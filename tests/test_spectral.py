"""
piu_mosso: fast single-cell utilities
Copyright (C) 2026 Ning Wang

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import sys

import numpy as np
import pytest
import scipy.sparse
import umap.spectral
from sklearn.utils import check_random_state

import piu_mosso.gpu_spectral
import piu_mosso.spectral
from piu_mosso import knn, umap_connectivities
from piu_mosso.spectral import choose_eigensolver, spectral_layout


def cupy_gpu_available():
    """Whether CuPy imports and sees a CUDA GPU (GPU tests are skipped otherwise)."""
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no CuPy, or no usable CUDA
        return False


HAS_CUPY_GPU = cupy_gpu_available()
needs_gpu = pytest.mark.skipif(not HAS_CUPY_GPU, reason="needs CuPy and a CUDA GPU")


def clustered_graph(n_clusters, cells_per_cluster, separation, seed=0):
    """Data in Gaussian clusters and its UMAP graph (15 neighbours); far-apart clusters give separate components."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=separation, size=(n_clusters, 10))
    noise = rng.normal(size=(n_clusters * cells_per_cluster, 10))
    X = (centers.repeat(cells_per_cluster, axis=0) + noise).astype(np.float32)
    return X, umap_connectivities(*knn(X, 14)).tocoo()


# Tests of an internal rule: the size at which the solver switches, checked without building graphs of millions
# of cells. The behaviour (lobpcg gives the same layout) is tested below.
@pytest.mark.parametrize(
    ("n_vertices", "expected"),
    [
        (1_000, "eigsh"),
        (1_600_000, "eigsh"),
        (1_700_000, "lobpcg"),  # eigsh's Lanczos basis would pass 2^31 - 1 entries
        (2_500_000, "lobpcg"),  # umap-learn's own switch, from 2,000,000
    ],
)
def test_eigensolver_switches_where_arpack_would_overflow(n_vertices, expected):
    assert choose_eigensolver(n_vertices, 2) == expected


def test_eigensolver_switches_at_the_first_overflowing_size():
    # int(sqrt(n)) = 1290 here: 1,664,716 x 1290 = 2,147,483,640 <= 2^31 - 1 = 2,147,483,647 < 1,664,717 x 1290
    assert choose_eigensolver(1_664_716, 2) == "eigsh"
    assert choose_eigensolver(1_664_717, 2) == "lobpcg"


@pytest.mark.parametrize(
    ("n_clusters", "separation"), [(1, 1.0), (12, 100.0)], ids=["one_component", "many_components"]
)
def test_spectral_layout_equals_umap_learn(n_clusters, separation):
    X, graph = clustered_graph(n_clusters, 1200 // n_clusters, separation)
    expected = umap.spectral.spectral_layout(X, graph, 2, check_random_state(0))
    result = spectral_layout(X, graph, 2, check_random_state(0))
    np.testing.assert_array_equal(result, expected)


def test_lobpcg_layout_spans_the_same_space_as_eigsh(monkeypatch):
    # Large graphs use lobpcg; forced here on a small one, its eigenvectors span eigsh's (up to sign and rotation)
    X, graph = clustered_graph(1, 1000, 1.0)
    eigsh_layout = spectral_layout(X, graph, 2, check_random_state(0))
    monkeypatch.setattr(piu_mosso.spectral, "choose_eigensolver", lambda n_vertices, dim: "lobpcg")
    lobpcg_layout = spectral_layout(X, graph, 2, check_random_state(0))
    # Projecting one basis onto the other keeps its length when the spaces are the same
    q_eigsh, _ = np.linalg.qr(eigsh_layout)
    q_lobpcg, _ = np.linalg.qr(lobpcg_layout)
    np.testing.assert_allclose(np.linalg.svd(q_eigsh.T @ q_lobpcg, compute_uv=False), 1.0, atol=1e-3)


def test_tiny_components_are_placed_at_random_as_umap_learn():
    # Components too small for an eigensolver (fewer than 2 dim cells) are placed at random near their centroid's
    # position, as umap-learn does, not treated as a failure
    sizes = [300, 5, 4, 3, 1, 2, 6, 200]
    rng = np.random.default_rng(2)
    blocks = [scipy.sparse.random(n, n, density=0.5, random_state=rng) for n in sizes]
    graph = scipy.sparse.block_diag([block + block.T for block in blocks])
    X = rng.normal(size=(graph.shape[0], 5))
    expected = umap.spectral.spectral_layout(X, graph.tocoo(), 2, check_random_state(0))
    np.testing.assert_array_equal(spectral_layout(X, graph.tocoo(), 2, check_random_state(0)), expected)


@pytest.mark.parametrize("solver", ["eigsh", "lobpcg"])
def test_failed_eigensolver_raises_naming_pca(monkeypatch, solver):
    # One iteration is too few for either solver to converge; umap-learn would fall back to a random start
    X, graph = clustered_graph(1, 1000, 1.0)
    monkeypatch.setattr(piu_mosso.spectral, "choose_eigensolver", lambda n_vertices, dim: solver)
    with pytest.raises(RuntimeError, match="init='pca'.*init_pos='pca'"):
        spectral_layout(X, graph, 2, check_random_state(0), maxiter=1)


def test_use_gpu_without_cupy_raises_naming_the_extra(monkeypatch):
    # sys.modules[name] = None makes `import cupy` fail, whether or not CuPy is installed
    monkeypatch.setitem(sys.modules, "cupy", None)
    X, graph = clustered_graph(1, 300, 1.0)
    with pytest.raises(ImportError, match=r"piu-mosso\[cuda12\]"):
        spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True)


def subspace_cosines(layout, reference):
    """Cosines of the principal angles between the column spaces of two layouts (1 = the same space; eigenvectors
    are defined up to sign, and up to rotation where eigenvalues are close)."""
    q_layout, _ = np.linalg.qr(layout)
    q_reference, _ = np.linalg.qr(reference)
    return np.linalg.svd(q_layout.T @ q_reference, compute_uv=False)


@pytest.fixture
def gpu_solves(monkeypatch):
    """(size, tol) of each component the GPU eigensolver is called on during a test."""
    calls = []
    solve = piu_mosso.gpu_spectral.lobpcg_eigenpairs

    def counting(graph, *args, **kwargs):
        calls.append((graph.shape[0], kwargs["tol"]))
        return solve(graph, *args, **kwargs)

    monkeypatch.setattr(piu_mosso.gpu_spectral, "lobpcg_eigenpairs", counting)
    return calls


@needs_gpu
def test_gpu_layout_has_the_cpu_eigenvectors(gpu_solves):
    # 12,000 cells: above GPU_SPECTRAL_MIN_CELLS, so solved on the GPU; its eigenvectors span the CPU's space within
    # the solvers' tolerance (eigsh on the CPU, lobpcg on the GPU, both 1e-4)
    X, graph = clustered_graph(1, 12_000, 1.0)
    cpu = spectral_layout(X, graph, 2, check_random_state(0))
    gpu = spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True, spectral_solver="lobpcg")
    # Solved once, on the GPU, at the GPU's default tolerance
    assert gpu_solves == [(12_000, 1e-5)]
    assert gpu.shape == cpu.shape
    assert subspace_cosines(gpu, cpu).min() > 0.999


def test_components_below_the_gpu_size_keep_the_cpu_result(monkeypatch, gpu_solves):
    # Runs without a GPU: the CuPy check is skipped, and a 1,000-cell graph never reaches the GPU solver
    monkeypatch.setattr(piu_mosso.spectral, "check_cupy", lambda: None)
    X, graph = clustered_graph(1, 1000, 1.0)
    cpu = spectral_layout(X, graph, 2, check_random_state(0))
    np.testing.assert_array_equal(spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True), cpu)
    assert gpu_solves == []


@needs_gpu
def test_gpu_layout_of_separate_components_is_finite(monkeypatch, gpu_solves):
    monkeypatch.setattr(piu_mosso.spectral, "GPU_SPECTRAL_MIN_CELLS", 500)
    X, graph = clustered_graph(2, 1000, 100.0)
    cpu = spectral_layout(X, graph, 2, check_random_state(0))
    gpu = spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True)
    assert [size for size, _ in gpu_solves] == [1000, 1000]
    assert gpu.shape == cpu.shape
    assert np.isfinite(gpu).all()


@needs_gpu
def test_failed_gpu_eigensolver_raises_naming_pca(monkeypatch, gpu_solves):
    # One iteration is too few for lobpcg to converge
    monkeypatch.setattr(piu_mosso.spectral, "GPU_SPECTRAL_MIN_CELLS", 500)
    X, graph = clustered_graph(1, 1000, 1.0)
    with pytest.raises(RuntimeError, match="init='pca'.*init_pos='pca'"):
        spectral_layout(X, graph, 2, check_random_state(0), maxiter=1, use_gpu=True)
    assert [size for size, _ in gpu_solves] == [1000]


@needs_gpu
def test_a_given_tolerance_overrides_the_gpu_default(monkeypatch, gpu_solves):
    monkeypatch.setattr(piu_mosso.spectral, "GPU_SPECTRAL_MIN_CELLS", 500)
    X, graph = clustered_graph(1, 1000, 1.0)
    spectral_layout(X, graph, 2, check_random_state(0), tol=1e-4, use_gpu=True)
    assert gpu_solves == [(1000, 1e-4)]


@needs_gpu
def test_running_out_of_gpu_memory_raises_naming_the_alternatives(monkeypatch):
    import cupy
    import cupyx.scipy.sparse.linalg

    def out_of_memory(*args, **kwargs):
        raise cupy.cuda.memory.OutOfMemoryError(2**40, 0)

    monkeypatch.setattr(cupyx.scipy.sparse.linalg, "lobpcg", out_of_memory)
    monkeypatch.setattr(piu_mosso.spectral, "GPU_SPECTRAL_MIN_CELLS", 500)
    X, graph = clustered_graph(1, 1000, 1.0)
    with pytest.raises(RuntimeError, match="use_gpu=False.*init='pca'"):
        spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True)


def test_lanczos_checks_the_edges_of_the_retained_space():
    # Repeated eigenvalues within the plotted plane are harmless. A tie with the
    # first discarded direction makes the choice of plane ambiguous.
    valid = piu_mosso.gpu_spectral._valid_lanczos
    vectors = np.eye(4)
    degrees = vectors[:, 0]
    residuals = np.zeros(4)
    values = np.array([0., 0.1, 0.1, 0.2])
    assert valid(values, vectors, residuals, degrees)
    assert not valid(np.array([0., 0.1, 0.2, 0.2]), vectors, residuals, degrees)
    assert not valid(values, vectors, residuals, vectors[:, 1])
    assert not valid(values, vectors, residuals + np.nan, degrees)
    assert not valid(values, vectors, residuals + 1e-4, degrees)


@needs_gpu
def test_auto_uses_lanczos_on_a_separated_graph(gpu_solves):
    X, graph = clustered_graph(1, 12_000, 1.0)
    reference = spectral_layout(X, graph, 2, check_random_state(0))
    auto = spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True)
    explicit = spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True, spectral_solver="lanczos")
    assert gpu_solves == []
    np.testing.assert_array_equal(auto, explicit)
    assert subspace_cosines(auto, reference).min() > 0.999


@needs_gpu
@pytest.mark.parametrize("n, fallback", [(8192, "cpu"), (12_000, "lobpcg")])
def test_rejected_lanczos_preserves_seeded_fallback(monkeypatch, n, fallback):
    X, graph = clustered_graph(1, n, 1.0)
    monkeypatch.setattr(piu_mosso.gpu_spectral, "_valid_lanczos", lambda *args: False)
    starts = []
    solve = piu_mosso.gpu_spectral.lobpcg_eigenpairs

    def record_start(graph, degrees, start, **kwargs):
        starts.append(start.copy())
        return solve(graph, degrees, start, **kwargs)

    monkeypatch.setattr(piu_mosso.gpu_spectral, "lobpcg_eigenpairs", record_start)
    rng = check_random_state(7)
    expected_rng = check_random_state(7)
    # GPU fallback retains the uncapped CPU start even when CPU-only calls use the new cap.
    kwargs = dict(n_lanczos_vectors="sqrt") if fallback == "cpu" else dict(use_gpu=True, spectral_solver="lobpcg")
    expected = spectral_layout(X, graph, 2, expected_rng, **kwargs)
    with pytest.warns(UserWarning, match="Lanczos"):
        actual = spectral_layout(X, graph, 2, rng, use_gpu=True)
    if fallback == "cpu":
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_array_equal(starts[0], starts[1])
        # Repeated GPU reductions can differ in the last digits of float64.
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
    assert rng.rand() == expected_rng.rand()
    with pytest.raises(RuntimeError, match="Lanczos"):
        spectral_layout(X, graph, 2, check_random_state(7), use_gpu=True, spectral_solver="lanczos")


@needs_gpu
def test_weak_bridge_requires_an_accurate_plane_or_rejection():
    from scipy.linalg import eigh_tridiagonal

    # A near-disconnected path can return plausible eigenvalues while missing
    # the direction separating the two halves. Compare to a direct solution.
    edges = np.ones(999)
    edges[499] = 1e-4
    graph = scipy.sparse.diags([edges, edges], [-1, 1])
    laplacian, degrees = scipy.sparse.csgraph.laplacian(graph, normed=True, return_diag=True)
    _, reference = eigh_tridiagonal(
        laplacian.diagonal(), laplacian.diagonal(1), select="i", select_range=(0, 2)
    )
    result = piu_mosso.gpu_spectral.lanczos_layout(laplacian.tocsr(), degrees, 2, 0, 4096, auto=True)
    if result is not None:
        assert subspace_cosines(result, reference[:, 1:]).min() > 0.999


@needs_gpu
def test_lanczos_out_of_memory_retries_only_in_auto(monkeypatch):
    import cupy

    import cupyx.scipy.sparse.linalg

    def out_of_memory(*args, **kwargs):
        raise cupy.cuda.memory.OutOfMemoryError(2**40, 0)

    monkeypatch.setattr(cupyx.scipy.sparse.linalg, "eigsh", out_of_memory)
    X, graph = clustered_graph(1, 8192, 1.0)
    with pytest.warns(UserWarning, match="CPU"):
        result = spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True)
    assert np.isfinite(result).all()
    with pytest.raises(cupy.cuda.memory.OutOfMemoryError):
        spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True, spectral_solver="lanczos")


@pytest.mark.parametrize("large", [8192, 100_001])
def test_auto_selects_per_component(monkeypatch, large):
    # Exercise dispatch without a device. One component is too small for auto,
    # while the other reaches Lanczos and must not be passed to LOBPCG.
    monkeypatch.setattr(piu_mosso.spectral, "check_cupy", lambda: None)
    sizes = []

    def solve(L, *args, **kwargs):
        sizes.append(L.shape[0])
        return np.ones((L.shape[0], 2))

    monkeypatch.setattr(piu_mosso.gpu_spectral, "lanczos_layout", solve)
    monkeypatch.setattr(piu_mosso.gpu_spectral, "lobpcg_eigenpairs", lambda *a, **kw: pytest.fail("unexpected LOBPCG"))
    small = 100
    graphs = [scipy.sparse.diags([np.ones(n - 1)] * 2, [-1, 1]) for n in (small, large)]
    graph = scipy.sparse.block_diag(graphs)
    X = np.arange(small + large).reshape(-1, 1)
    result = spectral_layout(X, graph, 2, check_random_state(0), use_gpu=True)
    assert sizes == [large]
    assert np.isfinite(result).all()


@pytest.mark.parametrize("limit, width", [(5000, 60), (10_500, 100)])
def test_explicit_width_cannot_overflow_arpack(monkeypatch, limit, width):
    X, graph = clustered_graph(1, 100, 1.0)
    monkeypatch.setattr(piu_mosso.spectral, "ARPACK_MAX_ENTRIES", limit)
    with pytest.raises(ValueError, match="ARPACK"):
        spectral_layout(X, graph, 2, check_random_state(0), n_lanczos_vectors=width)


@pytest.mark.parametrize("gpu", [False, True])
def test_unused_lanczos_width_warns(monkeypatch, gpu):
    X, graph = clustered_graph(1, 100, 1.0)
    monkeypatch.setattr(piu_mosso.spectral, "check_cupy", lambda: None)
    if not gpu:
        monkeypatch.setattr(piu_mosso.spectral, "choose_eigensolver", lambda n, dim: "lobpcg")
    with pytest.warns(UserWarning, match="n_lanczos_vectors"):
        result = spectral_layout(X, graph, 2, check_random_state(0), use_gpu=gpu, n_lanczos_vectors=32)
    assert np.isfinite(result).all()
