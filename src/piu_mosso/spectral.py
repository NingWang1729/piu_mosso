"""
The spectral start of the UMAP layout: umap-learn's spectral layout with CPU and GPU solvers.

1. The eigensolver is lobpcg wherever ARPACK (scipy's eigsh) would overflow its 32-bit indices, not only from
   2,000,000 vertices on (see choose_eigensolver).
2. A failed eigensolver raises RuntimeError, naming init="pca" as the fix, instead of warning and falling back to a
   random start.

3. GPU spectral starts can use Lanczos or LOBPCG on the normalized Laplacian.

multi_component_layout, spectral_layout and _spectral_layout are copied from umap-learn 0.5.12 (umap/spectral.py),
adapted for solver selection and failure handling. umap-learn is distributed under the BSD 3-Clause License:

Copyright (c) 2017, Leland McInnes
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The changes and the rest of this file are part of piu_mosso: fast single-cell utilities.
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

import warnings

import numpy as np

import scipy.sparse
import scipy.sparse.csgraph
import scipy.sparse.linalg
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import pairwise_distances
from umap.spectral import component_layout

from piu_mosso import gpu_spectral
from piu_mosso._cupy import check_cupy

# ARPACK indexes its work arrays with 32-bit signed integers
ARPACK_MAX_ENTRIES = 2**31 - 1
# umap-learn's own switch from eigsh to lobpcg
UMAP_LOBPCG_MIN_VERTICES = 2_000_000
# Limit the automatic 2D float64 basis to 512 bytes per cell. Higher dimensions keep their minimum.
CPU_LANCZOS_CAP = 64
# Leave small components on CPU to avoid GPU setup costs.
AUTO_LANCZOS_MIN_CELLS = 8192
# Below this size LOBPCG setup costs more than the CPU solve in automatic mode.
GPU_SPECTRAL_MIN_CELLS = 10_000
# LOBPCG's default tolerance on the GPU: at the CPU's 1e-4 it leaves the second eigenvector less converged than
# ARPACK's eigsh (which the CPU uses below 1.66M cells), and the layout's clusters come out less coherent; 1e-5 gives
# eigsh's eigenvectors at little extra cost on a GPU
GPU_SPECTRAL_TOL = 1e-5


def choose_eigensolver(n_vertices, dim):
    """
    The eigensolver for the spectral layout of a connected graph of n_vertices in dim dimensions: "lobpcg" from
    umap-learn's 2,000,000 vertices on, or wherever eigsh's Lanczos basis would overflow ARPACK; else "eigsh".

    Keep the original switch even when the CPU cap reduces the workspace. Before capping, eigsh keeps
    ncv = max(2 (dim + 1) + 1, int(sqrt(n_vertices))) Lanczos vectors of n_vertices values (the ncv
    umap-learn passes), one work array indexed with 32-bit integers. n_vertices x ncv passes 2^31 - 1 from about
    1,660,000 vertices on, where ARPACK crashes the process (a segmentation fault, not a Python error).
    """
    n_lanczos_vectors = max(2 * (dim + 1) + 1, int(np.sqrt(n_vertices)))
    if n_vertices >= UMAP_LOBPCG_MIN_VERTICES or n_vertices * n_lanczos_vectors > ARPACK_MAX_ENTRIES:
        return "lobpcg"
    return "eigsh"


def _lanczos_width(n, k, requested):
    """Choose eigsh's workspace for one component. k includes the trivial eigenvector."""
    if requested in ("auto", "sqrt"):
        width = int(np.sqrt(n))
        if requested == "auto":
            width = min(width, CPU_LANCZOS_CAP)
        width = max(2 * k + 1, width)
    else:
        width = int(requested)
    width = min(n, width)
    # An explicit width can exceed the square-root basis checked by choose_eigensolver.
    # ARPACK indexes the basis and its symmetric WORKL array (ncv**2 + 8*ncv) with signed integers.
    if max(n * width, width * (width + 8)) > ARPACK_MAX_ENTRIES:
        raise ValueError("n_lanczos_vectors exceeds ARPACK's indexing limit. Choose a smaller width.")
    return width


def multi_component_layout(
    data,
    graph,
    n_components,
    component_labels,
    dim,
    random_state,
    metric="euclidean",
    metric_kwds={},
    init="random",
    tol=0.0,
    maxiter=0,
    use_gpu=False,
    spectral_solver="auto",
    n_lanczos_vectors="auto",
):
    """Specialised layout algorithm for dealing with graphs with many connected components.
    This will first find relative positions for the components by spectrally embedding
    their centroids, then spectrally embed each individual connected component positioning
    them according to the centroid embeddings. This provides a decent embedding of each
    component while placing the components in good relative positions to one another.

    Parameters
    ----------
    data: array of shape (n_samples, n_features)
        The source data -- required so we can generate centroids for each
        connected component of the graph.

    graph: sparse matrix
        The adjacency matrix of the graph to be embedded.

    n_components: int
        The number of distinct components to be layed out.

    component_labels: array of shape (n_samples)
        For each vertex in the graph the label of the component to
        which the vertex belongs.

    dim: int
        The chosen embedding dimension.

    metric: string or callable (optional, default 'euclidean')
        The metric used to measure distances among the source data points.

    metric_kwds: dict (optional, default {})
        Keyword arguments to be passed to the metric function.

    init: string, either "random" or "tsvd"
        Indicates to initialize the eigensolver. Use "random" (the default) to
        use uniformly distributed random initialization; use "tsvd" to warm-start the
        eigensolver with singular vectors of the Laplacian associated to the largest
        singular values. This latter option also forces usage of the LOBPCG eigensolver;
        with the former, ARPACK's solver ``eigsh`` will be used for smaller Laplacians.

    tol: float, default chosen by implementation
        Stopping tolerance for the numerical algorithm computing the embedding.

    maxiter: int, default chosen by implementation
        Number of iterations the numerical algorithm will go through at most as it
        attempts to compute the embedding.

    use_gpu: bool (piu_mosso)
        Enable GPU solvers as described in spectral_layout.

    Returns
    -------
    embedding: array of shape (n_samples, dim)
        The initial embedding of ``graph``.
    """

    result = np.empty((graph.shape[0], dim), dtype=np.float32)

    if n_components > 2 * dim:
        meta_embedding = component_layout(
            data,
            n_components,
            component_labels,
            dim,
            random_state,
            metric=metric,
            metric_kwds=metric_kwds,
        )
    else:
        k = int(np.ceil(n_components / 2.0))
        base = np.hstack([np.eye(k), np.zeros((k, dim - k))])
        meta_embedding = np.vstack([base, -base])[:n_components]

    for label in range(n_components):
        component_graph = graph.tocsr()[component_labels == label, :].tocsc()
        component_graph = component_graph[:, component_labels == label].tocoo()

        distances = pairwise_distances([meta_embedding[label]], meta_embedding)
        data_range = distances[distances > 0.0].min() / 2.0

        if component_graph.shape[0] < 2 * dim or component_graph.shape[0] <= dim + 1:
            result[component_labels == label] = (
                random_state.uniform(
                    low=-data_range,
                    high=data_range,
                    size=(component_graph.shape[0], dim),
                )
                + meta_embedding[label]
            )
        else:
            component_embedding = _spectral_layout(
                data=None,
                graph=component_graph,
                dim=dim,
                random_state=random_state,
                metric=metric,
                metric_kwds=metric_kwds,
                init=init,
                tol=tol,
                maxiter=maxiter,
                use_gpu=use_gpu,
                spectral_solver=spectral_solver,
                n_lanczos_vectors=n_lanczos_vectors,
            )
            expansion = data_range / np.max(np.abs(component_embedding))
            component_embedding *= expansion
            result[component_labels == label] = (
                component_embedding + meta_embedding[label]
            )

    return result


def spectral_layout(
    data,
    graph,
    dim,
    random_state,
    metric="euclidean",
    metric_kwds={},
    tol=0.0,
    maxiter=0,
    use_gpu=False,
    spectral_solver="auto",
    n_lanczos_vectors="auto",
):
    """
    Given a graph compute the spectral embedding of the graph. This is
    simply the eigenvectors of the laplacian of the graph. Here we use the
    normalized laplacian.

    Parameters
    ----------
    data: array of shape (n_samples, n_features)
        The source data

    graph: sparse matrix
        The (weighted) adjacency matrix of the graph as a sparse matrix.

    dim: int
        The dimension of the space into which to embed.

    random_state: numpy RandomState or equivalent
        A state capable being used as a numpy random state.

    tol: float, default chosen by implementation
        Stopping tolerance for the numerical algorithm computing the embedding.

    maxiter: int, default chosen by implementation
        Number of iterations the numerical algorithm will go through at most as it
        attempts to compute the embedding.

    use_gpu: bool (piu_mosso, default False)
        Enable GPU eigensolvers. Requires CuPy and a CUDA GPU.

    spectral_solver: {"auto", "lanczos", "lobpcg"}
        In auto mode try Lanczos for 2D components of at least 8,192 cells.
        Otherwise or on rejection, use GPU LOBPCG from 10,000 cells and CPU below.
        Explicit GPU solvers apply from 64 cells, leaving tiny components on CPU.

    n_lanczos_vectors: "auto", "sqrt", or int
        CPU eigsh workspace per component. "auto" caps the square-root term at 64,
        "sqrt" leaves it uncapped. An integer overrides both rules and must exceed dim + 1.
        GPU layouts and LOBPCG ignore this option.

    Returns
    -------
    embedding: array of shape (n_vertices, dim)
        The spectral embedding of the graph.

    piu_mosso: Raises RuntimeError if the eigensolver fails (umap-learn warns and starts at random instead).
    """
    validate_spectral_solver(spectral_solver, use_gpu, n_lanczos_vectors, dim)
    if use_gpu:
        if n_lanczos_vectors != "auto":
            warnings.warn("GPU layouts ignore n_lanczos_vectors. Use use_gpu=False for CPU Lanczos.")
        check_cupy()
    return _spectral_layout(
        data=data,
        graph=graph,
        dim=dim,
        random_state=random_state,
        metric=metric,
        metric_kwds=metric_kwds,
        init="random",
        tol=tol,
        maxiter=maxiter,
        use_gpu=use_gpu,
        spectral_solver=spectral_solver,
        n_lanczos_vectors=n_lanczos_vectors,
    )


def _spectral_layout(
    data,
    graph,
    dim,
    random_state,
    metric="euclidean",
    metric_kwds={},
    init="random",
    method=None,
    tol=0.0,
    maxiter=0,
    use_gpu=False,
    spectral_solver="auto",
    n_lanczos_vectors="auto",
):
    """General implementation of the spectral embedding of the graph, derived as
    a subset of the eigenvectors of the normalized Laplacian of the graph. The numerical
    method for computing the eigendecomposition is chosen through heuristics.

    Parameters
    ----------
    data: array of shape (n_samples, n_features)
        The source data

    graph: sparse matrix
        The (weighted) adjacency matrix of the graph as a sparse matrix.

    dim: int
        The dimension of the space into which to embed.

    random_state: numpy RandomState or equivalent
        A state capable being used as a numpy random state.

    metric: string or callable (optional, default 'euclidean')
        The metric used to measure distances among the source data points.
        Used only if the multiple connected components are found in the
        graph.

    metric_kwds: dict (optional, default {})
        Keyword arguments to be passed to the metric function.
        If metric is 'precomputed', 'linkage' keyword can be used to specify
        'average', 'complete', or 'single' linkage. Default is 'average'.
        Used only if the multiple connected components are found in the
        graph.

    init: string, either "random" or "tsvd"
        Indicates to initialize the eigensolver. Use "random" (the default) to
        use uniformly distributed random initialization; use "tsvd" to warm-start the
        eigensolver with singular vectors of the Laplacian associated to the largest
        singular values. This latter option also forces usage of the LOBPCG eigensolver;
        with the former, ARPACK's solver ``eigsh`` will be used for smaller Laplacians.

    method: string -- either "eigsh" or "lobpcg" -- or None
        Name of the eigenvalue computation method to use to compute the spectral
        embedding. If left to None (or empty string), as by default, the method is
        chosen from the number of vectors in play: larger vector collections are
        handled with lobpcg, smaller collections with eigsh. Method names correspond
        to SciPy routines in scipy.sparse.linalg.

    tol: float, default chosen by implementation
        Stopping tolerance for the numerical algorithm computing the embedding.

    maxiter: int, default chosen by implementation
        Number of iterations the numerical algorithm will go through at most as it
        attempts to compute the embedding.

    use_gpu: bool (piu_mosso)
        Enable GPU solvers as described in spectral_layout.

    Returns
    -------
    embedding: array of shape (n_vertices, dim)
        The spectral embedding of the graph.

    piu_mosso: Raises RuntimeError if the eigensolver fails (umap-learn warns and starts at random instead).
    """
    n_samples = graph.shape[0]
    n_components, labels = scipy.sparse.csgraph.connected_components(graph)

    if n_components > 1:
        return multi_component_layout(
            data,
            graph,
            n_components,
            labels,
            dim,
            random_state,
            metric=metric,
            metric_kwds=metric_kwds,
            use_gpu=use_gpu,
            spectral_solver=spectral_solver,
            n_lanczos_vectors=n_lanczos_vectors,
        )

    sqrt_deg = np.sqrt(np.asarray(graph.sum(axis=0)).squeeze())
    # Choose per component. Lanczos uses a 64-vector basis (512 bytes per
    # cell in float64). Keep smaller components on CPU for either explicit solver.
    if spectral_solver == "auto":
        lanczos = use_gpu and dim == 2 and n_samples >= AUTO_LANCZOS_MIN_CELLS
        use_lobpcg = use_gpu and n_samples >= GPU_SPECTRAL_MIN_CELLS
    else:
        lanczos = spectral_solver == "lanczos" and n_samples >= gpu_spectral.LANCZOS_BASIS
        use_lobpcg = spectral_solver == "lobpcg" and n_samples >= gpu_spectral.LANCZOS_BASIS
    if lanczos or not use_lobpcg or init == "tsvd":
        # standard Laplacian
        # D = scipy.sparse.spdiags(diag_data, 0, graph.shape[0], graph.shape[0])
        # L = D - graph
        # Normalized Laplacian
        I = scipy.sparse.identity(graph.shape[0], dtype=np.float64)
        D = scipy.sparse.spdiags(1.0 / sqrt_deg, 0, graph.shape[0], graph.shape[0])
        L = I - D * graph * D
        if not scipy.sparse.issparse(L):
            L = np.asarray(L)

    k = dim + 1
    gen = (
        random_state
        if isinstance(random_state, (np.random.Generator, np.random.RandomState))
        else np.random.default_rng(seed=random_state)
    )
    if not method:
        # piu_mosso: lobpcg also wherever eigsh would overflow ARPACK (umap-learn: from 2,000,000 vertices on);
        # n_samples, as the host L is not built on the GPU path
        method = choose_eigensolver(n_samples, dim)

    try:
        if init == "random":
            # piu_mosso: n_samples, as the host L is not built on the GPU path (umap-learn: L.shape[0])
            X = gen.normal(size=(n_samples, k))
        elif init == "tsvd":
            X = TruncatedSVD(
                n_components=k,
                random_state=random_state,
                # algorithm="arpack"
            ).fit_transform(L)
        else:
            raise ValueError(
                "The init parameter must be either 'random' or 'tsvd': "
                f"{init} is invalid."
            )
        # For such a normalized Laplacian, the first eigenvector is always
        # proportional to sqrt(degrees). We thus replace the first t-SVD guess
        # with the exact value.
        X[:, 0] = sqrt_deg / np.linalg.norm(sqrt_deg)

        # Draw X first so success and fallback consume the same random numbers.
        if lanczos:
            result = gpu_spectral.lanczos_layout(L, sqrt_deg, dim, tol, maxiter, auto=spectral_solver == "auto")
            if result is not None:
                return result
            if spectral_solver == "lanczos":
                raise RuntimeError("Lanczos failed the spectral checks. Try spectral_solver='lobpcg'.")
            fallback = "GPU LOBPCG" if use_lobpcg else "the CPU solver"
            warnings.warn(f"Lanczos could not verify a spectral start for {n_samples} cells. Retrying with {fallback}.")

        if use_lobpcg:
            # piu_mosso: CuPy's LOBPCG does not warn when it stops short of tol; raise as the CPU path's warning does
            # (residuals are recomputed, so 10% slack above tol)
            method = "lobpcg on the GPU"
            tol = tol or GPU_SPECTRAL_TOL
            eigenvalues, eigenvectors, residuals = gpu_spectral.lobpcg_eigenpairs(
                graph, sqrt_deg, X, tol=tol, maxiter=maxiter or 5 * n_samples
            )
            if residuals.max() > 1.1 * tol:
                raise UserWarning(f"lobpcg on the GPU stopped with residuals {residuals} above tol {tol}")
        elif method == "eigsh":
            # GPU fallback keeps umap-learn's original CPU start.
            width = _lanczos_width(n_samples, k, "sqrt" if use_gpu else n_lanczos_vectors)
            eigenvalues, eigenvectors = scipy.sparse.linalg.eigsh(
                L,
                k,
                which="SM",
                ncv=width,
                tol=tol or 1e-4,
                v0=np.ones(L.shape[0]),
                maxiter=maxiter or graph.shape[0] * 5,
            )
        elif method == "lobpcg":
            if not use_gpu and n_lanczos_vectors != "auto":
                warnings.warn("This component uses LOBPCG and ignores n_lanczos_vectors.")
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    category=UserWarning,
                    message=r"(?ms).*not reaching the requested tolerance",
                    action="error",
                )
                eigenvalues, eigenvectors = scipy.sparse.linalg.lobpcg(
                    L,
                    np.asarray(X),
                    largest=False,
                    tol=tol or 1e-4,
                    maxiter=maxiter or 5 * graph.shape[0],
                )
        else:
            raise ValueError("Method should either be None, 'eigsh' or 'lobpcg'")

        order = np.argsort(eigenvalues)[1:k]
        return eigenvectors[:, order]
    except (scipy.sparse.linalg.ArpackError, UserWarning) as error:
        # piu_mosso: raise instead of warning and falling back to a random start (umap-learn)
        raise RuntimeError(
            f"The spectral start failed: the eigensolver ({method}) did not converge on a connected component of "
            f"{graph.shape[0]} cells, likely because of too small an eigengap. Start from a PCA instead with "
            f"init='pca' (init_pos='pca' in piu_mosso.tl.umap), or pass start coordinates"
        ) from error


def validate_spectral_solver(spectral_solver, use_gpu, n_lanczos_vectors, dim):
    """Check the solver before loading CUDA or building the graph Laplacian."""
    if isinstance(n_lanczos_vectors, str):
        valid = n_lanczos_vectors in ("auto", "sqrt")
    else:
        valid = isinstance(n_lanczos_vectors, (int, np.integer)) and n_lanczos_vectors > dim + 1
    if not valid:
        raise ValueError('n_lanczos_vectors must be "auto", "sqrt" or an integer greater than n_components + 1')
    if spectral_solver not in ("auto", "lobpcg", "lanczos"):
        raise ValueError("spectral_solver must be 'auto', 'lobpcg' or 'lanczos'")
    if spectral_solver != "auto" and not use_gpu:
        raise ValueError("An explicit spectral_solver requires use_gpu=True")
