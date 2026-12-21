# piu_mosso

*più mosso*: "more motion", faster. Fast single-cell utilities: FAISS nearest neighbours, a fast UMAP and Seurat v3
highly variable gene selection across several AnnDatas.

piu_mosso is free software, licensed under the GNU Lesser General Public License, version 3 or (at your option) any
later version (LGPL-3.0-or-later). The LGPL builds on the GNU General Public License, version 3;
[LICENSE](https://github.com/NingWang1729/piu_mosso/blob/master/LICENSE) holds both texts.

## Install

```bash
pip install piu-mosso
```

piu_mosso needs Python 3.11 or later.

For development, an editable install with the test dependencies (scanpy, pytest):

```bash
pip install -e ".[test]"
```

### GPU UMAP

The UMAP's spectral start and layout can run on a CUDA GPU with CuPy. Install one of the two extras, matching the
GPU's driver (a CUDA 13 driver for `cuda13`); both install the `cupy` module, so never both:

```bash
pip install "piu-mosso[cuda12]"   # or "piu-mosso[cuda13]"
```

Then pass `use_gpu=True` to `piu_mosso.tl.umap` or `piu_mosso.umap_embedding`. Without CuPy that raises ImportError
naming the extras (Python's convention for a missing optional dependency); without a usable GPU, RuntimeError. The GPU
layout follows umap-learn's updates and scanpy's defaults, moving both cells of each sampled edge, but it is not equal
to the CPU layout: updates are synchronous within each chunk of edges (8 chunks per epoch for 1,024 through
8,192 cells, 16 otherwise). A cell's summed move per chunk is
clipped to 4 times the learning rate, negative samples are drawn differently, and steps are summed in fixed point. In
exchange the layout is repeatable: from the same start, the same `random_state` gives the same layout on the same GPU
model with the same CUDA and CuPy versions (the CPU's parallel layout varies from run to run). The spectral start
itself can vary between runs where the graph has several connected components (their placement), on the GPU as on the
CPU.

### CPU spectral initialization

The CPU solver chooses its Lanczos workspace separately for each connected component.
For a two-dimensional layout, the default uses the integer square root of the component
size, with a minimum of 7 and a maximum of 64 vectors. To use more vectors, pass
`n_lanczos_vectors` to either UMAP entry point.

```python
piu_mosso.tl.umap(adata)                             # automatic, capped at 64 in 2D
piu_mosso.tl.umap(adata, n_lanczos_vectors="sqrt")   # umap-learn's uncapped rule
piu_mosso.tl.umap(adata, n_lanczos_vectors=128)      # request 128 vectors directly
```

For higher dimensions, the automatic and square-root rules keep a minimum of
`2 * (n_components + 1) + 1` even if that exceeds 64. An explicit integer must exceed
`n_components + 1`. Each component uses at most one vector per cell. A wider basis costs
more memory and can change the layout even with a fixed seed. GPU layouts and large
components that use LOBPCG keep their own settings.

### GPU spectral initialization

Both UMAP entry points accept `spectral_solver` with `use_gpu=True` and a spectral start.
The default needs only CuPy. No RAPIDS installation is required.

```python
piu_mosso.tl.umap(adata, use_gpu=True)  # automatic selection
piu_mosso.tl.umap(adata, use_gpu=True, spectral_solver="lobpcg")
```

- `"auto"` tries Lanczos for two-dimensional layouts on connected components of at least
  8,192 cells. It checks the eigenvectors and their residuals against the gaps around the plotting
  directions. If the check fails or CuPy runs out of memory, it warns and retries with the previous
  solver. For other dimensions or on retry it uses GPU LOBPCG from 10,000 cells and the CPU below.
- `"lobpcg"` selects the established GPU solver. It uses a smaller basis than Lanczos and can be
  useful when GPU memory is tight.
- `"lanczos"` requests GPU Lanczos and raises if the checks fail. Its 64-vector basis alone takes
  512 bytes per cell in double precision.

Both explicit choices leave components smaller than 64 cells on the existing CPU path. Changing the solver
can change a seeded layout. For GPU spectral starts, `adata.uns["umap"]["params"]["spectral_solver"]`
records the requested choice. In automatic mode different components can use different solvers.

### GPU nearest neighbours

The CuPy extra does not change the nearest-neighbour search. piu_mosso depends on `faiss-cpu`. FAISS's GPU build,
`faiss-gpu-cu12`, installs the same `faiss` module, so the two cannot share an environment (importing faiss fails when
both are installed). For GPU search, swap them:

```bash
pip uninstall faiss-cpu
pip install faiss-gpu-cu12
```

Then pass `use_gpu=True` to `piu_mosso.knn` or `piu_mosso.pp.neighbors`. faiss-gpu-cu12 has been tested next to the
`cuda12` extra.

## Usage

piu_mosso works on scanpy's AnnData objects and writes its results where scanpy does, so scanpy's other tools and
plots use them unchanged.

```python
import piu_mosso
import scanpy as sc

piu_mosso.pp.neighbors(adata, use_rep="X_pca")   # FAISS neighbours and the UMAP graph, where scanpy keeps them
piu_mosso.tl.umap(adata)                         # spectral start, parallel layout; writes .obsm["X_umap"]
sc.pl.umap(adata, color="cell_type")
```

Seurat v3 highly variable genes over several datasets together, from raw counts, without concatenating them or
loading them into memory:

```python
import anndata as ad

adatas = [ad.read_h5ad(path, backed="r") for path in ["part1.h5ad", "part2.h5ad"]]
hvg = piu_mosso.highly_variable_genes(adatas, n_top_genes=2000, batch_key="sample")
genes = hvg.index[hvg["highly_variable"]]
```

The lower-level functions are `piu_mosso.knn` (nearest neighbours of an array), `piu_mosso.umap_connectivities` and
`piu_mosso.knn_distance_matrix` (scanpy's graph and distances from them) and `piu_mosso.umap_embedding` (the layout of
a graph). Their docstrings give the details.

## Changes and citation

[CHANGELOG.md](https://github.com/NingWang1729/piu_mosso/blob/master/CHANGELOG.md) lists the changes in each release. To
cite piu_mosso, see [CITATION.cff](https://github.com/NingWang1729/piu_mosso/blob/master/CITATION.cff) (GitHub's "Cite
this repository" button reads it). Releases are archived on Zenodo under the concept DOI
[10.5281/zenodo.24576962](https://doi.org/10.5281/zenodo.24576962), which always resolves to the latest version.

## Tests

```bash
bash tests/run_tests.sh [pytest arguments]   # in the active environment
```

## Third-party code

src/piu_mosso/spectral.py holds a copy of umap-learn's spectral layout (umap/spectral.py, version 0.5.12), adapted for
CPU and GPU solver selection and failure handling. umap-learn is Copyright (c) 2017, Leland McInnes, under the
BSD 3-Clause License. The full notice
is at the top of that file.

src/piu_mosso/layout.py follows umap-learn's simplicial_set_embedding (umap/umap_.py) step by step, under the same
licence. The CUDA kernel in src/piu_mosso/gpu_layout.py follows umap-learn's _optimize_layout_euclidean_single_epoch
(umap/layouts.py) per edge, under the same licence.

src/piu_mosso/tl.py chooses the representation of a neighbour graph as scanpy's _choose_representation does
(scanpy/tools/_utils.py), Copyright (c) 2025 scverse and Copyright (c) 2017 F. Alexander Wolf, P. Angerer, Theis Lab,
under the BSD 3-Clause License.

piu_mosso.highly_variable_genes follows scanpy's Seurat v3 selection (scanpy/preprocessing/_highly_variable_genes.py),
Copyright (c) 2025 scverse and Copyright (c) 2017 F. Alexander Wolf, P. Angerer, Theis Lab, under the BSD 3-Clause
License; the full notice is in piu_mosso/hvg.py.
