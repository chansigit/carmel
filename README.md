# carmel

**C**-**A**ccelerated **R**NA **M**atrix **E**ngine and **L**ibrary.

A minimal scanpy-like single-cell toolkit on AnnData. The core steps run on the ECA engines, preprocessing on carmel's
own C kernels; plotting is scanpy's. Every slot carmel writes is the one scanpy writes, so `sc.pl` / `sc.get` read it.

| carmel | engine |
|---|---|
| `pp.pca` | [eca-pca](https://github.com/chansigit/eca-pca) (scales the HVGs itself: no `pp.scale`, X stays log-normalised) |
| `pp.neighbors` | [eca-neighbors](https://github.com/chansigit/eca-neighbors) exact kNN + [eca-umap](https://github.com/chansigit/eca-umap)'s fuzzy graph |
| `tl.umap` | eca-umap layout of that graph |
| `tl.leiden` | [eca-leiden](https://github.com/chansigit/eca-leiden) (deterministic: same labels for any thread count) |
| `tl.rank_genes_groups` | [eca-deg](https://github.com/chansigit/eca-deg) Wilcoxon |
| `read_h5ad`, `read_zarr` | carmel.io: whole or partial reads, chunks decoded in parallel |
| `pp.filter_cells`, `filter_genes`, `calculate_qc_metrics`, `normalize_total`, `log1p`, `highly_variable_genes` (seurat, cell_ranger, with or without `batch_key`) | carmel's C kernels: multithreaded, scanpy's results bit for bit |
| `pl.*`, `datasets`, HVG `seurat_v3` | scanpy |

## Reading files

```python
adata = cm.read_h5ad("x.h5ad")                                # everything, as anndata.read_h5ad
adata = cm.read_h5ad("x.h5ad", obs=slice(0, 10000))           # first 10,000 cells, every slot cut to them
adata = cm.read_h5ad("x.h5ad", obs=cells, var=genes,          # index arrays, masks or names
                     elems=["X", "obs/leiden", "obsm/X_umap"])  # only these slots
meta = cm.read_h5ad("x.h5ad", meta=True)                      # n_obs, n_vars, shapes, dtypes, nnz: no array read
adata = cm.read_zarr("x.zarr", obs=slice(0, 10000))           # same arguments for zarr stores
```

Only the bytes a request needs are read. gzip with or without shuffle (h5ad) and zstd (zarr, v2 or v3, sharded or not) chunks are inflated by
worker threads straight into the output arrays; other codecs go through h5py / zarr. On 16 CPUs, a 124k-cell file
(X and a counts layer, 393M nonzeros each, plus obsp and 150 obs columns), page cache warm:

| | anndata | carmel |
|---|---|---|
| h5ad, uncompressed (6.6 GB): whole file | 5.5 s | 2.5 s |
| h5ad, gzip (1.9 GB): whole file | 35.7 s | 6.1 s |
| zarr v3, sharded zstd (1.5 GB): whole store | 15.5 s | 3.4 s |
| h5ad gzip: first 10,000 cells (anndata: `backed="r"`, then `to_memory`) | 20.1 s, 4.3 GB peak | 1.6 s, 0.7 GB peak |
| h5ad gzip: `meta=True` (anndata: `backed="r"`) | 19.4 s | 0.1 s |
| h5ad shuffle + gzip (eca-pp `standardized.h5ad`, 103k × 101k, 213M nonzeros): X (h5py's three reads) | 7.9 s | 1.6 s |

## Preprocessing

`cm.pp.filter_cells`, `filter_genes`, `calculate_qc_metrics`, `normalize_total`, `log1p` and `highly_variable_genes`
take scanpy's arguments and leave the AnnData exactly as scanpy does: same slots, same dtypes, same floating-point
values. Every sum is taken in the order and precision of the scanpy / scipy / numba code it replaces (`carmel/_pp.h`),
elementwise maths is numpy's, and results do not depend on the thread count. Filters cut X and the CSR layers in one
parallel copy instead of anndata's. Inputs the kernels do not take (dense or CSC X, views, `seurat_v3`,
`exclude_highly_expressed`, ...) go to scanpy unchanged. With `batch_key`, each batch is read in place instead of copied. `python tests/test_pp.py` checks the equality.

Same 124k-cell counts (393M nonzeros), 16 CPUs; the six steps of the pbmc3k recipe, results identical:

| | scanpy (numba warm) | carmel |
|---|---|---|
| `filter_cells(min_genes=200)` | 10.8 s | 0.88 s |
| `filter_genes(min_cells=3)` | 16.7 s | 1.09 s |
| `calculate_qc_metrics(qc_vars=["mt"])` | 5.4 s | 0.87 s |
| `normalize_total(target_sum=1e4)` | 2.2 s | 0.21 s |
| `log1p` | 0.6 s | 0.07 s |
| `highly_variable_genes` (seurat) | 5.7 s | 1.33 s |
| total | 41 s | 4.5 s |
| `highly_variable_genes(batch_key=..., n_top_genes=2000)`, 27 batches: seurat / cell_ranger | 29.1 / 25.3 s | 3.37 / 2.56 s |

## Install

carmel compiles a small C extension (needs a C compiler with OpenMP, Cython and numpy). eca-pca is not on PyPI yet: install its wheel from the
[release](https://github.com/chansigit/eca-pca/releases) first (manylinux2014 wheels run on glibc 2.17, e.g. Sherlock).

```bash
pip install <eca_pca-...-manylinux2014_x86_64....whl>
pip install git+https://github.com/chansigit/carmel
```

## pbmc3k

Tutorial: [tutorials/pbmc3k.ipynb](tutorials/pbmc3k.ipynb), the classic scanpy / Seurat pbmc3k walkthrough (QC,
normalisation, PCA, graph, UMAP, Leiden, marker genes, annotation of the nine cell types) with carmel.

```python
import carmel as cm

adata = cm.datasets.pbmc3k()
cm.pp.filter_cells(adata, min_genes=200); cm.pp.filter_genes(adata, min_cells=3)
cm.pp.normalize_total(adata, target_sum=1e4); cm.pp.log1p(adata)
cm.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
cm.pp.pca(adata, n_comps=50)
cm.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
cm.tl.umap(adata)
cm.tl.leiden(adata, resolution=0.9)
cm.tl.rank_genes_groups(adata, "leiden")
cm.pl.umap(adata, color="leiden")
```

`python pbmc3k.py` runs the full tutorial (QC included), writes `figures/` and `pbmc3k_carmel.h5ad`, and checks the
result. On 16 CPUs (Sherlock, 2638 cells after QC): the five eca steps take 0.60 s together (PCA 0.20, graph 0.19,
UMAP 0.12, Leiden 0.05, DEG 0.04).

![umap](figures/umap_pbmc3k.png)
