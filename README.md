# carmel

A minimal scanpy-like single-cell toolkit on AnnData. The core steps run on the ECA engines; QC, normalisation, HVG
selection and plotting are scanpy's. Every slot carmel writes is the one scanpy writes, so `sc.pl` / `sc.get` read it.

| carmel | engine |
|---|---|
| `pp.pca` | [eca-pca](https://github.com/chansigit/eca-pca) (scales the HVGs itself: no `pp.scale`, X stays log-normalised) |
| `pp.neighbors` | [eca-neighbors](https://github.com/chansigit/eca-neighbors) exact kNN + [eca-umap](https://github.com/chansigit/eca-umap)'s fuzzy graph |
| `tl.umap` | eca-umap layout of that graph |
| `tl.leiden` | [eca-leiden](https://github.com/chansigit/eca-leiden) (deterministic: same labels for any thread count) |
| `tl.rank_genes_groups` | [eca-deg](https://github.com/chansigit/eca-deg) Wilcoxon |
| `pp.filter_*`, `normalize_total`, `log1p`, `highly_variable_genes`, `pl.*` | scanpy |

## Install

eca-pca is not on PyPI yet: install its wheel from the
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
UMAP 0.12, Leiden 0.05, DEG 0.04); the first calls of scanpy's normalize_total and HVG take 6.6 s, almost all numba
JIT compilation (0.2 s warm).

![umap](figures/umap_pbmc3k.png)
