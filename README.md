<p align="center"><img src="https://raw.githubusercontent.com/chansigit/carmel/main/docs/_static/logo.svg" alt="carmel logo" width="260"></p>
<p align="center">
<a href="https://pypi.org/project/carmel/"><img src="https://img.shields.io/pypi/v/carmel?color=blue" alt="PyPI version"></a>
<a href="https://pypi.org/project/carmel/"><img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12"></a>
<a href="https://pypi.org/project/carmel/#files"><img src="https://img.shields.io/badge/platform-linux--x86__64-lightgrey" alt="platform"></a>
<a href="https://github.com/chansigit/carmel/blob/main/LICENSE"><img src="https://img.shields.io/github/license/chansigit/carmel" alt="license"></a>
<br>
<a href="https://chansigit.github.io/carmel/"><img src="https://github.com/chansigit/carmel/actions/workflows/docs.yml/badge.svg" alt="docs"></a>
<a href="https://github.com/chansigit/carmel/actions/workflows/wheels.yml"><img src="https://github.com/chansigit/carmel/actions/workflows/wheels.yml/badge.svg" alt="wheels"></a>
<a href="https://pypistats.org/packages/carmel"><img src="https://img.shields.io/pypi/dm/carmel" alt="downloads"></a>
<a href="https://github.com/chansigit/carmel/stargazers"><img src="https://img.shields.io/github/stars/chansigit/carmel?style=flat" alt="stars"></a>
</p>

# carmel

**C**-**A**ccelerated **R**NA **M**atrix **E**ngine and **L**ibrary.

A minimal scanpy-like single-cell toolkit on AnnData. The core steps run on the ECA engines, preprocessing on carmel's
own C kernels; plotting is scanpy's plus a few plots of carmel's own. Every slot carmel writes is the one scanpy
writes, so `sc.pl` / `sc.get` read it.

carmel was **sjanpy** until 2026-12: this repository is sjanpy's, renamed, and keeps its history. sjanpy's plots,
gene filters and DEG helpers live on in `carmel.pl`, `carmel.pp` and `carmel.tl` (see [From sjanpy](#from-sjanpy)).

| carmel | engine |
|---|---|
| `pp.pca` | [eca-pca](https://github.com/chansigit/eca-pca) (scales the HVGs itself: no `pp.scale`, X stays log-normalised) |
| `pp.neighbors` | [eca-neighbors](https://github.com/chansigit/eca-neighbors) exact kNN + [eca-umap](https://github.com/chansigit/eca-umap)'s fuzzy graph |
| `tl.umap` | eca-umap layout of that graph |
| `tl.leiden` | [eca-leiden](https://github.com/chansigit/eca-leiden) (deterministic: same labels for any thread count) |
| `tl.rank_genes_groups` | [eca-deg](https://github.com/chansigit/eca-deg) Wilcoxon |
| `pp.scrublet` | [eca-doublet](https://github.com/chansigit/eca-doublet) (scanpy's defaults; exact neighbours. pbmc3k: scanpy's scores bit for bit. 103k cells x 101k genes, 16 CPUs: 3.6 s vs scanpy's 739 s, 99.96% of calls agree) |
| `read_h5ad`, `read_zarr` | carmel.io: whole or partial reads, chunks decoded in parallel |
| `pp.filter_cells`, `filter_genes`, `calculate_qc_metrics`, `normalize_total`, `log1p` | carmel's C kernels: multithreaded, scanpy's results bit for bit |
| `pp.highly_variable_genes` (seurat, cell_ranger, with or without `batch_key`) | carmel's C kernel: multithreaded, float64 sums in a fixed order; scanpy's method and slots, statistics equal to about 1e-7 |
| `pp.log1p(portable=True)` | carmel's own `log1p`: the same bits on every CPU (see Portable lognorm) |
| `pl.*`, `datasets`, HVG `seurat_v3` | scanpy (`pl` adds sjanpy's plots, below) |

`device="gpu"` runs `pp.pca`, `pp.neighbors` (the fuzzy graph; the kNN search stays exact on the CPU), `tl.umap`,
`tl.leiden`, `tl.rank_genes_groups` and `tl.fast_two_group_deg` on the eca engines' CUDA code. Against the CPU: the
same Leiden labels (deterministic mode), the same DEG results and the same fuzzy graph, bit for bit; UMAP and PCA
repeat run to run on the GPU but are not the CPU's bits (PCA within 1e-6). `tests/test_gpu.py` checks this.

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
take scanpy's arguments and write the slots and dtypes scanpy writes. All but `highly_variable_genes` leave the
AnnData exactly as scanpy does, floating-point values included: every sum is taken in the order and precision of the
scanpy / scipy / numba code it replaces (`carmel/_pp.h`) and elementwise maths is numpy's. Results do not depend on
the thread count. Filters cut X and the CSR layers in one parallel copy instead of anndata's. Inputs the kernels do
not take (dense or CSC X, views, `seurat_v3`, `exclude_highly_expressed`, ...) go to scanpy unchanged.

`highly_variable_genes` follows scanpy's method (`seurat` and `cell_ranger` flavours, binning, normalised dispersions
and cutoffs are scanpy's own functions) but not its arithmetic. scanpy takes `expm1` on a copy of the data and adds
float32 squares in stripes of cells, one stripe per numba thread, so its last bits depend on that thread count.
carmel takes each gene's sums in float64, in row order, with `expm1` on the fly: one pass, no copy, and the same
result for any thread count. Means and dispersions agree with scanpy's to about 1e-7 (float32 data), and the genes
selected were the same on every dataset compared (pbmc3k and four others, up to 684k cells); two genes closer than
that at the cutoff could swap. With `batch_key`, each batch is read in place instead of copied.

`python tests/test_pp.py` checks all of this: equality for the other steps; for `highly_variable_genes`, the
statistics within 1e-5, the selection exactly, and 1 thread against 5 exactly.

Same 124k-cell counts (393M nonzeros), 16 CPUs; the six steps of the pbmc3k recipe:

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

The `highly_variable_genes` rows were measured with the earlier kernel, which reproduced scanpy's float32 sums bit
for bit. Earlier against current kernel, `flavor="seurat"`, `n_top_genes=2000`, 4 threads of an EPYC 7543 (time of
the call; peak memory of the process holding the matrix):

| lognorm CSR, float32 | earlier kernel | current kernel |
|---|---|---|
| 317k cells × 101k genes, 819M nonzeros | 3.7–4.0 s, 9.65 GB | 2.8 s, 6.53 GB |
| 684k cells × 45k genes, 961M nonzeros | 4.8–4.9 s, 11.3 GB | 3.6 s, 7.63 GB |

### Portable lognorm: `log1p(portable=True)`

```python
cm.pp.normalize_total(adata, target_sum=1e4)
cm.pp.log1p(adata, portable=True)   # the same bits on every CPU; the default, portable=False, is unchanged
```

**Why.** By default `cm.pp.log1p` calls numpy's `log1p`, so it matches scanpy bit for bit and, like numpy, varies
with the machine: numpy picks its `log1p` at run time by CPU, Intel SVML's vector version with AVX-512 and the C
library's `log1pf` / `log1p` otherwise, and the C library's result changes between versions (glibc 2.41's `log1pf`
is correctly rounded, 2.17's is not). The same counts then give a lognorm whose last bits differ between two kinds
of node (10.64M nonzeros, Skylake-X against EPYC: 9% of the values differ, by at most 2 ulp). Differences of 1-2 ulp
are ordinary for a math library and do not matter for analysis; they matter only to something downstream that
addresses results by content or compares them byte for byte.

**What.** `portable=True` uses carmel's own kernel (`cm_log1p` in `carmel/_pp.h`): fdlibm's `log1p` (FreeBSD msun's
`s_log1p.c`) in double, rounded to the data's dtype. It takes only IEEE-754 double additions, subtractions,
multiplications and divisions and integer operations on the bit pattern, in a fixed order: no libm call, no table
lookup, no run-time CPU dispatch; the extension is built without FMA contraction (`-ffp-contract=off`) and without
`-ffast-math` (with it, `_pp.h` refuses to compile). Each of those operations is correctly rounded, so the result
depends on the input bits alone, not on the CPU, the C library, the numpy version or the thread count.

- float32: the correctly rounded `log1p`. All 2³² float32 inputs give the same bits as glibc 2.41's `log1pf`, which
  is what numpy returns on a machine without AVX-512 (glibc 2.41). For 9 of them the double result lands exactly
  halfway between two float32 values, and a table in `cm_log1pf` corrects them;
  `np.log1p(x.astype(np.float64)).astype(np.float32)` differs from it by 1 ulp on those 9 inputs only.
- float64: fdlibm's result (error below 1 ulp), within 1 ulp of numpy's.
- `log1p(-1) = -inf`; for x < -1 or x NaN the result is always the same quiet NaN; numpy's RuntimeWarning is not
  raised.

**Scope.** X or `layers[layer]` of an AnnData (not a view, not backed): a float32 or float64 CSR / CSC matrix or
C-contiguous dense array, with `base=None`. Anything else (integer data, a `base`, `copy`, `chunked`, `obsm`) raises
`ValueError` rather than going to scanpy silently. The default floating-point environment is assumed:
round-to-nearest, neither flush-to-zero nor denormals-are-zero.

**`normalize_total` needs no such switch.** The carmel kernel's path (CSR; float32 / float64 / int32 / int64; not a
view; no `exclude_highly_expressed`, `obsm`, `inplace=False` or `copy=True`) never depended on the CPU: each cell's
total is accumulated in C in double, one entry at a time in stored order (without `-ffast-math` the compiler may
neither reorder nor vectorise that sum, and for integer counts with totals below 2⁵³ the sum is exact anyway); what
follows is integer → float32 and double → float32 conversion and float32 division (plus one median for
`target_sum=None`), all correctly rounded elementwise IEEE-754 operations that the SIMD width does not affect. So
integer counts + `target_sum=1e4` + `log1p(portable=True)` is deterministic end to end. Inputs that go to scanpy are
outside this guarantee.

**Speed.** EPYC 7543, 4 threads, 10.64M float32 nonzeros: 1.17 ns per nonzero by default, 1.99 ns with
`portable=True` (1.7×).

**Self-check.** `python tests/test_portable.py`: fixed synthetic inputs (generated with integer arithmetic only) →
the BLAKE3 of the `normalize_total` and `log1p(portable=True)` results against the values written in the test
(needs the `blake3` package or the `b3sum` executable). It
is meant to pass on any machine (so far it has been run on EPYC 7543 only, a CPU without AVX-512), and it also
reports how many values this machine's own numpy `log1p` gets differently.
`python tests/test_portable.py --all-float32` compares all 2³² float32 values with numpy's float32 `log1p` (run it
where numpy calls a correctly rounded `log1pf`: no AVX-512, glibc 2.41).

## From sjanpy

```python
import carmel as cm

cm.pl.fancy_embedding_pro(adata, basis="umap", color="leiden")   # density overlays, labels, equal aspect

deg = cm.tl.fast_two_group_deg(adata, "leiden", lst1=["0"], lst2=["1"])   # Wilcoxon on eca-deg
cm.pl.plot_volcano(deg, logfc_col="log2FC", padj_col="padj")

cm.pl.nebulosa_density(adata, coord_key="X_umap", gene="CD3D", show=True)

adata = cm.pp.filter_human_sc_genes(adata, mask_hvg_only=True)   # keep artifact genes out of HVG selection

cm.pl.complex_dotplot(adata, genes=marker_genes, groupby="cell_type", z_score=True, cluster_rows=True, cmap="RdBu_r")
```

Nebulosa replaces points, which hide each other, with a weighted kernel density of the expression:

| Standard scatter | Nebulosa density |
|---|---|
| <img width="328" alt="before" src="https://github.com/user-attachments/assets/4c481b00-583b-4e7e-b064-95db59160024" /> | <img width="328" alt="after" src="https://github.com/user-attachments/assets/d4e2cc47-7d73-40d1-9b81-8360083780d1" /> |

| | |
|---|---|
| `pl.fancy_embedding_pro` | UMAP / t-SNE with density overlays, labels, equal-aspect axes |
| `pl.complex_dotplot`, `pl.fan_dotplot`, `pl.get_dotplot_df` | dot plot with hierarchical clustering and dendrograms; polar layout |
| `pl.plot_stacked_bar_repel` | stacked bars with non-overlapping labels |
| `pl.plot_volcano`, `pl.plot_cluster_deg_jitter_highlight` | volcano plot; per-cluster jitter plot with gene labels |
| `pl.nebulosa_density`, `pl.wkde2d`, `pl.wkde3d` | weighted kernel density on an embedding |
| `tl.fast_two_group_deg` | two groups of cells, Wilcoxon on eca-deg (sjanpy ran a Welch t-test) |
| `tl.compute_nested_deg_df` | within each cluster, condition against condition (Wilcoxon on eca-deg; other methods scanpy's) |
| `tl.clip_logfc_in_nested_deg_df`, `tl.generate_highlight_dict` | per-cluster logFC clipping; genes to label |
| `tl.PearsonResidualsScaler` | negative-binomial Pearson residuals |
| `pp.filter_human_sc_genes`, `filter_mouse_sc_genes`, `filter_rat_sc_genes`, `get_background_gene_dict` | mask or remove artifact genes (predicted, non-coding, IG variable, ...) |
| `pp.stratified_split` | two-stage stratified train / val / test split |
| `pp.prepare_hvg_sample`, `pp.compute_hvg` | stratified subsample; HVGs of those cells of an h5ad (read by `read_h5ad`, selected by carmel's HVG) |

sjanpy's `tl.gpuleiden` is gone: use `tl.leiden(device="gpu")` (eca-leiden). `carmel.ml` (h5ad I/O, dataset builder, torch datasets,
scIB / scGraph metrics) is kept for existing pipelines but no longer developed; `import carmel.ml` needs
`pip install "carmel[ml]"`.

## Install

carmel and the eca engines are on PyPI as manylinux2014 wheels for Linux x86_64, Python 3.12
(they run on glibc 2.17, e.g. Sherlock):

```bash
pip install carmel
```

Elsewhere pip builds carmel's small C extension from source (needs a C compiler with OpenMP); eca-doublet ships
cp312 wheels only.

Tested with eca-doublet 0.1.2, eca-pca 0.1.13, eca-neighbors 0.0.6, eca-umap 0.1.5, eca-leiden 0.3.1, eca-deg 0.1.4, scanpy 1.12.6
(carmel's HVG follows 1.12.6, which merges batches by gene position), anndata 0.13.5, numpy 2.2.6, pandas 3.1.2.

## pbmc3k

Tutorial: [tutorials/pbmc3k.ipynb](tutorials/pbmc3k.ipynb) (also [on the docs site](https://chansigit.github.io/carmel/tutorials/pbmc3k.html)), the classic scanpy / Seurat pbmc3k walkthrough (QC,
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

## License

MIT
