"""pbmc3k with carmel: scanpy's clustering tutorial, PCA / graph / UMAP / Leiden / DEG on the eca engines.
Run: /home/groups/lei/chensj16/venvs/carmel/bin/python pbmc3k.py   (writes figures/ and pbmc3k_carmel.h5ad)"""

import time

import numpy as np

import carmel as cm

cm.settings.figdir = "figures"
t0 = time.perf_counter()


def step(msg):
    print(f"[{time.perf_counter() - t0:6.2f}s] {msg}", flush=True)


adata = cm.datasets.pbmc3k()
adata.var_names_make_unique()

# QC (scanpy)
cm.pp.filter_cells(adata, min_genes=200)
cm.pp.filter_genes(adata, min_cells=3)
adata.var["mt"] = adata.var_names.str.startswith("MT-")
cm.pp.calculate_qc_metrics(
    adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
)
adata = adata[
    (adata.obs.n_genes_by_counts < 2500) & (adata.obs.pct_counts_mt < 5)
].copy()
step(f"QC: {adata.n_obs} cells x {adata.n_vars} genes")

# normalise + HVG (scanpy); X stays log-normalised over all genes: eca-pca scales the HVGs itself
cm.pp.normalize_total(adata, target_sum=1e4)
cm.pp.log1p(adata)
cm.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
step(f"HVG: {int(adata.var.highly_variable.sum())}")

# eca
cm.pp.pca(adata, n_comps=50)
step("eca-pca")
cm.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
step("eca-neighbors + eca-umap fuzzy graph")
cm.tl.umap(adata)
step("eca-umap layout")
cm.tl.leiden(adata, resolution=0.9)
step(f"eca-leiden: {adata.obs.leiden.cat.categories.size} clusters")
cm.tl.rank_genes_groups(adata, "leiden")
step("eca-deg")

# plots (scanpy)
markers = [
    "IL7R",
    "CCR7",
    "CD14",
    "LYZ",
    "MS4A1",
    "CD8A",
    "GNLY",
    "NKG7",
    "FCGR3A",
    "FCER1A",
    "CST3",
    "PPBP",
]
cm.pl.umap(
    adata,
    color=["leiden", "CST3", "NKG7", "MS4A1"],
    ncols=2,
    show=False,
    save="_pbmc3k.png",
)
cm.pl.rank_genes_groups(adata, n_genes=20, sharey=False, show=False, save="_pbmc3k.png")
cm.pl.dotplot(adata, markers, groupby="leiden", show=False, save="pbmc3k.png")
adata.write_h5ad("pbmc3k_carmel.h5ad")
step("figures/ + pbmc3k_carmel.h5ad written")

# sanity checks
C = adata.obsp["connectivities"]
assert abs(C - C.T).max() < 1e-6, "graph not symmetric"
assert (
    adata.obsm["X_pca"].shape == (adata.n_obs, 50)
    and np.isfinite(adata.obsm["X_umap"]).all()
)
k = adata.obs.leiden.cat.categories.size
assert 6 <= k <= 14, f"{k} clusters"
names = adata.uns["rank_genes_groups"]["names"]
top = {g: list(names[g][:10]) for g in names.dtype.names}
b = (
    adata.obs.groupby("leiden", observed=True)
    .apply(lambda d: adata[d.index, "MS4A1"].X.mean())
    .idxmax()
)
assert {"MS4A1", "CD79A", "CD79B"} & set(top[b]), (
    f"B-cell cluster {b} top genes {top[b]}"
)
for g, genes in top.items():
    print(
        f"  cluster {g:>2} ({(adata.obs.leiden == g).sum():4d} cells): {', '.join(genes[:6])}"
    )
step("checks passed")
