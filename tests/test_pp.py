"""carmel.pp against scanpy.pp: every step must leave the same AnnData, bit for bit, for any thread count.

python tests/test_pp.py [file.h5ad ...]     (default: pbmc3k raw counts plus synthetic matrices)
"""

import sys
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

import carmel as cm


def same_matrix(a, b, what):
    assert type(a) is type(b), (what, type(a), type(b))
    if sp.issparse(a):
        assert (
            a.format == b.format and a.shape == b.shape and a.data.dtype == b.data.dtype
        ), what
        assert np.array_equal(a.indptr, b.indptr) and np.array_equal(
            a.indices, b.indices
        ), what
        a, b = a.data, b.data
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype)
    assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), (
        what,
        np.flatnonzero(a != b)[:5],
    )


def same(a, b, what):
    """The two AnnData objects (or DataFrames / tuples / arrays) are identical."""
    if isinstance(a, ad.AnnData):
        assert a.shape == b.shape, (what, a.shape, b.shape)
        pd.testing.assert_frame_equal(a.obs, b.obs, check_exact=True, obj=what + " obs")
        pd.testing.assert_frame_equal(a.var, b.var, check_exact=True, obj=what + " var")
        same_matrix(a.X, b.X, what + " X")
        assert list(a.layers) == list(b.layers), what
        for k in a.layers:
            same_matrix(a.layers[k], b.layers[k], f"{what} layers/{k}")
        for slot in ("obsm", "varm", "obsp"):
            assert list(getattr(a, slot)) == list(getattr(b, slot)), (what, slot)
            for k in getattr(a, slot):
                same_matrix(
                    getattr(a, slot)[k], getattr(b, slot)[k], f"{what} {slot}/{k}"
                )
        assert a.uns.keys() == b.uns.keys(), (what, a.uns.keys(), b.uns.keys())
        for k in ("log1p", "hvg"):
            assert a.uns.get(k) == b.uns.get(k), (what, k)
        assert (a.raw is None) == (b.raw is None), what
        if a.raw is not None:
            same_matrix(a.raw.X, b.raw.X, what + " raw.X")
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True, obj=what)
    elif isinstance(a, tuple):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{what}[{i}]")
    else:
        same_matrix(np.asarray(a), np.asarray(b), what)


def run(adata, step, *args, **kw):
    """step(scanpy) on a copy and step(carmel) on copies with 1 and 5 threads; all three must agree."""
    ref = adata.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_ref = getattr(sc.pp, step)(ref, *args, **kw)
        outs = []
        for nt in (1, 5):
            x = adata.copy()
            r = getattr(cm.pp, step)(x, *args, num_threads=nt, **kw)
            outs.append((x, r))
    for x, r in outs:
        same(x, ref, step)
        if r_ref is not None or r is not None:
            same(r, r_ref, step + " result")
    return ref


def pipeline(adata, name):
    adata.var["mt"] = adata.var_names.str.startswith(("MT-", "mt-"))
    for kw in (
        {"min_genes": 200},
        {"min_counts": 500},
        {"max_counts": 20000},
        {"max_genes": 2500},
    ):
        run(adata, "filter_cells", inplace=False, **kw)
        run(adata, "filter_cells", **kw)
    for kw in (
        {"min_cells": 3},
        {"min_counts": 10},
        {"max_cells": 1000},
        {"max_counts": 1e5},
    ):
        run(adata, "filter_genes", inplace=False, **kw)
        run(adata, "filter_genes", **kw)
    a = run(adata, "filter_cells", min_genes=200)
    a = run(a, "filter_genes", min_cells=3)
    run(a, "calculate_qc_metrics", qc_vars=["mt"])
    run(
        a,
        "calculate_qc_metrics",
        qc_vars="mt",
        percent_top=None,
        log1p=False,
        inplace=True,
    )
    a = run(a, "calculate_qc_metrics", qc_vars=["mt"], inplace=True)
    run(a, "normalize_total")
    run(a, "normalize_total", target_sum=1e6, key_added="sf")
    a = run(a, "normalize_total", target_sum=1e4)
    a = run(a, "log1p")
    run(a, "highly_variable_genes", n_top_genes=500, inplace=False, subset=True)
    run(a, "highly_variable_genes", flavor="cell_ranger", n_top_genes=500)
    run(a, "highly_variable_genes", flavor="cell_ranger", n_top_genes=500, subset=True)
    run(
        a,
        "highly_variable_genes",
        min_mean=0.0125,
        max_mean=3,
        min_disp=0.5,
        subset=True,
    )
    run(a, "highly_variable_genes", min_mean=0.0125, max_mean=3, min_disp=0.5)
    # batches of uneven size, as strings (scanpy makes them categorical); the small one leaves genes unexpressed
    a.obs["batch"] = np.random.default_rng(1).choice(["a", "b", "c"], a.n_obs, p=[0.6, 0.35, 0.05]).astype(str)
    run(a, "highly_variable_genes", filter_unexpressed_genes=True, n_top_genes=500)
    run(a, "highly_variable_genes", batch_key="batch")
    run(a, "highly_variable_genes", batch_key="batch", n_top_genes=500, inplace=False)
    run(a, "highly_variable_genes", batch_key="batch", flavor="cell_ranger", n_top_genes=500, subset=True)
    run(a, "highly_variable_genes", batch_key="batch", min_mean=0.0125, max_mean=3, min_disp=0.5, subset=True)
    print(name, "ok")


def synthetic(dtype, seed=0):
    """Counts with explicit zeros, a counts layer, obsm, obsp and raw, X of the given dtype."""
    rng = np.random.default_rng(seed)
    n, g = 3000, 2000
    X = sp.random(n, g, density=0.2, format="csr", random_state=seed, dtype=np.float64)
    X.data = np.floor(rng.gamma(0.6, 6, X.nnz))  # includes explicit zeros
    X = X.astype(dtype)
    a = ad.AnnData(X, obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]))
    a.var_names = [("MT-" if i < 13 else "G") + str(i) for i in range(g)]
    a.layers["counts"] = X.copy()
    a.layers["dense"] = np.zeros((n, g), np.float32)
    a.obsm["X_r"] = rng.random((n, 4))
    a.obsp["d"] = sp.random(n, n, density=0.001, format="csr", random_state=1)
    a.raw = a.copy()
    return a


if __name__ == "__main__":
    for dt in (np.float32, np.float64, np.int32, np.int64):
        pipeline(synthetic(dt), f"synthetic {np.dtype(dt).name}")
    paths = sys.argv[1:]
    if not paths:
        pipeline(sc.datasets.pbmc3k(), "pbmc3k")
    for p in paths:
        pipeline(ad.read_h5ad(p), p)
