"""carmel's eca-deg entry points take CSR matrices with unsorted column indices (as adata.raw.to_adata() gives)."""

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import carmel as cm


def _unsorted():
    rng = np.random.default_rng(0)
    x = sp.random(300, 50, 0.3, format="csr", dtype=np.float32, random_state=0)
    x.data = np.log1p(x.data * 10).astype(np.float32)
    shuffled = x.copy()
    for i in range(x.shape[0]):  # reverse each row's entries
        a, b = x.indptr[i], x.indptr[i + 1]
        shuffled.indices[a:b] = x.indices[a:b][::-1]
        shuffled.data[a:b] = x.data[a:b][::-1]
    shuffled.has_sorted_indices = False
    obs = pd.DataFrame({"g": pd.Categorical(rng.choice(list("abc"), 300))}, index=[f"c{i}" for i in range(300)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(50)])
    return ad.AnnData(shuffled, obs=obs, var=var), ad.AnnData(x, obs=obs.copy(), var=var.copy())


def test_unsorted_indices():
    u, s = _unsorted()
    assert not u.X.has_sorted_indices
    cm.tl.rank_genes_groups(u, "g")
    cm.tl.rank_genes_groups(s, "g")
    for k in ("names", "scores"):
        assert (u.uns["rank_genes_groups"][k] == s.uns["rank_genes_groups"][k]).all()
    u, s = _unsorted()
    pd.testing.assert_frame_equal(cm.tl.fast_two_group_deg(u, "g", ["a"], ["b"]),
                                  cm.tl.fast_two_group_deg(s, "g", ["a"], ["b"]))


def test_clip_logfc_keeps_every_column():
    """clip_logfc_in_nested_deg_df: the cluster column survives pandas 3 (groupby().apply() dropped it), rows stay in
    order, the input is not changed, and each cluster is clipped at its own quantiles"""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "gene": [f"g{i}" for i in range(300)],
        "cluster": rng.choice(["0", "1", "2"], 300),
        "logfc": rng.normal(scale=4, size=300),
        "pval": rng.uniform(size=300),
    })
    df.loc[df.cluster == "2", "logfc"] = rng.uniform(-0.9, 0.9, (df.cluster == "2").sum())  # within +-1: not clipped
    before = df.copy()
    out = cm.tl.clip_logfc_in_nested_deg_df(df)
    pd.testing.assert_frame_equal(df, before)
    assert out.columns.tolist() == df.columns.tolist() and out.index.equals(df.index)
    pd.testing.assert_frame_equal(out.drop(columns="logfc"), df.drop(columns="logfc"))
    for c, g in df.groupby("cluster"):
        lfc = g.logfc
        hi = lfc[lfc > 0].quantile(0.95) if lfc.max() > 1 else 1
        lo = lfc[lfc < 0].quantile(1 - 0.95) if lfc.min() < -1 else -1
        assert np.array_equal(out.logfc[g.index], lfc.clip(lo, hi)), c
    assert np.array_equal(out.logfc[df.cluster == "2"], df.logfc[df.cluster == "2"])
