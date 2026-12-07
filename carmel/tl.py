"""Tools: UMAP layout, Leiden, Wilcoxon DEG on the eca engines. Slots match scanpy's."""

import pandas as pd

from ._util import threads


def _graph(adata, neighbors_key):
    nk = adata.uns[neighbors_key or "neighbors"]
    return adata.obsp[nk["connectivities_key"]], nk["params"]["use_rep"]


def umap(
    adata,
    *,
    min_dist=0.5,
    spread=1.0,
    n_epochs=None,
    seed=0,
    neighbors_key=None,
    num_threads=None,
    **kw,
):
    """eca-umap layout of pp.neighbors' graph (the one Leiden clusters). min_dist 0.5 = scanpy's default.
    Extra kwargs go to eca_umap.umap (init_scale, learning_rate, device, ...)."""
    import eca_umap

    conn, rep = _graph(adata, neighbors_key)
    adata.obsm["X_umap"] = eca_umap.umap(
        adata.obsm[rep],
        graph=conn,
        min_dist=min_dist,
        spread=spread,
        n_epochs=n_epochs,
        seed=seed,
        num_threads=threads(num_threads),
        **kw,
    )
    adata.uns["umap"] = {
        "params": {"min_dist": min_dist, "spread": spread}
    }


def leiden(
    adata,
    resolution=1.0,
    *,
    key_added="leiden",
    seed=0,
    neighbors_key=None,
    num_threads=None,
    deterministic=True,
    **kw,
):
    """eca-leiden on the connectivities. deterministic=True: same labels for any thread count.
    Writes obs[key_added] as a categorical of '0', '1', ... (0 = largest cluster)."""
    import eca_leiden

    conn, _ = _graph(adata, neighbors_key)
    labels = eca_leiden.leiden(
        conn,
        resolution,
        seed=seed,
        num_threads=threads(num_threads),
        deterministic=deterministic,
        **kw,
    )
    cats = [str(i) for i in range(labels.max() + 1)]
    adata.obs[key_added] = pd.Categorical(labels.astype(str), categories=cats)
    adata.uns[key_added] = {"params": {"resolution": resolution, "random_state": seed}}


def rank_genes_groups(adata, groupby, *, n_threads=None, **kw):
    """eca-deg Wilcoxon, scanpy's arguments and uns['rank_genes_groups'] layout (sc.pl / sc.get read it)."""
    import eca_deg

    return eca_deg.rank_genes_groups(adata, groupby, n_threads=threads(n_threads), **kw)
