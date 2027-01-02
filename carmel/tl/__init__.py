"""Tools: UMAP layout, Leiden clustering and Wilcoxon marker genes, run on the eca engines.

Each function writes the slots scanpy's function of the same name writes, so ``sc.pl`` and ``sc.get`` read them.
"""

import pandas as pd

from .._util import device_arg, threads


def _graph(adata, neighbors_key):
    """The fuzzy graph and the embedding key ``pp.neighbors`` recorded under ``uns[neighbors_key or "neighbors"]``."""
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
    device="cpu",
    **kw,
):
    """UMAP layout of the ``pp.neighbors`` graph, computed by eca-umap.

    Lays out the same fuzzy graph that ``tl.leiden`` clusters. The graph is not rebuilt. eca-umap follows
    umap-learn 0.6's new pipeline: a recursive initialisation (``init="recursive"``) anchored on the PCA of the embedding, then
    an Adam optimiser.

    Parameters
    ----------
    adata : AnnData
        Must have run ``pp.neighbors``.
    min_dist : float, default 0.5
        Minimum distance between points in the layout. 0.5 is scanpy's default; umap-learn's is 0.1.
    spread : float, default 1.0
        Scale of the embedded points; together with ``min_dist`` it sets the shape of the low-dimensional kernel.
    n_epochs : int or None
        Optimisation epochs. None means 500 up to 10,000 cells and 1,200 above (umap-learn uses 200 there). 0
        returns the scaled initialisation without optimising.
    seed : int, default 0
        Random seed. The same seed gives the same layout, bit for bit, for any thread count.
    neighbors_key : str or None
        The ``key_added`` given to ``pp.neighbors``; None reads ``uns["neighbors"]``.
    num_threads : int or None
        Threads; None uses every CPU of the process's affinity mask. Ignored with ``device="gpu"``.
    device : {"cpu", "gpu"}, default "cpu"
        ``"gpu"`` lays out the graph on the GPU (eca-umap's ``device="cuda"``; ``devices=`` spreads layouts of at
        least 2^20 cells over several GPUs). The same seed gives the same layout, bit for bit, on any number of the
        same GPUs, but not the CPU's layout. Raises if no CUDA GPU is visible.
    **kw
        Passed to ``eca_umap.umap``. The useful ones:

        - ``init_scale`` (default 0.15; umap-learn's ``init_scale_factor`` is 1). The smaller start keeps
          loosely tied groups next to the rest instead of far out. ``init_scale=1, n_epochs=200`` reproduces
          umap-learn 0.6.
        - ``learning_rate``, ``repulsion_strength``, ``negative_sample_rate``, ``negative_selection_range``: as in
          umap-learn.
        - ``devices`` (with ``device="gpu"``): None the current GPU, k the first k, or a list of GPU numbers.
        - ``pin_threads`` (default True) pins each thread to one CPU when ``num_threads`` equals the granted CPUs.

    Returns
    -------
    None. Writes into ``adata``:

    ``obsm["X_umap"]``
        float32, cells x 2. Cells without any edge in the graph get NaN.
    ``uns["umap"]["params"]``
        ``min_dist`` and ``spread``.

    Notes
    -----
    The initialisation is oriented by every column of ``obsm[use_rep]`` (the representation ``pp.neighbors``
    searched), even when ``pp.neighbors`` used only its first ``n_pcs`` columns. The orientation affects only the
    starting layout: the graph decides the result.
    """
    import eca_umap

    gpu = device_arg(device, "tl.umap") == "gpu"
    conn, rep = _graph(adata, neighbors_key)
    adata.obsm["X_umap"] = eca_umap.umap(
        adata.obsm[rep],
        graph=conn,
        min_dist=min_dist,
        spread=spread,
        n_epochs=n_epochs,
        seed=seed,
        num_threads=threads(num_threads),
        device="cuda" if gpu else "cpu",
        **kw,
    )
    adata.uns["umap"] = {"params": {"min_dist": min_dist, "spread": spread}}


def leiden(
    adata,
    resolution=1.0,
    *,
    key_added="leiden",
    seed=0,
    neighbors_key=None,
    num_threads=None,
    deterministic=True,
    device="cpu",
    **kw,
):
    """Leiden clustering of the ``pp.neighbors`` graph, computed by eca-leiden.

    Optimises modularity with a resolution parameter on the weighted connectivities. This is the objective of
    scanpy's ``tl.leiden(flavor="igraph")`` and igraph's ``community_leiden(objective_function="modularity")``.
    The quality matches igraph's; the labels are not igraph's, because the random choices differ.

    Needs eca-leiden 0.4.0 or newer. With it a small, tight group of cells inside a large cluster is split off as
    igraph does (eca-leiden 0.3.x could leave it there), so the labels differ from those of carmel 0.1.2 and before.

    Parameters
    ----------
    adata : AnnData
        Must have run ``pp.neighbors``.
    resolution : float, default 1.0
        Higher values give more, smaller clusters.
    key_added : str, default "leiden"
        Column of ``adata.obs`` to write.
    seed : int, default 0
        Random seed. The random numbers come from the seed and the resolution: the same seed and resolution give
        the same labels, and one seed draws anew at every resolution of a sweep.
    neighbors_key : str or None
        The ``key_added`` given to ``pp.neighbors``; None reads ``uns["neighbors"]``.
    num_threads : int or None
        Threads; None uses every CPU of the process's affinity mask. Ignored with ``device="gpu"``.
    deterministic : bool, default True
        True gives the same labels for the same seed on any thread count and any CPU, and on the GPU.
        **carmel's default differs from eca-leiden's (False).** False is faster, but with several threads the
        labels can change from run to run.
    device : {"cpu", "gpu"}, default "cpu"
        ``"gpu"`` runs ``eca_leiden.gpu.leiden`` on the current CUDA device (NVIDIA driver; compute capability 7.0
        or newer). It raises if no usable GPU is found instead of falling back to the CPU.
    **kw
        Passed to ``eca_leiden.leiden`` (``eca_leiden.gpu.leiden`` on the GPU). The useful ones:

        - ``n_iterations``: full Leiden passes, each starting from the previous result. The default is 2 below
          resolution 1 and 3 from resolution 1 on.
        - ``randomness``: igraph's beta, default 0.01.
        - ``workspace``: an ``eca_leiden.Workspace`` (``eca_leiden.gpu.Workspace`` on the GPU) reused across calls
          on one graph, for a resolution sweep.

    Returns
    -------
    None. Writes into ``adata``:

    ``obs[key_added]``
        Categorical of strings ``"0"``, ``"1"``, ... in that order. ``"0"`` is the largest cluster, and the
        labels are numbered by decreasing size.
    ``uns[key_added]["params"]``
        ``resolution`` and ``random_state`` (the seed).
    """
    import eca_leiden

    conn, _ = _graph(adata, neighbors_key)
    if device == "gpu":
        from eca_leiden import gpu

        if not gpu.available():
            raise RuntimeError("tl.leiden(device='gpu'): no usable CUDA GPU (needs compute capability 7.0 or newer)")
        labels = gpu.leiden(conn, resolution, seed=seed, deterministic=deterministic, **kw)
    elif device == "cpu":
        labels = eca_leiden.leiden(
            conn,
            resolution,
            seed=seed,
            num_threads=threads(num_threads),
            deterministic=deterministic,
            **kw,
        )
    else:
        raise ValueError(f"device must be 'cpu' or 'gpu', not {device!r}")
    cats = [str(i) for i in range(labels.max() + 1)]
    adata.obs[key_added] = pd.Categorical(labels.astype(str), categories=cats)
    adata.uns[key_added] = {"params": {"resolution": resolution, "random_state": seed}}


def rank_genes_groups(adata, groupby, *, n_threads=None, **kw):
    """Marker genes by the Wilcoxon rank-sum test, computed by eca-deg.

    A drop-in for scanpy's ``tl.rank_genes_groups(method="wilcoxon")``: the same arguments and the same
    ``uns["rank_genes_groups"]``, so ``sc.get.rank_genes_groups_df`` and the ``sc.pl.rank_genes_groups*`` plots
    read it unchanged. Every comparison is computed in one pass over the matrix.

    The test is the normal approximation of the Mann-Whitney U, with no continuity correction. p-values are
    corrected by Benjamini-Hochberg over all genes of a group. ``logfoldchanges`` is
    ``log2((expm1(mean1) + 1e-9) / (expm1(mean2) + 1e-9))``, with the log base taken from ``uns["log1p"]``.

    Parameters
    ----------
    adata : AnnData
        The expression values must be log-normalised and non-negative. They are read from ``adata.X``, or from
        ``layer``, or from ``adata.raw`` with ``use_raw``. ``pp.pca`` leaves ``adata.X`` in this state.
    groupby : str
        Categorical column of ``adata.obs``, for example ``"leiden"``.
    n_threads : int or None
        Threads; None uses every CPU of the process's affinity mask. The results do not depend on it.
    **kw
        scanpy's arguments: ``groups``, ``reference`` (default ``"rest"``), ``n_genes``, ``rankby_abs``, ``pts``,
        ``key_added``, ``copy``, ``use_raw``, ``layer``, ``corr_method`` (``"benjamini-hochberg"`` or
        ``"bonferroni"``), ``tie_correct`` (default False, as in scanpy), and ``method`` (only ``"wilcoxon"``).
        eca-deg's own arguments: ``device`` (``"cpu"`` or ``"gpu"``) and ``levels_per_unit`` (default 100).

    Returns
    -------
    AnnData with ``copy=True``, otherwise None. Writes ``uns[key_added or "rank_genes_groups"]``: ``params``, and
    ``names``, ``scores``, ``pvals``, ``pvals_adj`` and ``logfoldchanges`` as record arrays with one field per
    group; plus ``pts`` and ``pts_rest`` with ``pts=True``.

    Notes
    -----
    Values are compared on a grid of ``1 / levels_per_unit`` (two decimals by default): two cells tie when their
    values agree to two decimals. Ranks come from counting levels instead of sorting. Data already on that grid
    gives exactly scanpy's ranks; other data differs from scanpy by that rounding. Cells without a group (NaN)
    and groups not selected count in every "rest", as in scanpy. Genes with equal scores are ordered by index.
    """
    import eca_deg

    from .._util import canonical

    device_arg(kw.get("device", "cpu"), "tl.rank_genes_groups")
    layer = kw.get("layer")
    canonical(adata.layers[layer] if layer is not None else adata.X)
    if adata.raw is not None:
        canonical(adata.raw.X)
    return eca_deg.rank_genes_groups(adata, groupby, n_threads=threads(n_threads), **kw)


# From sjanpy.
from .deg import (  # noqa: E402
    clip_logfc_in_nested_deg_df,
    compute_nested_deg_df,
    fast_two_group_deg,
    generate_highlight_dict,
)
from .pres import PearsonResidualsScaler  # noqa: E402
