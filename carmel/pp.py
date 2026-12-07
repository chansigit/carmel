"""Preprocessing.

``pca`` and ``neighbors`` run on the eca engines. QC, normalisation and HVG selection are scanpy's, re-exported
unchanged (``filter_cells``, ``filter_genes``, ``calculate_qc_metrics``, ``normalize_total``, ``log1p``,
``highly_variable_genes``; see their scanpy docstrings).
"""

import numpy as np
import scipy.sparse as sp
from scanpy.pp import (  # noqa: F401
    calculate_qc_metrics,
    filter_cells,
    filter_genes,
    highly_variable_genes,
    log1p,
    normalize_total,
)

from ._util import threads


def pca(adata, n_comps=50, *, mask_var="highly_variable", num_threads=None):
    """Principal components of the highly variable genes, computed by eca-pca.

    Equivalent to scanpy's ``pp.scale(max_value=10)`` followed by ``tl.pca`` on ``adata[:, hvg]``, but the
    scaling is done inside the engine without densifying X or copying the HVG subset. So do **not** run
    ``pp.scale`` first: ``adata.X`` must stay log-normalised over all genes, which is also what
    ``tl.rank_genes_groups`` needs.

    For each selected gene the engine centres it to zero mean, scales it to unit variance (ddof=1; a gene with zero
    variance is left unscaled), clips at 10, and then computes the centred PCA. Component signs follow scikit-learn's
    ``svd_flip(u_based_decision=False)``: the loading with the largest absolute value of each component is positive.

    Parameters
    ----------
    adata : AnnData
        ``adata.X`` is the log-normalised cells x genes matrix (``normalize_total`` + ``log1p``): scipy sparse (CSR
        is used without a copy) or dense; float32 or float64.
    n_comps : int, default 50
        Number of principal components.
    mask_var : str or None, default "highly_variable"
        Boolean column of ``adata.var`` that selects the genes (written by ``highly_variable_genes``).
        None uses every gene.
    num_threads : int or None
        Threads for the engine; None uses every CPU of the process's affinity mask. The result is the same, bit
        for bit, for any thread count on one machine; it can differ in the last bits between CPU models.

    Returns
    -------
    None. Writes into ``adata``:

    ``obsm["X_pca"]``
        float32 array, cells x ``n_comps``: the PCA scores.
    ``uns["pca"]["params"]``
        ``zero_center``, ``use_highly_variable`` and ``mask_var``, as scanpy records them.

    Notes
    -----
    eca-pca returns the scores only: ``varm["PCs"]``, ``uns["pca"]["variance"]`` and
    ``uns["pca"]["variance_ratio"]`` are not written, so ``sc.pl.pca_variance_ratio`` and ``sc.pl.pca_loadings``
    do not work on the result. ``sc.pl.pca`` (the scatter plot) does.
    """
    import eca_pca

    hvg = (
        adata.var[mask_var].to_numpy(bool) if mask_var else np.ones(adata.n_vars, bool)
    )
    adata.obsm["X_pca"] = eca_pca.pca(
        adata.X, hvg, n_comps, num_threads=threads(num_threads)
    )
    adata.uns["pca"] = {
        "params": {
            "zero_center": True,
            "use_highly_variable": bool(mask_var),
            "mask_var": mask_var,
        }
    }


def neighbors(
    adata,
    n_neighbors=15,
    n_pcs=None,
    *,
    use_rep="X_pca",
    key_added=None,
    num_threads=None,
):
    """Neighbourhood graph of the cells: exact kNN by eca-neighbors, then umap-learn's fuzzy graph by eca-umap.

    Replaces scanpy's ``pp.neighbors(method="umap", metric="euclidean")``. scanpy finds the neighbours
    approximately (pynndescent) above a few thousand cells. eca-neighbors finds them exactly, in Euclidean
    distance, with ties broken by the lower cell index. The kNN table is then turned into umap-learn's fuzzy
    simplicial set: per-cell bandwidths, membership strengths, and the fuzzy union ``A + A.T - A * A.T``.
    That graph is what both ``tl.leiden`` and ``tl.umap`` use.

    Parameters
    ----------
    adata : AnnData
        Must hold ``obsm[use_rep]``, for example from ``pp.pca``.
    n_neighbors : int, default 15
        Neighbourhood size, counting the cell itself, as in scanpy. Each cell gets ``n_neighbors - 1`` other cells
        as neighbours. Must be at least 2 and at most ``n_obs``.
    n_pcs : int or None
        Use only the first ``n_pcs`` columns of ``obsm[use_rep]``. None uses every column.
        The search accepts 1 to 1024 dimensions.
    use_rep : str, default "X_pca"
        Key of ``adata.obsm`` to search in. Any cells x dims embedding works, for example a Harmony correction.
    key_added : str or None
        None writes ``obsp["distances"]``, ``obsp["connectivities"]`` and ``uns["neighbors"]``. A string ``k``
        writes ``obsp["k_distances"]``, ``obsp["k_connectivities"]`` and ``uns["k"]``, scanpy's naming.
        Pass the same string as ``neighbors_key`` to ``tl.umap`` and ``tl.leiden``.
    num_threads : int or None
        Threads for both engines; None uses every CPU of the process's affinity mask. The graph does not depend on
        the thread count.

    Returns
    -------
    None. Writes into ``adata``:

    ``obsp["distances"]``
        CSR, cells x cells, float64. Row i holds the Euclidean distances to its ``n_neighbors - 1`` nearest other
        cells. The cell itself is not stored. A distance of 0 to a duplicate cell is stored as an explicit entry.
    ``obsp["connectivities"]``
        CSR, cells x cells, float32, symmetric. The fuzzy graph's membership strengths in (0, 1].
    ``uns["neighbors"]``
        ``connectivities_key``, ``distances_key`` and ``params`` (``n_neighbors``, ``method="umap"``,
        ``metric="euclidean"``, ``use_rep`` and, when given, ``n_pcs``) in scanpy's layout.
    """
    import eca_neighbors
    import eca_umap

    nt = threads(num_threads)
    X = adata.obsm[use_rep][:, :n_pcs]
    idx, dist = eca_neighbors.knn(X, n_neighbors - 1, num_threads=nt)  # others only
    conn = eca_umap.fuzzy_graph(idx, dist, fix_self_nn=True, num_threads=nt)

    n = adata.n_obs
    distances = sp.csr_matrix(
        (dist.ravel(), idx.ravel(), np.arange(0, idx.size + 1, idx.shape[1])),
        shape=(n, n),
    )

    key = key_added or "neighbors"
    pre = "" if key_added is None else f"{key_added}_"
    adata.obsp[pre + "distances"] = distances
    adata.obsp[pre + "connectivities"] = conn
    adata.uns[key] = {
        "connectivities_key": pre + "connectivities",
        "distances_key": pre + "distances",
        "params": {
            "n_neighbors": n_neighbors,
            "method": "umap",
            "metric": "euclidean",
            "use_rep": use_rep,
            **({"n_pcs": n_pcs} if n_pcs else {}),
        },
    }
