"""Preprocessing. pca and neighbors are eca's; QC / normalisation / HVG are scanpy's, re-exported."""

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
    """eca-pca on log-normalised adata.X: scales the HVGs (ddof=1, clip 10) internally, so skip pp.scale.
    Writes obsm['X_pca'] and uns['pca']['params']."""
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
    """Exact kNN (eca-neighbors) + umap-learn's fuzzy graph (eca-umap). n_neighbors counts the cell itself,
    as in scanpy. Writes obsp distances / connectivities and uns['neighbors'] in scanpy's layout."""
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
