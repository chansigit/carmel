"""Deprecated: sjanpy's GPU Leiden, now :func:`carmel.tl.leiden` (eca-leiden)."""

import warnings


def gpuleiden(adata, resolution=1.0, *, random_state=0, key_added="leiden", neighbors_key=None, copy=False, **kw):
    """Deprecated: calls :func:`carmel.tl.leiden` (eca-leiden, CPU or GPU).

    ``random_state`` becomes ``seed``; ``gpu_flavor``, ``n_restarts``, ``temperature``, ``verbose``, ``directed`` and
    ``use_weights`` are ignored. ``adjacency`` and ``obsp`` are not supported: run ``pp.neighbors`` first.
    """
    from . import leiden

    warnings.warn(
        "carmel.tl.gpuleiden is deprecated; use carmel.tl.leiden (eca-leiden)", DeprecationWarning, stacklevel=2
    )
    if kw.get("adjacency") is not None or kw.get("obsp") is not None:
        raise ValueError("gpuleiden no longer takes adjacency / obsp; use carmel.tl.leiden on pp.neighbors' graph")
    if copy:
        adata = adata.copy()
    leiden(adata, resolution, key_added=key_added, seed=random_state, neighbors_key=neighbors_key)
    return adata if copy else None
