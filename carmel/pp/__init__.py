"""Preprocessing.

QC, filtering, normalisation, log1p and HVG selection run on carmel's C kernels (``_pp.h``). All but HVG selection
give scanpy's results bit for bit: the same obs / var / uns entries, the same matrices, the same floating-point
values; each sum is taken in the order and precision scanpy's code takes it, and log1p is numpy's, spread over
threads (or carmel's own with ``portable=True``). ``highly_variable_genes`` writes the same slots with statistics
that agree with scanpy's to about 1e-7: its sums are taken in fp64 in a fixed order instead. Inputs the kernels do
not take (dense or CSC matrices, backed or view AnnData, options such as
``exclude_highly_expressed`` or ``flavor="seurat_v3"``) go to scanpy unchanged.

``pca`` and ``neighbors`` run on the eca engines, ``scrublet`` on eca-doublet.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from scanpy import logging as logg
from scanpy import pp as _sc

from .. import _core
from .._util import device_arg, threads


def _csr(m, any_dtype=False):
    """(indptr as int64, indices, data) of a scipy CSR matrix the kernels take, else None.

    Taken: int32 or int64 indices, and data of a dtype in ``_core.KINDS`` (float32, float64, int32, int64), or any
    dtype with ``any_dtype`` (for copying rows and columns).
    """
    if not (sp.issparse(m) and m.format == "csr" and m.indices.dtype in (np.int32, np.int64)):
        return None
    if not any_dtype and m.data.dtype not in _core.KINDS:
        return None
    return (
        np.ascontiguousarray(m.indptr, np.int64),
        np.ascontiguousarray(m.indices),
        np.ascontiguousarray(m.data),
    )


def _rep(adata, layer):
    """adata.layers[layer], or adata.X for None."""
    return adata.X if layer is None else adata.layers[layer]


def _map(f, n, nt):
    """f(a, b) over consecutive pieces [a, b) of range(n), on nt threads (numpy's ufuncs release the GIL)."""
    b = np.linspace(0, n, 4 * nt + 1).astype(np.int64)
    with ThreadPoolExecutor(nt) as ex:
        list(ex.map(f, b[:-1], b[1:]))


def _rows(c, n_cols, nt, *, npos=False, dsum=False, psum=False, mask=None):
    """Per-row statistics of the CSR c (from ``_csr``) by ``_core.rows``.

    Returns a dict with the requested entries: ``npos`` (entries > 0, int64), ``dsum`` (sum in double, stored order),
    ``psum`` (scipy's ``sum(axis=1)``), ``msum`` (scipy's ``x[:, mask].sum(axis=1)``, when ``mask`` is given).
    """
    n, k = len(c[0]) - 1, _core.KINDS[c[2].dtype]
    out = {
        "npos": np.empty(n, np.int64) if npos else None,
        "dsum": np.empty(n) if dsum else None,
        "psum": np.empty(n, _core.SUM_DTYPE[k]) if psum else None,
        "msum": None if mask is None else np.empty(n, _core.SUM_DTYPE[k]),
    }
    m = None if mask is None else np.ascontiguousarray(mask, np.uint8)
    _core.rows(*c, n_cols, m, out["npos"], None, out["dsum"], out["psum"], out["msum"], nt)
    return out


def _cols(c, n_cols, nt):
    """Per gene: (entries > 0, entries != 0, entries, cumulative entries); None when c is not canonical."""
    r = _core.cols_count(*c, n_cols, nt)
    if r is None:
        return None
    cw = np.zeros(n_cols + 1, np.int64)
    np.cumsum(r[2], out=cw[1:])
    return (*r, cw)


def _subset(adata, nt, *, obs=None, var=None):
    """``adata._inplace_subset_obs(obs)`` or ``adata._inplace_subset_var(var)`` (boolean masks), with X and the CSR
    layers cut by the C kernel and the rest (obs, var, obsm, varm, obsp, uns, raw, other layers) by anndata."""
    rows = None if obs is None else np.flatnonzero(obs)
    gid = None
    if var is not None:
        keep = np.flatnonzero(var)
        gid = np.full(adata.n_vars, -1, np.int64)
        gid[keep] = np.arange(len(keep))
    if adata.is_view:  # anndata makes the view actual anyway
        big = {}
    else:
        big = {k: m for k, m in [(None, adata.X), *adata.layers.items()] if _csr(m, True) is not None}
    order = list(adata.layers.keys())
    for k in big:
        if k is None:
            adata.X = None
        else:
            del adata.layers[k]
    if obs is not None:
        adata._inplace_subset_obs(obs)
    else:
        adata._inplace_subset_var(var)
    for k, m in big.items():
        op, oi, ox = _core.take(*_csr(m, True), rows, gid, nt)
        big[k] = type(m)((ox, oi, op), shape=adata.shape)
    if None in big:
        adata.X = big[None]
    for k in order:  # back in their order
        adata.layers[k] = big[k] if k in big else adata.layers.pop(k)


def _one_option(what, options):
    """scanpy's check that exactly one threshold is given; what: "genes" or "cells"."""
    if sum(o is not None for o in options) != 1:
        raise ValueError(
            f"Only provide one of the optional parameters `min_counts`, `min_{what}`, `max_counts`, `max_{what}` "
            "per call."
        )


def filter_cells(
    data,
    *,
    min_counts=None,
    min_genes=None,
    max_counts=None,
    max_genes=None,
    inplace=True,
    copy=False,
    num_threads=None,
):
    """Remove cells with too few or too many expressed genes or counts: scanpy's ``pp.filter_cells``.

    Exactly one of the four thresholds must be given. A cell's genes are its entries > 0; its counts are the sum of
    its row, taken as scipy's ``sum(axis=1)`` takes it (numpy's ``add.reduceat``), so ``n_counts`` and the cells
    kept match scanpy bit for bit.

    Parameters
    ----------
    data : AnnData
        Cells x genes, X a scipy CSR matrix (float32, float64, int32 or int64). Anything else (a dense or CSC X, a
        view, backed mode, a bare matrix) goes to scanpy.
    min_counts, min_genes, max_counts, max_genes : int or None
        Keep the cells with at least / at most this many counts or genes.
    inplace : bool, default True
        True subsets ``data`` and records the number; False returns ``(cell_subset, number_per_cell)`` and leaves
        ``data`` unchanged.
    copy : bool, default False
        Deprecated in scanpy; given to scanpy.
    num_threads : int or None
        Threads; None uses every CPU of the affinity mask. Results do not depend on it.

    Returns
    -------
    None, or with ``inplace=False`` the boolean mask of the cells kept and the number per cell (int64 genes, or the
    counts in scipy's sum dtype). With ``inplace=True``, writes ``obs["n_genes"]`` (gene thresholds) or
    ``obs["n_counts"]`` (count thresholds) and keeps the cells that pass, in every slot (X, layers, obs, obsm, obsp,
    raw). X and the CSR layers are cut by carmel's kernel, the rest by anndata.
    """
    c = (
        _csr(data.X)
        if isinstance(data, AnnData) and not copy and not data.is_view and not data.isbacked
        else None
    )
    if c is None:
        return _sc.filter_cells(
            data,
            min_counts=min_counts,
            min_genes=min_genes,
            max_counts=max_counts,
            max_genes=max_genes,
            inplace=inplace,
            copy=copy,
        )
    _one_option("genes", [min_counts, min_genes, max_counts, max_genes])
    nt = threads(num_threads)
    genes = min_genes is not None or max_genes is not None
    r = _rows(c, data.n_vars, nt, npos=genes, psum=not genes)
    number = r["npos"] if genes else r["psum"]
    lo, hi = (min_genes, max_genes) if genes else (min_counts, max_counts)
    keep = number >= lo if lo is not None else number <= hi
    if (s := int((~keep).sum())) > 0:
        what = f"{lo if lo is not None else hi} {'genes expressed' if genes else 'counts'}"
        logg.info(f"filtered out {s} cells that have {'less than' if lo is not None else 'more than'} {what}")
    if not inplace:
        return keep, number
    data.obs["n_genes" if genes else "n_counts"] = number
    _subset(data, nt, obs=keep)
    return None


def filter_genes(
    data,
    *,
    min_counts=None,
    min_cells=None,
    max_counts=None,
    max_cells=None,
    inplace=True,
    copy=False,
    num_threads=None,
):
    """Remove genes expressed in too few or too many cells, or with too few or too many counts: scanpy's
    ``pp.filter_genes``.

    Exactly one of the four thresholds must be given. A gene's cells are its entries > 0; its counts are the sum of
    its column, taken as scipy's ``sum(axis=0)`` takes it (in the data's dtype, cell by cell in order), so
    ``n_counts`` and the genes kept match scanpy bit for bit.

    Parameters
    ----------
    data : AnnData
        Cells x genes, X a scipy CSR matrix (float32, float64, int32 or int64) with canonical indices (sorted, no
        duplicates). Anything else goes to scanpy.
    min_counts, min_cells, max_counts, max_cells : int or None
        Keep the genes with at least / at most this many counts or cells.
    inplace : bool, default True
        True subsets ``data`` and records the number; False returns ``(gene_subset, number_per_gene)``.
    copy : bool, default False
        Deprecated in scanpy; given to scanpy.
    num_threads : int or None
        Threads; None uses every CPU of the affinity mask. Results do not depend on it.

    Returns
    -------
    None, or with ``inplace=False`` the boolean mask of the genes kept and the number per gene. With
    ``inplace=True``, writes ``var["n_cells"]`` (int64) or ``var["n_counts"]`` and keeps the genes that pass in X,
    layers, var, varm and varp (raw is left whole, as in scanpy). X and the CSR layers are cut by carmel's kernel.
    """
    c = (
        _csr(data.X)
        if isinstance(data, AnnData) and not copy and not data.is_view and not data.isbacked
        else None
    )
    cells = min_cells is not None or max_cells is not None
    cols = None if c is None else _cols(c, data.n_vars, threads(num_threads))
    if cols is None:
        return _sc.filter_genes(
            data,
            min_counts=min_counts,
            min_cells=min_cells,
            max_counts=max_counts,
            max_cells=max_cells,
            inplace=inplace,
            copy=copy,
        )
    _one_option("cells", [min_counts, min_cells, max_counts, max_cells])
    nt = threads(num_threads)
    number = cols[0] if cells else _core.cols_sum(*c, data.n_vars, cols[3], nt)
    lo, hi = (min_cells, max_cells) if cells else (min_counts, max_counts)
    keep = number >= lo if lo is not None else number <= hi
    if (s := int((~keep).sum())) > 0:
        what = f"{lo if lo is not None else hi} {'cells' if cells else 'counts'}"
        logg.info(
            f"filtered out {s} genes that are detected {'in less than' if lo is not None else 'in more than'} {what}"
        )
    if not inplace:
        return keep, number
    data.var["n_cells" if cells else "n_counts"] = number
    _subset(data, nt, var=keep)
    return None


def calculate_qc_metrics(
    adata,
    *,
    expr_type="counts",
    var_type="genes",
    qc_vars=(),
    percent_top=(50, 100, 200, 500),
    layer=None,
    use_raw=False,
    inplace=False,
    log1p=True,
    parallel=None,
    num_threads=None,
):
    """Per-cell and per-gene QC metrics: scanpy's ``pp.calculate_qc_metrics``, same columns, same values.

    As in scanpy, explicit zeros are first removed from the matrix (in place). The sums are taken as scipy takes
    them (per cell: numpy's ``add.reduceat``; per gene: in the data's dtype, cell by cell), so every column matches
    scanpy bit for bit. ``percent_top`` is computed by scanpy's own numba kernel.

    Parameters
    ----------
    adata : AnnData
        Cells x genes; the matrix (X or ``layers[layer]``) a scipy CSR matrix (float32, float64, int32 or int64)
        with canonical indices. Anything else, and ``use_raw=True``, goes to scanpy.
    expr_type, var_type : str, default "counts", "genes"
        Names used in the column names, as in scanpy.
    qc_vars : str or sequence of str
        Boolean columns of ``adata.var`` (e.g. "mt") for which the counts in those genes are reported.
    percent_top : sequence of int or None, default (50, 100, 200, 500)
        For each n, the percentage of a cell's counts in its n most expressed genes. None skips it.
    layer : str or None
        Layer to use instead of X.
    use_raw : bool, default False
        True goes to scanpy (``adata.raw``).
    inplace : bool, default False
        True writes the columns into ``adata.obs`` and ``adata.var``; False returns them.
    log1p : bool, default True
        Also report log1p of the counts and totals.
    parallel : None
        Deprecated in scanpy; given to scanpy.
    num_threads : int or None
        Threads; None uses every CPU of the affinity mask. Results do not depend on it.

    Returns
    -------
    None with ``inplace=True``; otherwise ``(obs_metrics, var_metrics)`` DataFrames. obs: ``n_genes_by_counts``,
    ``total_counts``, ``pct_counts_in_top_{n}_genes``, ``total_counts_{qc_var}``, ``pct_counts_{qc_var}`` (and log1p
    columns). var: ``n_cells_by_counts``, ``mean_counts``, ``pct_dropout_by_counts``, ``total_counts`` (and log1p
    columns).
    """
    x = None if use_raw or parallel is not None or adata.is_view else _rep(adata, layer)
    qc_vars = [qc_vars] if isinstance(qc_vars, str) else list(qc_vars)
    masks = [adata.var[q].to_numpy() for q in qc_vars]
    c = None if x is None or any(m.dtype != bool for m in masks) else _csr(x)
    nt = threads(num_threads)
    cols = None if c is None else _cols(c, adata.n_vars, nt)
    if cols is not None and cols[1].sum() < len(c[1]):  # explicit zeros: scanpy removes them first
        x.eliminate_zeros()
        c = _csr(x)
        cols = _cols(c, adata.n_vars, nt)
    if cols is None:
        return _sc.calculate_qc_metrics(
            adata,
            expr_type=expr_type,
            var_type=var_type,
            qc_vars=qc_vars,
            percent_top=percent_top,
            layer=layer,
            use_raw=use_raw,
            inplace=inplace,
            log1p=log1p,
            parallel=parallel,
        )
    n_cells, cw = cols[1], cols[3]

    obs = pd.DataFrame(index=adata.obs_names)
    obs[f"n_{var_type}_by_{expr_type}"] = np.diff(x.indptr)  # scipy's count_nonzero(axis=1), zeros removed
    if log1p:
        obs[f"log1p_n_{var_type}_by_{expr_type}"] = np.log1p(obs[f"n_{var_type}_by_{expr_type}"])
    obs[f"total_{expr_type}"] = _rows(c, adata.n_vars, nt, psum=True)["psum"]
    if log1p:
        obs[f"log1p_total_{expr_type}"] = np.log1p(obs[f"total_{expr_type}"])
    if percent_top:
        from scanpy.preprocessing._qc import top_segment_proportions

        percent_top = sorted(percent_top)
        proportions = top_segment_proportions(x, percent_top)
        for i, n in enumerate(percent_top):
            obs[f"pct_{expr_type}_in_top_{n}_{var_type}"] = proportions[:, i] * 100
    for q, m in zip(qc_vars, masks, strict=True):
        obs[f"total_{expr_type}_{q}"] = _rows(c, adata.n_vars, nt, mask=m)["msum"]
        if log1p:
            obs[f"log1p_total_{expr_type}_{q}"] = np.log1p(obs[f"total_{expr_type}_{q}"])
        obs[f"pct_{expr_type}_{q}"] = obs[f"total_{expr_type}_{q}"] / obs[f"total_{expr_type}"] * 100

    total = _core.cols_sum(*c, adata.n_vars, cw, nt)
    var = pd.DataFrame(index=adata.var_names)
    var[f"n_cells_by_{expr_type}"], var[f"mean_{expr_type}"] = n_cells, total / x.shape[0]
    if log1p:
        var[f"log1p_mean_{expr_type}"] = np.log1p(var[f"mean_{expr_type}"])
    var[f"pct_dropout_by_{expr_type}"] = (1 - var[f"n_cells_by_{expr_type}"] / x.shape[0]) * 100
    var[f"total_{expr_type}"] = total
    if log1p:
        var[f"log1p_total_{expr_type}"] = np.log1p(var[f"total_{expr_type}"])

    if not inplace:
        return obs, var
    adata.obs[obs.columns] = obs
    adata.var[var.columns] = var
    return None


def normalize_total(
    adata,
    *,
    target_sum=None,
    exclude_highly_expressed=False,
    max_fraction=0.05,
    key_added=None,
    layer=None,
    obsm=None,
    inplace=True,
    copy=False,
    num_threads=None,
):
    """Scale every cell to the same total count: scanpy's ``pp.normalize_total``, same values bit for bit.

    Each cell's total is summed in double in stored order and rounded to the data's dtype (scanpy's numba kernel);
    the cell's entries are then divided, in place, by ``total / target_sum`` (cells with total 0 are left as they
    are). Integer data are first converted to float32, as in scanpy.

    On the carmel kernel's path (the inputs listed under ``adata`` below) the result does not depend on the CPU: it
    takes only IEEE-754 additions in a fixed order, conversions and divisions. Inputs that go to scanpy are not
    covered.

    Parameters
    ----------
    adata : AnnData
        Cells x genes; the matrix (X or ``layers[layer]``) a scipy CSR matrix (float32, float64, int32 or int64).
        Anything else, ``exclude_highly_expressed=True``, ``obsm``, ``inplace=False`` and ``copy=True`` go to scanpy.
    target_sum : float or None
        Total of every cell after scaling. None takes the median of the nonzero totals.
    exclude_highly_expressed, max_fraction
        scanpy's options; ``exclude_highly_expressed=True`` goes to scanpy.
    key_added : str or None
        Name of an obs column for the scaling factors (``total / target_sum``).
    layer : str or None
        Layer to normalise instead of X.
    obsm, inplace, copy
        scanpy's options; ``obsm``, ``inplace=False`` and ``copy=True`` go to scanpy.
    num_threads : int or None
        Threads; None uses every CPU of the affinity mask. Results do not depend on it.

    Returns
    -------
    None. The matrix is normalised in place (a float32 copy for integer data), and ``obs[key_added]`` written if
    asked. Warns "Some cells have zero counts" as scanpy does.
    """
    x = None if exclude_highly_expressed or obsm is not None or not inplace or copy or adata.is_view else _rep(adata, layer)
    c = None if x is None else _csr(x)
    if c is None or not 0 <= max_fraction <= 1:
        return _sc.normalize_total(
            adata,
            target_sum=target_sum,
            exclude_highly_expressed=exclude_highly_expressed,
            max_fraction=max_fraction,
            key_added=key_added,
            layer=layer,
            obsm=obsm,
            inplace=inplace,
            copy=copy,
        )
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32)
        c = _csr(x)
    nt = threads(num_threads)
    counts = _rows(c, adata.n_vars, nt, dsum=True)["dsum"].astype(x.dtype)
    if target_sum is None:
        target_sum = np.median(counts[counts > 0])
    counts = counts / target_sum
    if not np.all(counts > 0):
        warnings.warn("Some cells have zero counts", UserWarning, stacklevel=2)
    scale = counts.copy() + (counts == 0)
    if scale.dtype == x.dtype:
        _core.divide(c[0], x.data, scale, nt)
    else:  # e.g. a float64 target_sum on float32 data: numpy's result dtype, as in scanpy
        x.data = np.true_divide(x.data, np.repeat(scale, np.diff(c[0])))
    if key_added is not None:
        adata.obs[key_added] = counts
    if layer is None:
        adata.X = x
    else:
        adata.layers[layer] = x
    return None


def log1p(
    data,
    *,
    base=None,
    copy=False,
    chunked=False,
    chunk_size=None,
    layer=None,
    obsm=None,
    num_threads=None,
    portable=False,
):
    """``log(1 + x)`` of the matrix, in place: scanpy's ``pp.log1p``, same values (numpy's log1p, on threads).

    numpy picks its ``log1p`` at run time by CPU (Intel SVML with AVX-512, the C library's otherwise), so on the
    default path, as in scanpy, the last bits of the result vary with the CPU and the C library (by 1-2 ulp, which
    is ordinary for a math library). ``portable=True`` uses carmel's own kernel instead (``cm_log1p`` in ``_pp.h``:
    fdlibm's ``log1p``, in double, with IEEE-754 basic operations only) and gives the same bits on every CPU:
    float32 data get the correctly rounded ``log1p`` (what numpy returns through glibc 2.41 on a machine without
    AVX-512), float64 data get fdlibm's result (within 1 ulp of numpy's). See "Portable lognorm" in the README.

    Parameters
    ----------
    data : AnnData
        Its X (or ``layers[layer]``) a float32 or float64 scipy CSR / CSC matrix or C-contiguous array. Anything
        else (integer data, a bare matrix, a view, ``copy``, ``chunked``, ``obsm``) goes to scanpy.
    base : float or None
        Logarithm base; None is the natural log.
    copy, chunked, chunk_size, obsm
        scanpy's options, which go to scanpy.
    layer : str or None
        Layer to transform instead of X.
    num_threads : int or None
        Threads; None uses every CPU of the affinity mask.
    portable : bool, default False
        Use carmel's own ``log1p`` instead of numpy's: the same bits on every CPU and for any thread count. Nothing
        goes to scanpy then: an input the kernel does not take, or a ``base``, raises ValueError.

    Returns
    -------
    None. Transforms the matrix in place and writes ``uns["log1p"] = {"base": base}``; warns, as scanpy does, when
    ``uns["log1p"]`` is already there.
    """
    x = (
        _rep(data, layer)
        if isinstance(data, AnnData) and not (copy or chunked or obsm is not None or data.is_view or data.isbacked)
        else None
    )
    flat = None
    if sp.issparse(x) and x.format in ("csr", "csc"):
        flat = x.data
    elif isinstance(x, np.ndarray) and x.flags.c_contiguous:
        flat = x.reshape(-1)
    ok = flat is not None and flat.dtype in (np.float32, np.float64)
    if portable and not (ok and base is None and flat.flags.c_contiguous and flat.flags.writeable):
        raise ValueError(
            "carmel: log1p(portable=True) takes an AnnData (not a view, not backed) whose matrix is a float32 or "
            "float64 CSR / CSC matrix or C-contiguous array, with base=None and without copy, chunked or obsm"
        )
    if not ok:
        return _sc.log1p(data, base=base, copy=copy, chunked=chunked, chunk_size=chunk_size, layer=layer, obsm=obsm)
    if "log1p" in data.uns:
        logg.warning("adata.X seems to be already log-transformed.")

    def piece(a, b):
        np.log1p(flat[a:b], out=flat[a:b])
        if base is not None:
            np.divide(flat[a:b], np.log(base), out=flat[a:b])

    if portable:
        _core.log1p(flat, threads(num_threads))
    else:
        _map(piece, len(flat), threads(num_threads))
    data.uns["log1p"] = {"base": base}
    return None


def highly_variable_genes(
    adata,
    *,
    layer=None,
    n_top_genes=None,
    min_disp=0.5,
    max_disp=np.inf,
    min_mean=0.0125,
    max_mean=3,
    span=0.3,
    n_bins=20,
    flavor="seurat",
    subset=False,
    inplace=True,
    batch_key=None,
    check_values=True,
    filter_unexpressed_genes=None,
    num_threads=None,
):
    """Highly variable genes: scanpy's ``pp.highly_variable_genes`` for ``flavor="seurat"`` and ``"cell_ranger"``.
    The same method and the same slots; the statistics agree with scanpy's to about 1e-7 (float32 data), not bit for
    bit, and so do the genes selected unless two of them are that close at the cutoff.

    The per-gene means and variances are the expensive part; carmel computes them in C in one pass over the matrix:
    each gene's sums in fp64, in row order, by one thread, with ``expm1`` (for "seurat") taken on the fly, so nothing
    is copied and the result is the same for any thread count. scanpy's own sums are float32 squares added in
    stripes of cells, one per numba thread, after an ``expm1`` copy of the data, and depend on that thread count in
    the last bits. The binning, normalised dispersions and cutoffs are scanpy's own functions.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, log-normalised (``normalize_total`` + ``log1p``); X (or ``layers[layer]``) a float32 or
        float64 scipy CSR matrix with canonical indices. Anything else (a view, ``flavor="seurat_v3"`` /
        ``"seurat_v3_paper"``, a log1p ``base`` with "seurat", a batch with no cells) goes to scanpy.
    layer : str or None
        Layer to use instead of X.
    n_top_genes : int or None
        Keep this many genes, ranked by normalised dispersion; the four cutoffs below are then ignored.
    min_disp, max_disp, min_mean, max_mean : float
        Cutoffs on the normalised dispersion and the mean (exclusive bounds, as in scanpy).
    span, check_values
        seurat_v3 options, given to scanpy.
    n_bins : int, default 20
        Number of mean bins for the normalisation of the dispersions ("seurat").
    flavor : {"seurat", "cell_ranger", "seurat_v3", "seurat_v3_paper"}, default "seurat"
    subset : bool, default False
        Keep only the highly variable genes (in place, or in the returned DataFrame).
    inplace : bool, default True
        True writes into ``adata.var``; False returns the DataFrame.
    batch_key : str or None
        Categorical obs column (string columns are made categorical first, as scanpy does). The genes are then
        selected in each batch separately (genes with no positive entry in a batch left out there), the statistics
        averaged over the batches, and genes ranked by the number of batches they are selected in, ties broken by
        the mean normalised dispersion, as in scanpy. Each batch is read in place: no per-batch copy of the matrix.
    filter_unexpressed_genes : bool or None
        Without ``batch_key``: leave out the genes with no positive entry (their statistics are 0).
    num_threads : int or None
        Threads; None uses every CPU of the affinity mask. Results do not depend on it.

    Returns
    -------
    None with ``inplace=True``: writes ``var["highly_variable"]``, ``var["means"]``, ``var["dispersions"]``,
    ``var["dispersions_norm"]`` (float32), with ``batch_key`` also ``var["highly_variable_nbatches"]`` and
    ``var["highly_variable_intersection"]``, and ``uns["hvg"] = {"flavor": flavor}``. Otherwise the DataFrame with
    those columns (and ``mean_bin`` without ``batch_key``).
    """
    kw = dict(
        layer=layer,
        n_top_genes=n_top_genes,
        min_disp=min_disp,
        max_disp=max_disp,
        min_mean=min_mean,
        max_mean=max_mean,
        span=span,
        n_bins=n_bins,
        flavor=flavor,
        subset=subset,
        inplace=inplace,
        batch_key=batch_key,
        check_values=check_values,
        filter_unexpressed_genes=filter_unexpressed_genes,
    )
    ok = (
        isinstance(adata, AnnData)
        and not adata.is_view
        and flavor in ("seurat", "cell_ranger")
        and not (flavor == "seurat" and adata.uns.get("log1p", {}).get("base") is not None)
    )
    c = _csr(_rep(adata, layer)) if ok else None
    nt = threads(num_threads)
    cols = _cols(c, adata.n_vars, nt) if c is not None and c[2].dtype in (np.float32, np.float64) else None
    if cols is not None and batch_key:
        adata._sanitize()  # scanpy's sanitize_anndata: string columns to categoricals
        b = adata.obs[batch_key]
        if not isinstance(b.dtype, pd.CategoricalDtype) or b.value_counts().min() == 0:
            cols = None  # scanpy's errors and empty batches
    if cols is None:
        return _sc.highly_variable_genes(adata, **kw)
    from scanpy.preprocessing._highly_variable_genes import _Cutoffs, _get_disp_stats, _get_mean_bins, _subset_genes

    cutoff = _Cutoffs.validate(
        n_top_genes=n_top_genes, min_disp=min_disp, max_disp=max_disp, min_mean=min_mean, max_mean=max_mean
    )
    ip, ix, d = c

    def single_batch(rows, filter_unexpressed):
        """scanpy's _highly_variable_genes_single_batch on the cells ``rows`` (None: all)."""
        s, ss, npos = _core.cols_meanvar(ip, ix, d, adata.n_vars, cols[3], flavor == "seurat", rows, nt)
        filt = npos >= 1 if filter_unexpressed else np.ones(adata.n_vars, bool)
        n_removed = np.sum(~filt)
        s, ss = s[filt], ss[filt]
        n = adata.n_obs if rows is None else len(rows)
        mean = s / n  # fast-array-utils' mean_var, correction=1
        var = ss / n - (s / n) ** 2
        if n != 1:
            var *= n / (n - 1)
        mean[mean == 0] = 1e-12
        dispersion = var / mean
        if flavor == "seurat":
            dispersion[dispersion == 0] = np.nan
            dispersion = np.log(dispersion)
            mean = np.log1p(mean)
        df = pd.DataFrame(dict(zip(["means", "dispersions"], (mean, dispersion), strict=True)))
        df["mean_bin"] = _get_mean_bins(df["means"], flavor, n_bins)
        disp_stats = _get_disp_stats(df, flavor)
        df["dispersions_norm"] = (df["dispersions"] - disp_stats["avg"]) / disp_stats["dev"]
        df["highly_variable"] = _subset_genes(
            SimpleNamespace(n_vars=int(filt.sum())),
            mean=mean,
            dispersion_norm=df["dispersions_norm"].to_numpy(),
            cutoff=cutoff,
        )
        df.index = adata.var_names[filt]
        if n_removed > 0:
            missing_hvg = pd.DataFrame(np.zeros((n_removed, len(df.columns))), columns=df.columns)
            missing_hvg["highly_variable"] = missing_hvg["highly_variable"].astype(bool)
            missing_hvg.index = adata.var_names[~filt]
            # back in the genes' order by position: var_names may be duplicated
            order = np.argsort(np.r_[np.flatnonzero(filt), np.flatnonzero(~filt)])
            df = pd.concat([df, missing_hvg]).iloc[order]
        return df

    if not batch_key:
        df = single_batch(None, bool(filter_unexpressed_genes))
    else:  # scanpy's _highly_variable_genes_batched (1.12.6: batches merged by gene position, not name)
        if filter_unexpressed_genes is False:
            warnings.warn(
                f"filter_unexpressed_genes is set to False, but will ignored for batch-aware {flavor=!r} HVG "
                "computation",
                UserWarning,
                stacklevel=2,
            )
        batches = adata.obs[batch_key].cat.categories
        df = pd.concat(
            [
                single_batch(np.flatnonzero((adata.obs[batch_key] == b).to_numpy()), True).reset_index(drop=True)
                for b in batches
            ],
            axis=0,
        )
        df["highly_variable"] = df["highly_variable"].astype(int)
        df = df.groupby(level=0).agg(
            dict(means="mean", dispersions="mean", dispersions_norm="mean", highly_variable="sum")
        )
        df["highly_variable_nbatches"] = df["highly_variable"]
        df["highly_variable_intersection"] = df["highly_variable_nbatches"] == len(batches)
        if isinstance(cutoff, int):
            df = df.sort_values(["highly_variable_nbatches", "dispersions_norm"], ascending=False, na_position="last")
            df["highly_variable"] = np.arange(df.shape[0]) < cutoff
            df = df.sort_index()
        else:
            df["dispersions_norm"] = df["dispersions_norm"].fillna(0)
            df["highly_variable"] = cutoff.in_bounds(df["means"], df["dispersions_norm"])
        df.index = adata.var_names

    if not inplace:
        return df.loc[df["highly_variable"]] if subset else df
    adata.uns["hvg"] = {"flavor": flavor}
    adata.var["highly_variable"] = df["highly_variable"]
    adata.var["means"] = df["means"]
    adata.var["dispersions"] = df["dispersions"]
    adata.var["dispersions_norm"] = df["dispersions_norm"].astype(np.float32)
    if batch_key is not None:
        adata.var["highly_variable_nbatches"] = df["highly_variable_nbatches"]
        adata.var["highly_variable_intersection"] = df["highly_variable_intersection"]
    if subset:
        _subset(adata, nt, var=df["highly_variable"].to_numpy())
    return None


def scrublet(
    adata,
    adata_sim=None,
    *,
    batch_key=None,
    sim_doublet_ratio=2.0,
    expected_doublet_rate=0.05,
    stdev_doublet_rate=0.02,
    synthetic_doublet_umi_subsampling=1.0,
    knn_dist_metric="euclidean",
    normalize_variance=True,
    log_transform=False,
    mean_center=True,
    n_prin_comps=30,
    use_approx_neighbors=None,
    get_doublet_neighbor_parents=False,
    n_neighbors=None,
    threshold=None,
    verbose=True,
    copy=False,
    random_state=0,
    num_threads=None,
):
    """Doublet scores by Scrublet: scanpy's ``pp.scrublet`` at its defaults, computed by eca-doublet.

    eca-doublet runs scanpy's steps (gene and cell filters, median normalisation, seurat HVGs, two simulated
    doublets per cell, normalisation to 1e6, z-scores, PCA, neighbour count, score, threshold) in C with scanpy's
    arithmetic, the PCA by eca-pca and the neighbours by eca-neighbors, searched exactly (scanpy's search is
    approximate). The same result for any thread count. On pbmc3k it calls the same cells with the same threshold
    as scanpy, about 30 times faster.

    Parameters
    ----------
    adata : AnnData
        Raw counts in X (cells x genes; CSR, CSC or dense).
    adata_sim, sim_doublet_ratio, expected_doublet_rate, stdev_doublet_rate, synthetic_doublet_umi_subsampling, knn_dist_metric, normalize_variance, log_transform, mean_center, use_approx_neighbors, get_doublet_neighbor_parents, n_neighbors, threshold, verbose, copy
        scanpy's options. eca-doublet runs their defaults; any other value (and ``copy=True``) goes to scanpy.
    batch_key : str or None
        obs column: Scrublet runs on each batch separately, as in scanpy.
    n_prin_comps : int, default 30
        Principal components of the manifold.
    random_state : int, default 0
        Seed of the simulated doublets' parents.
    num_threads : int or None
        Threads; None uses every CPU of the affinity mask. Results do not depend on it.

    Returns
    -------
    None. Writes ``obs["doublet_score"]`` (float64; NaN for the cells scanpy's filter drops, those with under 3
    genes), ``obs["predicted_doublet"]`` (bool; False for those cells and for every cell when no threshold is found)
    and ``uns["scrublet"]`` (``doublet_scores_sim``, ``parameters``, ``threshold`` when found; with ``batch_key``,
    ``{"batches": {batch: ...}, "batched_by": batch_key}``). Unlike scanpy's, the record has no ``doublet_parents``.
    """
    defaults = (
        adata_sim is None
        and sim_doublet_ratio == 2.0
        and expected_doublet_rate == 0.05
        and stdev_doublet_rate == 0.02
        and synthetic_doublet_umi_subsampling == 1.0
        and knn_dist_metric == "euclidean"
        and normalize_variance
        and not log_transform
        and mean_center
        and not use_approx_neighbors
        and not get_doublet_neighbor_parents
        and n_neighbors is None
        and threshold is None
        and not copy
        and isinstance(adata, AnnData)
        and not adata.isbacked
    )
    if not defaults:
        return _sc.scrublet(
            adata,
            adata_sim,
            batch_key=batch_key,
            sim_doublet_ratio=sim_doublet_ratio,
            expected_doublet_rate=expected_doublet_rate,
            stdev_doublet_rate=stdev_doublet_rate,
            synthetic_doublet_umi_subsampling=synthetic_doublet_umi_subsampling,
            knn_dist_metric=knn_dist_metric,
            normalize_variance=normalize_variance,
            log_transform=log_transform,
            mean_center=mean_center,
            n_prin_comps=n_prin_comps,
            use_approx_neighbors=use_approx_neighbors,
            get_doublet_neighbor_parents=get_doublet_neighbor_parents,
            n_neighbors=n_neighbors,
            threshold=threshold,
            verbose=verbose,
            copy=copy,
            random_state=random_state,
        )
    import eca_doublet

    nt = threads(num_threads)

    def run(x):
        return eca_doublet.scrublet(x, n_prin_comps=n_prin_comps, seed=random_state, num_threads=nt)

    if batch_key is None:
        r = run(adata.X)
        score, called, uns = r["doublet_score"], r["predicted_doublet"], r["uns"]
    else:
        if batch_key not in adata.obs.columns:
            raise ValueError(
                "`batch_key` must be a column of .obs in the input AnnData object,"
                f"but {batch_key!r} is not in {adata.obs.keys()!r}."
            )
        b = adata.obs[batch_key].to_numpy()
        batches = np.unique(b)
        score, called = np.full(adata.n_obs, np.nan), np.zeros(adata.n_obs, bool)
        uns = {"batches": {}, "batched_by": batch_key}
        for batch in batches:
            rows = np.flatnonzero(b == batch)
            r = run(adata.X[rows])
            score[rows], called[rows] = r["doublet_score"], r["predicted_doublet"]
            uns["batches"][batch] = r["uns"]
    adata.obs["doublet_score"] = score
    adata.obs["predicted_doublet"] = called
    adata.uns["scrublet"] = uns
    return None


def pca(adata, n_comps=50, *, mask_var="highly_variable", num_threads=None, device="cpu"):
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
    device : {"cpu", "gpu"}, default "cpu"
        ``"gpu"`` runs ``eca_pca.pca_gpu``: the GPU engine when the HVG part of X has at least 3M nonzeros,
        ``min(cells, HVGs) > 256``, ``2 (n_comps + 16) <= HVGs <= 4096`` and the device has room; otherwise eca-pca
        runs its CPU engine (the CPU's bits). The GPU result repeats run to run on one card, but is not the CPU's to
        the bit. Raises if no CUDA GPU is visible.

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
    run = eca_pca.pca_gpu if device_arg(device, "pp.pca") == "gpu" else eca_pca.pca
    adata.obsm["X_pca"] = run(adata.X, hvg, n_comps, num_threads=threads(num_threads))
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
    device="cpu",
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
        The search accepts 1 to 4096 dimensions, so foundation-model embeddings such as UCE's 1280 work as they are.
    use_rep : str, default "X_pca"
        Key of ``adata.obsm`` to search in. Any cells x dims embedding works, for example a Harmony correction.
    key_added : str or None
        None writes ``obsp["distances"]``, ``obsp["connectivities"]`` and ``uns["neighbors"]``. A string ``k``
        writes ``obsp["k_distances"]``, ``obsp["k_connectivities"]`` and ``uns["k"]``, scanpy's naming.
        Pass the same string as ``neighbors_key`` to ``tl.umap`` and ``tl.leiden``.
    num_threads : int or None
        Threads for both engines; None uses every CPU of the process's affinity mask. The graph does not depend on
        the thread count.
    device : {"cpu", "gpu"}, default "cpu"
        ``"gpu"`` builds the fuzzy graph on the GPU (eca-umap). The kNN search stays on the CPU and exact:
        eca-neighbors' GPU search is approximate. Raises if no CUDA GPU is visible.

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
    gpu = device_arg(device, "pp.neighbors") == "gpu"
    conn = eca_umap.fuzzy_graph(idx, dist, fix_self_nn=True, num_threads=nt, device="cuda" if gpu else "cpu")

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


# From sjanpy.
from .genecraft import (  # noqa: E402
    filter_human_sc_genes,
    filter_mouse_sc_genes,
    filter_rat_sc_genes,
    get_background_gene_dict,
)
from .hvg import compute_hvg, prepare_hvg_sample  # noqa: E402
from .split import stratified_split  # noqa: E402
