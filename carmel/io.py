"""Reading AnnData files (h5ad and zarr): whole, in part, or only their description.

``read_h5ad`` and ``read_zarr`` take the same arguments and return what ``anndata.read_h5ad`` /
``anndata.read_zarr`` return, restricted to the cells, genes and slots asked for. Only the bytes those need are read.

Numeric arrays are read without the file library's data path: the chunks' locations are looked up once (HDF5's
chunk index, zarr's chunk files or shard indexes), then worker threads ``pread`` the stored bytes and decode them
(gzip via the system libz, zstd via libzstd, both called without the GIL; HDF5's shuffle undone in C) straight
into the output array. Each chunk must span every column (true of anndata's sparse components and obs/var columns).
Other layouts and codecs (lzf, blosc, fletcher32, column-split chunks, remote stores), strings and arrays under 64 KB go through h5py / zarr.
``uns`` and rare encodings are decoded by anndata's own reader.
"""

import ctypes
import ctypes.util
import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from math import prod

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import _core
from ._util import threads

SLOTS = ("X", "layers", "obs", "var", "obsm", "varm", "obsp", "varp", "uns", "raw")
_SMALL = 64 << 10  # arrays below this many bytes are read whole by their own library
_TASK = 4 << 20  # least output bytes per thread task
_PIECE = 64 << 20  # contiguous reads are split into pieces of this size for the threads
_H5_FILTERS = {1: "deflate", 2: "shuffle"}  # HDF5 filter ids the plan decodes


def read_h5ad(
    filename, obs=None, var=None, *, elems=None, meta=False, num_threads=None
):
    """Read an h5ad file, or part of it.

    Parameters
    ----------
    filename : str or path
        The .h5ad file.
    obs, var : slice, int array, bool mask, list of names, or None
        Cells (``obs``) and genes (``var``) to read, in the order given; None reads all. Every slot is cut the
        same way: ``obsm`` and ``layers`` by rows, ``varm`` by genes, ``obsp`` / ``varp`` on both axes;
        ``uns`` is not cut. A ``slice`` is the cheapest selection; names need the whole index read first.
    elems : list of str, str, or None
        Slots to read; None reads every slot in the file, as anndata does. ``"obs"`` is the whole table,
        ``"obs/leiden"`` one column, ``"layers/counts"`` one layer, ``"uns/neighbors"`` one entry. The
        ``obs`` / ``var`` index is always read (AnnData needs it); slots not asked for stay empty.
    meta : bool, default False
        True reads no array at all and returns a :class:`Meta`: ``n_obs``, ``n_vars``, and per element its
        encoding, shape, dtype, nnz, compression and bytes on disk. The other arguments are ignored.
    num_threads : int or None
        Threads for reading and inflating; None uses every CPU of the process's affinity mask.

    Returns
    -------
    AnnData, or :class:`Meta` with ``meta=True``.

    Notes
    -----
    Selecting genes of a CSR matrix still reads every value of the selected cells: CSR is stored cell by cell.
    The same holds for cells of a CSC matrix.
    """
    with h5py.File(filename, "r") as f, _Reader(num_threads) as r:
        return _read(f, r, obs, var, elems, meta)


def read_zarr(store, obs=None, var=None, *, elems=None, meta=False, num_threads=None):
    """Read an AnnData zarr store, or part of it. Same arguments and result as :func:`read_h5ad`.

    ``store`` is a path or anything ``zarr.open_group`` accepts. Arrays on local disk stored raw or with zstd
    (zarr v2 or v3, sharded or not) are decoded by carmel's threads; anything else by zarr, with up to
    ``num_threads`` threads.
    """
    import zarr

    g = zarr.open_group(store, mode="r")
    nt = threads(num_threads)
    with zarr.config.set({"threading.max_workers": nt}), _Reader(nt) as r:
        return _read(g, r, obs, var, elems, meta)


class Meta(dict):
    """Description of an AnnData file, read without loading any array.

    A dict from element path (``"X"``, ``"layers/counts"``, ``"obs/leiden"``, ``"obsm/X_pca"``,
    ``"uns/neighbors"``) to a dict with ``encoding`` and, where they apply, ``shape``, ``dtype``, ``nnz``,
    ``n_categories``, ``compression`` and ``stored_bytes`` (h5ad only). ``meta["obs"]`` (any slot name) gives
    the sub-dict of that slot. ``n_obs`` and ``n_vars`` are attributes.
    """

    def __missing__(self, slot):
        sub = {
            k.partition("/")[2]: v
            for k, v in self.items()
            if k.partition("/")[0] == slot
        }
        if not sub:
            raise KeyError(slot)
        return sub

    def __repr__(self):
        lines = [f"AnnData file with n_obs × n_vars = {self.n_obs} × {self.n_vars}"]
        for k, v in self.items():
            if k.split("/")[0] in ("obs", "var", "uns"):
                continue
            desc = [v["encoding"], str(v.get("shape", "")), str(v.get("dtype", ""))]
            if "nnz" in v:
                desc.append(f"nnz={v['nnz']:,}")
            if v.get("compression"):
                desc.append(str(v["compression"]))
            if v.get("stored_bytes") is not None:
                desc.append(f"{v['stored_bytes'] / 1e6:,.1f} MB on disk")
            lines.append(f"    {k}: " + ", ".join(d for d in desc if d))
        for slot in ("obs", "var", "uns"):
            keys = [k.partition("/")[2] for k in self if k.partition("/")[0] == slot]
            if keys:
                lines.append(f"    {slot}: " + ", ".join(repr(k) for k in keys))
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# selections


class _Sel:
    """Positions to read along one axis: sorted disjoint runs ``[lo, hi)``, plus ``post``, the order to put the
    sorted rows in (None when the request was already sorted and unique)."""

    def __init__(self, n, sel, names):
        self.n, self.post = n, None
        if sel is None:
            sel = slice(None)
        if isinstance(sel, slice) and sel.indices(n)[2] == 1:
            a, b, _ = sel.indices(n)
            self.lo, self.hi = np.array([a]), np.array([max(a, b)])
            return
        if isinstance(sel, slice):
            idx = np.arange(*sel.indices(n))
        else:
            idx = np.asarray(sel)
            if idx.dtype == bool:
                if idx.shape != (n,):
                    raise IndexError(
                        f"boolean mask of length {idx.size} for an axis of length {n}"
                    )
                idx = np.flatnonzero(idx)
            elif idx.dtype.kind in "OUST":
                index = pd.Index(names())
                pos = index.get_indexer(idx)
                if (pos < 0).any():
                    raise KeyError(f"not in the index: {list(idx[pos < 0][:5])}")
                idx = pos
            else:
                idx = idx.astype(np.int64).ravel()
                idx = np.where(idx < 0, idx + n, idx)
                if idx.size and (idx.min() < 0 or idx.max() >= n):
                    raise IndexError(f"index out of range for an axis of length {n}")
        u, inv = np.unique(idx, return_inverse=True)
        if u.size != idx.size or (idx.size and (np.diff(idx) <= 0).any()):
            self.post = inv
        brk = np.flatnonzero(np.diff(u) != 1) + 1
        starts, ends = np.r_[0, brk], np.r_[brk, u.size]
        self.lo, self.hi = (
            (u[starts], u[ends - 1] + 1) if u.size else (np.array([0]), np.array([0]))
        )

    @property
    def full(self):
        return (
            self.post is None
            and len(self.lo) == 1
            and self.lo[0] == 0
            and self.hi[0] == self.n
        )

    def index(self):
        """The selection as one integer array, in the requested order."""
        idx = np.concatenate([np.arange(a, b) for a, b in zip(self.lo, self.hi)])
        return idx if self.post is None else idx[self.post]

    def take(self, x, axis=0):
        """Apply the selection to an array already in memory."""
        if self is None or self.full:
            return x
        idx = self.index()
        if isinstance(x, pd.DataFrame):
            return x.iloc[idx]
        return x[idx] if axis == 0 else x[:, idx]


def _take(sel, x, axis=0):
    return x if sel is None else sel.take(x, axis)


# --------------------------------------------------------------------------------------------------------------
# reading


def _read(root, r, obs, var, elems, meta):
    if root.attrs.get("encoding-type") != "anndata":
        raise ValueError(
            "not an AnnData file written by anndata >= 0.7; read it with anndata"
        )
    if meta:
        return _meta(root)
    want = _want(elems, root)

    def names(g):
        return lambda: r.elem(g[g.attrs["_index"]], None, None)

    so = _Sel(_n(root["obs"]), obs, names(root["obs"]))
    sv = _Sel(_n(root["var"]), var, names(root["var"]))
    d = {
        "obs": r.df(root["obs"], so, want.get("obs", [])),
        "var": r.df(root["var"], sv, want.get("var", [])),
    }
    if "X" in want:
        d["X"] = r.elem(root["X"], so, sv)
    axes = {
        "layers": (so, sv),
        "obsm": (so, None),
        "varm": (sv, None),
        "obsp": (so, so),
        "varp": (sv, sv),
    }
    for slot, (ra, ca) in axes.items():
        if slot in want:
            g = root[slot]
            d[slot] = {k: r.elem(g[k], ra, ca) for k in want[slot] or g.keys()}
    if "uns" in want:
        g = root["uns"]
        d["uns"] = {k: ad.io.read_elem(g[k]) for k in want["uns"] or g.keys()}
    if "raw" in want:
        g = root["raw"]
        d["raw"] = {
            "X": r.elem(g["X"], so, None),
            "var": r.df(g["var"], None, None),
            **(
                {"varm": {k: r.elem(g["varm"][k], None, None) for k in g["varm"]}}
                if "varm" in g
                else {}
            ),
        }
    # as adata[sel].copy(): drop the categories no selected cell uses, and their colours
    for key, s in (("obs", so), ("var", sv)):
        if not s.full:
            ad.AnnData._remove_unused_categories(d[key], d[key], d.get("uns", {}))
    return ad.AnnData(**d)


def _n(df_group):
    e = df_group[df_group.attrs["_index"]]
    return (e if hasattr(e, "shape") else e["values"]).shape[0]  # a group: nullable-string-array (pandas 3)


def _has(root, slot):
    """``slot`` is in the file and not anndata's placeholder for None (zarr stores write ``raw=None`` that way)."""
    return slot in root and root[slot].attrs.get("encoding-type") != "null"


def _want(elems, root):
    """``{slot: None (everything) or [keys]}`` for the slots to read."""
    if elems is None:
        return {k: None for k in SLOTS if _has(root, k)}
    want = {}
    for e in [elems] if isinstance(elems, str) else elems:
        slot, _, key = e.partition("/")
        if slot not in SLOTS:
            raise ValueError(f"unknown slot {slot!r} in elems; slots are {SLOTS}")
        if not _has(root, slot) or (key and key not in root[slot]):
            raise KeyError(f"{e!r} is not in the file")
        if not key:
            want[slot] = None
        elif want.get(slot, []) is not None:
            want.setdefault(slot, []).append(key)
    return want


class _Reader:
    """Decodes anndata elements, reading only the selected rows. Holds the thread pool and open file handles."""

    def __init__(self, num_threads):
        nt = threads(num_threads)
        self.pool = ThreadPoolExecutor(nt)  # chunks of one array
        self.cols = ThreadPoolExecutor(
            nt
        )  # columns of a dataframe, each using `pool` for its chunks
        self.fds = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown()
        self.cols.shutdown()
        for fd in self.fds.values():
            os.close(fd)

    # elements -------------------------------------------------------------------------------------------------

    def elem(self, e, rows, cols):
        """Element ``e`` cut to ``rows`` (axis 0) and ``cols`` (axis 1); either may be None (all)."""
        enc = e.attrs.get("encoding-type", "")
        if enc in ("array", "string-array"):
            x = self.array(e, rows)
            return _take(cols, x, 1) if x.ndim > 1 else x
        if enc in ("csr_matrix", "csc_matrix"):
            csr = enc == "csr_matrix"
            major, minor = (rows, cols) if csr else (cols, rows)
            return _take(minor, self.sparse(e, major, csr), 1 if csr else 0)
        if enc == "dataframe" and "column-order" in e.attrs:
            return self.df(e, rows, None)
        if enc == "categorical":
            return pd.Categorical.from_codes(
                self.array(e["codes"], rows),
                ad.io.read_elem(e["categories"]),
                ordered=bool(e.attrs["ordered"]),
            )
        if enc in ("nullable-integer", "nullable-boolean"):
            cls = (
                pd.arrays.IntegerArray
                if enc == "nullable-integer"
                else pd.arrays.BooleanArray
            )
            return cls(self.array(e["values"], rows), mask=self.array(e["mask"], rows))
        # anything else (old dataframes, nullable strings, awkward, ...): anndata reads it whole
        return _take(cols, _take(rows, ad.io.read_elem(e)), 1)

    def df(self, g, rows, columns):
        """Dataframe ``g`` cut to ``rows``; ``columns`` None reads every column, a list only those."""
        order = list(g.attrs["column-order"])
        cols = order if columns is None else [c for c in order if c in columns]
        idx_key = g.attrs["_index"]
        df = pd.DataFrame(
            dict(zip(cols, self.cols.map(lambda k: self.elem(g[k], rows, None), cols))),
            index=self.elem(g[idx_key], rows, None),
            columns=cols or None,
        )
        if idx_key != "_index":
            df.index.name = idx_key
        return df

    def sparse(self, g, sel, csr):
        """CSR (``csr``) or CSC group ``g`` cut along its compressed axis to ``sel``."""
        shape = tuple(int(s) for s in g.attrs["shape"])
        cls = sp.csr_matrix if csr else sp.csc_matrix
        if sel is None or sel.full:
            m = cls(
                (
                    self.array(g["data"], None),
                    self.array(g["indices"], None),
                    self.array(g["indptr"], None),
                ),
                shape=shape,
            )
            return m
        lo, hi = sel.lo, sel.hi
        ip = self.runs(
            g["indptr"], lo, hi + 1
        )  # indptr[lo:hi+1] of every run, concatenated
        lens = hi - lo + 1
        ends = np.cumsum(lens)
        starts = ends - lens
        dlo, dhi = ip[starts], ip[ends - 1]
        data, indices = (
            self.runs(g["data"], dlo, dhi),
            self.runs(g["indices"], dlo, dhi),
        )
        off = np.cumsum(dhi - dlo) - (dhi - dlo)
        ip = ip + np.repeat(off - dlo, lens).astype(ip.dtype)
        keep = np.ones(ip.size, bool)
        keep[starts] = False
        indptr = np.r_[np.zeros(1, ip.dtype), ip[keep]]
        n_major = int((hi - lo).sum())
        m = cls(
            (data, indices, indptr),
            shape=(n_major, shape[1]) if csr else (shape[0], n_major),
        )
        if sel.post is not None:
            m = m[sel.post] if csr else m[:, sel.post]
        return m

    def array(self, ds, sel):
        """Rows ``sel`` of dataset ``ds`` (all if None), in the requested order."""
        if sel is None:
            sel = _Sel(ds.shape[0], None, None) if ds.ndim else None
        if sel is None:  # scalar
            return ad.io.read_elem(ds)
        x = self.runs(ds, sel.lo, sel.hi)
        return x if sel.post is None else x[sel.post]

    # rows of one array ----------------------------------------------------------------------------------------

    def runs(self, ds, lo, hi):
        """Rows ``[lo[i], hi[i])`` of array ``ds``, concatenated. Runs are sorted and disjoint."""
        nz = hi > lo
        lo, hi = np.asarray(lo, np.int64)[nz], np.asarray(hi, np.int64)[nz]
        plan = _h5_plan(ds) if isinstance(ds, h5py.Dataset) else _zarr_plan(ds)
        if plan is None:
            return _lib_runs(ds, lo, hi)
        out = np.empty((int((hi - lo).sum()), *ds.shape[1:]), ds.dtype)
        if out.size:
            self._fill(plan, lo, hi, out)
        return out

    def _fd(self, path):
        if path not in self.fds:
            self.fds[path] = os.open(path, os.O_RDONLY)
        return self.fds[path]

    def _fill(self, plan, lo, hi, out):
        """Read rows ``[lo, hi)`` into ``out`` chunk by chunk, following ``plan``."""
        c0, n, fill = plan.c0, plan.n, plan.fill
        rb = out.itemsize * prod(out.shape[1:])
        dst = np.cumsum(hi - lo) - (hi - lo)
        ks = np.unique(np.concatenate([np.arange(a // c0, (b - 1) // c0 + 1) for a, b in zip(lo, hi)]))
        raw, packed = [], []  # raw reads [source, offset, out row, rows]; compressed chunks to decode
        for k, ref in zip(ks, plan.locate(self, ks)):
            r0 = int(k) * c0
            r1 = min(r0 + c0, n)
            i0, i1 = np.searchsorted(hi, r0, "right"), np.searchsorted(lo, r1, "left")
            pieces = [
                (max(a, r0), min(b, r1), d + max(a, r0) - a) for a, b, d in zip(lo[i0:i1], hi[i0:i1], dst[i0:i1])
            ]  # rows [s, e) of this chunk go to out[t:]
            if ref is None:  # never written
                for s, e, t in pieces:
                    out[t : t + e - s] = fill
            elif ref[3] is None:  # stored raw: read just the rows wanted, straight into place
                src, off = ref[0], ref[1]
                for s, e, t in pieces:
                    o = off + (s - r0) * rb
                    last = raw[-1] if raw else None
                    if last and last[0] == src and last[1] + last[3] * rb == o and last[2] + last[3] == t:
                        last[3] += e - s  # continues the previous read in the file and in out: merge
                    else:
                        raw.append([src, o, t, e - s])
            else:
                packed.append((ref, r0, pieces))

        step = max(1, _PIECE // rb)
        reads = [(src, o + i * rb, t + i, min(step, m - i)) for src, o, t, m in raw for i in range(0, m, step)]

        def read(r):
            _read_from(r[0], out[r[2] : r[2] + r[3]], r[1])

        def decode(batch):
            for (src, off, size, codec), r0, pieces in batch:
                buf = np.empty(size, np.uint8)
                _read_from(src, buf, off)
                (s, e, t) = pieces[0]
                if len(pieces) == 1 and s == r0 and e == r0 + c0:  # the whole chunk is wanted: decode into place
                    _DECODE[codec](out[t : t + c0], buf)
                else:
                    tmp = np.empty((c0, *out.shape[1:]), out.dtype)
                    _DECODE[codec](tmp, buf)
                    for s, e, t in pieces:
                        _memmove(out[t : t + e - s], tmp[s - r0 : e - r0])

        # compressed chunks go in runs of at least _TASK output bytes: the pool's per-task cost holds the GIL
        nb = min(len(packed), 8 * self.pool._max_workers, -(-len(packed) * c0 * rb // _TASK))
        cuts = np.linspace(0, len(packed), nb + 1).astype(int)
        tasks = [(read, r) for r in reads] + [(decode, packed[a:b]) for a, b in itertools.pairwise(cuts)]
        if len(tasks) <= 1 or out.nbytes < _TASK:
            for f, x in tasks:
                f(x)
        else:
            list(self.pool.map(lambda fx: fx[0](fx[1]), tasks))


class _Plan:
    """Where the chunks of an array are: ``c0`` rows per chunk (each spans every other axis), ``n`` rows, the
    fill value of chunks never written, and ``locate(reader, ks)``: for each chunk index, ``None`` (not
    written) or ``(source, offset, size, codec)``. ``source`` is an open fd, or a path to open per read; codec is
    None (raw) or a key of ``_DECODE``."""

    def __init__(self, c0, n, fill, locate):
        self.c0, self.n, self.fill, self.locate = c0, n, fill, locate


def _h5_plan(ds):
    """Plan for an HDF5 dataset h5py would otherwise read, or None to let h5py read it (strings, tiny arrays,
    filters other than shuffle and deflate, chunks that split the columns)."""
    if ds.ndim == 0 or ds.dtype.kind not in "biuf" or ds.nbytes < _SMALL or ds.file.userblock_size:
        return None
    plist = ds.id.get_create_plist()
    layout = plist.get_layout()
    filters = [plist.get_filter(i) for i in range(plist.get_nfilters())]
    path, n, fill = ds.file.filename, ds.shape[0], ds.fillvalue
    if layout == h5py.h5d.CONTIGUOUS and not filters:
        base = ds.id.get_offset()
        return _Plan(n, n, fill, lambda r, ks: [None if base is None else (r._fd(path), base, ds.nbytes, None)])
    if layout != h5py.h5d.CHUNKED or ds.chunks[1:] != ds.shape[1:]:
        return None
    names = [_H5_FILTERS.get(f[0]) for f in filters]
    if None in names or names not in ([], ["deflate"], ["shuffle"], ["shuffle", "deflate"]):
        return None
    if ("deflate" in names and _libz is None) or any(f[0] == 2 and tuple(f[2][:1]) not in ((), (ds.dtype.itemsize,)) for f in filters):
        return None

    def codec(mask):  # bit i of a chunk's filter mask: filter i of the pipeline was skipped for it
        return "+".join(x for i, x in enumerate(names) if not mask >> i & 1) or None
    c0, dsid = ds.chunks[0], ds.id
    zeros = (0,) * (ds.ndim - 1)

    def locate(r, ks):
        fd = r._fd(path)
        if len(ks) * 16 > -(-n // c0):  # many chunks: one walk of the index beats a lookup each
            found = {}
            dsid.chunk_iter(lambda si: found.__setitem__(si.chunk_offset[0], si))
            infos = [found.get(int(k) * c0) for k in ks]
        else:
            infos = [dsid.get_chunk_info_by_coord((int(k) * c0, *zeros)) for k in ks]
        return [
            None
            if si is None or si.byte_offset is None
            else (fd, si.byte_offset, si.size, codec(si.filter_mask))
            for si in infos
        ]

    return _Plan(c0, n, fill, locate)


def _zarr_plan(arr):
    """Plan for a zarr array on local disk with no codec or zstd (zarr v2 or v3, sharded or not), or None to let
    zarr read it."""
    from zarr.storage import LocalStore

    if (
        arr.ndim == 0
        or arr.dtype.kind not in "biuf"
        or arr.dtype.byteorder == ">"
        or arr.nbytes < _SMALL
        or not isinstance(arr.store, LocalStore)
    ):
        return None
    md = arr.metadata.to_dict()
    shape = tuple(arr.shape)
    if md["zarr_format"] == 2:
        comp = md.get("compressor")
        if md.get("filters") or md.get("order", "C") != "C" or (comp and comp.get("id") != "zstd"):
            return None
        outer, inner, codecs, index = tuple(md["chunks"]), None, ["zstd"] if comp else [], None
    else:
        outer = tuple(md["chunk_grid"]["configuration"]["chunk_shape"])
        codecs, inner, index = md["codecs"], None, None
        if codecs and codecs[0]["name"] == "sharding_indexed":
            cfg = codecs[0]["configuration"]
            inner, codecs = tuple(cfg["chunk_shape"]), cfg["codecs"]
            ic = [c["name"] for c in cfg.get("index_codecs", [])]
            if ic not in (["bytes"], ["bytes", "crc32c"]) or len(md["codecs"]) > 1:
                return None
            index = (cfg.get("index_location", "end"), 4 * (ic[-1] == "crc32c"))
        names = [c["name"] for c in codecs]
        if names[:1] != ["bytes"] or names[1:] not in ([], ["zstd"]):
            return None
        if codecs[0].get("configuration", {}).get("endian", "little") != "little":
            return None
        codecs = names[1:]
    codec = codecs[0] if codecs else None
    if codec == "zstd" and _libzstd is None:
        return None
    c0 = (inner or outer)[0]
    if (inner or outer)[1:] != shape[1:] or outer[1:] != shape[1:] or outer[0] % c0:
        return None
    root = os.path.join(str(arr.store.root), arr.path)
    zeros = (0,) * (arr.ndim - 1)

    def key(i):
        return os.path.join(root, arr.metadata.encode_chunk_key((i, *zeros)))

    def locate(r, ks):
        if inner is None:  # one file per chunk
            refs = []
            for k in ks:
                p = key(int(k))
                refs.append((p, 0, os.path.getsize(p), codec) if os.path.exists(p) else None)
            return refs
        per = outer[0] // c0  # chunks per shard
        loc, crc = index
        tables = {}
        refs = []
        for k in ks:
            sh, j = divmod(int(k), per)
            if sh not in tables:
                p = key(sh)
                if not os.path.exists(p):
                    tables[sh] = None
                else:
                    fd = r._fd(p)
                    nb = per * 16
                    tab = np.empty(nb // 8, "<u8")
                    _read_from(fd, tab, 0 if loc == "start" else os.fstat(fd).st_size - nb - crc)
                    tables[sh] = (fd, tab.reshape(-1, 2))
            t = tables[sh]
            if t is None or t[1][j, 0] == 2**64 - 1:
                refs.append(None)
            else:
                refs.append((t[0], int(t[1][j, 0]), int(t[1][j, 1]), codec))
        return refs

    return _Plan(c0, shape[0], arr.fill_value, locate)


def _lib_runs(ds, lo, hi):
    """Rows by the file's own library: h5py or zarr."""
    if not isinstance(ds, h5py.Dataset):
        if len(lo) == 1:
            return ds[int(lo[0]) : int(hi[0])]
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(lo) else np.zeros(0, int)
        return ds.oindex[(idx, *[slice(None)] * (ds.ndim - 1))]
    if h5py.check_string_dtype(ds.dtype) is not None:
        ds = ds.asstr()
    if len(lo) == 1:
        return ds[lo[0] : hi[0]]
    whole = ds[()]
    return np.concatenate([whole[a:b] for a, b in zip(lo, hi)]) if len(lo) else whole[:0]


def _read_from(src, arr, off):
    """Fill the C-contiguous ``arr`` with the bytes at ``off`` of ``src`` (an open fd or a path)."""
    fd = src if isinstance(src, int) else os.open(src, os.O_RDONLY)
    try:
        mv = memoryview(arr).cast("B")
        n = 0
        while n < len(mv):
            k = os.preadv(fd, [mv[n:]], off + n)
            if k == 0:
                raise EOFError("file shorter than its layout says")
            n += k
    finally:
        if fd is not src:
            os.close(fd)


def _load(name, fn, argtypes, restype):
    try:
        lib = ctypes.CDLL(ctypes.util.find_library(name) or f"lib{name}.so.1")
    except OSError:
        return None
    getattr(lib, fn).argtypes, getattr(lib, fn).restype = argtypes, restype
    return lib


# ctypes drops the GIL during the call, so threads decode in parallel, straight into the output
_vp, _sz = ctypes.c_void_p, ctypes.c_size_t
_libz = _load("z", "uncompress", [_vp, ctypes.POINTER(ctypes.c_ulong), _vp, ctypes.c_ulong], ctypes.c_int)
_libzstd = _load("zstd", "ZSTD_decompress", [_vp, _sz, _vp, _sz], _sz)


def _inflate(dst, raw):
    n = ctypes.c_ulong(dst.nbytes)
    rc = _libz.uncompress(dst.ctypes.data, ctypes.byref(n), raw.ctypes.data, raw.nbytes)
    if rc != 0 or n.value != dst.nbytes:
        raise OSError(f"corrupt deflate chunk (zlib error {rc})")


def _unzstd(dst, raw):
    n = _libzstd.ZSTD_decompress(dst.ctypes.data, dst.nbytes, raw.ctypes.data, raw.nbytes)
    if n != dst.nbytes:
        raise OSError("corrupt zstd chunk")


def _inflate_unshuffle(dst, raw):
    tmp = np.empty(dst.nbytes, np.uint8)
    _inflate(tmp, raw)
    _core.unshuffle(dst, tmp)


_DECODE = {
    "deflate": _inflate,
    "zstd": _unzstd,
    "shuffle": lambda dst, raw: _core.unshuffle(dst, raw),
    "shuffle+deflate": _inflate_unshuffle,
}


def _memmove(dst, src):
    ctypes.memmove(dst.ctypes.data, src.ctypes.data, src.nbytes)  # without the GIL, unlike numpy's copy


# --------------------------------------------------------------------------------------------------------------
# meta


def _meta(root):
    m = Meta()
    m.n_obs, m.n_vars = _n(root["obs"]), _n(root["var"])
    for slot in SLOTS:
        if not _has(root, slot):
            continue
        g = root[slot]
        if slot == "X":
            m["X"] = _describe(g)
        elif slot in ("obs", "var"):
            for k in g.attrs["column-order"]:
                m[f"{slot}/{k}"] = _describe(g[k])
        elif slot == "raw":
            for k in ("X", "var"):
                if k in g:
                    m[f"raw/{k}"] = _describe(g[k])
        else:
            for k in g:
                m[f"{slot}/{k}"] = _describe(g[k])
    return m


def _describe(e):
    enc = e.attrs.get("encoding-type", "")
    d = {"encoding": enc}
    if enc in ("csr_matrix", "csc_matrix"):
        data = e["data"]
        d.update(
            shape=tuple(int(s) for s in e.attrs["shape"]),
            dtype=data.dtype,
            nnz=data.shape[0],
        )
        d.update(_storage(data, e["indices"], e["indptr"]))
    elif enc == "dataframe":
        d.update(shape=(_n(e), len(e.attrs.get("column-order", []))))
    elif enc == "categorical":
        d.update(
            shape=e["codes"].shape,
            n_categories=e["categories"].shape[0],
            dtype="category",
        )
    elif enc in ("nullable-integer", "nullable-boolean", "nullable-string-array"):
        d.update(shape=e["values"].shape, dtype=e["values"].dtype)
    elif hasattr(e, "shape"):
        d.update(shape=e.shape, dtype=e.dtype, **_storage(e))
    return d


def _storage(*arrays):
    a = arrays[0]
    if isinstance(a, h5py.Dataset):
        return {
            "compression": a.compression,
            "stored_bytes": sum(x.id.get_storage_size() for x in arrays),
        }
    comp = [type(c).__name__ for c in getattr(a, "compressors", ()) or ()]
    return {"compression": ",".join(comp) or None}
