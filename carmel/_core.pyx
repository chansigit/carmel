# distutils: language = c
"""C kernels of carmel.pp (_pp.h). The callers in pp.py pass C-contiguous arrays of the right dtypes: indptr int64,
indices int32 or int64, values of a kind in KINDS; None for an output means not computed."""
import numpy as np

cimport numpy as cnp

cnp.import_array()
from libc.stdint cimport int64_t, uint8_t


cdef extern from "_pp.h" nogil:
    int cm_rows(int64_t n_rows, const int64_t *ip, const void *ix, int w64, const void *x, int kind, int64_t n_cols,
                const uint8_t *mask, int64_t maxlen, int64_t *npos, int64_t *nz, double *dsum, void *psum, void *msum,
                int threads)
    int cm_cols_count(int64_t n_rows, const int64_t *ip, const void *ix, int w64, const void *x, int kind,
                      int64_t n_cols, int64_t *npos, int64_t *nz, int64_t *nnz, int threads)
    void cm_cols_sum(int64_t n_rows, const int64_t *ip, const void *ix, int w64, const void *x, int kind,
                     int64_t n_cols, const int64_t *cw, void *out, int threads)
    void cm_cols_meanvar(int64_t n_rows, const int64_t *rows, const int64_t *ip, const void *ix, int w64,
                         const void *x, int kind, int64_t n_cols, const int64_t *cw, int em, double *s,
                         double *ss, int64_t *npos, int threads)
    void cm_take_count(int64_t n_out, const int64_t *rows, const int64_t *ip, const void *ix, int w64,
                       const int64_t *gid, int64_t *len, int threads)
    void cm_take(int64_t n_out, const int64_t *rows, const int64_t *ip, const void *ix, int w64, const void *x,
                 int sz, const int64_t *gid, const int64_t *op, void *oi, void *ox, int threads)
    void cm_divide(int64_t n_rows, const int64_t *ip, void *x, int kind, const void *scale, int threads)
    void cm_unshuffle(uint8_t *dst, const uint8_t *src, int64_t n, int64_t es)
    void cm_log1p_inplace(void *x, int kind, int64_t n, int threads)


KINDS = {np.dtype(np.float32): 0, np.dtype(np.float64): 1, np.dtype(np.int32): 2, np.dtype(np.int64): 3}
SUM_DTYPE = {0: np.float32, 1: np.float64, 2: np.int64, 3: np.int64}  # the dtype of psum / msum / column sums


cdef void *P(a):
    return NULL if a is None else cnp.PyArray_DATA(a)


def _check(int ret):
    if ret == -1:
        raise MemoryError("carmel: out of memory")
    if ret == 1:
        raise ValueError("carmel: a column index is out of range")


def rows(ip, ix, x, int64_t n_cols, mask, npos, nz, dsum, psum, msum, int threads):
    """Per-row counts and sums of the CSR (ip, ix, x) into the given outputs (see cm_rows)."""
    cdef int64_t n = ip.shape[0] - 1, maxlen = int(np.diff(ip).max()) if n else 0
    cdef int ret, w64 = ix.dtype == np.int64, kind = KINDS[x.dtype]
    cdef const int64_t *ip_ = <const int64_t *>P(ip)
    cdef const void *ix_ = P(ix)
    cdef const void *x_ = P(x)
    cdef const uint8_t *m_ = <const uint8_t *>P(mask)
    cdef int64_t *np_ = <int64_t *>P(npos)
    cdef int64_t *nz_ = <int64_t *>P(nz)
    cdef double *ds_ = <double *>P(dsum)
    cdef void *ps_ = P(psum)
    cdef void *ms_ = P(msum)
    with nogil:
        ret = cm_rows(n, ip_, ix_, w64, x_, kind, n_cols, m_, maxlen, np_, nz_, ds_, ps_, ms_, threads)
    _check(ret)


def cols_count(ip, ix, x, int64_t n_cols, int threads):
    """Per gene: entries > 0, entries != 0, entries. Returns None when the indices are not canonical."""
    cdef int64_t n = ip.shape[0] - 1
    cdef int ret, w64 = ix.dtype == np.int64, kind = KINDS[x.dtype]
    npos, nz, nnz = (np.empty(n_cols, np.int64) for _ in range(3))
    cdef const int64_t *ip_ = <const int64_t *>P(ip)
    cdef const void *ix_ = P(ix)
    cdef const void *x_ = P(x)
    cdef int64_t *a = <int64_t *>P(npos)
    cdef int64_t *b = <int64_t *>P(nz)
    cdef int64_t *c = <int64_t *>P(nnz)
    with nogil:
        ret = cm_cols_count(n, ip_, ix_, w64, x_, kind, n_cols, a, b, c, threads)
    if ret == 2:
        return None
    _check(ret)
    return npos, nz, nnz


def cols_sum(ip, ix, x, int64_t n_cols, cw, int threads):
    """scipy's x.sum(axis=0), in SUM_DTYPE; cw: cumulative entries per gene (n_cols + 1)."""
    cdef int64_t n = ip.shape[0] - 1
    cdef int w64 = ix.dtype == np.int64, kind = KINDS[x.dtype]
    out = np.zeros(n_cols, SUM_DTYPE[kind])
    cdef const int64_t *ip_ = <const int64_t *>P(ip)
    cdef const void *ix_ = P(ix)
    cdef const void *x_ = P(x)
    cdef const int64_t *cw_ = <const int64_t *>P(cw)
    cdef void *o = P(out)
    with nogil:
        cm_cols_sum(n, ip_, ix_, w64, x_, kind, n_cols, cw_, o, threads)
    return out


def cols_meanvar(ip, ix, x, int64_t n_cols, cw, bint em, rows, int threads):
    """Per-gene sums of f and f * f in fp64 over the rows `rows` (int64, in order; None: all), f = expm1(x) if `em`
    else x; x float32 or float64. Each gene is summed in row order by one thread. Returns (s, ss, npos): npos the
    entries with x > 0."""
    cdef int64_t n = ip.shape[0] - 1 if rows is None else rows.shape[0]
    cdef int w64 = ix.dtype == np.int64, kind = KINDS[x.dtype]
    s, ss, npos = np.empty(n_cols), np.empty(n_cols), np.empty(n_cols, np.int64)
    cdef const int64_t *r_ = <const int64_t *>P(rows)
    cdef const int64_t *ip_ = <const int64_t *>P(ip)
    cdef const void *ix_ = P(ix)
    cdef const void *x_ = P(x)
    cdef const int64_t *cw_ = <const int64_t *>P(cw)
    cdef double *s_ = <double *>P(s)
    cdef double *ss_ = <double *>P(ss)
    cdef int64_t *np_ = <int64_t *>P(npos)
    with nogil:
        cm_cols_meanvar(n, r_, ip_, ix_, w64, x_, kind, n_cols, cw_, em, s_, ss_, np_, threads)
    return s, ss, npos


def take(ip, ix, x, rows, gid, int threads):
    """Rows `rows` (int64, None: all) and genes with gid >= 0 (int64, None: all), renumbered to gid: (indptr int64,
    indices, data)."""
    cdef int64_t n = ip.shape[0] - 1 if rows is None else rows.shape[0]
    cdef int w64 = ix.dtype == np.int64, sz = x.dtype.itemsize
    lens = np.diff(ip) if rows is None else np.diff(ip)[rows]
    cdef const int64_t *ip_ = <const int64_t *>P(ip)
    cdef const void *ix_ = P(ix)
    cdef const void *x_ = P(x)
    cdef const int64_t *r_ = <const int64_t *>P(rows)
    cdef const int64_t *g_ = <const int64_t *>P(gid)
    cdef int64_t *l_
    if gid is not None:
        lens = np.empty(n, np.int64)
        l_ = <int64_t *>P(lens)
        with nogil:
            cm_take_count(n, r_, ip_, ix_, w64, g_, l_, threads)
    op = np.zeros(n + 1, np.int64)
    np.cumsum(lens, out=op[1:])
    oi = np.empty(op[n], ix.dtype)
    ox = np.empty(op[n], x.dtype)
    cdef const int64_t *op_ = <const int64_t *>P(op)
    cdef void *oi_ = P(oi)
    cdef void *ox_ = P(ox)
    with nogil:
        cm_take(n, r_, ip_, ix_, w64, x_, sz, g_, op_, oi_, ox_, threads)
    return op, oi, ox


def divide(ip, x, scale, int threads):
    """x[e] /= scale[row] in place; x and scale both float32 or both float64."""
    cdef int64_t n = ip.shape[0] - 1
    cdef int kind = KINDS[x.dtype]
    cdef const int64_t *ip_ = <const int64_t *>P(ip)
    cdef void *x_ = P(x)
    cdef const void *s_ = P(scale)
    with nogil:
        cm_divide(n, ip_, x_, kind, s_, threads)


def log1p(x, int threads):
    """In place x = log1p(x) with cm_log1pf / cm_log1p (the same bits on every CPU); x is 1-D, C-contiguous float32 or float64."""
    cdef int kind = KINDS[x.dtype]
    cdef int64_t n = x.shape[0]
    cdef void *x_ = P(x)
    with nogil:
        cm_log1p_inplace(x_, kind, n, threads)


def unshuffle(dst, src):
    """HDF5's shuffle filter undone, without the GIL: the bytes of src (C-contiguous, dst.nbytes of them) into the
    C-contiguous array dst, element size dst.itemsize."""
    cdef int64_t es = dst.itemsize, n = dst.nbytes // es
    cdef uint8_t *d = <uint8_t *>P(dst)
    cdef const uint8_t *s = <const uint8_t *>P(src)
    if src.nbytes != dst.nbytes:
        raise ValueError("carmel: shuffled chunk of the wrong size")
    with nogil:
        cm_unshuffle(d, s, n, es)
