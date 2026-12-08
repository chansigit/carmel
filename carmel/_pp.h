/* carmel's preprocessing kernels on CSR matrices: indptr int64, indices int32 or int64 (w64), values float32,
 * float64, int32 or int64 (kind). Each reproduces the operation order of the scanpy / scipy / numpy code it
 * replaces, so the results are the same bit for bit:
 *
 * - per-row sums as scipy's sum(axis=1) takes them: numpy's add.reduceat, a[0] + pairwise(a[1:]) in the value type;
 * - per-row sums as scanpy's normalize_total takes them: double, in stored order;
 * - per-gene sums as scipy's sum(axis=0) takes them: in the value type, in row order;
 * - per-gene sums as fast-array-utils' mean_var takes them: S stripes (numba's thread count), stripe i summing rows
 *   i, i + S, ... in double, then the stripes added in order.
 *
 * Loops over rows run in parallel, and every sum over rows runs on one thread in row order: results do not depend on
 * the thread count. Compile without FMA contraction (-ffp-contract=off). */
#ifndef CARMEL_PP_H
#define CARMEL_PP_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

enum { CM_F32, CM_F64, CM_I32, CM_I64 };

static inline int64_t cm_ix(const void *ix, int w64, int64_t e) {
    return w64 ? ((const int64_t *)ix)[e] : (int64_t)((const int32_t *)ix)[e];
}

static inline double cm_v(const void *x, int kind, int64_t e) {
    switch (kind) {
    case CM_F32: return ((const float *)x)[e];
    case CM_F64: return ((const double *)x)[e];
    case CM_I32: return ((const int32_t *)x)[e];
    default: return (double)((const int64_t *)x)[e];
    }
}

static inline int64_t cm_i(const void *x, int kind, int64_t e) {
    return kind == CM_I32 ? (int64_t)((const int32_t *)x)[e] : ((const int64_t *)x)[e];
}

/* numpy's pairwise summation (loops_utils.h.src), in T. */
#define CM_PW(T, NAME)                                                                                                \
    static T NAME(const T *a, int64_t n) {                                                                            \
        if (n < 8) {                                                                                                  \
            T res = -0.0;                                                                                             \
            for (int64_t i = 0; i < n; i++) res += a[i];                                                              \
            return res;                                                                                               \
        }                                                                                                             \
        if (n <= 128) {                                                                                               \
            T r[8], res;                                                                                              \
            int64_t i;                                                                                                \
            for (int j = 0; j < 8; j++) r[j] = a[j];                                                                  \
            for (i = 8; i < n - (n % 8); i += 8)                                                                      \
                for (int j = 0; j < 8; j++) r[j] += a[i + j];                                                         \
            res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));                                  \
            for (; i < n; i++) res += a[i];                                                                           \
            return res;                                                                                               \
        }                                                                                                             \
        int64_t n2 = n / 2;                                                                                           \
        n2 -= n2 % 8;                                                                                                 \
        return NAME(a, n2) + NAME(a + n2, n - n2);                                                                    \
    }
CM_PW(float, cm_pwf)
CM_PW(double, cm_pwd)

/* numpy's add.reduceat over one segment: the first element, plus the pairwise sum of the rest. */
static inline float cm_ratf(const float *a, int64_t n) { return n == 0 ? 0.0f : n == 1 ? a[0] : a[0] + cm_pwf(a + 1, n - 1); }
static inline double cm_ratd(const double *a, int64_t n) { return n == 0 ? 0.0 : n == 1 ? a[0] : a[0] + cm_pwd(a + 1, n - 1); }

/* Per row r; every output may be NULL:
 *   npos[r]: entries > 0;  nz[r]: entries != 0;
 *   dsum[r]: the sum in double, in stored order (float kinds);
 *   psum[r]: scipy's x.sum(axis=1): reduceat in the value type (float, double; int64 for the integer kinds);
 *   msum[r]: scipy's x[:, mask].sum(axis=1): the same over the entries of the genes with mask[g] != 0.
 * maxlen: the longest row (size of the per-thread buffer for msum).
 * Returns 0; 1 when an index is out of range; -1 when out of memory. */
static int cm_rows(int64_t n_rows, const int64_t *ip, const void *ix, int w64, const void *x, int kind, int64_t n_cols,
                   const uint8_t *mask, int64_t maxlen, int64_t *npos, int64_t *nz, double *dsum, void *psum, void *msum,
                   int threads) {
    int bad = 0;
    const int fl = kind == CM_F32 || kind == CM_F64, sz = kind == CM_F32 ? 4 : 8;
#pragma omp parallel num_threads(threads) reduction(| : bad)
    {
        char *buf = msum && fl ? malloc((size_t)(maxlen > 0 ? maxlen : 1) * sz) : NULL;
        if (msum && fl && !buf) bad |= 2;
#pragma omp for schedule(dynamic, 256)
        for (int64_t r = 0; r < n_rows; r++) {
            if (bad & 2) continue;
            int64_t b = ip[r], e1 = ip[r + 1], np_ = 0, nz_ = 0, m = 0, is = 0, ims = 0;
            double ds = 0;
            for (int64_t e = b; e < e1; e++) {
                int64_t g = cm_ix(ix, w64, e);
                if (g < 0 || g >= n_cols) {
                    bad |= 1;
                    break;
                }
                double v = cm_v(x, kind, e);
                np_ += v > 0;
                nz_ += v != 0;
                ds += v;
                if (!fl) is += cm_i(x, kind, e);
                if (msum && mask[g]) {
                    if (kind == CM_F32) ((float *)buf)[m++] = ((const float *)x)[e];
                    else if (kind == CM_F64) ((double *)buf)[m++] = ((const double *)x)[e];
                    else ims += cm_i(x, kind, e);
                }
            }
            if (npos) npos[r] = np_;
            if (nz) nz[r] = nz_;
            if (dsum) dsum[r] = ds;
            if (psum) {
                if (kind == CM_F32) ((float *)psum)[r] = cm_ratf((const float *)x + b, e1 - b);
                else if (kind == CM_F64) ((double *)psum)[r] = cm_ratd((const double *)x + b, e1 - b);
                else ((int64_t *)psum)[r] = is;
            }
            if (msum) {
                if (kind == CM_F32) ((float *)msum)[r] = cm_ratf((const float *)buf, m);
                else if (kind == CM_F64) ((double *)msum)[r] = cm_ratd((const double *)buf, m);
                else ((int64_t *)msum)[r] = ims;
            }
        }
        free(buf);
    }
    return bad & 2 ? -1 : bad;
}

/* Per gene g: npos[g] entries > 0, nz[g] entries != 0, nnz[g] entries. Each thread counts its rows.
 * Returns 0; 1 when an index is out of range; 2 when a row's indices are not strictly increasing (not canonical);
 * -1 when out of memory. */
static int cm_cols_count(int64_t n_rows, const int64_t *ip, const void *ix, int w64, const void *x, int kind,
                         int64_t n_cols, int64_t *npos, int64_t *nz, int64_t *nnz, int threads) {
    int64_t *cnt = calloc((size_t)threads * 3 * (size_t)n_cols + 1, sizeof(int64_t));
    int bad = 0;
    if (!cnt) return -1;
#pragma omp parallel num_threads(threads) reduction(| : bad)
    {
        int64_t *c = cnt + (size_t)omp_get_thread_num() * 3 * (size_t)n_cols;
#pragma omp for schedule(static)
        for (int64_t r = 0; r < n_rows; r++)
            for (int64_t e = ip[r], prev = -1; e < ip[r + 1]; e++) {
                int64_t g = cm_ix(ix, w64, e);
                if (g < 0 || g >= n_cols) {
                    bad |= 1;
                    break;
                }
                if (g <= prev) bad |= 2;
                prev = g;
                double v = cm_v(x, kind, e);
                c[3 * g] += v > 0;
                c[3 * g + 1] += v != 0;
                c[3 * g + 2]++;
            }
    }
    if (!bad)
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t g = 0; g < n_cols; g++) {
            int64_t a = 0, b = 0, n = 0;
            for (int t = 0; t < threads; t++) {
                const int64_t *c = cnt + (size_t)t * 3 * (size_t)n_cols + 3 * g;
                a += c[0];
                b += c[1];
                n += c[2];
            }
            npos[g] = a;
            nz[g] = b;
            nnz[g] = n;
        }
    free(cnt);
    return bad & 1 ? 1 : bad;
}

/* Genes [g0, g1) of thread t of nt, so that every thread gets about the same share of cw[n] (cw: cumulative
 * weights, n + 1 entries). */
static void cm_range(const int64_t *cw, int64_t n, int t, int nt, int64_t *g0, int64_t *g1) {
    int64_t b[2];
    for (int j = 0; j < 2; j++) {
        int64_t want = (int64_t)((double)cw[n] * (t + j) / nt), lo = 0, hi = n;
        while (lo < hi) { /* first g with cw[g] >= want */
            int64_t m = lo + (hi - lo) / 2;
            if (cw[m] < want) lo = m + 1;
            else hi = m;
        }
        b[j] = j && t + 1 == nt ? n : lo;
    }
    *g0 = b[0];
    *g1 = b[1];
}

/* First entry of [b, e) with an index >= g (indices increasing). */
static inline int64_t cm_lower(const void *ix, int w64, int64_t b, int64_t e, int64_t g) {
    while (b < e) {
        int64_t m = b + (e - b) / 2;
        if (cm_ix(ix, w64, m) < g) b = m + 1;
        else e = m;
    }
    return b;
}

/* Loop over the entries of the thread's genes [g0, g1), row r = rows[k] (rows NULL: r = k) for k < n_rows in order
 * (indices canonical). */
#define CM_BY_GENE(...)                                                                                              \
    _Pragma("omp parallel num_threads(threads)") {                                                                    \
        int64_t g0, g1;                                                                                               \
        cm_range(cw, n_cols, omp_get_thread_num(), omp_get_num_threads(), &g0, &g1);                                  \
        if (g0 < g1)                                                                                                  \
            for (int64_t k = 0; k < n_rows; k++) {                                                                    \
                const int64_t r = rows ? rows[k] : k;                                                                 \
                for (int64_t e = cm_lower(ix, w64, ip[r], ip[r + 1], g0); e < ip[r + 1]; e++) {                       \
                    int64_t g = cm_ix(ix, w64, e);                                                                    \
                    if (g >= g1) break;                                                                               \
                    __VA_ARGS__                                                                                       \
                }                                                                                                     \
            }                                                                                                         \
    }

/* scipy's x.sum(axis=0) into out (zeroed; float, double, or int64 for the integer kinds): each gene's sum in the
 * value type, in row order. cw: cumulative entries per gene. */
static void cm_cols_sum(int64_t n_rows, const int64_t *ip, const void *ix, int w64, const void *x, int kind,
                        int64_t n_cols, const int64_t *cw, void *out, int threads) {
    const int64_t *rows = NULL;
    if (kind == CM_F32) {
        float *o = out;
        const float *v = x;
        CM_BY_GENE(o[g] += v[e];)
    } else if (kind == CM_F64) {
        double *o = out;
        const double *v = x;
        CM_BY_GENE(o[g] += v[e];)
    } else {
        int64_t *o = out;
        CM_BY_GENE(o[g] += cm_i(x, kind, e);)
    }
}

/* fast-array-utils' sparse_mean_var_minor_axis sums over the rows rows[0..n_rows) (NULL: every row), with S
 * stripes: stripe i adds the rows k = i, i + S, ... of that list in order, s += (double)v and ss += (double)(v * v)
 * (the square in the value type); then s[g] and ss[g] are 0 plus the stripes in order. x: float32 (kind CM_F32) or
 * float64. npos[g] (if not NULL): the entries of those rows with orig > 0 (orig: the data x was computed from, same
 * kind). Returns -1 when out of memory. */
static int cm_cols_meanvar(int64_t n_rows, const int64_t *rows, const int64_t *ip, const void *ix, int w64,
                           const void *x, const void *orig, int kind, int64_t n_cols, const int64_t *cw, int64_t S,
                           double *s, double *ss, int64_t *npos, int threads) {
    double *acc = calloc((size_t)S * 2 * (size_t)n_cols + 1, sizeof(double));
    if (!acc) return -1;
    double *as = acc, *ass = acc + (size_t)S * (size_t)n_cols;
    if (npos) memset(npos, 0, (size_t)n_cols * sizeof(int64_t));
    if (kind == CM_F32) {
        const float *v = x;
        CM_BY_GENE({
            int64_t a = (k % S) * n_cols + g;
            float f = v[e], q = f * f;
            as[a] += (double)f;
            ass[a] += (double)q;
            if (npos) npos[g] += ((const float *)orig)[e] > 0;
        })
    } else {
        const double *v = x;
        CM_BY_GENE({
            int64_t a = (k % S) * n_cols + g;
            double f = v[e];
            as[a] += f;
            ass[a] += f * f;
            if (npos) npos[g] += ((const double *)orig)[e] > 0;
        })
    }
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t g = 0; g < n_cols; g++) {
        double a = 0, b = 0;
        for (int64_t i = 0; i < S; i++) {
            a += as[i * n_cols + g];
            b += ass[i * n_cols + g];
        }
        s[g] = a;
        ss[g] = b;
    }
    free(acc);
    return 0;
}

/* Entries of each kept row rows[k] (NULL: row k) in the kept genes (gid[g] >= 0). */
static void cm_take_count(int64_t n_out, const int64_t *rows, const int64_t *ip, const void *ix, int w64,
                          const int64_t *gid, int64_t *len, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t k = 0; k < n_out; k++) {
        int64_t r = rows ? rows[k] : k, n = 0;
        for (int64_t e = ip[r]; e < ip[r + 1]; e++) n += gid[cm_ix(ix, w64, e)] >= 0;
        len[k] = n;
    }
}

/* x[rows][:, genes] into (op, oi, ox): rows[k] (NULL: row k) restricted to the genes with gid[g] >= 0 (NULL: every
 * gene), renumbered to gid[g], in stored order. sz: bytes per value; indices keep their width. */
static void cm_take(int64_t n_out, const int64_t *rows, const int64_t *ip, const void *ix, int w64, const void *x,
                    int sz, const int64_t *gid, const int64_t *op, void *oi, void *ox, int threads) {
    const int isz = w64 ? 8 : 4;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 256)
    for (int64_t k = 0; k < n_out; k++) {
        int64_t r = rows ? rows[k] : k, o = op[k];
        if (!gid) {
            memcpy((char *)oi + o * isz, (const char *)ix + ip[r] * isz, (size_t)(ip[r + 1] - ip[r]) * isz);
            memcpy((char *)ox + o * sz, (const char *)x + ip[r] * sz, (size_t)(ip[r + 1] - ip[r]) * sz);
            continue;
        }
        for (int64_t e = ip[r]; e < ip[r + 1]; e++) {
            int64_t g = gid[cm_ix(ix, w64, e)];
            if (g < 0) continue;
            if (w64) ((int64_t *)oi)[o] = g;
            else ((int32_t *)oi)[o] = (int32_t)g;
            switch (sz) {
            case 1: ((uint8_t *)ox)[o] = ((const uint8_t *)x)[e]; break;
            case 2: ((uint16_t *)ox)[o] = ((const uint16_t *)x)[e]; break;
            case 4: ((uint32_t *)ox)[o] = ((const uint32_t *)x)[e]; break;
            case 8: ((uint64_t *)ox)[o] = ((const uint64_t *)x)[e]; break;
            default: memcpy((char *)ox + o * sz, (const char *)x + e * sz, (size_t)sz);
            }
            o++;
        }
    }
}

/* x[e] /= scale[r] for the entries of row r, in place; x and scale both float32 (kind CM_F32) or both float64. */
static void cm_divide(int64_t n_rows, const int64_t *ip, void *x, int kind, const void *scale, int threads) {
#pragma omp parallel for num_threads(threads) schedule(dynamic, 256)
    for (int64_t r = 0; r < n_rows; r++)
        if (kind == CM_F32) {
            float *v = x, c = ((const float *)scale)[r];
            for (int64_t e = ip[r]; e < ip[r + 1]; e++) v[e] /= c;
        } else {
            double *v = x, c = ((const double *)scale)[r];
            for (int64_t e = ip[r]; e < ip[r + 1]; e++) v[e] /= c;
        }
}

/* HDF5's shuffle filter undone: src holds byte j of every element, then byte j + 1, ...; dst gets the n elements of
 * es bytes back (n * es bytes; HDF5 chunks are whole elements, so no trailing bytes). */
static void cm_unshuffle(uint8_t *dst, const uint8_t *src, int64_t n, int64_t es) {
    if (es == 4)
        for (int64_t i = 0; i < n; i++) {
            dst[4 * i] = src[i];
            dst[4 * i + 1] = src[n + i];
            dst[4 * i + 2] = src[2 * n + i];
            dst[4 * i + 3] = src[3 * n + i];
        }
    else
        for (int64_t j = 0; j < es; j++)
            for (int64_t i = 0; i < n; i++) dst[i * es + j] = src[j * n + i];
}

#endif
