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

#include <math.h> /* exp and expm1 in cm_cols_meanvar; INFINITY and NAN in cm_log1p, which calls no libm function */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

#ifdef __FAST_MATH__
#error "carmel: compile without -ffast-math (the kernels reproduce exact floating-point results)"
#endif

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

/* The per-gene sums highly_variable_genes needs, over the rows rows[0..n_rows) (NULL: every row): s[g] the sum of f
 * and ss[g] the sum of f * f, in fp64, where f = expm1(x) (em nonzero: log1p data back to the normalised counts) or
 * f = x. Each gene is summed by one thread, row after row, so the sums do not depend on the thread count; nothing is
 * copied. expm1(x) is taken as exp(x) - 1 from 2**-10 up: glibc's exp is 1.8 times faster than its expm1 (5.2 against
 * 9.4 ns per value) and the two agree there to 1e-12, far below the resolution of float32 data.
 * x: float32 (kind CM_F32) or float64. npos[g] (if not NULL): the entries of those rows with x > 0. cw: cumulative
 * entries per gene. Not scanpy's sums bit for bit (fast-array-utils adds float32 squares in stripes of cells, one per
 * numba thread): the means and variances agree with its to about 1e-7 on float32 data. */
static void cm_cols_meanvar(int64_t n_rows, const int64_t *rows, const int64_t *ip, const void *ix, int w64,
                            const void *x, int kind, int64_t n_cols, const int64_t *cw, int em, double *s, double *ss,
                            int64_t *npos, int threads) {
    memset(s, 0, (size_t)n_cols * sizeof(double));
    memset(ss, 0, (size_t)n_cols * sizeof(double));
    if (npos) memset(npos, 0, (size_t)n_cols * sizeof(int64_t));
#define CM_MOMENTS                                                                                                     \
    CM_BY_GENE({                                                                                                       \
        const double a = v[e], f = !em ? a : a < 0x1p-10 ? expm1(a) : exp(a) - 1.0;                                    \
        s[g] += f;                                                                                                     \
        ss[g] += f * f;                                                                                                \
        if (npos) npos[g] += a > 0;                                                                                    \
    })
    if (kind == CM_F32) {
        const float *v = x;
        CM_MOMENTS
    } else {
        const double *v = x;
        CM_MOMENTS
    }
#undef CM_MOMENTS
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

/* log1p for carmel.pp.log1p(portable=True): the same bits on every CPU. It uses only IEEE-754 double +, -, *, / and
 * integer operations on the bit pattern, in a fixed order: no libm call, no table lookup, no CPU dispatch. Built
 * without FMA contraction (-ffp-contract=off) and without -ffast-math, every operation is correctly rounded, so the
 * result depends on the input bits alone (assuming round-to-nearest and neither flush-to-zero nor
 * denormals-are-zero).
 *
 * The arithmetic is that of FreeBSD msun's s_log1p.c (fdlibm, error below 1 ulp), written differently in three
 * places that change no bit: no floating-point exception flags are raised; the reduction of 1+x to
 * [sqrt(2)/2, sqrt(2)) adds to the high word instead of branching; and with single nonzero (x came from a float32,
 * so 1+x is exact and the correction term is 0) the correction term is skipped. A NaN result (x < -1, or x is NaN)
 * is always the same quiet NaN.
 *
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */
static inline uint64_t cm_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

static inline double cm_double(uint64_t u) {
    double x;
    memcpy(&x, &u, 8);
    return x;
}

static inline double cm_log1p(double x, int single) {
    static const double ln2_hi = 6.93147180369123816490e-01, /* 3fe62e42 fee00000 */
                        ln2_lo = 1.90821492927058770002e-10, /* 3dea39ef 35793c76 */
                        Lp1 = 6.666666666666735130e-01,      /* 3FE55555 55555593 */
                        Lp2 = 3.999999999940941908e-01,      /* 3FD99999 9997FA04 */
                        Lp3 = 2.857142874366239149e-01,      /* 3FD24924 94229359 */
                        Lp4 = 2.222219843214978396e-01,      /* 3FCC71C5 1D8E78AF */
                        Lp5 = 1.818357216161805012e-01,      /* 3FC74664 96CB03DE */
                        Lp6 = 1.531383769920937332e-01,      /* 3FC39A09 D078C69F */
                        Lp7 = 1.479819860511658591e-01;      /* 3FC2F112 DF3E5244 */
    const int32_t hx = (int32_t)(cm_bits(x) >> 32), ax = hx & 0x7fffffff; /* high words of x and |x| */
    double hfsq, f, c = 0, s, z, R, u;
    int32_t k = 0;
    uint32_t m = 4; /* <= 3 when |f| < 2**-20 */

    if (hx < 0x3FDA827A) {                                                 /* 1+x < sqrt(2)+ */
        if (ax >= 0x3ff00000) return x == -1.0 ? -INFINITY : NAN;          /* log1p(-1) = -inf, log1p(x < -1) = NaN */
        if (ax < 0x3e200000) return ax < 0x3c900000 ? x : x - x * x * 0.5; /* |x| < 2**-29 */
    }
    if (hx >= 0x7ff00000) return x == x ? x : NAN;                  /* +inf, NaN */
    if (hx < 0x3FDA827A && (hx > 0 || hx <= (int32_t)0xbfd2bec4)) { /* sqrt(2)/2- <= 1+x < sqrt(2)+: k = 0 */
        f = x;
    } else { /* 1+x = 2**k * (1+f), sqrt(2)/2 <~ 1+f <~ sqrt(2), k != 0 */
        u = x;
        if (hx < 0x43400000) {
            u = 1.0 + x;
            if (!single) { /* correction term ((1+x) - u) / u */
                c = u >= 2.0 ? 1.0 - (u - x) : x - (u - 1.0);
                if (c != 0) c /= u;
            }
        }
        /* Add 0x3ff00000 - 0x3fe6a09e to the high word: a mantissa above that of sqrt(2) carries into the exponent.
         * The exponent field is then k, and the mantissa bits plus 0x3fe6a09e are the high word of u / 2**k. */
        uint64_t iu = cm_bits(u) + ((uint64_t)(0x3ff00000 - 0x3fe6a09e) << 32);
        k = (int32_t)(iu >> 52) - 1023;
        f = cm_double((iu & 0x000fffffffffffffull) + ((uint64_t)0x3fe6a09e << 32)) - 1.0;
        m = ((uint32_t)(iu >> 32) & 0x000fffff) - 0x95f5fu; /* s_log1p.c's hu == 0 */
    }
    hfsq = 0.5 * f * f;
    if (m <= 3) { /* |f| < 2**-20 */
        if (f == 0) return k == 0 ? 0.0 : k * ln2_hi + (c + k * ln2_lo);
        R = hfsq * (1.0 - 0.66666666666666666 * f);
        return k == 0 ? f - R : k * ln2_hi - ((R - (k * ln2_lo + c)) - f);
    }
    s = f / (2.0 + f);
    z = s * s;
    R = z * (Lp1 + z * (Lp2 + z * (Lp3 + z * (Lp4 + z * (Lp5 + z * (Lp6 + z * Lp7))))));
    /* for k = 0 (where c = 0) the same bits as s_log1p.c's f - (hfsq - s * (hfsq + R)) */
    return k * ln2_hi - ((hfsq - (s * (hfsq + R) + (k * ln2_lo + c))) - f);
}

/* Correctly rounded float32 log1p: cm_log1p in double, then rounded to float32. Of all 2**32 float32 inputs only 9
 * do not come out correctly rounded that way: their double result lands exactly halfway between two adjacent float32
 * values and the tie rounds to the wrong side. tie lists those 9 inputs with the correct results
 * (tests/test_portable.py --all-float32 compares all 2**32 inputs with a correctly rounded log1pf). */
static inline float cm_log1pf(float x) {
    static const uint32_t tie[9][2] = {{0x35400003, 0x353fffff}, {0x3710001b, 0x370ffff3}, {0x3efd81ad, 0x3ecdeee1},
                                       {0x41078feb, 0x400fe5e7}, {0x65d890d3, 0x4254d1f9}, {0x6f31a8ec, 0x42845a89},
                                       {0xb53ffffd, 0xb5400001}, {0xb70fffe5, 0xb710000d}, {0xbb0ec8c4, 0xbb0ef0a5}};
    double r = cm_log1p((double)x, 1);
    float y = (float)r;
    if ((cm_bits(r) & 0x1fffffff) == 0x10000000) { /* r is halfway between two float32 values */
        uint32_t b;
        memcpy(&b, &x, 4);
        for (int j = 0; j < 9; j++)
            if (b == tie[j][0]) memcpy(&y, &tie[j][1], 4);
    }
    return y;
}

/* In place x[i] = log1p(x[i]): x is float32 (kind CM_F32, through cm_log1pf) or float64 (cm_log1p). */
static void cm_log1p_inplace(void *x, int kind, int64_t n, int threads) {
    if (kind == CM_F32) {
        float *v = x;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t i = 0; i < n; i++) v[i] = cm_log1pf(v[i]);
    } else {
        double *v = x;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t i = 0; i < n; i++) v[i] = cm_log1p(v[i], 0);
    }
}

#endif
