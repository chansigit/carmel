"""Portable lognorm (normalize_total + log1p(portable=True)): the same bits on every CPU.

python tests/test_portable.py                fixed synthetic inputs -> BLAKE3 of the results against EXPECTED; meant
                                             to pass on any machine
python tests/test_portable.py --all-float32  all 2**32 float32: portable log1p against numpy's float32 log1p. Run it
                                             where numpy calls a correctly rounded log1pf (no AVX-512, glibc 2.41);
                                             about a minute on 12 CPUs

Runs from anywhere (the script puts the repository on sys.path). The inputs are generated with integer arithmetic
only, so they do not vary with the machine or the numpy version either. BLAKE3 comes from the blake3 package
(pip install blake3) or, without it, from the b3sum executable ($B3SUM, else the one on PATH).
"""

import os
import subprocess
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import anndata as ad
import numpy as np
import scipy.sparse as sp

import carmel as cm
from carmel import _core

EXPECTED = {
    "counts (input)": "9f0bb4c19b5d5b8a905efce3776965ac04d6d3e8dfb22affd76657cd5f0ea156",
    "normalize_total(target_sum=1e4)": "40346ea0cda2f09ae396a095024f718c90b9206bda20c9f83b4c4de601c59ddb",
    "lognorm float32": "cce6070279e82641488b465eb06ff73d0ded05724ba78ae4ea93736265790d7c",
    "log1p float32 sweep": "c0307ff9f2624ab7a2d32617d082d90c14833b17e2304a5d7296f5e2f671cf46",
    "log1p float64 sweep": "35dddc1e6634c39e30d1af3c887e6343ec192e88c885f7538348c3966b090217",
}
# the 9 float32 inputs whose double result is exactly halfway between two float32 values (cm_log1pf's tie table)
TIES = [0x35400003, 0x3710001B, 0x3EFD81AD, 0x41078FEB, 0x65D890D3]
TIES += [0x6F31A8EC, 0xB53FFFFD, 0xB70FFFE5, 0xBB0EC8C4]
# special values and the boundaries of each branch
SPECIAL = [0.0, -0.0, 1.0, -1.0, -1.5, np.inf, -np.inf, np.nan, 1e4, 0.5, 3.0, 1e-5]
SPECIAL += [0.41421356237309515, 0.41421357, -0.2928932188134524, 2.0**24, 2.0**53]
SPECIAL += [2.0**-29, -(2.0**-29), 2.0**-30, -(2.0**-30), 2.0**-54]


def mix(n, seed):
    """n pseudo-random uint64 (splitmix64 of seed + 1, seed + 2, ...)."""
    z = np.arange(1, n + 1, dtype=np.uint64) + np.uint64(seed)
    z = z * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def counts():
    """int32 CSR of 2000 cells x 4000 genes: up to 2999 counts per cell, most of them 1 to 5, some up to 165, a few up
    to 2**17; plus an empty cell, a cell of explicit zeros only, and a cell whose total float32 cannot represent."""
    n, g = 2000, 4000
    lens = (mix(n, 1) % 3000).astype(np.int64)
    lens[[5, 7, 9]] = 0, 40, 40
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(lens, out=indptr[1:])
    row = np.repeat(np.arange(n), lens)
    indices = ((row + np.arange(indptr[-1]) - indptr[row]) % g).astype(np.int32)
    r = mix(indptr[-1], 2)
    kind, v = r & 63, r >> 18
    small = [np.uint64(1), 2 + v % 4, 6 + v % 32]
    data = np.select([kind < 40, kind < 56, kind < 62], small, 38 + v % 128)
    data = np.where((r >> 6) % 4096 == 0, 1 + v % (1 << 17), data).astype(np.int32)
    data[indptr[9] : indptr[10]] = 0
    data[indptr[7]] = (1 << 24) + 1
    return sp.csr_matrix((data, indices, indptr), shape=(n, g))


def sweep(bits, lo, hi):
    """Floats of every kind (bits wide): special values, TIES, 2**21 random bit patterns, 2**21 with exponent in [lo, hi)."""
    u, f, w, bias = (np.uint32, np.float32, 23, 127)
    if bits == 64:
        u, f, w, bias = (np.uint64, np.float64, 52, 1023)
    tiny, big = float(np.finfo(f).tiny), float(np.finfo(f).max)
    special = np.array(SPECIAL + [tiny, -tiny, big], f).view(u)
    sign, one, nan = 1 << (bits - 1), bias << w, ((2 * bias + 1) << w) + 1
    # a denormal, the float before 1, the float after -1, NaN
    edge = np.array([1, sign | 1, one - 1, sign | (one - 1), nan, sign | nan], u)
    ties = np.array(TIES, np.uint32).view(np.float32).astype(f).view(u)
    n = 1 << 21
    r = mix(n, 3 + bits)
    exponent = np.uint64(bias + lo) + (r >> np.uint64(w)) % np.uint64(hi - lo)
    ranged = (r & np.uint64((1 << w) - 1)) | (exponent << np.uint64(w))
    ranged |= (r >> np.uint64(63)) << np.uint64(bits - 1)
    parts = [special, edge, ties, mix(n, 4 + bits).astype(u), ranged.astype(u)]
    return np.concatenate(parts).view(f)


def b3(*arrays):
    """BLAKE3 hex digest of the arrays' bytes, one after another."""
    data = b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)
    try:
        from blake3 import blake3
    except ImportError:
        cmd = [os.environ.get("B3SUM", "b3sum"), "--no-names"]
        return subprocess.run(cmd, input=data, check=True, capture_output=True).stdout.decode().strip()
    return blake3(data).hexdigest()


def results(nt):
    """BLAKE3 of each result on nt threads, plus the normalised values and the lognorm (for the info line in __main__)."""
    c = counts()
    index = c.indices.astype(np.int32), c.indptr.astype(np.int64)
    out = {"counts (input)": b3(c.data, *index)}
    a = ad.AnnData(c.copy())
    cm.pp.normalize_total(a, target_sum=1e4, num_threads=nt)
    out["normalize_total(target_sum=1e4)"] = b3(a.X.data)
    norm = a.X.data.copy()
    cm.pp.log1p(a, num_threads=nt, portable=True)
    assert a.X.dtype == np.float32 and a.uns["log1p"] == {"base": None}
    out["lognorm float32"] = b3(a.X.data)
    for bits in (32, 64):
        d = ad.AnnData(sweep(bits, -40, 60).reshape(-1, 8))
        cm.pp.log1p(d, num_threads=nt, portable=True)
        out[f"log1p float{bits} sweep"] = b3(d.X)
    return out, norm, a.X.data


def refused():
    """portable=True never goes to scanpy: an input the kernel does not take must raise ValueError."""
    for kw, x in (
        ({}, counts()),
        ({"base": 2}, counts().astype(np.float32)),
        ({"copy": True}, np.ones((2, 2), np.float32)),
    ):
        try:
            cm.pp.log1p(ad.AnnData(x), portable=True, **kw)
        except ValueError:
            continue
        raise AssertionError(("portable log1p did not raise", kw, x.dtype))


def all_float32(nt):
    """How many of all 2**32 float32 get different bits from portable log1p and numpy's float32 log1p (NaN results are
    not compared bit for bit)."""
    bad, n = 0, 1 << 24
    for c in range(256):
        x = np.arange(c * n, (c + 1) * n, dtype=np.uint32).view(np.float32)
        ref, p = np.empty_like(x), x.copy()
        cm.pp._map(lambda a, b: np.log1p(x[a:b], out=ref[a:b]), n, nt)
        _core.log1p(p, nt)
        xb, pb, rb = x.view(np.uint32), p.view(np.uint32), ref.view(np.uint32)
        diff = (pb != rb) & ~(np.isnan(p) & np.isnan(ref))
        bad += int(diff.sum())
        for i in np.flatnonzero(diff)[:5]:
            print(f"  x=0x{xb[i]:08x} portable=0x{pb[i]:08x} numpy=0x{rb[i]:08x}")
    return bad


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    cpu = np._core._multiarray_umath.__cpu_features__
    cpu = [k for k, v in cpu.items() if v and k.startswith(("AVX", "X86_V"))]
    print(f"numpy {np.__version__}, CPU features: {' '.join(cpu)}")
    if sys.argv[1:] == ["--all-float32"]:
        bad = all_float32(cm._util.threads(None))
        print(f"portable log1p != numpy float32 log1p for {bad} of 2**32 float32")
        sys.exit(bad != 0)
    refused()
    (got, norm, lognorm), (got5, _, _) = results(1), results(5)
    failed = 0
    for k, want in EXPECTED.items():
        ok = got[k] == want and got5[k] == want
        failed += not ok
        print(f"{'ok      ' if ok else 'MISMATCH'} {k}: {got[k]}")
        if not ok:
            print(f"         5 threads: {got5[k]}\n         expected:  {want}")
    # Not a check: numpy's own float32 log1p varies with the CPU (SVML with AVX-512) and the C library; this only
    # reports how far it is from the portable result
    differ = int((np.log1p(norm).view(np.uint32) != lognorm.view(np.uint32)).sum())
    print(
        f"info: numpy's own float32 log1p differs from portable in {differ} of {len(norm)} values on this machine"
    )
    print("portable lognorm: " + ("FAILED" if failed else "all checks passed"))
    sys.exit(failed != 0)
