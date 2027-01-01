"""carmel.io against anndata: python tests/test_io.py [file.h5ad | store.zarr ...] (default: tutorials/pbmc3k_carmel.h5ad)."""

import sys
from math import prod

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from carmel import io


def same(a, b, what):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (what, a.keys(), b.keys())
        for k in a:
            same(a[k], b[k], f"{what}/{k}")
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, obj=what)
    elif sp.issparse(a):
        assert type(a) is type(b) and a.shape == b.shape and a.dtype == b.dtype, what
        assert (a != b).nnz == 0, what
    else:
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), what


def read(path, **kw):
    return (io.read_zarr if str(path).rstrip("/").endswith(".zarr") else io.read_h5ad)(path, **kw)


def check(path, ref, **kw):
    got = read(path, **kw)
    want = ref[kw.get("obs", slice(None)), kw.get("var", slice(None))].copy()
    same(got.obs, want.obs, "obs")
    same(got.var, want.var, "var")
    for slot in ("X", "layers", "obsm", "varm", "obsp"):
        a = getattr(got, slot)
        same(dict(a) if slot != "X" else a, dict(getattr(want, slot)) if slot != "X" else want.X, slot)


def main(paths):
    for path in paths:
        ref = (ad.read_zarr if str(path).rstrip("/").endswith(".zarr") else ad.read_h5ad)(path)
        n, m = ref.shape
        rng = np.random.default_rng(0)
        rows = rng.choice(n, 500, replace=False)
        cases = [
            {},
            {"obs": slice(0, 1000)},
            {"obs": slice(n // 3, n // 3 + 777), "var": slice(10, 2000)},
            {"obs": np.sort(rows)},
            {"obs": rows, "var": rng.choice(m, 300, replace=False)},  # unsorted
            {"obs": np.r_[5, 5, 3, 3]},  # duplicates
            {"obs": ref.obs_names[[7, 2, 9]].tolist()},
            {"obs": slice(None, None, 7)},
            {"obs": rng.random(n) < 0.3},
        ]
        for kw in cases:
            check(path, ref, **kw)
        got = read(path)
        same(got.uns, ref.uns, "uns")
        part = read(path, obs=slice(0, 100), elems=["obs/" + ref.obs.columns[-1], "obsm"])
        assert part.X is None and list(part.obs.columns) == [ref.obs.columns[-1]] and part.var.shape[1] == 0
        meta = read(path, meta=True)
        assert (meta.n_obs, meta.n_vars) == ref.shape and "X" in meta
        print(path, "ok")


def zarr_layouts():
    """The zarr fast path on every layout it accepts, with chunks never written (read as the fill value)."""
    import tempfile

    import numcodecs
    import zarr
    from zarr.codecs import ZstdCodec

    x = np.random.default_rng(0).random((100003, 3)).astype(np.float32)
    layouts = {
        "v2 zstd": {"zarr_format": 2, "compressors": numcodecs.Zstd()},
        "v2 raw": {"zarr_format": 2, "compressors": None},
        "v3 zstd": {"compressors": ZstdCodec()},
        "v3 sharded zstd": {"shards": (10000, 3), "compressors": ZstdCodec()},
        "v3 sharded raw": {"shards": (10000, 3), "compressors": None},
    }
    with tempfile.TemporaryDirectory() as d, io._Reader(8) as r:
        for i, (name, kw) in enumerate(layouts.items()):
            a = zarr.create_array(f"{d}/{i}.zarr", shape=x.shape, chunks=(1000, 3), dtype=x.dtype, **kw)
            a[:50000] = x[:50000]
            a[60000:] = x[60000:]
            want = a[:]
            assert io._zarr_plan(a) is not None, name
            for lo, hi in [([0], [100003]), ([5, 49990, 99000], [700, 60010, 100003])]:
                got = r.runs(a, np.array(lo), np.array(hi))
                assert np.array_equal(got, np.concatenate([want[a_:b] for a_, b in zip(lo, hi)])), name
    print("zarr layouts ok")


def h5_layouts():
    """The HDF5 fast path on every filter pipeline it accepts and several dtypes, with chunks never written and
    chunks whose filter mask skips part of the pipeline (written directly)."""
    import tempfile
    import zlib

    rng = np.random.default_rng(0)
    pipelines = {
        "raw": {},
        "gzip": {"compression": "gzip"},
        "shuffle": {"shuffle": True},
        "shuffle+gzip": {"shuffle": True, "compression": "gzip", "compression_opts": 4},
    }
    with tempfile.TemporaryDirectory() as d, io._Reader(8) as r, h5py.File(f"{d}/t.h5", "w") as f:
        for dt in (np.uint32, np.float64, np.int16, np.uint8):
            for shape in ((100003,), (100003, 3)):
                x = (rng.random(shape) * 1000).astype(dt)
                for name, kw in pipelines.items():
                    key = f"{np.dtype(dt).name}-{len(shape)}-{name}"
                    a = f.create_dataset(key, shape=shape, dtype=dt, chunks=(1000, *shape[1:]), **kw)
                    a[:50000] = x[:50000]
                    a[60000:] = x[60000:]
                    if name == "shuffle+gzip":  # chunks 52-54 with deflate (bit 1), shuffle (bit 0), both skipped
                        es, n = x.itemsize, 1000 * prod(shape[1:])
                        for k, mask in ((52, 2), (53, 1), (54, 3)):
                            c = x[k * 1000 : (k + 1) * 1000].tobytes()
                            sh = np.frombuffer(c, np.uint8).reshape(n, es).T.tobytes()
                            raw = {2: sh, 1: zlib.compress(c), 3: c}[mask]
                            a.id.write_direct_chunk((k * 1000, *[0] * (len(shape) - 1)), raw, filter_mask=mask)
                        assert np.array_equal(a[52000:55000], x[52000:55000]), key  # h5py reads them back
                    want = a[:]
                    assert io._h5_plan(a) is not None, key
                    for lo, hi in [([0], [100003]), ([5, 49990, 99000], [700, 60010, 100003])]:
                        got = r.runs(a, np.array(lo), np.array(hi))
                        assert np.array_equal(got, np.concatenate([want[a_:b] for a_, b in zip(lo, hi)])), key
    print("h5 layouts ok")


if __name__ == "__main__":
    io._SMALL, io._TASK = 0, 1 << 12  # small test arrays through the fast path and the thread pool too
    zarr_layouts()
    h5_layouts()
    if len(sys.argv) > 1:
        main(sys.argv[1:])
    else:
        import tempfile

        # a file written by this anndata / pandas (pandas 3 writes string indexes as nullable-string-array)
        tmp = tempfile.mkdtemp()
        x = sp.random(600, 400, 0.1, format="csr", dtype=np.float32, random_state=0)
        new = ad.AnnData(x, obs=pd.DataFrame({"g": list("ab") * 300}, index=[f"c{i}" for i in range(600)]),
                         var=pd.DataFrame(index=[f"g{i}" for i in range(400)]))
        new.write_h5ad(f"{tmp}/new.h5ad")
        new.write_zarr(f"{tmp}/new.zarr")
        main(["tutorials/pbmc3k_carmel.h5ad", f"{tmp}/new.h5ad", f"{tmp}/new.zarr"])
