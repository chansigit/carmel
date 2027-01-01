"""device="gpu" against the CPU. Skips without a usable GPU.

python -m pytest tests/test_gpu.py (uses tutorials/pbmc3k_carmel.h5ad, written by pbmc3k.py)
"""

import numpy as np
import pytest
import scipy.sparse as sp

import carmel as cm

gpu = pytest.importorskip("eca_leiden.gpu")
pytestmark = pytest.mark.skipif(not gpu.available(), reason="no usable CUDA GPU")


@pytest.fixture
def pbmc():
    return cm.read_h5ad("tutorials/pbmc3k_carmel.h5ad")


@pytest.mark.parametrize("resolution", [0.5, 1.0, 2.0])
def test_leiden(pbmc, resolution):
    """Deterministic mode: the CPU's labels, run to run."""
    a = pbmc
    cm.tl.leiden(a, resolution, key_added="cpu", num_threads=4)
    cm.tl.leiden(a, resolution, key_added="gpu", device="gpu")
    cm.tl.leiden(a, resolution, key_added="gpu2", device="gpu")
    assert (a.obs["gpu"] == a.obs["cpu"]).all()
    assert (a.obs["gpu2"] == a.obs["gpu"]).all()


def test_deg(pbmc):
    """eca-deg's CUDA engine gives the CPU's bytes."""
    a = pbmc
    cpu = cm.tl.fast_two_group_deg(a, "leiden", ["0"], ["1"])
    cuda = cm.tl.fast_two_group_deg(a, "leiden", ["0"], ["1"], device="gpu")
    assert cpu.equals(cuda)
    cm.tl.rank_genes_groups(a, "leiden", key_added="cpu")
    cm.tl.rank_genes_groups(a, "leiden", key_added="gpu", device="gpu")
    for k in ("names", "scores", "pvals_adj", "logfoldchanges"):
        assert (a.uns["cpu"][k] == a.uns["gpu"][k]).all(), k


def test_neighbors(pbmc):
    """Fuzzy graph on the GPU: the same edges; weights equal to float32 rounding."""
    a = pbmc
    cm.pp.neighbors(a, 10, 40, key_added="cpu")
    cm.pp.neighbors(a, 10, 40, key_added="gpu", device="gpu")
    c, g = a.obsp["cpu_connectivities"], a.obsp["gpu_connectivities"]
    assert (a.obsp["cpu_distances"] != a.obsp["gpu_distances"]).nnz == 0  # kNN stays on the CPU
    assert c.nnz == g.nnz and (c.indptr == g.indptr).all() and (c.indices == g.indices).all()
    print(f"fuzzy graph: max |gpu - cpu| = {np.abs(c.data - g.data).max():.2e}, equal {np.mean(c.data == g.data):.4f}")
    np.testing.assert_allclose(g.data, c.data, rtol=1e-5, atol=1e-6)


def test_umap(pbmc):
    """The same layout run to run on the GPU."""
    a = pbmc
    cm.tl.umap(a, device="gpu")
    x = a.obsm["X_umap"].copy()
    cm.tl.umap(a, device="gpu")
    assert np.isfinite(x).all() and np.array_equal(x, a.obsm["X_umap"])


def test_pca():
    """Large enough for eca-pca's GPU engine (HVG part >= 3M nonzeros): the same bits run to run, not the CPU's
    bits (which would mean it fell back to the CPU), and the CPU's signal components up to rounding."""
    import anndata as ad

    rng = np.random.default_rng(0)  # 10 groups of cells, each with its own gene means: 9 components with signal
    means = rng.gamma(0.2, 1.0, (10, 2000)).astype(np.float32)
    counts = rng.poisson(means[rng.integers(10, size=40000)]).astype(np.float32)
    x = sp.csr_matrix(np.log1p(counts))
    assert x.nnz >= 3_000_000
    a = ad.AnnData(x)
    a.var["highly_variable"] = True
    cm.pp.pca(a, 30)
    cpu = a.obsm["X_pca"].copy()
    cm.pp.pca(a, 30, device="gpu")
    g1 = a.obsm["X_pca"].copy()
    cm.pp.pca(a, 30, device="gpu")
    assert np.array_equal(g1, a.obsm["X_pca"])
    assert not np.array_equal(g1, cpu), "same bits as the CPU: eca-pca fell back to its CPU engine"
    err = np.abs(g1[:, :9] - cpu[:, :9]).max() / np.abs(cpu[:, :9]).max()
    print(f"pca: max |gpu - cpu| / max |cpu| = {err:.2e}")
    assert err < 1e-3
