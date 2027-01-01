"""pp.neighbors on a 1,280-dimension embedding (UCE's size; eca-neighbors took at most 1,024 before 0.0.7): the exact
neighbours and distances of a float64 brute force."""

import anndata as ad
import numpy as np

import carmel as cm


def test_neighbors_on_uce_sized_embedding():
    rng = np.random.default_rng(0)
    E = (rng.normal(scale=3, size=(8, 1280))[rng.integers(8, size=500)] + rng.normal(size=(500, 1280))).astype(np.float32)
    a = ad.AnnData(np.zeros((500, 1), np.float32), obsm={"X_uce": E})
    cm.pp.neighbors(a, n_neighbors=11, use_rep="X_uce")
    D = a.obsp["distances"]
    E64 = E.astype(np.float64)
    sq = (E64**2).sum(1)
    B = sq[:, None] + sq[None] - 2 * E64 @ E64.T
    np.fill_diagonal(B, np.inf)
    want = np.sqrt(np.sort(B, 1)[:, :10])
    assert D.shape == (500, 500) and (D.getnnz(1) == 10).all()
    got = np.sort(D.data.reshape(500, 10), 1)
    assert np.allclose(got, want, rtol=1e-12, atol=0)
    assert a.obsp["connectivities"].shape == (500, 500)
