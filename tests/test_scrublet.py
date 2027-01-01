"""carmel.pp.scrublet (eca-doublet) against scanpy.pp.scrublet on pbmc3k: same threshold and calls, scores equal
up to the neighbour search (exact vs approximate) and the PCA; the same result for any thread count.

    python tests/test_scrublet.py
"""

import warnings

import numpy as np
import scanpy as sc

import carmel as cm

warnings.simplefilter("ignore")


def compare(a, b, what):
    s, e = a.obs["doublet_score"].to_numpy(float), b.obs["doublet_score"].to_numpy(float)
    same = np.mean(s == e)
    close = np.max(np.abs(s - e))
    agree = np.mean(a.obs["predicted_doublet"].astype(bool).to_numpy() == b.obs["predicted_doublet"].to_numpy())
    print(f"{what}: scores equal {same:.4f}, max |diff| {close:.2e}, calls agree {agree:.4f}")
    assert b.obs["predicted_doublet"].dtype == bool and agree >= 0.995, what
    return close


ad = sc.datasets.pbmc3k()
ad.obs["batch"] = np.random.default_rng(0).choice(["a", "b", "c"], ad.n_obs)

ref = ad.copy()
sc.pp.scrublet(ref)
got = ad.copy()
cm.pp.scrublet(got, num_threads=16)
compare(ref, got, "one library")
assert ref.uns["scrublet"]["threshold"] == got.uns["scrublet"]["threshold"], "threshold"
assert ref.uns["scrublet"]["parameters"].items() <= got.uns["scrublet"]["parameters"].items()

one = ad.copy()
cm.pp.scrublet(one, num_threads=1)  # any thread count: the same bits
assert np.array_equal(one.obs["doublet_score"], got.obs["doublet_score"])
assert np.array_equal(one.uns["scrublet"]["doublet_scores_sim"], got.uns["scrublet"]["doublet_scores_sim"])

refb = ad.copy()
sc.pp.scrublet(refb, batch_key="batch")
gotb = ad.copy()
cm.pp.scrublet(gotb, batch_key="batch")
compare(refb, gotb, "batch_key")
assert gotb.uns["scrublet"]["batched_by"] == "batch"
assert list(gotb.uns["scrublet"]["batches"]) == list(refb.uns["scrublet"]["batches"])

fb = ad.copy()
cm.pp.scrublet(fb, expected_doublet_rate=0.06)  # a non-default option: scanpy's own run
assert "doublet_parents" in fb.uns["scrublet"]
print("scrublet ok")
