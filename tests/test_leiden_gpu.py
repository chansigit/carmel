"""tl.leiden(device="gpu") gives tl.leiden's CPU labels in deterministic mode. Skips without a usable GPU.

python -m pytest tests/test_leiden_gpu.py (uses tutorials/pbmc3k_carmel.h5ad, written by pbmc3k.py)
"""

import pytest

import carmel as cm

gpu = pytest.importorskip("eca_leiden.gpu")
pytestmark = pytest.mark.skipif(not gpu.available(), reason="no usable CUDA GPU")


@pytest.mark.parametrize("resolution", [0.5, 1.0, 2.0])
def test_gpu_equals_cpu(resolution):
    a = cm.read_h5ad("tutorials/pbmc3k_carmel.h5ad")
    cm.tl.leiden(a, resolution, key_added="cpu", num_threads=4)
    cm.tl.leiden(a, resolution, key_added="gpu", device="gpu")
    cm.tl.leiden(a, resolution, key_added="gpu2", device="gpu")
    assert (a.obs["gpu"] == a.obs["cpu"]).all()
    assert (a.obs["gpu2"] == a.obs["gpu"]).all()
