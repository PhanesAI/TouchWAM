"""training.pinned_input_h2d moves the same values to the device, and caches the RoPE tables only when on."""

import pytest
import torch

from touchwam.models import h2d as h2d_module
from touchwam.models.h2d import h2d, sample_tensor, set_pinned_input_h2d


@pytest.fixture
def pinned():
    set_pinned_input_h2d(True)
    yield
    set_pinned_input_h2d(False)


def test_off_is_the_plain_copy():
    t = torch.arange(4)
    out = h2d(t, "cpu", torch.float32)
    assert out.dtype == torch.float32 and out.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert sample_tensor(t, "cpu", torch.float32).dtype == torch.float32


def test_on_cpu_target_converts_without_pinning(pinned):
    assert h2d_module.pinned_input_h2d()
    out = h2d(torch.arange(4), "cpu", torch.float32)
    assert out.dtype == torch.float32 and out.tolist() == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned host memory needs CUDA")
def test_on_matches_blocking_copy(pinned):
    t = torch.rand(5, 3, dtype=torch.float64)
    out = h2d(t, "cuda", torch.bfloat16)
    assert out.is_cuda and torch.equal(out, t.to(dtype=torch.bfloat16, device="cuda"))
    assert not t.is_pinned()
    assert sample_tensor(t, "cuda", torch.bfloat16).device.type == "cpu"
