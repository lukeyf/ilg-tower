"""No-gradient products preserve values while releasing unneeded transforms."""

import weakref

import numpy as np
import pytest
import torch

from ilg_tower.graphs import index_graph
from ilg_tower.neural.fourier_backend import build_fourier_backend


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inference_releases_transforms_before_inverse(monkeypatch, dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    backend = build_fourier_backend(
        index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5)),
        [np.array([1, 0, 2, 3, 4])],
        depth=2,
        transform_chunk_entries=4,
        product_channel_chunk=1,
    )
    torch.manual_seed(381)
    left = torch.randn(backend.pair_state_count, 4, dtype=dtype, device=device, requires_grad=True)
    right = torch.randn_like(left, requires_grad=True)
    expected = backend.matmul(left, right)
    expected.square().sum().backward()
    assert left.grad is not None and right.grad is not None
    transforms = []
    original = backend._transform

    def track(value, *, inverse=False, adjoint=False):
        if inverse:
            assert len(transforms) == 2
            assert all(reference() is None for reference in transforms)
        output = original(value, inverse=inverse, adjoint=adjoint)
        if not inverse:
            transforms.append(weakref.ref(output))
        return output

    monkeypatch.setattr(backend, "_transform", track)
    with torch.no_grad():
        actual = backend.matmul(left, right)
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
