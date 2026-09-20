"""Fixed CUDA metadata contents, reuse, and two-graph memory accounting."""

# ruff: noqa: E402

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import index_graph
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.streaming_executor import streaming_memory_estimate


def _backend():
    return build_fourier_backend(
        index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5)),
        [np.array([1, 0, 2, 3, 4])],
        depth=2,
        transform_chunk_entries=4,
        product_channel_chunk=1,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_path_stays_uncached_and_structural_cache_values_are_exact(dtype):
    backend = _backend()
    values = torch.randn(backend.pair_state_count, 2, dtype=dtype)
    baseline = backend.matmul(values, values)
    assert backend._cuda_metadata is None
    # The builder uses only fixed structure. Materialize it on CPU here to
    # validate contents and logical-byte accounting without requiring CUDA.
    cached = backend._cuda_metadata_for(values)
    assert backend._cuda_metadata_for(values + 1) is cached
    buckets, inverse = cached
    tensors = []
    for (starts, packed, offsets), original in zip(
        buckets, backend.transform_plan.buckets, strict=True
    ):
        torch.testing.assert_close(starts, torch.tensor(original.spatial_starts.astype(np.int64)))
        torch.testing.assert_close(packed, torch.tensor(original.packed_indices.astype(np.int64)))
        torch.testing.assert_close(
            starts[:, None] + offsets,
            torch.tensor(
                original.spatial_starts[:, None].astype(np.int64)
                + np.arange(original.quotient_order)
            ),
        )
        tensors.extend((starts, packed, offsets))
    for values_cached, support in zip(inverse, backend.layout.supports, strict=True):
        expected = torch.from_numpy(1.0 / backend.stabilizer_orders[support]).to(dtype)
        torch.testing.assert_close(values_cached, expected, atol=0, rtol=0)
        tensors.append(values_cached)
    assert all(not tensor.requires_grad for tensor in tensors)
    assert sum(t.numel() * t.element_size() for t in tensors) == backend.cuda_metadata_bytes(dtype)
    # Normal CPU evaluation ignores the device cache and preserves its result.
    torch.testing.assert_close(backend.matmul(values, values), baseline, atol=0, rtol=0)
    estimate = streaming_memory_estimate(backend, 4, 2, dtype=dtype)
    assert estimate["resident_metadata_bytes"] == (
        backend.cuda_metadata_bytes(dtype) + estimate["atomic_code_cache_reserve_bytes"]
    )
    assert estimate["estimated_device_bytes"] == (
        estimate["activation_estimate_bytes"]
        + estimate["product_workspace_estimate_bytes"]
        + estimate["resident_metadata_bytes"]
    )
    ordinary = backend.memory_estimate(4, 2, dtype=dtype)
    assert ordinary["resident_metadata_bytes"] == backend.cuda_metadata_bytes(dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_structure_is_reused_and_preserves_products_and_adjoints():
    backend = _backend()
    torch.manual_seed(772)
    x = torch.randn(backend.pair_state_count, 2, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    incoming = torch.randn_like(x)
    expected = backend.matmul(x, y)
    expected_grads = torch.autograd.grad(expected, (x, y), incoming)
    left, right = x.detach().cuda().requires_grad_(), y.detach().cuda().requires_grad_()
    actual = backend.matmul(left, right)
    cached = backend._cuda_metadata
    actual_grads = torch.autograd.grad(actual, (left, right), incoming.cuda())
    backend.matmul(left + 1, right + 2)
    assert backend._cuda_metadata is cached
    assert backend._cuda_metadata_key == (left.device, torch.float64)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-11, rtol=1e-11)
    for gradient, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(gradient.cpu(), reference, atol=1e-11, rtol=1e-11)
    tensors = [tensor for bucket in cached[0] for tensor in bucket] + list(cached[1])
    assert all(tensor.device.type == "cuda" and not tensor.requires_grad for tensor in tensors)
    assert sum(t.numel() * t.element_size() for t in tensors) == backend.cuda_metadata_bytes(
        torch.float64
    )
