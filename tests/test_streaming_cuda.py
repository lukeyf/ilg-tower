"""CUDA FP64 sine encoder/VJP parity against unchanged dense execution."""

# ruff: noqa: E402
import json
from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import index_graph
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.streaming_executor import execute_streaming

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


def _backends(kind):
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    dense = build_line_backend(graph, depth=2)
    if kind == "dense":
        return dense, dense
    fourier = build_fourier_backend(
        graph,
        [np.array([1, 0, 2, 3, 4])],
        depth=2,
        transform_chunk_entries=4,
        product_channel_chunk=1,
    )
    assert fourier.order == dense.order
    assert fourier.pair_state_count < dense.pair_state_count
    assert len(set(fourier.point_sizes)) == 2
    assert len(set(fourier.stabilizer_orders)) == 2
    assert max(fourier.stabilizer_orders) > 1
    return fourier, dense


def _sine_mlp_activations(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.ReLU):
            setattr(module, name, Sine(5))
        else:
            _sine_mlp_activations(child)


def _encoder(kind):
    options = dict(hidden_dim=4, output_dim=3, layers=2, normalization="layernorm")
    if kind == "joint":
        return JointILG3Encoder(
            **options,
            activation_name="sine",
            activation_frequency=5,
            residual=True,
            relation_dim=3,
            message_dim=5,
            pair_chunk_size=3,
            replacement_chunk_size=2,
            checkpoint_chunks=False,
        )
    model = {"ppgnpp": PPGNPlusPlusEncoder, "g2n2": G2N2Encoder}[kind](**options)
    _sine_mlp_activations(model)
    return model


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "joint"])
@pytest.mark.parametrize("backend_kind", ["dense", "fourier"])
def test_cuda_sine5_fp64_complete_encoder_and_all_parameter_gradients(
    kind, backend_kind, record_property
):
    torch.manual_seed(691)
    streamed_backend, dense_backend = _backends(backend_kind)
    model = _encoder(kind).to(device="cuda", dtype=torch.float64)
    reference = deepcopy(model)
    with torch.autocast(device_type="cuda", enabled=False):
        actual = execute_streaming(model, streamed_backend, row_chunk_size=3, channel_chunk_size=1)
        expected = reference(dense_backend)
        if kind == "g2n2":
            # Weighted node scatter may reassociate additions on CUDA. Report
            # repeated-forward drift without weakening the parity assertions.
            with torch.no_grad():
                repeats = torch.stack(
                    [
                        execute_streaming(
                            model, streamed_backend, row_chunk_size=3, channel_chunk_size=1
                        )
                        for _ in range(3)
                    ]
                )
                delta = repeats - actual.detach()
                relative = delta.norm(dim=1) / actual.detach().norm().clamp_min(1e-300)
                diagnostic = {
                    "backend": backend_kind,
                    "repeat_max_absolute_difference": float(delta.abs().max()),
                    "repeat_max_relative_l2_difference": float(relative.max()),
                    "repeats_bitwise_equal": bool(torch.equal(repeats, actual.expand_as(repeats))),
                }
            for name, value in diagnostic.items():
                record_property(f"g2_{name}", value)
            print(json.dumps({"g2_cuda_repeated_forward": diagnostic}), flush=True)
        # Use the identical external cotangent, so this compares encoder VJPs
        # without additionally changing a loss derivative through output noise.
        cotangent = actual.new_tensor([0.7, -1.1, 0.4])
        actual.backward(cotangent)
        expected.backward(cotangent)
    torch.cuda.synchronize()
    assert actual.device.type == "cuda" and actual.dtype == torch.float64
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    for (name, parameter), (other_name, target) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == other_name
        assert parameter.grad is not None and target.grad is not None, name
        assert parameter.grad.device.type == "cuda"
        assert parameter.grad.dtype == torch.float64
        assert torch.isfinite(parameter.grad).all(), name
        torch.testing.assert_close(
            parameter.grad, target.grad, atol=2e-7, rtol=2e-7, msg=f"{kind}/{backend_kind}/{name}"
        )
