"""Check the ablation's causal comparisons, not benchmark scores."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from experiments.neural.probe_native_nonseparation import build_variant, state_digest
from ilg_tower.graphs import index_graph
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder


def test_saved_weight_anchor_and_activation_only_change():
    base, _, _ = build_variant(0, "baseline", 14092)
    saved = {"encoder." + k: v.clone() for k, v in base.state_dict().items()}
    restored, _, _ = build_variant(0, "baseline", 14092, saved)
    changed, _, _ = build_variant(0, "sin1", 14092, saved)
    assert state_digest(base) == state_digest(restored) == state_digest(changed)
    assert all(m.frequency == 1 for m in changed.modules() if isinstance(m, Sine))
    assert all(m.frequency == 5 for m in restored.modules() if isinstance(m, Sine))


@pytest.mark.parametrize(
    "name,kind,count",
    [
        ("unscale_messages", "messages", 10),
        ("unscale_head", "head", 1),
    ],
)
def test_selective_dyadic_inverse_changes_only_declared_archived_parameters(name, kind, count):
    base, _, original_scale = build_variant(0, "baseline", 14092)
    saved = {"encoder." + key: value.clone() for key, value in base.state_dict().items()}
    changed, spec, record = build_variant(0, name, 14092, saved)
    assert spec["frequency"] == 5 and spec["seed"] == 100
    assert record["override"] == kind and record["base_conditioning"] == original_scale
    assert len(record["undo_factors"]) == count
    assert record["parameter_scales"].keys() == dict(changed.named_parameters()).keys()
    for key, value in base.state_dict().items():
        selected = (
            ".message_second." in key if kind == "messages" else key == "graph_readout.net.0.weight"
        )
        factor = original_scale["parameter_scales"].get(key, 1.0)
        expected = value / factor if selected else value
        assert torch.equal(changed.state_dict()[key], expected), key
        assert record["parameter_scales"][key] == (1.0 if selected else factor)
        assert record["undo_factors"].get(key, 1.0) == (1.0 / factor if selected else 1.0)
        assert torch.equal(saved["encoder." + key], value), key
    assert all(module.frequency == 5 for module in changed.modules() if isinstance(module, Sine))
    with pytest.raises(ValueError, match="archived baseline"):
        build_variant(0, name, 14092)


@pytest.mark.parametrize("name,count", [("layers4", 4), ("layers6", 6)])
def test_depth_change_retains_common_weights_and_object_head_block(name, count):
    base, _, _ = build_variant(0, "baseline", 14092)
    saved = {"encoder." + k: v.clone() for k, v in base.state_dict().items()}
    changed, _, _ = build_variant(0, name, 14092, saved)
    for i in range(min(5, count)):
        for key, value in base.layers[i].state_dict().items():
            assert torch.equal(value, changed.layers[i].state_dict()[key])
    common = (min(5, count) + 1) * 16
    old, new = base.graph_readout.net[0], changed.graph_readout.net[0]
    assert torch.equal(old.weight[:, :common], new.weight[:, :common])
    assert torch.equal(old.weight[:, -16:], new.weight[:, -16:])
    assert torch.equal(old.bias, new.bias)


@pytest.mark.parametrize(
    "name", ["sin1", "sin2p5", "sin10", "message10", "layers4", "layers6", "hiddenln"]
)
def test_ablation_dense_and_optimized_forward_parity(name):
    graph = index_graph([(0, 1), (1, 2), (2, 0), (2, 3)], nodes=range(4))
    backend = build_fourier_backend(
        graph,
        [np.array([1, 0, 2, 3])],
        depth=3,
        transform_chunk_entries=128,
        product_channel_chunk=1,
    )
    permutation = np.arange(4)[::-1]
    mapped = index_graph(np.sort(permutation[graph.endpoints], axis=1).tolist(), nodes=range(4))
    backend = FourierRelabelFamily(backend, graph).relabel(mapped, permutation)
    dense = build_line_backend(mapped, depth=3)
    encoder, _, _ = build_variant(0, name, backend.order)
    ordinary = deepcopy(encoder)
    fast = StreamingEncoder(
        encoder,
        row_chunk_size=32,
        channel_chunk_size=1,
        atomic_first_layer=True,
        cache_joint_operands=True,
    )
    with torch.no_grad():
        expected, actual = ordinary(dense), fast(backend)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-7)
