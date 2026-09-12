"""Fixed-cell conditioning preserves parameter coverage and backbone operations."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.neural.run_canonical_fourier import construct_encoder, predict
from ilg_tower.graphs import index_graph
from ilg_tower.neural.cell_scale import adam_parameters, apply_cell_scale
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.streaming_executor import StreamingEncoder


@pytest.mark.parametrize("kind,count", [("ppgnpp", 9), ("g2n2", 5), ("jointilg3", 5)])
def test_exact_tensor_scaling_and_complete_nonduplicated_optimizer_groups(kind, count):
    torch.manual_seed(77)
    encoder = construct_encoder(kind, hidden_dim=4, layers=2).double()
    original = {name: parameter.clone() for name, parameter in encoder.named_parameters()}
    rng = torch.get_rng_state().clone()
    profile = apply_cell_scale(encoder, carrier_order=109156)
    assert profile.scale == 1 / 128 and profile.exponent == 7
    assert profile.as_dict()["head_scale"] == 1 / 16384
    factors = dict(profile.parameter_scales)
    assert len(factors) == count
    assert torch.equal(torch.get_rng_state(), rng)
    for name, parameter in encoder.named_parameters():
        assert torch.equal(parameter, original[name] * factors.get(name, 1.0)), name
    optimizer = torch.optim.Adam(
        adam_parameters(encoder, profile, learning_rate=1e-4), lr=1e-4, weight_decay=1e-4
    )
    selected = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(selected) == len(set(map(id, selected))) == len(list(encoder.parameters()))
    assert set(map(id, selected)) == set(map(id, encoder.parameters()))
    names = {id(p): name for name, p in encoder.named_parameters()}
    for group in optimizer.param_groups:
        assert group["weight_decay"] == 1e-4 and group["eps"] == 1e-8
        for parameter in group["params"]:
            assert group["lr"] == 1e-4 * factors.get(names[id(parameter)], 1.0)


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "jointilg3"])
def test_small_carrier_is_bitwise_identity_including_adam_path(kind):
    torch.manual_seed(18)
    encoder = construct_encoder(kind, hidden_dim=4, layers=2).double()
    reference = deepcopy(encoder)
    versions = [p._version for p in encoder.parameters()]
    rng = torch.get_rng_state().clone()
    profile = apply_cell_scale(encoder, carrier_order=945)
    assert profile.scale == 1.0
    assert [p._version for p in encoder.parameters()] == versions
    assert torch.equal(torch.get_rng_state(), rng)
    actual_optimizer = torch.optim.Adam(
        adam_parameters(encoder, profile, learning_rate=1e-4), lr=1e-4, weight_decay=1e-4
    )
    expected_optimizer = torch.optim.Adam(reference.parameters(), lr=1e-4, weight_decay=1e-4)
    assert len(actual_optimizer.param_groups) == 1
    for model, optimizer in ((encoder, actual_optimizer), (reference, expected_optimizer)):
        sum(parameter.square().sum() for parameter in model.parameters()).backward()
        optimizer.step()
    for actual, expected in zip(encoder.parameters(), reference.parameters(), strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "jointilg3"])
def test_complete_aggregate_scales_including_bias_and_head_bias_stays_unscaled(kind):
    torch.manual_seed(143)
    before = construct_encoder(kind, hidden_dim=4, layers=2).double()
    after = deepcopy(before)
    profile = apply_cell_scale(after, carrier_order=4096)
    old, new = before.layers[1], after.layers[1]
    pair = torch.randn(3, 3, 4, dtype=torch.float64)
    if kind == "ppgnpp":
        mask = torch.eye(3, dtype=torch.float64)[..., None]
        source = torch.cat((pair, pair.transpose(0, 1)), -1)
        first = torch.einsum("ikc,kjc->ijc", old.left(source, mask), old.right(pair, mask))
        second = torch.einsum("ikc,kjc->ijc", new.left(source, mask), new.right(pair, mask))
    elif kind == "g2n2":
        first = torch.einsum("ikc,kjc->ijc", old.product_left(pair), old.product_right(pair))
        second = torch.einsum("ikc,kjc->ijc", new.product_left(pair), new.product_right(pair))
        nodes = torch.randn(3, 4, dtype=torch.float64)
        old_vector = torch.einsum("ijc,jc->ic", old.matvec_pairs(pair), old.matvec_nodes(nodes))
        new_vector = torch.einsum("ijc,jc->ic", new.matvec_pairs(pair), new.matvec_nodes(nodes))
        torch.testing.assert_close(new_vector, profile.scale * old_vector, atol=1e-14, rtol=1e-14)
    else:
        sums = torch.randn(3, 3, 4, dtype=torch.float64)
        first = F.linear(sums, old.message_second.weight) + 3 * old.message_second.bias
        second = F.linear(sums, new.message_second.weight) + 3 * new.message_second.bias
    torch.testing.assert_close(second, profile.scale * first, atol=1e-14, rtol=1e-14)
    old_head = before.graph_readout.net[0] if kind == "jointilg3" else before.head[0]
    new_head = after.graph_readout.net[0] if kind == "jointilg3" else after.head[0]
    assert torch.equal(new_head.bias, old_head.bias)
    summary = torch.randn(old_head.in_features, dtype=torch.float64)
    expected = profile.scale**2 * F.linear(summary, old_head.weight) + old_head.bias
    torch.testing.assert_close(new_head(summary), expected, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "jointilg3"])
def test_fixed_scale_preserves_relabel_invariance_and_streaming_forward(kind):
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    permutation = np.array([4, 2, 0, 3, 1])
    mapped = index_graph(np.sort(permutation[graph.endpoints], axis=1).tolist(), nodes=range(5))
    original_backend, relabelled_backend = [build_line_backend(g, depth=1) for g in (graph, mapped)]
    torch.manual_seed(791)
    encoder = construct_encoder(kind, hidden_dim=4, layers=2).double()
    # A fixed conditioning scale is valid on any input order, including this tiny fixture.
    apply_cell_scale(encoder, carrier_order=4096)
    original = predict(encoder, original_backend, kind)
    relabelled = predict(encoder, relabelled_backend, kind)
    streamed = predict(
        StreamingEncoder(deepcopy(encoder), row_chunk_size=3, channel_chunk_size=2),
        relabelled_backend,
        kind,
    )
    torch.testing.assert_close(relabelled, original, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(streamed, relabelled, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "order,reference,scale",
    [
        (0, 1024, 1.0),
        (1024, 1024, 1.0),
        (1025, 1024, 0.5),
        (2048, 1024, 0.5),
        (2049, 1024, 0.25),
        (3000, 1000, 0.25),
    ],
)
def test_dyadic_boundaries_without_floating_logarithms(order, reference, scale):
    encoder = construct_encoder("g2n2", hidden_dim=2, layers=1)
    profile = apply_cell_scale(encoder, carrier_order=order, reference_order=reference)
    assert profile.scale == scale and order * scale <= reference
    with pytest.raises(ValueError, match="already been applied"):
        apply_cell_scale(encoder, carrier_order=order, reference_order=reference)
    with pytest.raises(ValueError, match="not applied"):
        adam_parameters(
            construct_encoder("g2n2", hidden_dim=2, layers=1), profile, learning_rate=1e-4
        )
