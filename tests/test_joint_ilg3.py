"""Independent joint-message equations and execution invariants on tiny graphs."""

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import GraphResourceError, index_graph  # noqa: E402
from ilg_tower.neural.joint_ilg3 import (  # noqa: E402
    CheckpointedJointPairLayer,
    JointILG3Encoder,
    prepare_joint_backend,
)
from ilg_tower.neural.layers import FactoredJointPairLayer  # noqa: E402
from ilg_tower.neural.matrix_backend import (  # noqa: E402
    DensePairBackend,
    MatrixBackendLimits,
    build_line_backend,
)
from ilg_tower.neural.universal_adapter import UniversalLineAdapter  # noqa: E402


def codes(n=4):
    result = torch.full((n, n), 2, dtype=torch.long)
    result.fill_diagonal_(0)
    for i in range(n - 1):
        result[i, i + 1] = result[i + 1, i] = 1
    return result


def naive(layer, states, features, relations):
    """Literal replacement tuples and full message MLP before summation."""
    embedded = layer.relation_embedding(relations)
    n = len(states)
    rows = []
    for i in range(n):
        columns = []
        for j in range(n):
            messages = []
            for g in range(n):
                joint = torch.cat(
                    (features[g], embedded[g, i], embedded[g, j], states[g, j], states[i, g])
                )
                messages.append(
                    layer.message_second(layer.message_activation(layer.message_first(joint)))
                )
            aggregate = torch.stack(messages).sum(0)
            updated = layer.update(torch.cat((states[i, j], aggregate)))
            columns.append(states[i, j] + updated if layer.residual else updated)
        rows.append(torch.stack(columns))
    return torch.stack(rows)


@pytest.mark.parametrize("activation", ["relu", "sine"])
@pytest.mark.parametrize("checkpoint_chunks", [False, True])
def test_ragged_joint_tiles_match_unfactored_equation_and_all_gradients(
    activation, checkpoint_chunks
):
    torch.manual_seed(73)
    tiled = CheckpointedJointPairLayer(
        3,
        2,
        message_dim=5,
        relation_dim=2,
        pair_chunk_size=3,
        replacement_chunk_size=2,
        checkpoint_chunks=checkpoint_chunks,
        residual=False,
        activation_name=activation,
        activation_frequency=2.3,
    ).double()
    direct = deepcopy(tiled)
    states = torch.randn(4, 4, 3, dtype=torch.float64, requires_grad=True)
    features = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    x, f = states.detach().clone().requires_grad_(), features.detach().clone().requires_grad_()
    assert not torch.equal(states, states.transpose(0, 1))
    actual = tiled(states, features, codes())
    expected = naive(direct, x, f, codes())
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    probe = torch.randn_like(actual)
    first = torch.autograd.grad((actual * probe).sum(), (states, features, *tiled.parameters()))
    second = torch.autograd.grad((expected * probe).sum(), (x, f, *direct.parameters()))
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, atol=2e-11, rtol=2e-11)


def test_existing_layer_state_dict_and_residual_semantics_are_reused():
    torch.manual_seed(31)
    existing = FactoredJointPairLayer(4, 1, relation_dim=2, pair_chunk_size=2).double()
    tiled = CheckpointedJointPairLayer(
        4, 1, relation_dim=2, pair_chunk_size=2, replacement_chunk_size=2
    ).double()
    tiled.load_state_dict(existing.state_dict(), strict=True)
    states = torch.randn(3, 3, 4, dtype=torch.float64)
    objects = torch.ones(3, 1, dtype=torch.float64)
    torch.testing.assert_close(
        tiled(states, objects, codes(3)), existing(states, objects, codes(3))
    )


def test_tile_checkpoint_discards_nonlinear_tile_activations():
    def saved_shapes(enabled):
        model = CheckpointedJointPairLayer(
            4,
            1,
            message_dim=5,
            relation_dim=2,
            pair_chunk_size=2,
            replacement_chunk_size=3,
            checkpoint_chunks=enabled,
        )
        saved = []

        def pack(value):
            saved.append(tuple(value.shape))
            return value

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
            output = model(torch.randn(5, 5, 4, requires_grad=True), torch.ones(5, 1), codes(5))
        assert output.requires_grad
        return saved

    assert (2, 3, 5) in saved_shapes(False)
    assert (2, 3, 5) not in saved_shapes(True)


@pytest.mark.parametrize("normalization", ["none", "layernorm"])
@pytest.mark.parametrize("readout", ["all", "last"])
def test_nested_checkpoints_preserve_full_encoder_and_parameter_gradients(normalization, readout):
    torch.manual_seed(51)
    plain = JointILG3Encoder(
        4,
        3,
        layers=2,
        normalization=normalization,
        checkpoint_layers=False,
        checkpoint_chunks=False,
        pair_chunk_size=3,
        replacement_chunk_size=2,
        readout_layers=readout,
    ).double()
    checkpointed = JointILG3Encoder(
        4,
        3,
        layers=2,
        normalization=normalization,
        checkpoint_layers=True,
        checkpoint_chunks=True,
        pair_chunk_size=3,
        replacement_chunk_size=2,
        readout_layers=readout,
    ).double()
    checkpointed.load_state_dict(plain.state_dict())
    backend = DensePairBackend(codes())
    first, second = plain(backend), checkpointed(backend)
    torch.testing.assert_close(first, second)
    grads_a = torch.autograd.grad(first.square().sum(), tuple(plain.parameters()))
    grads_b = torch.autograd.grad(second.square().sum(), tuple(checkpointed.parameters()))
    for a, b in zip(grads_a, grads_b, strict=True):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_encoder_permutation_invariance_and_parameter_gradient_invariance():
    torch.manual_seed(19)
    model = JointILG3Encoder(
        5, 4, layers=2, checkpoint_layers=True, pair_chunk_size=4, replacement_chunk_size=3
    ).double()
    permutation = torch.tensor([2, 0, 3, 1])
    relation = codes()
    original, permuted = (
        model(DensePairBackend(relation)),
        model(DensePairBackend(relation[permutation][:, permutation])),
    )
    torch.testing.assert_close(original, permuted, atol=1e-11, rtol=1e-11)
    first = torch.autograd.grad(original.sum(), tuple(model.parameters()))
    second = torch.autograd.grad(permuted.sum(), tuple(model.parameters()))
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_empty_zero_has_defined_zero_gradients_and_singleton_is_trainable():
    model = JointILG3Encoder(4, 3, layers=1, checkpoint_layers=True)
    empty = model(DensePairBackend(codes(0)))
    assert torch.equal(empty, torch.zeros(3))
    empty.sum().backward()
    assert all(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0
        for parameter in model.parameters()
    )
    model.zero_grad(set_to_none=True)
    singleton = model(DensePairBackend(codes(1)))
    assert singleton.shape == (3,) and torch.isfinite(singleton).all()
    singleton.square().sum().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_universal_adapter_root_plus_top_and_empty_top():
    graph = index_graph([(0, 1)], nodes=range(2))
    encoder = JointILG3Encoder(4, 8, layers=1)
    adapter = UniversalLineAdapter(encoder, depth=2, mode="general")
    root = build_line_backend(graph, depth=0, kind="dense")
    top = build_line_backend(graph, depth=2, kind="dense")
    value = adapter(graph, top, root)
    assert value.shape == (16,) and torch.equal(value[8:], torch.zeros(8))
    value.square().sum().backward()
    assert all(parameter.grad is not None for parameter in adapter.parameters())


def test_workspace_estimate_retains_limits_and_precedes_learned_allocation():
    limits = MatrixBackendLimits(hard_device_bytes=1000, preferred_device_bytes=500)
    base = DensePairBackend(codes(3), limits=limits)
    prepared = prepare_joint_backend(base)
    assert prepared.relations.data_ptr() == base.relations.data_ptr()
    assert prepared.limits is limits
    assert prepare_joint_backend(prepared) is prepared
    estimate = prepared.memory_estimate(8, 4, checkpoint_layers=True)
    assert not estimate["within_hard_budget"]
    assert estimate["joint_messages_per_layer"] == 27
    model = JointILG3Encoder(8, 4, checkpoint_layers=True)
    invoked = []
    model.pair_initialization.register_forward_hook(lambda *args: invoked.append(True))
    with pytest.raises(GraphResourceError, match="estimated tensors"):
        model(prepared)
    assert not invoked
    with pytest.raises(GraphResourceError, match="max_dense_order"):
        DensePairBackend(codes(3), limits=MatrixBackendLimits(max_dense_order=2))


def test_non_dense_backends_are_explicitly_refused():
    with pytest.raises(TypeError, match="plain DensePairBackend"):
        JointILG3Encoder()(object())


@pytest.mark.parametrize(
    "option",
    [
        {"pair_chunk_size": 0},
        {"replacement_chunk_size": 0},
        {"checkpoint_chunks": 1},
        {"activation_frequency": 0},
        {"activation_frequency": float("nan")},
        {"activation_name": "mystery"},
        {"readout_layers": "first"},
        {"normalization": "batchnorm"},
    ],
)
def test_invalid_configuration_is_rejected(option):
    with pytest.raises(ValueError):
        JointILG3Encoder(**option)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available on this host")
def test_cuda_tiny_forward_backward_matches_cpu():
    torch.manual_seed(17)
    cpu = JointILG3Encoder(
        4, 3, layers=2, checkpoint_layers=True, pair_chunk_size=3, replacement_chunk_size=2
    ).double()
    gpu = deepcopy(cpu).cuda()
    backend = DensePairBackend(codes())
    first, second = cpu(backend), gpu(backend)
    torch.testing.assert_close(first, second.cpu(), atol=1e-9, rtol=1e-9)
    first.sum().backward()
    second.sum().backward()
    for a, b in zip(cpu.parameters(), gpu.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad.cpu(), atol=1e-8, rtol=1e-8)
