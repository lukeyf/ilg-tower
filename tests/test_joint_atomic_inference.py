"""Integer replacement counts and inference parity for native atomic layer zero."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from ilg_tower.graphs import index_graph
from ilg_tower.neural.backbones import G2N2Encoder
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.joint_atomic_inference import LineAtomicCounts, atomic_first_layer
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder
from ilg_tower.neural.streaming_ops import PairStructure


def fixture(edges=None, order=5, depth=3, actions=None):
    graph = index_graph(
        [(0, 1), (0, 2), (1, 2), (2, 3)] if edges is None else edges, nodes=range(order)
    )
    actions = [np.array([1, 0, 2, 3, 4])] if actions is None else actions
    base = build_fourier_backend(
        graph, actions, depth=depth, transform_chunk_entries=128, product_channel_chunk=1
    )
    family = FourierRelabelFamily(base, graph)
    permutation = np.arange(order)[::-1]
    mapped = index_graph(np.sort(permutation[graph.endpoints], axis=1).tolist(), nodes=range(order))
    view = family.relabel(mapped, permutation)
    return view, build_line_backend(mapped, depth=depth)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize(
    "edges,order",
    [
        ([], 3),
        ([(0, 1)], 2),
        ([(0, 1), (1, 2), (2, 0)], 3),
        ([(0, 1), (0, 2), (0, 3)], 4),
        ([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5)], 7),
    ],
)
def test_line_counts_match_every_dense_integer_atomic_product(edges, order, depth):
    view, dense = fixture(edges, order, depth, actions=[])
    counts = LineAtomicCounts(view)
    codes = dense.relations.numpy()
    matrices = [(codes == a).astype(np.int64) for a in range(3)]
    expected = np.stack([a @ b for a in matrices for b in matrices], axis=-1)
    for start in range(0, view.pair_state_count, 7):
        stop = min(start + 7, view.pair_state_count)
        relation, actual = counts.rows(start, stop)
        representatives = view.carrier_representatives(np.arange(start, stop))
        np.testing.assert_array_equal(relation, codes[representatives])
        np.testing.assert_array_equal(actual, expected[representatives])
        assert actual.dtype == np.int64 and (actual >= 0).all()
        np.testing.assert_array_equal(actual.sum(1), view.order)
        torch_relation, torch_counts = counts.rows_torch(start, stop, torch.empty(0))
        np.testing.assert_array_equal(torch_relation.numpy(), relation)
        np.testing.assert_array_equal(torch_counts.numpy(), actual)
    empty_relation, empty_counts = counts.rows_torch(0, 0, torch.empty(0))
    assert empty_relation.shape == (0,) and empty_counts.shape == (0, 9)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_integer_counts_follow_gauges_exactly_with_reused_small_metadata(depth, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA parity requires a GPU")
    view, _ = fixture(depth=depth)
    assert np.any(view.gauges)
    counts = LineAtomicCounts(view)
    prototype = torch.empty(0, device=device, dtype=torch.float64)
    for start in range(0, view.pair_state_count, 7):
        stop = min(start + 7, view.pair_state_count)
        reference = counts.rows(start, stop)
        actual = counts.rows_torch(start, stop, prototype)
        for value, expected in zip(actual, reference, strict=True):
            assert value.dtype == torch.long and value.device == prototype.device
            np.testing.assert_array_equal(value.cpu().numpy(), expected)
        assert (actual[1] >= 0).all()
        assert (actual[1].sum(1) == view.order).all()
        tables = counts._torch_tables
        assert tables is counts._tables_for(prototype)
        assert not {"sources", "targets", "relative_cosets"}.intersection(tables)
    with pytest.raises(ValueError, match="outside"):
        counts.rows_torch(0, view.pair_state_count + 1, prototype)


@pytest.mark.parametrize("cache_enabled", [False, True])
def test_atomic_counts_prime_only_the_existing_bounded_relation_cache(cache_enabled, monkeypatch):
    view, _ = fixture()
    expected = view.relation_codes_at(np.arange(view.pair_state_count))
    ops = PairStructure(view, row_chunk_size=7, cache_relation_codes=cache_enabled)
    encoder = JointILG3Encoder(3, 7, layers=1, activation_name="sine").double()
    with torch.no_grad():
        atomic_first_layer(encoder, ops)
    if not cache_enabled:
        assert ops._relation_code_cache is None
        return
    assert ops._relation_code_cache.dtype == torch.uint8
    np.testing.assert_array_equal(ops._relation_code_cache.numpy(), expected)

    def forbidden(*args, **kwargs):
        raise AssertionError("primed cache rebuilt CPU relations")

    monkeypatch.setattr(view, "relation_codes_at", forbidden)
    actual = ops.relation_codes(0, view.pair_state_count, "cpu")
    np.testing.assert_array_equal(actual.numpy(), expected)


def test_counts_follow_nontrivial_relabel_gauges():
    view, dense = fixture()
    assert np.any(view.gauges)
    codes = dense.relations.numpy()
    matrices = [(codes == a).astype(np.int64) for a in range(3)]
    expected = np.stack([a @ b for a in matrices for b in matrices], axis=-1)
    relation, actual = LineAtomicCounts(view).rows(0, view.pair_state_count)
    representatives = view.carrier_representatives(np.arange(view.pair_state_count))
    np.testing.assert_array_equal(relation, codes[representatives])
    np.testing.assert_array_equal(actual, expected[representatives])


@pytest.mark.parametrize("readout", ["all", "last"])
@pytest.mark.parametrize("layers", [1, 3])
@pytest.mark.parametrize("normalization,residual", [("none", False), ("layernorm", True)])
def test_full_output_matches_dense_and_ordinary_streaming_and_preserves_state(
    readout,
    layers,
    normalization,
    residual,
):
    view, dense = fixture()
    torch.manual_seed(833)
    encoder = JointILG3Encoder(
        4,
        7,
        layers=layers,
        normalization=normalization,
        residual=residual,
        readout_layers=readout,
        relation_dim=2,
        message_dim=3,
        activation_name="sine",
        activation_frequency=5,
    ).double()
    if residual:
        encoder.layers[0].message_second.bias = None
    reference = deepcopy(encoder)
    states = {key: value.clone() for key, value in encoder.state_dict().items()}
    versions = tuple(p._version for p in encoder.parameters())
    rng = torch.get_rng_state().clone()
    ordinary = StreamingEncoder(encoder, row_chunk_size=7)
    shortcut = StreamingEncoder(encoder, row_chunk_size=7, atomic_first_layer=True)
    with torch.no_grad():
        expected = reference(dense)
        normal = ordinary(view)
        first, second = shortcut(view), shortcut(view)
    torch.testing.assert_close(first, expected, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(first, normal, atol=1e-8, rtol=1e-8)
    assert torch.equal(first, second)
    assert versions == tuple(p._version for p in encoder.parameters())
    assert all(torch.equal(value, states[key]) for key, value in encoder.state_dict().items())
    assert all(p.grad is None for p in encoder.parameters())
    assert torch.equal(torch.get_rng_state(), rng)


def test_first_layer_uses_no_fourier_products_or_replay(monkeypatch):
    from ilg_tower.neural import streaming_executor

    view, _ = fixture()
    encoder = JointILG3Encoder(
        4, 7, layers=1, activation_name="sine", activation_frequency=5
    ).double()
    model = StreamingEncoder(encoder, row_chunk_size=7, atomic_first_layer=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("atomic first layer entered Fourier multiplication or backward replay")

    monkeypatch.setattr(view, "matmul", forbidden)
    monkeypatch.setattr(streaming_executor._EncoderReplay, "apply", forbidden)
    with torch.no_grad():
        assert model(view).shape == (7,)


def test_shortcut_rejects_gradients_other_models_and_missing_ancestry():
    view, dense = fixture()
    encoder = JointILG3Encoder(3, 7, layers=1, activation_name="sine").double()
    model = StreamingEncoder(encoder, atomic_first_layer=True)
    with pytest.raises(ValueError, match="no_grad"):
        model(view)
    with pytest.raises(ValueError, match="no_grad"):
        atomic_first_layer(encoder, PairStructure(view))
    with torch.no_grad(), pytest.raises(TypeError, match="Fourier relabel view"):
        model(dense)
    other = StreamingEncoder(G2N2Encoder(3, 7, layers=1).double(), atomic_first_layer=True)
    with torch.no_grad(), pytest.raises(ValueError, match="native joint"):
        other(view)


def test_empty_carrier_preserves_native_zero_output():
    view, _ = fixture([(0, 1)], 2, 3, actions=[])
    encoder = JointILG3Encoder(3, 7, layers=1, activation_name="sine").double()
    with torch.no_grad():
        expected = StreamingEncoder(encoder)(view)
        actual = StreamingEncoder(encoder, atomic_first_layer=True)(view)
    assert torch.equal(actual, expected) and torch.equal(actual, torch.zeros(7).double())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA parity requires a GPU")
def test_cuda_actual_relabel_full_forward_matches_dense_and_streaming(monkeypatch):
    view, dense = fixture()
    assert np.any(view.gauges)
    torch.manual_seed(834)
    encoder = JointILG3Encoder(
        4,
        7,
        layers=3,
        relation_dim=2,
        message_dim=3,
        activation_name="sine",
        activation_frequency=5,
    ).to(device="cuda", dtype=torch.float64)
    state = {key: value.clone() for key, value in encoder.state_dict().items()}
    rng = torch.cuda.get_rng_state().clone()
    with torch.no_grad():
        expected = encoder(dense)
        normal = StreamingEncoder(encoder, row_chunk_size=7)(view)

        def forbidden(*args, **kwargs):
            raise AssertionError("CUDA atomic path rebuilt counts on CPU")

        monkeypatch.setattr(LineAtomicCounts, "rows", forbidden)
        actual = StreamingEncoder(encoder, row_chunk_size=7, atomic_first_layer=True)(view)
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(actual, normal, atol=1e-8, rtol=1e-8)
    assert torch.equal(torch.cuda.get_rng_state(), rng)
    assert all(torch.equal(value, state[key]) for key, value in encoder.state_dict().items())
