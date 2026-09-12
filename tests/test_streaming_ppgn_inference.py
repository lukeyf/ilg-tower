"""Bitwise channel-one inference and logical full-feature-buffer lifetimes."""

import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from ilg_tower.graphs import index_graph
from ilg_tower.neural import streaming_executor
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder, PPGNPlusPlusLayer
from ilg_tower.neural.cell_scale import apply_cell_scale
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder, ppgn_layer_forward
from ilg_tower.neural.streaming_ops import PairStructure
from ilg_tower.neural.streaming_ppgn_inference import ppgn_cached_layer_forward


def sine(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.ReLU):
            setattr(module, name, Sine(5))
        else:
            sine(child)


def backend(kind="dense", empty=False):
    graph = index_graph(
        [] if empty else [(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(0 if empty else 5)
    )
    if kind == "dense":
        return build_line_backend(graph, depth=3)
    action = [] if empty else [np.array([1, 0, 2, 3, 4])]
    base = build_fourier_backend(
        graph, action, depth=3, transform_chunk_entries=32, product_channel_chunk=1
    )
    if empty:
        return base
    permutation = np.array([4, 2, 0, 3, 1])
    mapped = index_graph(np.sort(permutation[graph.endpoints], axis=1).tolist(), nodes=range(5))
    return FourierRelabelFamily(base, graph).relabel(mapped, permutation)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scaled", [False, True])
def test_cuda_cached_forward_matches_channel_one_bitwise(dtype, scaled):
    prepared = backend("fourier_relabel")
    torch.manual_seed(183)
    encoder = PPGNPlusPlusEncoder(4, 16, layers=3, normalization="layernorm").to(
        device="cuda", dtype=dtype
    )
    sine(encoder)
    if scaled:
        apply_cell_scale(encoder, carrier_order=2048)
    normal = StreamingEncoder(encoder, row_chunk_size=7)
    cached = StreamingEncoder(encoder, row_chunk_size=7, cache_ppgn_producers=True)
    with torch.no_grad():
        expected = normal(prepared)
        actual = cached(prepared)
        repeat = normal(prepared)
    assert torch.equal(expected, actual) and torch.equal(expected, repeat)


@pytest.mark.parametrize("kind", ["dense", "fourier_relabel"])
@pytest.mark.parametrize("readout", ["all", "last"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_complete_forward_is_bitwise_and_preserves_parameters_rng_and_backend(kind, readout, dtype):
    prepared = backend(kind)
    torch.manual_seed(192)
    encoder = PPGNPlusPlusEncoder(
        4, 16, layers=3, normalization="layernorm", readout_layers=readout
    ).to(dtype)
    sine(encoder)
    original_parameters = tuple(encoder.parameters())
    versions = tuple(parameter._version for parameter in original_parameters)
    state = {name: value.clone() for name, value in encoder.state_dict().items()}
    rng = torch.get_rng_state().clone()
    baseline = StreamingEncoder(encoder, row_chunk_size=7)
    cached = StreamingEncoder(encoder, row_chunk_size=7, cache_ppgn_producers=True)
    with torch.no_grad():
        expected = baseline(prepared)
        first, second = cached(prepared), cached(prepared)
        # A subsequent ordinary run also checks that backend inputs were not consumed.
        final = baseline(prepared)
    assert (
        torch.equal(first, expected)
        and torch.equal(second, expected)
        and torch.equal(final, expected)
    )
    assert all(a is b for a, b in zip(encoder.parameters(), original_parameters, strict=True))
    assert tuple(p._version for p in encoder.parameters()) == versions
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, state[name]) for name, value in encoder.state_dict().items())


@pytest.mark.parametrize("widths", [(4, 4, 4, 4), (3, 5, 4, 6), (4, 2, 5, 4)])
@pytest.mark.parametrize("activation", ["relu", "sine"])
def test_unequal_widths_and_both_diagonal_branches_are_bitwise(widths, activation):
    incoming, outgoing, products, hidden = widths
    prepared = backend("fourier_relabel")
    ops = PairStructure(prepared, row_chunk_size=7)
    torch.manual_seed(661)
    layer = PPGNPlusPlusLayer(
        incoming,
        outgoing,
        product_channels=products,
        mlp_hidden_dim=hidden,
        normalization="layernorm",
    ).double()
    if activation == "sine":
        sine(layer)
    pairs = torch.randn(prepared.pair_state_count, incoming, dtype=torch.float64)
    owned = pairs.clone()
    with torch.no_grad():
        expected = ppgn_layer_forward(layer, pairs, ops, 1)
        actual = ppgn_cached_layer_forward(layer, owned, ops)
    assert torch.equal(actual, expected)
    if incoming == hidden == outgoing:
        assert actual.data_ptr() == owned.data_ptr()
    elif incoming != hidden:
        assert torch.equal(owned, pairs)


def test_hidden_producers_run_once_per_tile_instead_of_once_per_channel():
    prepared = backend()
    ops = PairStructure(prepared, row_chunk_size=7)
    layer = PPGNPlusPlusLayer(4, 4).double()
    pairs = torch.randn(prepared.pair_state_count, 4, dtype=torch.float64)
    counts = []
    handles = [
        branch[0].register_forward_hook(lambda *_: counts.append(1))
        for module in (layer.left, layer.right)
        for branch in (module.diagonal, module.off_diagonal)
    ]
    with torch.no_grad():
        ppgn_layer_forward(layer, pairs, ops, 1)
        baseline = len(counts)
        counts.clear()
        ppgn_cached_layer_forward(layer, pairs.clone(), ops)
    for handle in handles:
        handle.remove()
    assert baseline == 4 * len(counts) and len(counts) > 0


class FullFeatureStorage(TorchDispatchMode):
    """Count live full-Q feature storages; stripe and row-tile scratch is excluded."""

    def __init__(self, q, widths):
        super().__init__()
        self.q, self.widths = q, set(widths)
        self.references = {}
        self.peak_bytes = 0

    def watch(self, value):
        if (
            isinstance(value, torch.Tensor)
            and value.ndim == 2
            and value.shape[0] == self.q
            and value.shape[1] in self.widths
        ):
            storage = value.untyped_storage()
            self.references[id(value)] = (weakref.ref(value), storage.data_ptr(), storage.nbytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for value in tree_flatten(result)[0]:
            self.watch(value)
        live = {
            pointer: size
            for reference, pointer, size in self.references.values()
            if reference() is not None
        }
        self.peak_bytes = max(self.peak_bytes, sum(live.values()))
        return result


@pytest.mark.parametrize(
    "incoming,outgoing,products,hidden,expected_width_sum", [(4, 4, 4, 4, 12), (3, 5, 4, 6, 17)]
)
def test_logical_full_feature_storage_lifetimes(
    incoming, outgoing, products, hidden, expected_width_sum
):
    prepared = backend()
    ops = PairStructure(prepared, row_chunk_size=7)
    layer = PPGNPlusPlusLayer(
        incoming, outgoing, product_channels=products, mlp_hidden_dim=hidden
    ).double()
    pairs = torch.randn(prepared.pair_state_count, incoming, dtype=torch.float64)
    tracker = FullFeatureStorage(len(pairs), (incoming, outgoing, products, hidden))
    tracker.watch(pairs)
    with torch.no_grad(), tracker:
        output = ppgn_cached_layer_forward(layer, pairs, ops)
    assert output.shape == (len(pairs), outgoing)
    assert tracker.peak_bytes == len(pairs) * expected_width_sum * 8


def test_flag_rejects_autograd_other_backbones_and_wider_channels():
    model = StreamingEncoder(
        PPGNPlusPlusEncoder(4, 16, layers=1).double(), cache_ppgn_producers=True
    )
    with pytest.raises(ValueError, match="no_grad"):
        model(backend())
    with pytest.raises(ValueError, match="channel_chunk_size=1"):
        StreamingEncoder(model.encoder, channel_chunk_size=2, cache_ppgn_producers=True)
    other = StreamingEncoder(G2N2Encoder(4, 16, layers=1).double(), cache_ppgn_producers=True)
    with torch.no_grad(), pytest.raises(ValueError, match="only for PPGN"):
        other(backend())


@pytest.mark.parametrize("readout", ["all", "last"])
def test_empty_graph_matches_baseline(readout):
    encoder = PPGNPlusPlusEncoder(4, 16, layers=2, readout_layers=readout).double()
    with torch.no_grad():
        expected = StreamingEncoder(encoder)(backend(empty=True))
        actual = StreamingEncoder(encoder, cache_ppgn_producers=True)(backend(empty=True))
    assert torch.equal(actual, expected)


def test_scaled_profile_is_bitwise_and_cached_inference_never_enters_replay(monkeypatch):
    encoder = PPGNPlusPlusEncoder(4, 16, layers=2, normalization="layernorm").double()
    sine(encoder)
    apply_cell_scale(encoder, carrier_order=109156)
    prepared = backend("fourier_relabel")
    with torch.no_grad():
        expected = StreamingEncoder(encoder, row_chunk_size=7)(prepared)

    def forbidden(*args, **kwargs):
        raise AssertionError("cached inference entered the autograd/replay implementation")

    monkeypatch.setattr(streaming_executor._EncoderReplay, "apply", forbidden)
    with torch.no_grad():
        actual = StreamingEncoder(encoder, row_chunk_size=7, cache_ppgn_producers=True)(prepared)
    assert torch.equal(actual, expected)
