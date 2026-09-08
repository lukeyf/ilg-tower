"""Actual plan-free final queries through unchanged public encoder forwards."""

from copy import deepcopy

import networkx as nx
import numpy as np
import pytest
import torch
from torch import nn

from ilg_tower.graphs import GraphResourceError, index_graph
from ilg_tower.neural import (
    G2N2Encoder,
    JointILG3Encoder,
    PPGNPlusPlusEncoder,
    build_finite_line_backend,
)
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import DensePairBackend


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _root(graph):
    return index_graph(tuple(graph.edges()), nodes=tuple(graph.nodes()))


def _literal_codes(query):
    # Independent top adjacency from shared earlier edges in the wedge history.
    n = query.order
    wedges = query.vertex_wedges(np.arange(n, dtype=np.int64))
    edges = [
        {tuple(sorted((int(a), int(b)))), tuple(sorted((int(a), int(c))))} for a, b, c in wedges
    ]
    codes = torch.full((n, n), 2, dtype=torch.long)
    for i in range(n):
        for j in range(n):
            codes[i, j] = 0 if i == j else 1 if edges[i] & edges[j] else 2
    return codes


def _model(kind, dtype, readout, activation="sine"):
    options = dict(
        hidden_dim=4, output_dim=3, layers=2, normalization="layernorm", readout_layers=readout
    )
    if kind == "ppgn":
        result = PPGNPlusPlusEncoder(**options, product_channels=3, mlp_hidden_dim=5)
    elif kind == "g2":
        result = G2N2Encoder(**options, product_channels=3, matvec_channels=2)
    else:
        return JointILG3Encoder(
            **options,
            activation_name=activation,
            activation_frequency=5,
            message_dim=3,
            relation_dim=2,
            pair_chunk_size=6,
        ).to(dtype)

    def replace(module):
        for name, child in tuple(module.named_children()):
            if type(child) is nn.ReLU:
                setattr(module, name, Sine(5))
            else:
                replace(child)

    if activation == "sine":
        replace(result)
    return result.to(dtype)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize(
    "dtype,activation", [(torch.float32, "relu"), (torch.float64, "relu"), (torch.float64, "sine")]
)
@pytest.mark.parametrize("readout", ["all", "last"])
def test_actual_analytic_final_source_matches_dense_model(kind, dtype, activation, readout):
    torch.manual_seed(872)
    backend = build_finite_line_backend(
        _root(nx.complete_graph(4)),
        3,
        2,
        stream_final=True,
        final_pair_chunk_size=128,
        token_chunk_size=64,
    )
    assert len(backend.plan.transitions) == 1  # No complete second-round plan.
    assert backend.final_source is not None
    model = _model(kind, dtype, readout, activation)
    reference = deepcopy(model)
    observed = model(backend)
    expected = reference(DensePairBackend(_literal_codes(backend.final_source.query)))
    tolerance = dict(atol=4e-3, rtol=4e-4) if dtype == torch.float32 else dict(atol=2e-8, rtol=2e-8)
    torch.testing.assert_close(observed, expected, **tolerance)
    cotangent = torch.tensor([0.3, -0.7, 1.2], dtype=dtype)
    a = torch.autograd.grad(observed, tuple(model.parameters()), cotangent)
    b = torch.autograd.grad(expected, tuple(reference.parameters()), cotangent)
    for first, second in zip(a, b, strict=True):
        torch.testing.assert_close(first, second, **tolerance)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize(
    "graph", [nx.empty_graph(0), nx.empty_graph(3), nx.path_graph(2), nx.cycle_graph(3)]
)
def test_actual_source_empty_and_absent_colors(kind, graph):
    torch.manual_seed(9)
    backend = build_finite_line_backend(
        _root(graph), 3, 2, stream_final=True, final_pair_chunk_size=8
    )
    model = _model(kind, torch.float64, "all")
    reference = deepcopy(model)
    observed = model(backend)
    expected = reference(DensePairBackend(_literal_codes(backend.final_source.query)))
    torch.testing.assert_close(observed, expected, atol=1e-9, rtol=1e-9)
    for a, b in zip(
        torch.autograd.grad(observed.sum(), tuple(model.parameters())),
        torch.autograd.grad(expected.sum(), tuple(reference.parameters())),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=2e-8, rtol=2e-8)


def test_work_guard_and_requested_rounds_are_not_silently_changed():
    root = _root(nx.complete_graph(4))
    with pytest.raises(GraphResourceError, match="enumeration"):
        build_finite_line_backend(root, 3, 2, stream_final=True, max_target_pairs=10)
    with pytest.raises(GraphResourceError, match="max_tokens"):
        build_finite_line_backend(root, 3, 2, stream_final=True, max_tokens=0)
    for depth, layers in [(2, 2), (3, 1), (3, 5)]:
        with pytest.raises(ValueError, match="depth=3, layers=2"):
            build_finite_line_backend(root, depth, layers, stream_final=True)
    with pytest.raises(ValueError, match="regular root"):
        build_finite_line_backend(_root(nx.path_graph(4)), 3, 2, stream_final=True)


def test_batch_domain_coverage_and_no_second_namespace():
    root = _root(nx.complete_graph(4))
    backend = build_finite_line_backend(root, 3, 2, stream_final=True, final_pair_chunk_size=7)
    first = list(backend.final_source.batches(torch.device("cpu")))
    second = list(backend.final_source.batches(torch.device("cpu")))
    assert sum(len(batch.weights) for batch in first) == backend.order**2
    assert max(len(batch.weights) for batch in first) <= 7
    for a, b in zip(first, second, strict=True):
        for x, y in zip(a.transition.tensors, b.transition.tensors, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        masses = torch.zeros(len(a.weights), dtype=torch.long)
        masses.index_add_(0, a.transition.target, a.transition.multiplicity)
        assert torch.all(masses == backend.order)


def test_total_work_refusal_precedes_query_preparation(monkeypatch):
    from ilg_tower.neural import regular_second_tiles

    def forbidden(*args, **kwargs):
        raise AssertionError("query preparation must not begin")

    monkeypatch.setattr(regular_second_tiles, "prepare_regular_second_tiles", forbidden)
    with pytest.raises(GraphResourceError, match="enumeration"):
        build_finite_line_backend(
            _root(nx.complete_graph(4)), 3, 2, stream_final=True, max_target_pairs=1
        )


def test_final_source_checks_batch_before_flat_index_allocation():
    from dataclasses import replace

    from ilg_tower.neural.regular_second_stream import RegularSecondFinalSource
    from ilg_tower.neural.regular_second_tiles import prepare_regular_second_tiles

    query = prepare_regular_second_tiles(_root(nx.complete_graph(4)), max_tile_pairs=4)
    with pytest.raises(GraphResourceError, match="max_tile_pairs"):
        RegularSecondFinalSource(query, pair_batch_size=10**12)
    query = replace(
        query, max_tile_pairs=2048, max_working_bytes=query.resident_numpy_bytes + 10_000
    )
    with pytest.raises(GraphResourceError, match="max_working_bytes"):
        RegularSecondFinalSource(query, pair_batch_size=1024)
