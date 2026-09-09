# ruff: noqa: E402 -- optional torch is checked before neural imports.

"""Contract, exceptional-domain and gradient checks for general ILG augmentation."""

from copy import deepcopy
from dataclasses import dataclass, replace

import networkx as nx
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from ilg_tower.graphs import IndexedGraph
from ilg_tower.neural.matrix_backend import build_line_backend, root_graph_digest
from ilg_tower.neural.universal_adapter import UniversalLineAdapter, append_exact_root_order


def indexed(graph):
    return IndexedGraph(len(graph), sorted(tuple(sorted(edge)) for edge in graph.edges()))


@dataclass(frozen=True)
class ContractBackend:
    order: int
    depth: int
    root_digest: str
    features: torch.Tensor


def prepared(graph, depth):
    current = nx.Graph()
    current.add_nodes_from(range(graph.order))
    current.add_edges_from(graph.iter_edges())
    for _ in range(depth):
        current = nx.line_graph(current)
    features = torch.tensor(
        [len(current), current.number_of_edges(), sum(d * d for _, d in current.degree())],
        dtype=torch.float64,
    )
    return ContractBackend(len(current), depth, root_graph_digest(graph), features)


class ContractEncoder(nn.Module):
    def __init__(self, width=4):
        super().__init__()
        self.layer = nn.Linear(3, width, dtype=torch.float64)
        self.calls = 0

    def forward(self, backend):
        self.calls += 1
        return self.layer(backend.features)


@pytest.mark.parametrize("mode", ["connected", "general"])
@pytest.mark.parametrize("depth", [0, 1, 3])
def test_direct_outputs_and_shared_parameter_gradients(mode, depth):
    graph = indexed(nx.cycle_graph(5))
    root, top = prepared(graph, 0), prepared(graph, depth)
    encoder = ContractEncoder()
    direct = deepcopy(encoder)
    model = UniversalLineAdapter(encoder, depth, mode)
    actual = model(graph, top, root)
    if mode == "connected":
        expected = torch.cat((direct(top), torch.tensor([5.0], dtype=torch.float64)))
    elif depth == 0:
        value = direct(top)
        expected = torch.cat((value, value))
    else:
        expected = torch.cat((direct(root), direct(top)))
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for actual_parameter, direct_parameter in zip(
        model.parameters(), direct.parameters(), strict=True
    ):
        torch.testing.assert_close(actual_parameter.grad, direct_parameter.grad)
    assert encoder.calls == (2 if mode == "general" and depth > 0 else 1)
    assert list(model.parameters()) == list(encoder.parameters())


def test_connected_order_resolves_whitney_pair_and_vanished_paths():
    model = UniversalLineAdapter(ContractEncoder(), 3)
    roots = [indexed(nx.path_graph(n)) for n in (1, 2, 3)]
    values = [model(graph, prepared(graph, 3)) for graph in roots]
    for value in values[1:]:
        torch.testing.assert_close(value[:-1], values[0][:-1])
    assert [value[-1].item() for value in values] == [1, 2, 3]
    triangle, claw = indexed(nx.complete_graph(3)), indexed(nx.star_graph(3))
    first, second = (model(graph, prepared(graph, 3)) for graph in (triangle, claw))
    torch.testing.assert_close(first[:-1], second[:-1])
    assert first[-1].item() == 3 and second[-1].item() == 4


@pytest.mark.parametrize(
    "graph",
    [nx.empty_graph(0), nx.empty_graph(2), nx.disjoint_union(nx.cycle_graph(3), nx.path_graph(2))],
)
def test_connected_mode_rejects_outside_domain(graph):
    root = indexed(graph)
    encoder = ContractEncoder()
    with pytest.raises(ValueError, match="nonempty connected"):
        UniversalLineAdapter(encoder, 1)(root, prepared(root, 1))
    assert encoder.calls == 0


def test_general_handles_disconnected_and_empty_roots():
    for graph in (
        nx.empty_graph(0),
        nx.empty_graph(3),
        nx.disjoint_union(nx.cycle_graph(3), nx.path_graph(2)),
    ):
        root = indexed(graph)
        encoder = ContractEncoder()
        root_backend, top = prepared(root, 0), prepared(root, 2)
        actual = UniversalLineAdapter(encoder, 2, "general")(root, top, root_backend)
        torch.testing.assert_close(actual, torch.cat((encoder(root_backend), encoder(top))))


@pytest.mark.parametrize("graph", [nx.empty_graph(0), nx.empty_graph(3), nx.path_graph(4)])
def test_root_mode_returns_one_native_embedding_with_unchanged_gradients(graph):
    root = indexed(graph)
    backend = prepared(root, 0)
    encoder = ContractEncoder(width=16)
    direct = deepcopy(encoder)
    model = UniversalLineAdapter(encoder, 0, "root")
    actual = model(root, backend)
    expected = direct(backend)
    assert actual.shape == (16,)
    assert encoder.calls == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weights = torch.arange(16, dtype=torch.float64)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    for parameter, reference in zip(model.parameters(), direct.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0)


def test_root_mode_requires_depth_zero_and_validates_provenance_before_encoding():
    encoder = ContractEncoder()
    root = indexed(nx.path_graph(4))
    with pytest.raises(ValueError, match="root mode requires depth zero"):
        UniversalLineAdapter(encoder, 1, "root")
    model = UniversalLineAdapter(encoder, 0, "root")
    backend = prepared(root, 0)
    for bad, message in (
        (replace(backend, depth=1), "line depth"),
        (replace(backend, root_digest="wrong"), "provenance"),
        (replace(backend, order=5), "order disagrees"),
    ):
        with pytest.raises(ValueError, match=message):
            model(root, bad)
    assert encoder.calls == 0


def test_separate_root_encoder_is_registered_and_receives_gradients():
    graph = indexed(nx.path_graph(4))
    root, top = prepared(graph, 0), prepared(graph, 1)
    root_encoder, top_encoder = ContractEncoder(3), ContractEncoder(5)
    model = UniversalLineAdapter(top_encoder, 1, "general", root_encoder=root_encoder)
    result = model(graph, top, root)
    assert result.shape == (8,)
    result.square().sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert len(list(model.parameters())) == 4


def test_relabelled_roots_with_matching_provenance_give_same_output():
    original = nx.path_graph(6)
    permutation = dict(zip(range(6), [2, 0, 5, 1, 4, 3], strict=True))
    first, second = indexed(original), indexed(nx.relabel_nodes(original, permutation))
    assert root_graph_digest(first) != root_graph_digest(second)
    model = UniversalLineAdapter(ContractEncoder(), 2, "general")
    torch.testing.assert_close(
        model(first, prepared(first, 2), prepared(first, 0)),
        model(second, prepared(second, 2), prepared(second, 0)),
    )


def test_provenance_and_order_failures_precede_neural_execution():
    root = indexed(nx.path_graph(4))
    top = prepared(root, 1)
    encoder = ContractEncoder()
    model = UniversalLineAdapter(encoder, 1)
    for wrong, message in (
        (replace(top, root_digest="wrong"), "provenance"),
        (replace(top, depth=0), "line depth"),
        (replace(top, order=100), "order disagrees"),
        (replace(top, order=True), "nonnegative integer"),
    ):
        with pytest.raises(ValueError, match=message):
            model(root, wrong)
    with pytest.raises(ValueError, match="root backend"):
        UniversalLineAdapter(encoder, 1, "general")(root, top)
    with pytest.raises(ValueError, match="line depth"):
        UniversalLineAdapter(encoder, 1, "general")(root, top, top)
    assert encoder.calls == 0


@pytest.mark.parametrize(
    "dtype, boundary",
    [(torch.bfloat16, 256), (torch.float16, 2048), (torch.float32, 2**24), (torch.float64, 2**53)],
)
def test_root_order_cast_exactness_guard(dtype, boundary):
    embedding = torch.ones(2, dtype=dtype, requires_grad=True)
    result = append_exact_root_order(embedding, boundary)
    assert int(result[-1].item()) == boundary
    result.sum().backward()
    torch.testing.assert_close(embedding.grad, torch.ones_like(embedding))
    with pytest.raises(ValueError, match="exact-integer range"):
        append_exact_root_order(embedding, boundary + 1)


def test_constructor_and_output_contracts():
    encoder = ContractEncoder()
    for kwargs in ({"depth": -1}, {"depth": True}, {"depth": 1, "mode": "top"}):
        with pytest.raises(ValueError):
            UniversalLineAdapter(encoder, **kwargs)
    with pytest.raises(ValueError, match="general mode"):
        UniversalLineAdapter(encoder, 1, root_encoder=ContractEncoder())
    with pytest.raises(ValueError, match="exactly once"):
        UniversalLineAdapter(encoder, 0, "general", root_encoder=ContractEncoder())
    with pytest.raises(ValueError, match="floating graph vector"):
        append_exact_root_order(torch.ones(2, 2), 3)


class PrimitiveEncoder(nn.Module):
    """Small differentiable matrix program exercising the real backend contract."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 4, dtype=torch.float64)

    def forward(self, backend):
        initial = backend.atomic_features(
            dtype=self.linear.weight.dtype, device=self.linear.weight.device
        )
        states = self.linear(initial)
        product = backend.matmul(states, backend.transpose(states))
        return backend.pair_pool(torch.tanh(states + 0.1 * product))


@pytest.mark.parametrize("mode", ["connected", "general"])
@pytest.mark.parametrize("depth", [0, 2])
def test_real_dense_orbital_factory_integration(mode, depth):
    pytest.importorskip("pynauty")
    graph = indexed(nx.cycle_graph(5))
    dense_top = build_line_backend(graph, depth=depth, kind="dense")
    orbital_top = build_line_backend(graph, depth=depth, kind="orbital")
    dense_root = build_line_backend(graph, depth=0, kind="dense")
    orbital_root = build_line_backend(graph, depth=0, kind="orbital")
    encoder = PrimitiveEncoder()
    dense_model = UniversalLineAdapter(encoder, depth, mode)
    orbital_model = UniversalLineAdapter(deepcopy(encoder), depth, mode)
    dense_value = dense_model(graph, dense_top, dense_root)
    orbital_value = orbital_model(graph, orbital_top, orbital_root)
    torch.testing.assert_close(dense_value, orbital_value, rtol=1e-10, atol=1e-10)
    dense_value.square().sum().backward()
    orbital_value.square().sum().backward()
    for dense_parameter, orbital_parameter in zip(
        dense_model.parameters(), orbital_model.parameters(), strict=True
    ):
        torch.testing.assert_close(
            dense_parameter.grad, orbital_parameter.grad, rtol=1e-10, atol=1e-10
        )
