"""Independent paper-neighborhood and shared-weight execution checks."""

from copy import deepcopy
from dataclasses import asdict, replace

import networkx as nx
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import GraphResourceError, IndexedGraph  # noqa: E402
from ilg_tower.neural.backbones import PPGNPlusPlusEncoder  # noqa: E402
from ilg_tower.neural.cosparsify import (  # noqa: E402
    COSPARSE_LABEL,
    CoSpDenseBackend,
    CoSpPPGNPlusPlusEncoder,
    prepare_cosparsify_backend,
)
from ilg_tower.neural.matrix_backend import (  # noqa: E402
    DensePairBackend,
    MatrixBackendLimits,
    build_line_backend,
)


def _backend(graph, **kwargs):
    n = len(graph)
    codes = torch.full((n, n), 2, dtype=torch.long)
    codes.fill_diagonal_(0)
    for u, v in graph.edges:
        codes[u, v] = codes[v, u] = 1
    return DensePairBackend(codes, **kwargs)


def _graphs():
    bowtie = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)])
    joined = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
    joined.add_edge(2, 3)
    disconnected = nx.disjoint_union_all([bowtie, nx.path_graph(3), nx.empty_graph(2)])
    return [
        nx.empty_graph(0),
        nx.empty_graph(1),
        nx.path_graph(2),
        nx.path_graph(5),
        nx.star_graph(4),
        nx.cycle_graph(4),
        bowtie,
        joined,
        disconnected,
    ]


def _literal(graph, a, b):
    """Enumerate pivots directly, independently of the implemented block formula."""
    blocks = [set(block) for block in nx.biconnected_components(graph) if len(block) >= 3]
    components = {u: set(c) for c in nx.connected_components(graph) for u in c}
    rows = []
    for u in graph:
        row = []
        for v in graph:
            pivots = set()
            if v in components[u]:
                pivots = components[u] if u == v else {u, v}
                if u != v:
                    for block in blocks:
                        if u in block and v in block:
                            pivots = pivots | block
            value = a[u, v] * 0 + b[u, v] * 0
            for t in sorted(pivots):
                value = value + a[u, t] * b[t, v]
            row.append(value)
        rows.append(torch.stack(row))
    return torch.stack(rows) if rows else a * 0 + b * 0


@pytest.mark.parametrize("graph", _graphs())
def test_paper_product_and_input_gradients(graph):
    torch.manual_seed(12)
    plan = prepare_cosparsify_backend(_backend(graph))
    n = len(graph)
    a = torch.randn(n, n, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(n, n, 3, dtype=torch.float64, requires_grad=True)
    observed, expected = plan.matmul(a, b), _literal(graph, a, b)
    torch.testing.assert_close(observed, expected, atol=1e-12, rtol=1e-12)
    cotangent = torch.randn_like(observed)
    actual_grad = torch.autograd.grad((observed * cotangent).sum(), (a, b))
    expected_grad = torch.autograd.grad((expected * cotangent).sum(), (a, b))
    for actual, reference in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)


def test_both_endpoint_pivots_and_off_block_diagonal_pivots():
    plan = prepare_cosparsify_backend(_backend(nx.path_graph(3)))
    a = torch.zeros(3, 3, 1, dtype=torch.float64)
    b = torch.zeros_like(a)
    a[0, 0], b[0, 2] = 2, 3  # t=u
    a[0, 2], b[2, 2] = 5, 7  # t=v
    b[2, 0] = 11  # diagonal target uses the far vertex as pivot
    product = plan.matmul(a, b)
    assert product[0, 2].item() == 41
    assert product[0, 0].item() == 55


@pytest.mark.parametrize("depth", range(4))
@pytest.mark.parametrize("checkpoint", [False, True])
def test_single_block_same_weights_outputs_and_all_parameter_gradients(depth, checkpoint):
    torch.manual_seed(9)
    graph = IndexedGraph(4, np.asarray(list(nx.complete_graph(4).edges)))
    backend = build_line_backend(graph, depth=depth, kind="dense")
    plain = PPGNPlusPlusEncoder(3, 4, layers=2, checkpoint_layers=checkpoint).double()
    sparse = CoSpPPGNPlusPlusEncoder(3, 4, layers=2, checkpoint_layers=checkpoint).double()
    sparse.load_state_dict(plain.state_dict())
    assert prepare_cosparsify_backend(backend).full_product
    first, second = plain(backend), sparse(backend)
    assert torch.equal(first, second)
    first.square().sum().backward()
    second.square().sum().backward()
    for a, b in zip(plain.parameters(), sparse.parameters(), strict=True):
        assert torch.equal(a.grad, b.grad)


@pytest.mark.parametrize("normalization", ["none", "layernorm"])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_component_encoder_literal_reference_and_relabeling(normalization, checkpoint):
    graph = _graphs()[-1]
    torch.manual_seed(24)
    model = CoSpPPGNPlusPlusEncoder(
        4, 5, layers=2, normalization=normalization, checkpoint_layers=checkpoint
    ).double()
    reference = PPGNPlusPlusEncoder(
        4, 5, layers=2, normalization=normalization, checkpoint_layers=checkpoint
    ).double()
    reference.load_state_dict(model.state_dict())
    summaries = []
    for component in nx.connected_components(graph):
        child = nx.convert_node_labels_to_integers(graph.subgraph(sorted(component)))
        backend = _backend(child)
        backend.matmul = lambda a, b, child=child: _literal(child, a, b)
        summaries.append(reference(backend))
    expected = torch.stack(summaries).sum(0)
    actual = model(_backend(graph))
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
    expected.square().sum().backward()
    actual.square().sum().backward()
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-9, rtol=1e-10)
    permutation = np.random.default_rng(19).permutation(len(graph))
    moved = nx.relabel_nodes(graph, dict(enumerate(permutation)))
    torch.testing.assert_close(model(_backend(moved)), actual, atol=1e-11, rtol=1e-11)


def test_isolates_and_declared_empty_sum():
    model = CoSpPPGNPlusPlusEncoder(3, 4, layers=1).double()
    singleton = model(_backend(nx.empty_graph(1)))
    torch.testing.assert_close(model(_backend(nx.empty_graph(3))), 3 * singleton)
    empty = model(_backend(nx.empty_graph(0)))
    assert torch.equal(empty, torch.zeros(4, dtype=torch.float64))
    empty.sum().backward()
    assert all(torch.equal(p.grad, torch.zeros_like(p)) for p in model.parameters())


def test_resource_limits_provenance_and_unsupported_backend():
    tiny_cpu = MatrixBackendLimits(max_cpu_plan_bytes=1)
    with pytest.raises(GraphResourceError, match="CPU plan"):
        prepare_cosparsify_backend(_backend(nx.path_graph(3), limits=tiny_cpu))
    limits = MatrixBackendLimits(preferred_device_bytes=2000, hard_device_bytes=2000)
    backend = _backend(nx.path_graph(4), limits=limits, depth=2, root_digest="test")
    plan = prepare_cosparsify_backend(backend)
    assert plan.depth == 2 and plan.root_digest == "test"
    values = torch.ones(4, 4, 2, dtype=torch.float64)
    backend.matmul(values, values)  # Ordinary dense product fits this guard.
    with pytest.raises(GraphResourceError, match="CoSp product"):
        plan.matmul(values, values)
    assert (
        plan.memory_estimate(2, 1)["product_workspace_estimate_bytes"]
        > (backend.memory_estimate(2, 1)["product_workspace_estimate_bytes"])
    )
    with pytest.raises(TypeError, match="DensePairBackend"):
        CoSpPPGNPlusPlusEncoder()(object())
    with pytest.raises(TypeError, match="plain DensePairBackend"):
        CoSpDenseBackend(plan)


def test_topology_matches_independent_tarjan_on_seeded_graphs():
    for seed in range(20):
        graph = nx.gnp_random_graph(12, (seed % 5) / 10, seed=seed)
        plan = prepare_cosparsify_backend(_backend(graph))
        expected = {frozenset(b) for b in nx.biconnected_components(graph) if len(b) >= 3}
        assert {frozenset(b) for b in plan.blocks} == expected
        assert {frozenset(c) for c in plan.components} == {
            frozenset(c) for c in nx.connected_components(graph)
        }


def test_component_preparation_counts_retained_parent_and_child_workspace(monkeypatch):
    from ilg_tower.neural import cosparsify

    original = cosparsify._topology
    prepared_orders = []

    def recording_topology(codes):
        prepared_orders.append(len(codes))
        return original(codes)

    monkeypatch.setattr(cosparsify, "_topology", recording_topology)
    graph = nx.disjoint_union(nx.path_graph(9), nx.empty_graph(1))
    limits = MatrixBackendLimits(max_cpu_plan_bytes=11_400)
    with pytest.raises(GraphResourceError, match="component plans"):
        prepare_cosparsify_backend(_backend(graph, limits=limits))
    assert prepared_orders == [10]  # Refusal precedes the child's topology allocation.


def test_toy_training_cost_and_checkpoint_registration(tmp_path, monkeypatch):
    from experiments._provenance import atomic_write_json, source_manifest
    from experiments.brec.common import BREC_ARTIFACT_SHA256
    from experiments.neural import audit_trained_pair as audit
    from experiments.neural.benchmark_backbones import benchmark_cell
    from experiments.neural.train_brec import BrecTrainingConfig, make_model, train_cell

    config = BrecTrainingConfig(
        backbone="cospppgnpp",
        backend="dense",
        device="cpu",
        dtype="float64",
        layers=1,
        hidden_dim=3,
        output_dim=4,
        relabelings=2,
        epochs=1,
        batch_graphs=2,
        depth=1,
    )
    with pytest.raises(ValueError, match="requires backend='dense'"):
        replace(config, backend="orbital")
    torch.manual_seed(11)
    plain = make_model(replace(config, backbone="ppgnpp"))
    torch.manual_seed(11)
    sparse = make_model(config)
    assert all(torch.equal(v, sparse.state_dict()[k]) for k, v in plain.state_dict().items())
    graphs = [
        IndexedGraph(4, np.asarray(list(g.edges))) for g in (nx.path_graph(4), nx.star_graph(3))
    ]
    record = train_cell(
        *graphs,
        pair_index=0,
        config=config,
        cache_dir=tmp_path / "plans",
        checkpoint_path=tmp_path / "toy.pt",
    )
    assert record["status"] == "completed", record.get("error")
    assert record["backbone_label"] == COSPARSE_LABEL
    saved = torch.load(tmp_path / "toy.pt", weights_only=True)
    assert "src/ilg_tower/neural/cosparsify.py" in saved["source_manifest"]["files"]
    cost = benchmark_cell(*graphs, config=config, cache_dir=tmp_path / "plans", warmup=0, repeats=1)
    assert cost["status"] == "completed", cost.get("error")
    assert cost["config"] == asdict(config)
    assert cost["backbone_label"] == COSPARSE_LABEL
    architecture = [*audit.ARCHITECTURE_SOURCES, "src/ilg_tower/neural/cosparsify.py"]
    record.update(
        dataset_sha256=BREC_ARTIFACT_SHA256,
        source_manifest=source_manifest(
            ["experiments/neural/train_brec.py", *architecture], root=audit.ROOT
        ),
    )
    atomic_write_json(tmp_path / "toy.json", record)
    atomic_write_json(
        tmp_path / "ledger.json",
        {
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "pairs": [{"index": 0, "status": "exact_minimum", "minimum_depth": 0}],
        },
    )
    monkeypatch.setattr(
        audit, "load_brec_artifact", lambda _: [(nx.path_graph(4), nx.star_graph(3))]
    )
    replay = audit.audit_trained_pair(tmp_path / "toy.json", ledger_path=tmp_path / "ledger.json")
    assert replay["status"] == "completed"
    assert replay["trained_weights_reused"] and replay["retraining_steps"] == 0
    assert "src/ilg_tower/neural/cosparsify.py" in replay["source_manifest"]["files"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available on this host")
def test_cuda_multiblock_disconnected_output_and_all_parameter_gradients():
    torch.manual_seed(217)
    cpu = CoSpPPGNPlusPlusEncoder(
        4, 5, layers=2, normalization="layernorm", checkpoint_layers=True
    ).double()
    gpu = deepcopy(cpu).cuda()
    backend = _backend(_graphs()[-1])  # Bowtie, path and isolates exercise the sparse path.
    first, second = cpu(backend), gpu(backend)
    torch.testing.assert_close(first, second.cpu(), atol=1e-9, rtol=1e-9)
    first.square().sum().backward()
    second.square().sum().backward()
    for a, b in zip(cpu.parameters(), gpu.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad.cpu(), atol=1e-8, rtol=1e-8)
