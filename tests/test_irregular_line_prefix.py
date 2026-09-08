"""Independent exact oracles for the degree-colored first-round compiler."""

from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pytest

from ilg_tower.graphs import GraphResourceError, IndexedGraph
from ilg_tower.neural.irregular_line_prefix import (
    _check_workspace,
    _disjoint_pattern_histograms,
    _EntryBudget,
    _prepare_host,
    compile_irregular_r3_prefix,
)


def _indexed(graph):
    graph = nx.convert_node_labels_to_integers(graph)
    edges = sorted(tuple(sorted(edge)) for edge in graph.edges)
    return IndexedGraph(len(graph), np.array(edges, dtype=np.int64).reshape(-1, 2))


def _chosen_four_edge_oracle(graph):
    """Enumerate selected K edges and perfect matchings of their line graph.

    This deliberately does not classify shapes or use any production pattern
    formula. K chords not among the four selected edges remain irrelevant.
    """
    histograms = tuple(Counter() for _ in range(4))
    degrees = dict(graph.degree())
    for chosen in combinations(graph.edges, 4):
        h = nx.Graph()
        h.add_nodes_from(range(4))
        for a, b in combinations(range(4), 2):
            if set(chosen[a]) & set(chosen[b]):
                h.add_edge(a, b)
        h_degrees = [degrees[u] + degrees[v] - 2 for u, v in chosen]
        for (a, b), (c, d) in combinations(h.edges, 2):
            if len({a, b, c, d}) != 4:
                continue
            cross = sum(h.has_edge(u, v) for u in (a, b) for v in (c, d))
            if cross:
                alpha = h_degrees[a] + h_degrees[b] - 2
                beta = h_degrees[c] + h_degrees[d] - 2
                histograms[cross - 1][alpha, beta] += 1
                histograms[cross - 1][beta, alpha] += 1
    return histograms


def test_colored_patterns_against_every_graph_with_at_most_five_vertices():
    checked = 0
    for graph in nx.graph_atlas_g():
        if len(graph) > 5:
            continue
        budget = _EntryBudget(2_000_000)
        host = _prepare_host(nx.to_numpy_array(graph, dtype=np.uint16), budget)
        actual = _disjoint_pattern_histograms(host, budget)
        assert actual == _chosen_four_edge_oracle(graph), graph.edges
        checked += 1
    assert checked == 53


@pytest.mark.parametrize("seed", range(8))
def test_colored_patterns_with_larger_degree_palettes(seed):
    graph = nx.gnp_random_graph(7, 0.3 + 0.05 * seed, seed=seed)
    budget = _EntryBudget(2_000_000)
    host = _prepare_host(nx.to_numpy_array(graph, dtype=np.uint16), budget)
    assert _disjoint_pattern_histograms(host, budget) == _chosen_four_edge_oracle(graph)


def _literal_prefix(root, *, replacement_rows=True):
    graph = root
    for _ in range(3):
        graph = nx.line_graph(graph)
    graph = nx.convert_node_labels_to_integers(graph)
    adjacency = nx.to_numpy_array(graph, dtype=np.int64)
    degrees = adjacency.sum(axis=1)
    common = adjacency @ adjacency
    relations = np.where(adjacency, 1, 2)
    np.fill_diagonal(relations, 0)
    multiplicities = Counter()
    rows = {}
    for i in range(len(graph)):
        for j in range(len(graph)):
            key = tuple(map(int, (relations[i, j], degrees[i], degrees[j], common[i, j])))
            multiplicities[key] += 1
            if replacement_rows and key not in rows:
                rows[key] = tuple(
                    int(np.count_nonzero((relations[i] == a) & (relations[:, j] == b)))
                    for a in range(3)
                    for b in range(3)
                )
    return len(graph), multiplicities, rows


@pytest.mark.parametrize(
    "root",
    [
        nx.empty_graph(0),
        nx.empty_graph(8),
        nx.path_graph(2),
        nx.path_graph(3),
        nx.path_graph(4),
        nx.path_graph(6),
        nx.star_graph(3),
        nx.star_graph(4),
        nx.star_graph(5),
        nx.Graph([(0, 1), (1, 2), (0, 2), (0, 3)]),
        nx.diamond_graph(),
        nx.house_graph(),
        nx.complete_graph(4),
        nx.disjoint_union(nx.Graph([(0, 1), (1, 2), (0, 2), (0, 3)]), nx.path_graph(4)),
        nx.disjoint_union(nx.cycle_graph(3), nx.empty_graph(5)),
    ],
)
def test_prefix_matches_literal_r3_pair_and_replacement_counts(root):
    plan = compile_irregular_r3_prefix(_indexed(root))
    n, multiplicities, rows = _literal_prefix(root)
    assert plan.order == n
    actual = {
        (c.atomic_relation, c.source_degree, c.target_degree, c.common_neighbors): c.multiplicity
        for c in plan.classes
    }
    assert actual == multiplicities
    for c in plan.classes:
        assert (
            c.replacement_counts
            == rows[c.atomic_relation, c.source_degree, c.target_degree, c.common_neighbors]
        )
    assert sum(plan.initial_weights) == n * n
    result = plan.to_dict()
    for i, c in enumerate(plan.classes):
        t = plan.classes[result["transpose"][i]]
        assert (c.source_degree, c.target_degree) == (t.target_degree, t.source_degree)
        assert plan.classes[result["source_diagonal"][i]].source_degree == c.source_degree
        assert plan.classes[result["target_diagonal"][i]].source_degree == c.target_degree
    assert result["metrics"]["top_pair_positions_enumerated"] == 0
    assert result["metrics"]["parent_pair_positions_enumerated"] == 0


def test_literal_r3_histograms_for_every_root_with_at_most_five_vertices():
    checked = 0
    for root in nx.graph_atlas_g():
        if len(root) > 5:
            continue
        plan = compile_irregular_r3_prefix(_indexed(root))
        n, counts, _ = _literal_prefix(root, replacement_rows=False)
        assert plan.order == n
        assert {
            (
                c.atomic_relation,
                c.source_degree,
                c.target_degree,
                c.common_neighbors,
            ): c.multiplicity
            for c in plan.classes
        } == counts
        checked += 1
    assert checked == 53


def test_relabeling_preserves_complete_structural_plan():
    root = nx.house_graph()
    transformed = nx.relabel_nodes(root, {i: len(root) - 1 - i for i in root})
    rebuilt = nx.Graph()
    rebuilt.add_nodes_from(sorted(transformed))
    rebuilt.add_edges_from(reversed(list(transformed.edges)))
    left = compile_irregular_r3_prefix(_indexed(root)).to_dict()
    right = compile_irregular_r3_prefix(_indexed(rebuilt)).to_dict()
    for result in (left, right):
        result["metrics"].pop("preparation_seconds")
    assert left == right


def test_huge_isolated_root_order_does_not_allocate_root_degree_vector(monkeypatch):
    def fail_degrees(self):
        raise AssertionError("root-sized degree vector must not be used")

    monkeypatch.setattr(IndexedGraph, "degrees", property(fail_degrees))
    small = _indexed(nx.Graph([(0, 1), (1, 2), (0, 2), (0, 3)]))
    huge = IndexedGraph(1_000_000, small.endpoints)
    left = compile_irregular_r3_prefix(small)
    right = compile_irregular_r3_prefix(huge)
    assert left.order == right.order
    assert left.initial_weights == right.initial_weights
    assert left.classes == right.classes
    assert (
        left.metrics["estimated_peak_numpy_payload_bytes"]
        == right.metrics["estimated_peak_numpy_payload_bytes"]
    )


def test_order_and_workspace_guards_precede_matrix_allocation(monkeypatch):
    import ilg_tower.neural.irregular_line_prefix as module

    root = _indexed(nx.house_graph())

    def fail_allocation(*args, **kwargs):
        raise AssertionError("large matrix allocation occurred before the guard")

    monkeypatch.setattr(module.np, "zeros", fail_allocation)
    with pytest.raises(GraphResourceError, match="max_intermediate_order"):
        compile_irregular_r3_prefix(root, max_intermediate_order=root.edge_count - 1)
    with pytest.raises(GraphResourceError, match="max_working_bytes"):
        compile_irregular_r3_prefix(root, max_working_bytes=1)


def test_histogram_guard():
    with pytest.raises(GraphResourceError, match="max_histogram_entries"):
        compile_irregular_r3_prefix(_indexed(nx.house_graph()), max_histogram_entries=1)


def test_group_guard_precedes_pattern_enumeration(monkeypatch):
    import ilg_tower.neural.irregular_line_prefix as module

    def fail_patterns(*args, **kwargs):
        raise AssertionError("pattern enumeration occurred before the group guard")

    monkeypatch.setattr(module, "_disjoint_pattern_histograms", fail_patterns)
    with pytest.raises(GraphResourceError, match="max_group_operations"):
        compile_irregular_r3_prefix(_indexed(nx.house_graph()), max_group_operations=1)


@pytest.mark.parametrize(
    "name",
    [
        "max_intermediate_order",
        "max_working_bytes",
        "max_histogram_entries",
        "max_group_operations",
    ],
)
@pytest.mark.parametrize("value", [-1, True, 2.5])
def test_invalid_resource_arguments(name, value):
    with pytest.raises(ValueError, match=name):
        compile_irregular_r3_prefix(_indexed(nx.empty_graph()), **{name: value})


def test_fixed_width_common_count_overflow_guard():
    with pytest.raises(GraphResourceError, match="uint16"):
        _check_workspace(65536, 1, 10**30)


def test_common_counts_above_uint8_and_large_python_multiplicities():
    # L(star_m) is K_m; its common counts exceed uint8 here. The final
    # carrier has millions of vertices, but is never constructed in this test.
    m = 260
    plan = compile_irregular_r3_prefix(_indexed(nx.star_graph(m)))
    order = m * (m - 1) * (m - 2) // 2
    degree = 4 * m - 10
    assert plan.order == order
    assert plan.initial_weights == (order, order * degree, order * (order - degree - 1))
    assert sum(c.multiplicity for c in plan.classes) == order**2
    assert max(c.multiplicity for c in plan.classes) > 2**32
    assert all(type(c.multiplicity) is int for c in plan.classes)


def test_only_occurring_classes_and_python_integer_counts():
    plan = compile_irregular_r3_prefix(_indexed(nx.house_graph()))
    assert len(plan.classes) > 3
    for c in plan.classes:
        assert type(c.multiplicity) is int and c.multiplicity > 0
        assert all(type(value) is int for value in c.replacement_counts)
        assert sum(c.replacement_counts) == plan.order
    assert plan.metrics["group_operations_upper_bound"] <= 50_000_000
    assert plan.metrics["histogram_entries_charged"] <= 2_000_000
