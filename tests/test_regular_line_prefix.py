"""Independent enumeration oracles for the analytic regular-root r3 prefix."""

from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pytest

from ilg_tower.graphs import GraphResourceError, IndexedGraph
from ilg_tower.neural.regular_line_prefix import (
    _four_edge_pattern_counts,
    compile_regular_r3_prefix,
)


def _indexed(graph):
    graph = nx.convert_node_labels_to_integers(graph)
    edges = sorted(tuple(sorted(edge)) for edge in graph.edges)
    return IndexedGraph(len(graph), np.array(edges, dtype=np.int64).reshape(-1, 2))


def _pattern_oracle(graph):
    counts = dict.fromkeys(("path5", "extended_three_star", "cycle4", "paw", "star4"), 0)
    shapes = {
        (1, 1, 2, 2, 2): "path5",
        (1, 1, 1, 2, 3): "extended_three_star",
        (2, 2, 2, 2): "cycle4",
        (1, 2, 2, 3): "paw",
        (1, 1, 1, 1, 4): "star4",
    }
    for edges in combinations(graph.edges, 4):
        selected = nx.Graph(edges)
        if nx.is_connected(selected):
            shape = tuple(sorted(dict(selected.degree()).values()))
            if shape in shapes:
                counts[shapes[shape]] += 1
    counts["triangles"] = sum(nx.triangles(graph).values()) // 3
    return counts


def test_four_edge_counts_against_all_five_vertex_graphs():
    checked = 0
    for graph in nx.graph_atlas_g():
        if len(graph) > 5:
            continue
        adjacency = nx.to_numpy_array(graph, dtype=np.int64)
        assert _four_edge_pattern_counts(adjacency) == _pattern_oracle(graph)
        checked += 1
    assert checked == 53


def _prefix_oracle(root):
    graph = root
    for _ in range(3):
        graph = nx.line_graph(graph)
    graph = nx.convert_node_labels_to_integers(graph)
    n = len(graph)
    adjacency = nx.to_numpy_array(graph, dtype=np.int64)
    common = adjacency @ adjacency
    relations = np.where(adjacency, 1, 2)
    np.fill_diagonal(relations, 0)
    multiplicity = Counter()
    rows = {}
    for i in range(n):
        for j in range(n):
            key = int(relations[i, j]), int(common[i, j])
            multiplicity[key] += 1
            # Literal replacement enumeration, independent of the regular
            # degree/common-neighbor transition formulas in production.
            counts = tuple(
                int(np.count_nonzero((relations[i] == a) & (relations[:, j] == b)))
                for a in range(3)
                for b in range(3)
            )
            if key in rows:
                assert rows[key] == counts
            else:
                rows[key] = counts
    return n, multiplicity, rows


@pytest.mark.parametrize(
    "root",
    [
        nx.empty_graph(0),
        nx.empty_graph(5),
        nx.path_graph(2),
        nx.disjoint_union(nx.path_graph(2), nx.path_graph(2)),
        nx.cycle_graph(3),
        nx.cycle_graph(4),
        nx.cycle_graph(5),
        nx.complete_graph(4),
        nx.complete_graph(5),
        nx.complete_bipartite_graph(3, 3),
        nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(4)),
    ],
)
def test_prefix_matches_literal_pair_and_replacement_enumeration(root):
    plan = compile_regular_r3_prefix(_indexed(root))
    n, weights, rows = _prefix_oracle(root)
    assert plan.order == n
    assert sum(plan.initial_weights) == n * n
    assert {
        (c.atomic_relation, c.common_neighbors): c.multiplicity for c in plan.classes
    } == weights
    assert {
        (c.atomic_relation, c.common_neighbors): c.replacement_counts for c in plan.classes
    } == rows
    result = plan.to_dict()
    assert result["transpose"] == list(range(len(plan.classes)))
    assert result["source_diagonal"] == [0] * len(plan.classes)
    assert result["diagonal_classes"] == ([0] if n else [])
    assert result["metrics"]["top_pair_positions_enumerated"] == 0
    assert result["metrics"]["parent_pair_positions_enumerated"] == 0


def test_chords_are_not_excluded_from_chosen_pattern_counts():
    # Every permutation of K5 gives a path, counted modulo path reversal.
    counts = _four_edge_pattern_counts(nx.to_numpy_array(nx.complete_graph(5), dtype=np.int64))
    assert counts["path5"] == 60
    assert counts["star4"] == 5
    assert counts["cycle4"] == 15
    assert counts["paw"] == 60
    assert counts["extended_three_star"] == 60


def test_regular_relabelling_preserves_entire_structural_plan():
    graph = nx.cubical_graph()
    left = compile_regular_r3_prefix(_indexed(graph)).to_dict()
    relabeled = nx.relabel_nodes(graph, {v: 7 - v for v in graph})
    # Rebuild in a different insertion order, rather than preserving nx order.
    right_graph = nx.Graph()
    right_graph.add_nodes_from(sorted(relabeled))
    right_graph.add_edges_from(reversed(list(relabeled.edges)))
    right = compile_regular_r3_prefix(_indexed(right_graph)).to_dict()
    left["metrics"].pop("preparation_seconds")
    right["metrics"].pop("preparation_seconds")
    assert left == right


def test_large_top_plan_only_allocates_on_first_line(monkeypatch):
    import ilg_tower.neural.regular_line_prefix as module

    graph = nx.circulant_graph(31, list(range(1, 8)))
    root = _indexed(graph)
    allocated_shapes = []
    original_zeros = module.np.zeros

    def record_zeros(shape, *args, **kwargs):
        allocated_shapes.append(shape)
        return original_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(module.np, "zeros", record_zeros)
    plan = compile_regular_r3_prefix(root)
    assert plan.order == root.edge_count * 26 * 25 // 2
    assert plan.order > 70_000
    assert (root.edge_count, root.edge_count) in allocated_shapes
    assert (plan.order, plan.order) not in allocated_shapes
    assert sum(c.multiplicity for c in plan.classes) == plan.order**2
    assert len(plan.classes) <= 8
    assert all(sum(c.replacement_counts) == plan.order for c in plan.classes)
    assert plan.to_dict()["metrics"]["largest_dense_array_entries"] == root.edge_count**2


@pytest.mark.parametrize(
    "graph", [nx.path_graph(3), nx.disjoint_union(nx.path_graph(2), nx.empty_graph(1))]
)
def test_rejects_irregular_roots(graph):
    with pytest.raises(ValueError, match="regular"):
        compile_regular_r3_prefix(_indexed(graph))


def test_refuses_resource_limits_before_dense_allocation(monkeypatch):
    import ilg_tower.neural.regular_line_prefix as module

    root = _indexed(nx.complete_graph(4))

    def forbidden(*args, **kwargs):
        raise AssertionError("dense allocation occurred before refusal")

    monkeypatch.setattr(module.np, "zeros", forbidden)
    with pytest.raises(GraphResourceError, match="max_intermediate_order"):
        compile_regular_r3_prefix(root, max_intermediate_order=5)
    with pytest.raises(GraphResourceError, match="max_working_bytes"):
        compile_regular_r3_prefix(root, max_working_bytes=1)


def test_integer_overflow_guard_precedes_matrix_multiply():
    import ilg_tower.neural.regular_line_prefix as module

    with pytest.raises(GraphResourceError, match="int64"):
        module._check_resources(10_000, 1, 10_000, 10**12)


@pytest.mark.parametrize("key,value", [("max_intermediate_order", True), ("max_working_bytes", -1)])
def test_resource_parameter_validation(key, value):
    with pytest.raises(ValueError):
        compile_regular_r3_prefix(_indexed(nx.cycle_graph(3)), **{key: value})


def test_empty_top_requires_no_numpy_matrix_payload():
    plan = compile_regular_r3_prefix(_indexed(nx.path_graph(2)), max_working_bytes=0)
    assert plan.order == 0
    assert plan.classes == ()
    assert plan.estimated_peak_numpy_payload_bytes == 0
    assert plan.to_dict()["metrics"]["largest_dense_array_entries"] == 0


def test_rejects_nonindexed_input():
    with pytest.raises(TypeError, match="IndexedGraph"):
        compile_regular_r3_prefix(nx.cycle_graph(3))
