"""Exact tile queries checked with literal NetworkX line graphs."""

# ruff: noqa: E402 -- torch is an optional transitive dependency.

from dataclasses import replace

import networkx as nx
import numpy as np
import pytest

pytest.importorskip("torch")

from ilg_tower.graphs import GraphResourceError, IndexedGraph
from ilg_tower.neural import regular_second_tiles as implementation
from ilg_tower.neural.regular_second_tiles import prepare_regular_second_tiles


def _root(graph):
    return IndexedGraph(len(graph), sorted(tuple(sorted(edge)) for edge in graph.edges()))


def _literal(root):
    """No production query, matrix constructor, or refinement implementation."""
    graph = nx.Graph()
    graph.add_nodes_from(range(root.order))
    graph.add_edges_from(root.iter_edges())
    labels = {frozenset(edge): i for i, edge in enumerate(root.iter_edges())}
    first = nx.line_graph(graph)
    first = nx.relabel_nodes(first, {edge: labels[frozenset(edge)] for edge in first})
    top = nx.line_graph(nx.line_graph(first))
    items = []
    for vertex in top:
        e, f = map(set, vertex)
        center = next(iter(e & f))
        items.append(((center, *sorted((e | f) - {center})), vertex))
    items.sort()
    wedges = np.array([wedge for wedge, _ in items], dtype=np.int64).reshape(-1, 3)
    a = nx.to_numpy_array(top, nodelist=[vertex for _, vertex in items], dtype=np.int64)
    common = a @ a
    colors = common.astype(np.uint8) + 3
    degree = next(iter(dict(first.degree()).values())) if len(first) else 0
    colors[a != 0] = 1 + (common[a != 0] == 2 * degree - 3)
    np.fill_diagonal(colors, 0)
    return wedges, colors


ROOTS = [
    IndexedGraph(0, []),
    IndexedGraph(5, []),
    _root(nx.disjoint_union_all([nx.path_graph(2)] * 3)),
    _root(nx.cycle_graph(3)),
    _root(nx.cycle_graph(5)),
    _root(nx.cycle_graph(6)),
    _root(nx.complete_graph(4)),
    _root(nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))),
    _root(nx.complete_bipartite_graph(3, 3)),
    _root(nx.random_regular_graph(3, 8, seed=47)),
]


@pytest.mark.parametrize("root", ROOTS)
def test_all_small_histograms_and_predecessors_match_independent_literal(root):
    query = prepare_regular_second_tiles(root)
    wedges, colors = _literal(root)
    assert query.order == len(wedges)
    assert np.array_equal(query.vertex_wedges(np.arange(query.order)), wedges)
    actual = query.evaluate_cartesian(wedges, wedges)
    assert actual.predecessor.dtype == np.uint8
    assert actual.histogram.dtype == np.int64
    assert np.array_equal(actual.predecessor, colors)
    for i in range(query.order):
        for j in range(query.order):
            expected = np.bincount(colors[i].astype(np.int64) * 8 + colors[:, j], minlength=64)
            assert np.array_equal(actual.histogram[i, j].ravel(), expected)
    for absent in set(range(8)) - set(query.prefix_class_slots):
        assert not actual.histogram[..., absent, :].any()
        assert not actual.histogram[..., :, absent].any()


def test_aligned_queries_support_arm_swaps_duplicates_and_noncontiguous_unsigned_arrays():
    query = prepare_regular_second_tiles(_root(nx.complete_bipartite_graph(3, 3)))
    ids = np.array([2, 17, 3, 17, 41, 8], dtype=np.uint64)
    first = query.vertex_wedges(ids)
    second = query.vertex_wedges(ids[::-1])
    expected = query.evaluate_pairs(first, second)
    assert np.array_equal(expected.predecessor, expected.predecessor[::-1])
    # Transposing targets transposes the histogram, but need not preserve it.
    assert np.array_equal(expected.histogram, expected.histogram[::-1].swapaxes(-1, -2))
    padded_first = np.zeros((len(first), 6), dtype=np.uint16)
    padded_second = padded_first.copy()
    padded_first[:, ::2], padded_second[:, ::2] = first[:, [0, 2, 1]], second[:, [0, 2, 1]]
    actual = query.evaluate_pairs(padded_first[:, ::2], padded_second[:, ::2])
    assert np.array_equal(actual.predecessor, expected.predecessor)
    assert np.array_equal(actual.histogram, expected.histogram)


def test_root_relabeling_preserves_every_requested_histogram():
    root = ROOTS[-1]
    permutation = np.random.default_rng(818).permutation(root.order)
    other = IndexedGraph(
        root.order,
        sorted(
            tuple(sorted((int(permutation[a]), int(permutation[b])))) for a, b in root.iter_edges()
        ),
    )
    query, renamed = prepare_regular_second_tiles(root), prepare_regular_second_tiles(other)
    lookup = {edge: i for i, edge in enumerate(other.iter_edges())}
    mapping = np.array(
        [
            lookup[tuple(sorted((int(permutation[a]), int(permutation[b]))))]
            for a, b in root.iter_edges()
        ]
    )
    wedges = query.vertex_wedges(np.arange(query.order))
    indices = np.random.default_rng(55).integers(query.order, size=(2, 128))
    first, second = wedges[indices[0]], wedges[indices[1]]
    a, b = (
        query.evaluate_pairs(first, second),
        renamed.evaluate_pairs(mapping[first], mapping[second]),
    )
    assert np.array_equal(a.predecessor, b.predecessor)
    assert np.array_equal(a.histogram, b.histogram)


def test_fixed_slots_keep_absent_colors_and_map_the_actual_prefix():
    query = prepare_regular_second_tiles(_root(nx.cycle_graph(3)))
    assert query.prefix_class_slots == (0, 2)
    for slot, item in zip(query.prefix_class_slots, query.prefix.classes, strict=True):
        assert query.first_colors[slot] == (item.atomic_relation, item.common_neighbors)
    wedges = query.vertex_wedges(np.arange(3))
    value = query.evaluate_cartesian(wedges, wedges)
    assert value.histogram.shape == (3, 3, 8, 8)
    assert not value.histogram[..., [1, 3, 4, 5, 6, 7], :].any()


@pytest.mark.parametrize("root", [IndexedGraph(10**8, []), ROOTS[2]])
def test_empty_carriers_need_no_matrix_payload_and_support_zero_budgets(root):
    query = prepare_regular_second_tiles(root, max_working_bytes=0, max_tile_pairs=0)
    empty = np.empty((0, 3), dtype=np.int64)
    assert query.order == query.resident_numpy_bytes == 0
    assert query.prefix_class_slots == ()
    assert query.vertex_wedges(np.empty(0, dtype=np.int64)).shape == (0, 3)
    assert query.evaluate_pairs(empty, empty).histogram.shape == (0, 8, 8)
    assert query.evaluate_cartesian(empty, empty).histogram.shape == (0, 0, 8, 8)


def test_empty_cartesian_side_preserves_shape():
    query = prepare_regular_second_tiles(ROOTS[6])
    some = query.vertex_wedges(np.arange(3))
    empty = np.empty((0, 3), dtype=np.int64)
    assert query.evaluate_cartesian(some, empty).histogram.shape == (3, 0, 8, 8)
    assert query.evaluate_cartesian(empty, some).predecessor.shape == (0, 3)


def test_pair_count_refusal_precedes_validation_expansion_and_query(monkeypatch):
    query = prepare_regular_second_tiles(ROOTS[6], max_tile_pairs=8)
    targets = np.full((3, 3), -1, dtype=np.int64)

    def forbidden(*args, **kwargs):
        pytest.fail("resource guard must run before expanded arrays or query work")

    monkeypatch.setattr(implementation.np, "repeat", forbidden)
    monkeypatch.setattr(implementation, "_disjoint_histograms", forbidden)
    monkeypatch.setattr(implementation, "_second_histogram", forbidden)
    with pytest.raises(GraphResourceError, match="max_tile_pairs"):
        query.evaluate_cartesian(targets, targets)
    with pytest.raises(GraphResourceError, match="max_tile_pairs"):
        query.evaluate_pairs(np.tile(targets, (3, 1)), np.tile(targets, (3, 1)))


def test_query_payload_boundary_and_vertex_resource_bounds():
    query = prepare_regular_second_tiles(ROOTS[6])
    first = query.vertex_wedges(np.array([1, 3, 18]))
    bound = query.query_payload_bound(3, 6)
    exact = replace(query, max_working_bytes=bound)
    assert exact.evaluate_pairs(first, first).histogram.shape == (3, 8, 8)
    with pytest.raises(GraphResourceError, match="max_working_bytes"):
        replace(query, max_working_bytes=bound - 1).evaluate_pairs(first, first)
    with pytest.raises(GraphResourceError, match="max_tile_pairs"):
        replace(query, max_tile_pairs=2).vertex_wedges(np.arange(3))
    with pytest.raises(GraphResourceError, match="max_working_bytes"):
        replace(query, max_working_bytes=query.resident_numpy_bytes).vertex_wedges(np.arange(1))


@pytest.mark.parametrize("limit", [{"max_intermediate_order": 5}, {"max_working_bytes": 1}])
def test_preparation_limits_precede_prefix_and_matrix_allocation(limit, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("preparation guard must precede either matrix compiler")

    monkeypatch.setattr(implementation, "compile_regular_r3_prefix", forbidden)
    monkeypatch.setattr(implementation, "_first_line_matrices", forbidden)
    with pytest.raises(GraphResourceError):
        prepare_regular_second_tiles(ROOTS[6], **limit)


def test_int64_safety_guard_precedes_preparation(monkeypatch):
    root = _root(nx.complete_graph(112))

    def forbidden(*args, **kwargs):
        pytest.fail("arithmetic guard must precede matrix preparation")

    monkeypatch.setattr(implementation, "compile_regular_r3_prefix", forbidden)
    with pytest.raises(GraphResourceError, match="int64"):
        prepare_regular_second_tiles(root, max_intermediate_order=10000, max_working_bytes=10**12)


@pytest.mark.parametrize("name", ["max_intermediate_order", "max_working_bytes", "max_tile_pairs"])
@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_resource_limits_are_nonnegative_python_integers(name, value):
    with pytest.raises(ValueError, match=name):
        prepare_regular_second_tiles(ROOTS[6], **{name: value})


@pytest.mark.parametrize(
    "value,error",
    [
        (np.array([[0, 0, 1]]), "distinct"),
        (np.array([[-1, 1, 2]]), "outside"),
        (np.array([[0, 1, 999]], dtype=np.uint64), "outside"),
        (np.array([[0, 1, 2**64 - 1]], dtype=np.uint64), "outside"),
        (np.array([[0, 1, 4]]), "neighbors"),
    ],
)
def test_invalid_wedges_are_refused(value, error):
    query = prepare_regular_second_tiles(_root(nx.cycle_graph(5)))
    with pytest.raises(ValueError, match=error):
        query.evaluate_pairs(value, value)


@pytest.mark.parametrize("value", [[], np.empty((0, 3), dtype=float), np.zeros((2, 3), dtype=bool)])
def test_input_arrays_require_integer_numpy_storage(value):
    query = prepare_regular_second_tiles(ROOTS[6])
    with pytest.raises(TypeError):
        query.evaluate_pairs(value, value)


def test_invalid_shapes_lengths_indices_and_roots():
    query = prepare_regular_second_tiles(ROOTS[6])
    with pytest.raises(ValueError, match="shape"):
        query.evaluate_pairs(np.zeros(3, dtype=int), np.zeros(3, dtype=int))
    with pytest.raises(ValueError, match="same length"):
        query.evaluate_pairs(np.zeros((2, 3), dtype=int), np.zeros((1, 3), dtype=int))
    with pytest.raises(ValueError, match="shape"):
        query.vertex_wedges(np.zeros((1, 1), dtype=int))
    for value in (-1, query.order, 2**64 - 1):
        with pytest.raises(ValueError, match="outside"):
            query.vertex_wedges(np.array([value], dtype=np.int64 if value < 0 else np.uint64))
    with pytest.raises(ValueError, match="regular"):
        prepare_regular_second_tiles(IndexedGraph(10**8, [(0, 1)]))
    with pytest.raises(TypeError, match="IndexedGraph"):
        prepare_regular_second_tiles(nx.complete_graph(4))
    empty = prepare_regular_second_tiles(ROOTS[0])
    with pytest.raises(ValueError, match="empty top carrier"):
        empty.evaluate_pairs(np.array([[0, 1, 2]]), np.array([[0, 1, 2]]))


def test_prepared_storage_contains_only_host_arrays_and_is_readonly():
    root = _root(nx.complete_graph(12))
    query = prepare_regular_second_tiles(root)
    assert query.order > query.prefix.first_line_order**2
    for array in (query.adjacency, query.common, query.neighbors, query.arm_row_starts):
        assert array.size <= root.edge_count**2
        assert not array.flags.writeable
    indices = np.array([0, query.order // 2, query.order - 1])
    wedges = query.vertex_wedges(indices)
    assert query.evaluate_pairs(wedges, wedges[::-1]).histogram.shape == (3, 8, 8)
