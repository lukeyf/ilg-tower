from __future__ import annotations

import numpy as np
import pytest

from ilg_tower.graphs import (
    CompactUpperGraph,
    GraphResourceError,
    IndexedGraph,
    LineGraphLimits,
    index_graph,
    iterated_line_graph,
    line_graph_once,
    line_graph_once_compact,
    preflight_compact_line_graph,
)


def test_index_graph_normalizes_labels_duplicates_and_isolates() -> None:
    graph = index_graph(
        [("b", "a"), ("a", "b"), ("b", "c")],
        nodes=["isolated", "a", "b", "c"],
    )

    assert graph.order == 4
    assert graph.edge_count == 2
    assert graph.degrees.tolist() == [0, 1, 2, 1]
    assert list(graph.iter_edges()) == [(1, 2), (2, 3)]
    assert not graph.endpoints.flags.writeable


def test_simple_graph_validation_rejects_loops_and_direct_duplicates() -> None:
    with pytest.raises(ValueError, match="loops"):
        index_graph([(0, 0)])
    with pytest.raises(ValueError, match="duplicate"):
        IndexedGraph(2, np.asarray([(0, 1), (0, 1)]))
    with pytest.raises(ValueError, match="u < v"):
        IndexedGraph(2, np.asarray([(1, 0)]))


@pytest.mark.parametrize("endpoints", [[[0.9, 1.9]], [[0.0, 1.0]], [["0", "1"]], [[False, True]]])
def test_indexed_graph_rejects_endpoint_coercion(endpoints) -> None:
    # In particular 0.9--1.9 must not silently turn into the edge 0--1.
    with pytest.raises(ValueError, match="integers"):
        IndexedGraph(3, endpoints)


def test_indexed_graph_rejects_unsigned_overflow_and_accepts_integer_storage() -> None:
    with pytest.raises(ValueError, match="fit in int64"):
        IndexedGraph(3, np.array([[0, 2**64 - 1]], dtype=np.uint64))
    for dtype in (np.int32, np.int64, np.uint64):
        graph = IndexedGraph(3, np.array([[1, 2], [0, 1]], dtype=dtype))
        assert graph.endpoints.dtype == np.int64
        assert list(graph.iter_edges()) == [(0, 1), (1, 2)]
        assert not graph.endpoints.flags.writeable
    # Arbitrary labels remain supported by the public indexing function.
    assert list(index_graph([(0.9, 1.9), (1.1, 2.1)]).iter_edges()) == [(0, 1), (2, 3)]


def test_endpoint_native_path_tower() -> None:
    path = index_graph([(0, 1), (1, 2), (2, 3)])
    levels = iterated_line_graph(path, 2)

    assert [level.graph.order for level in levels] == [4, 3, 2]
    assert [level.graph.edge_count for level in levels] == [3, 2, 1]
    assert levels[0].vertex_endpoints is None
    np.testing.assert_array_equal(levels[1].vertex_endpoints, path.endpoints)
    np.testing.assert_array_equal(levels[2].vertex_endpoints, levels[1].graph.endpoints)
    assert levels[1].vertex_endpoints is path.endpoints


def test_triangle_and_claw_have_the_same_first_line_graph() -> None:
    triangle = index_graph([(0, 1), (1, 2), (0, 2)])
    claw = index_graph([(0, 1), (0, 2), (0, 3)])

    triangle_line = line_graph_once(triangle)
    claw_line = line_graph_once(claw)

    assert triangle_line.order == claw_line.order == 3
    np.testing.assert_array_equal(triangle_line.endpoints, claw_line.endpoints)


def test_line_size_is_guarded_before_construction() -> None:
    complete_five = index_graph((left, right) for left in range(5) for right in range(left + 1, 5))
    # L(K5) has 10 vertices and 5 * C(4,2) = 30 edges.
    with pytest.raises(GraphResourceError, match="30 edges"):
        line_graph_once(
            complete_five,
            limits=LineGraphLimits(max_vertices=10, max_edges=29),
        )


def test_compact_line_graph_matches_indexed_graph_without_duplicate_storage() -> None:
    rng = np.random.default_rng(20260814)
    for order in range(2, 12):
        for _ in range(8):
            graph = index_graph(
                (
                    (left, right)
                    for left in range(order)
                    for right in range(left + 1, order)
                    if rng.random() < 0.4
                ),
                nodes=range(order),
            )
            ordinary = line_graph_once(
                graph,
                limits=LineGraphLimits(max_vertices=None, max_edges=None),
            )
            compact = line_graph_once_compact(
                graph,
                limits=LineGraphLimits(max_vertices=None, max_edges=None),
            )
            assert compact.order == ordinary.order
            assert compact.edge_count == ordinary.edge_count
            assert compact.payload_bytes <= ordinary.endpoints.nbytes + 8 * (ordinary.order + 1)
            assert list(compact.iter_edges()) == list(ordinary.iter_edges())
            np.testing.assert_array_equal(compact.degrees, ordinary.degrees)
            assert not compact.row_offsets.flags.writeable
            assert not compact.upper_neighbors.flags.writeable


def test_compact_line_preflight_and_peak_payload_gate_fail_closed() -> None:
    graph = index_graph((left, right) for left in range(5) for right in range(left + 1, 5))
    preflight = preflight_compact_line_graph(
        graph,
        limits=LineGraphLimits(max_vertices=10, max_edges=30),
    )
    assert (preflight.vertices, preflight.edges, preflight.index_bytes) == (10, 30, 4)
    assert preflight.retained_bytes == 11 * 8 + 30 * 4
    with pytest.raises(GraphResourceError, match="estimated peak payload"):
        line_graph_once_compact(
            graph,
            limits=LineGraphLimits(max_vertices=10, max_edges=30),
            max_estimated_peak_payload_bytes=preflight.estimated_peak_payload_bytes - 1,
        )


def test_compact_upper_graph_rejects_noncanonical_rows() -> None:
    offsets = np.asarray([0, 2, 2, 2], dtype="<u8")
    neighbors = np.asarray([2, 1], dtype="<u4")
    with pytest.raises(ValueError, match="strictly sorted"):
        CompactUpperGraph(3, offsets, neighbors)


def test_root_is_also_checked_against_tower_limits() -> None:
    graph = index_graph([(0, 1)], nodes=range(4))
    with pytest.raises(GraphResourceError, match="root graph"):
        iterated_line_graph(graph, 0, limits=LineGraphLimits(max_vertices=3))


def test_graph_public_counts_and_depths_require_integers() -> None:
    with pytest.raises(ValueError, match="order must be an integer"):
        IndexedGraph(2.0, np.empty((0, 2), dtype=np.int64))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="depth must be an integer"):
        iterated_line_graph(index_graph([]), 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_vertices must be an integer"):
        LineGraphLimits(max_vertices=True)


def test_endpoint_line_tower_matches_networkx_at_two_depths() -> None:
    nx = pytest.importorskip("networkx")
    rng = np.random.default_rng(20260812)

    for order in range(2, 10):
        for _ in range(12):
            edges = [
                (left, right)
                for left in range(order)
                for right in range(left + 1, order)
                if rng.random() < 0.35
            ]
            ours = index_graph(edges, nodes=range(order))
            current_nx = nx.Graph()
            current_nx.add_nodes_from(range(order))
            current_nx.add_edges_from(edges)

            for _depth in range(2):
                ours = line_graph_once(ours)
                current_nx = nx.line_graph(current_nx)
                assert ours.order == current_nx.number_of_nodes()
                assert ours.edge_count == current_nx.number_of_edges()
                ours_degrees = sorted(int(value) for value in ours.degrees)
                nx_degrees = sorted(degree for _, degree in current_nx.degree())
                assert ours_degrees == nx_degrees
