from __future__ import annotations

import random

import pytest

from ilg_tower.graphs import IndexedGraph, index_graph, line_graph_once


def _networkx_line_graph_in_endpoint_order(
    nx: object,
    graph: object,
    parent: IndexedGraph,
) -> object:
    """Relabel NetworkX line vertices by the matching parent-edge row."""

    edge_to_line_vertex = {
        frozenset((left, right)): edge_index
        for edge_index, (left, right) in enumerate(parent.iter_edges())
    }
    line_graph = nx.line_graph(graph)  # type: ignore[attr-defined]
    nx_edge_nodes = {frozenset(edge_node) for edge_node in line_graph.nodes}
    assert nx_edge_nodes == set(edge_to_line_vertex)

    mapping = {
        edge_node: edge_to_line_vertex[frozenset(edge_node)] for edge_node in line_graph.nodes
    }
    return nx.relabel_nodes(line_graph, mapping, copy=True)  # type: ignore[attr-defined]


def _normalized_edges(graph: object) -> set[tuple[int, int]]:
    return {
        (min(int(left), int(right)), max(int(left), int(right)))
        for left, right in graph.edges  # type: ignore[attr-defined]
    }


def test_line_tower_matches_networkx_exact_adjacency_under_endpoint_mapping() -> None:
    nx = pytest.importorskip("networkx")
    rng = random.Random(20260812)

    for order in range(2, 10):
        for _case in range(12):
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
                next_nx = _networkx_line_graph_in_endpoint_order(nx, current_nx, ours)
                ours = line_graph_once(ours)

                assert set(next_nx.nodes) == set(range(ours.order))
                assert _normalized_edges(next_nx) == set(ours.iter_edges())

                current_nx = next_nx
