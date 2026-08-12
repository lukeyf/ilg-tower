from __future__ import annotations

import random
from collections.abc import Hashable, Sequence
from itertools import product

import numpy as np
import pytest

from ilg_tower.exact import _initial_colors, _one_exact_round
from ilg_tower.graphs import IndexedGraph, index_graph, iterated_line_graph

TupleState = tuple[int, ...]


def _state_spaces(graphs: Sequence[IndexedGraph], arity: int) -> list[list[TupleState]]:
    return [list(product(range(graph.order), repeat=arity)) for graph in graphs]


def _assign_joint_colors(
    signatures_by_graph: Sequence[Sequence[Hashable]],
) -> list[list[int]]:
    """Assign literal signature classes in one namespace for both graphs."""

    palette: dict[Hashable, int] = {}
    colors_by_graph: list[list[int]] = []
    for signatures in signatures_by_graph:
        graph_colors: list[int] = []
        for signature in signatures:
            if signature not in palette:
                palette[signature] = len(palette)
            graph_colors.append(palette[signature])
        colors_by_graph.append(graph_colors)
    return colors_by_graph


def _literal_atomic_colors(
    graphs: Sequence[IndexedGraph],
    state_spaces: Sequence[Sequence[TupleState]],
) -> list[list[int]]:
    signatures_by_graph: list[list[Hashable]] = []
    for graph, states in zip(graphs, state_spaces, strict=True):
        edges = set(graph.iter_edges())
        graph_signatures: list[Hashable] = []
        for state in states:
            relations: list[str] = []
            for left_coordinate in range(len(state)):
                for right_coordinate in range(left_coordinate + 1, len(state)):
                    left = state[left_coordinate]
                    right = state[right_coordinate]
                    if left == right:
                        relations.append("equal")
                    elif (min(left, right), max(left, right)) in edges:
                        relations.append("edge")
                    else:
                        relations.append("nonedge")
            graph_signatures.append(tuple(relations))
        signatures_by_graph.append(graph_signatures)
    return _assign_joint_colors(signatures_by_graph)


def _literal_fwl_round(
    graphs: Sequence[IndexedGraph],
    state_spaces: Sequence[Sequence[TupleState]],
    colors_by_graph: Sequence[Sequence[int]],
) -> list[list[int]]:
    signatures_by_graph: list[list[Hashable]] = []
    for graph, states, colors in zip(
        graphs,
        state_spaces,
        colors_by_graph,
        strict=True,
    ):
        color_of = dict(zip(states, colors, strict=True))
        graph_signatures: list[Hashable] = []
        for state in states:
            messages: list[tuple[int, ...]] = []
            for replacement in range(graph.order):
                message = tuple(
                    color_of[state[:coordinate] + (replacement,) + state[coordinate + 1 :]]
                    for coordinate in range(len(state))
                )
                messages.append(message)
            graph_signatures.append((color_of[state], tuple(sorted(messages))))
        signatures_by_graph.append(graph_signatures)
    return _assign_joint_colors(signatures_by_graph)


def _assert_same_joint_partition(
    literal: Sequence[Sequence[int]],
    implementation: Sequence[np.ndarray],
) -> None:
    """Compare one partition across both graphs, allowing color relabeling."""

    literal_labels = [color for graph_colors in literal for color in graph_colors]
    implementation_labels = [
        int(color) for graph_colors in implementation for color in graph_colors.reshape(-1)
    ]
    assert len(literal_labels) == len(implementation_labels)

    literal_to_implementation: dict[int, int] = {}
    implementation_to_literal: dict[int, int] = {}
    for literal_color, implementation_color in zip(
        literal_labels,
        implementation_labels,
        strict=True,
    ):
        if literal_color in literal_to_implementation:
            assert literal_to_implementation[literal_color] == implementation_color
        else:
            literal_to_implementation[literal_color] = implementation_color

        if implementation_color in implementation_to_literal:
            assert implementation_to_literal[implementation_color] == literal_color
        else:
            implementation_to_literal[implementation_color] = literal_color


def _assert_generic_rounds_match_literal_oracle(
    graphs: Sequence[IndexedGraph],
    *,
    paper_k: int,
    rounds: int,
) -> None:
    arity = paper_k - 1
    state_spaces = _state_spaces(graphs, arity)
    literal = _literal_atomic_colors(graphs, state_spaces)
    implementation, color_count, strides = _initial_colors(graphs, arity)

    _assert_same_joint_partition(literal, implementation)
    assert color_count == len({color for graph_colors in literal for color in graph_colors})

    for _round in range(1, rounds + 1):
        literal = _literal_fwl_round(graphs, state_spaces, literal)
        implementation, color_count, _signature_bytes = _one_exact_round(
            implementation,
            strides,
            tuple(graph.order for graph in graphs),
            arity,
            color_count,
            max_signature_bytes=None,
        )

        _assert_same_joint_partition(literal, implementation)
        assert color_count == len({color for graph_colors in literal for color in graph_colors})


def _random_graph(order: int, rng: random.Random) -> IndexedGraph:
    probability = rng.uniform(0.15, 0.85)
    edges = [
        (left, right)
        for left in range(order)
        for right in range(left + 1, order)
        if rng.random() < probability
    ]
    return index_graph(edges, nodes=range(order))


@pytest.mark.parametrize("paper_k", [4, 5])
def test_generic_fwl_round_partitions_match_literal_oracle_on_random_graph_pairs(
    paper_k: int,
) -> None:
    rng = random.Random(20260812 + paper_k)
    order_pairs = [(1, 3), (2, 4), (3, 3), (4, 2), (4, 4)]

    for left_order, right_order in order_pairs:
        for _case in range(3):
            graphs = (
                _random_graph(left_order, rng),
                _random_graph(right_order, rng),
            )
            _assert_generic_rounds_match_literal_oracle(graphs, paper_k=paper_k, rounds=2)


@pytest.mark.parametrize("paper_k", [4, 5])
def test_generic_fwl_oracle_checks_one_joint_two_graph_color_namespace(paper_k: int) -> None:
    graph = index_graph(
        [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)],
        nodes=range(5),
    )

    # Comparing the combined partition makes this fail if either side is
    # refined in a separate namespace, even though its within-graph partition
    # would still look correct.
    _assert_generic_rounds_match_literal_oracle((graph, graph), paper_k=paper_k, rounds=3)


@pytest.mark.parametrize(("paper_k", "line_depth"), [(4, 1), (5, 1), (4, 2), (5, 2)])
def test_generic_fwl_round_partitions_match_literal_oracle_on_positive_line_carriers(
    paper_k: int,
    line_depth: int,
) -> None:
    cycle_five = index_graph(
        [(vertex, (vertex + 1) % 5) for vertex in range(5)],
        nodes=range(5),
    )
    path_six = index_graph(
        [(vertex, vertex + 1) for vertex in range(5)],
        nodes=range(6),
    )
    carriers = (
        iterated_line_graph(cycle_five, line_depth)[-1].graph,
        iterated_line_graph(path_six, line_depth)[-1].graph,
    )

    _assert_generic_rounds_match_literal_oracle(carriers, paper_k=paper_k, rounds=2)
