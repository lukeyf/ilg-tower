from __future__ import annotations

import random
from itertools import product

import numpy as np
import pytest

import ilg_tower.exact as exact
from ilg_tower.graphs import IndexedGraph, index_graph, iterated_line_graph


def _random_graph(order: int, rng: random.Random) -> IndexedGraph:
    return index_graph(
        [
            (left, right)
            for left in range(order)
            for right in range(left + 1, order)
            if rng.random() < 0.45
        ],
        nodes=range(order),
    )


@pytest.mark.parametrize("arity", [2, 3, 4])
def test_shared_initialization_and_rounds_match_independent_scalar_backend(
    arity: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Small tiles exercise all chunk boundaries without large graph inputs.
    monkeypatch.setattr(exact, "_SHARED_TILE_BYTES", 256)
    rng = random.Random(17031 + arity)
    for orders in [(0, 0), (0, 3), (1, 1), (2, 4), (4, 2), (4, 4), (5, 5)]:
        for _ in range(3):
            graphs = [_random_graph(order, rng) for order in orders]
            reference, reference_count, reference_strides = exact._initial_colors(graphs, arity)
            shared, shared_count, shared_strides = exact._initial_colors_shared(graphs, arity)
            for _round in range(4):
                assert shared_count == reference_count
                for expected, actual in zip(reference, shared, strict=True):
                    np.testing.assert_array_equal(actual, expected)
                reference, reference_count, _ = exact._one_exact_round(
                    reference, reference_strides, orders, arity, reference_count,
                    max_signature_bytes=None,
                )
                shared, shared_count, _ = exact._one_shared_multiset_round(
                    shared, shared_strides, orders, arity, shared_count,
                    max_signature_bytes=None,
                )


@pytest.mark.parametrize("paper_k", [3, 4])
def test_shared_backend_preserves_isomorphic_relabelings(paper_k: int) -> None:
    graph = _random_graph(7, random.Random(100))
    permutation = [4, 2, 5, 0, 6, 1, 3]
    relabelled = index_graph(
        [(permutation[a], permutation[b]) for a, b in graph.iter_edges()],
        nodes=range(7),
    )
    result = exact.compare_paper_wl(
        graph, relabelled, paper_k=paper_k, refinement_backend="shared-multiset",
    )
    assert result.stable and not result.distinguished
    assert result.backend == "joint-exact-shared-multiset-fwl"
    assert result.arity == paper_k - 1
    assert all(row.pair_kernel == "shared-multiset" for row in result.round_trace[1:])


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_shared_line_endpoint_initialization_matches_explicit_line_graph(depth: int) -> None:
    roots = [_random_graph(5, random.Random(seed)) for seed in (42, 47)]
    limits = exact.ResourceLimits()
    tops = [exact._stream_line_top(root, depth, limits) for root in roots]
    explicit = [iterated_line_graph(root, depth)[-1].graph for root in roots]
    implicit_colors, implicit_count, strides = exact._initial_colors_shared(
        [top[0] for top in tops], 2, pair_vertex_endpoints=[top[1] for top in tops],
    )
    explicit_colors, explicit_count, _ = exact._initial_colors(explicit, 2)
    assert implicit_count == explicit_count
    for expected, actual in zip(explicit_colors, implicit_colors, strict=True):
        np.testing.assert_array_equal(actual, expected)
    orders = [graph.order for graph in explicit]
    implicit_next = exact._one_shared_multiset_round(
        implicit_colors, strides, orders, 2, implicit_count, max_signature_bytes=None,
    )
    explicit_next = exact._one_exact_round(
        explicit_colors, [None, None], orders, 2, explicit_count, max_signature_bytes=None,
    )
    assert implicit_next[1:] == explicit_next[1:]
    for expected, actual in zip(explicit_next[0], implicit_next[0], strict=True):
        np.testing.assert_array_equal(actual, expected)


def _literal_partition(matrices: list[np.ndarray], arity: int) -> list[int]:
    namespace: dict[tuple, int] = {}
    labels = []
    for matrix in matrices:
        order = round(matrix.size ** (1 / arity))
        colors = matrix.reshape((order,) * arity)
        for state in product(range(order), repeat=arity):
            messages = tuple(sorted(
                tuple(
                    int(colors[state[:coordinate] + (vertex,) + state[coordinate + 1:]])
                    for coordinate in range(arity)
                )
                for vertex in range(order)
            ))
            key = int(colors[state]), messages
            if key not in namespace:
                namespace[key] = len(namespace)
            labels.append(namespace[key])
    return labels


@pytest.mark.parametrize("arity", [2, 3])
def test_shared_overflow_fallback_retains_exact_joint_partition(arity: int) -> None:
    # These color names are deliberately large, so packing C**arity would overflow.
    palette = 2**40 + 3
    rng = np.random.default_rng(192 + arity)
    matrices = [rng.choice([0, 2**40, 2**40 + 2], size=2**arity).astype(np.uint64)
                for _ in range(2)]
    if arity == 2:
        matrices = [matrix.reshape(2, 2) for matrix in matrices]
    strides = [tuple(2 ** (arity - index - 1) for index in range(arity))] * 2
    result, _, _ = exact._one_shared_multiset_round(
        matrices, strides, [2, 2], arity, palette, max_signature_bytes=None,
    )
    labels = _literal_partition(matrices, arity)
    actual = np.concatenate([matrix.reshape(-1) for matrix in result]).tolist()
    assert len(set(zip(labels, actual, strict=True))) == len(set(labels)) == len(set(actual))


def test_shared_public_apis_forward_the_selected_backend() -> None:
    cycle = [(vertex, (vertex + 1) % 6) for vertex in range(6)]
    triangles = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    shared = dict(refinement_backend="shared-multiset")
    root = exact.compare_paper_wl(cycle, triangles, **shared)
    assert root.distinguished and root.first_separating_round == 1
    for actual in (
        exact.compare_ilg_wl(cycle, triangles, line_depth=1, **shared).comparison,
        exact.compare_ilg_endpoint(cycle, triangles, max_depth=1, **shared).top_comparison,
        exact.compare_ilg_tower(cycle, triangles, max_depth=1, **shared).levels[-1].comparison,
    ):
        assert actual is not None and actual.distinguished
        assert actual.backend == "joint-exact-shared-multiset-fwl"


def test_shared_empty_graphs_and_input_validation() -> None:
    for paper_k in (3, 4):
        result = exact.compare_paper_wl([], [], paper_k=paper_k,
                                      refinement_backend="shared-multiset")
        assert result.stable and not result.distinguished
        assert result.rounds_executed == 0
    with pytest.raises(ValueError, match="refinement_backend"):
        exact.compare_paper_wl([], [], refinement_backend="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="line-vertex endpoints require paper-3"):
        exact._initial_colors_shared([index_graph([])] * 2, 3,
                                     pair_vertex_endpoints=[None, None])


def test_shared_backend_enforces_signature_and_lookup_limits() -> None:
    graph = _random_graph(5, random.Random(172))
    with pytest.raises(exact.ResourceLimitError, match="signature"):
        exact.compare_paper_wl(
            graph, graph, refinement_backend="shared-multiset",
            limits=exact.ResourceLimits(max_signature_bytes=0),
        )
    with pytest.raises(exact.ResourceLimitError, match="color lookups"):
        exact.compare_paper_wl(
            graph, graph, refinement_backend="shared-multiset",
            limits=exact.ResourceLimits(max_color_lookups_per_round=0),
        )
