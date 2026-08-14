from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from ilg_tower.graphs import IndexedGraph, index_graph, line_graph_once
from ilg_tower.line_pair_round import (
    ATOMIC_DIAGONAL,
    ATOMIC_EDGE,
    ATOMIC_NONEDGE,
    line_point_orbits_from_automorphisms,
)
from ilg_tower.line_pair_second_round import (
    PUBLIC_MOMENT_MODULI,
    LinePairSecondRoundResourceError,
    SecondRoundMomentResult,
    SparseSecondRoundLimits,
    preflight_sparse_second_round,
    second_signature_fingerprint,
    sparse_second_round_moments,
    sparse_second_round_signature,
)


def _literal_second_signatures(root: IndexedGraph) -> list[object]:
    line = line_graph_once(root)
    order = line.order
    adjacency = np.zeros((order, order), dtype=np.uint8)
    if line.edge_count:
        adjacency[line.endpoints[:, 0], line.endpoints[:, 1]] = 1
        adjacency[line.endpoints[:, 1], line.endpoints[:, 0]] = 1
    degrees = adjacency.sum(axis=1, dtype=np.uint64)

    first: list[list[tuple[int, int, int, int]]] = []
    for left in range(order):
        row: list[tuple[int, int, int, int]] = []
        for right in range(order):
            atomic = (
                ATOMIC_DIAGONAL
                if left == right
                else ATOMIC_EDGE
                if adjacency[left, right]
                else ATOMIC_NONEDGE
            )
            common = int(np.count_nonzero(adjacency[left] & adjacency[right]))
            row.append((atomic, int(degrees[left]), int(degrees[right]), common))
        first.append(row)

    result: list[object] = []
    for left in range(order):
        for right in range(order):
            messages = Counter(
                (first[middle][right], first[left][middle]) for middle in range(order)
            )
            result.append((first[left][right], tuple(sorted(messages.items()))))
    return result


def _literal_moments(
    signatures: list[object],
    *,
    moment_orders: tuple[int, ...],
    moduli: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    values: list[tuple[int, ...]] = []
    for channel, modulus in enumerate(moduli):
        row = []
        for order in moment_orders:
            row.append(
                sum(
                    pow(
                        second_signature_fingerprint(
                            signature,  # type: ignore[arg-type]
                            modulus=modulus,
                            channel=channel,
                        ),
                        order,
                        modulus,
                    )
                    for signature in signatures
                )
                % modulus
            )
        values.append(tuple(row))
    return tuple(values)


@pytest.mark.parametrize("seed", range(8))
def test_sparse_identity_matches_full_literal_second_round(seed: int) -> None:
    rng = np.random.default_rng(20_260_814 + seed)
    for root_order in range(2, 8):
        root = index_graph(
            (
                (left, right)
                for left in range(root_order)
                for right in range(left + 1, root_order)
                if rng.random() < 0.42
            ),
            nodes=range(root_order),
        )
        literal = _literal_second_signatures(root)
        actual = [
            sparse_second_round_signature(root, left, right)
            for left in range(root.edge_count)
            for right in range(root.edge_count)
        ]
        assert actual == literal


@pytest.mark.parametrize("seed", range(6))
def test_nested_moment_schedule_matches_random_full_literal_oracle(seed: int) -> None:
    rng = np.random.default_rng(354_000 + seed)
    root_order = 5 + seed % 3
    root = index_graph(
        (
            (left, right)
            for left in range(root_order)
            for right in range(left + 1, root_order)
            if rng.random() < 0.48
        ),
        nodes=range(root_order),
    )
    point_orbits = line_point_orbits_from_automorphisms(root, [])
    moment_orders = (1, 3)
    moduli = PUBLIC_MOMENT_MODULI[:1]
    actual = sparse_second_round_moments(
        root,
        point_orbits,
        moment_orders=moment_orders,
        moduli=moduli,
    )
    expected = _literal_moments(
        _literal_second_signatures(root),
        moment_orders=moment_orders,
        moduli=moduli,
    )
    assert actual.values == expected


def test_point_orbit_weighted_moments_match_all_literal_rows() -> None:
    root = index_graph(
        [(vertex, (vertex + 1) % 7) for vertex in range(7)],
        nodes=range(7),
    )
    point_orbits = line_point_orbits_from_automorphisms(
        root,
        [(np.arange(7, dtype=np.int64) + 1) % 7],
    )
    assert point_orbits.orbit_count == 1
    moment_orders = (1, 2, 4)
    moduli = PUBLIC_MOMENT_MODULI[:2]
    actual = sparse_second_round_moments(
        root,
        point_orbits,
        moment_orders=moment_orders,
        moduli=moduli,
    )
    expected = _literal_moments(
        _literal_second_signatures(root),
        moment_orders=moment_orders,
        moduli=moduli,
    )
    assert actual.values == expected


def test_moment_mismatch_is_a_literal_histogram_mismatch() -> None:
    path = index_graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    star = index_graph([(0, 1), (0, 2), (0, 3), (0, 4)])
    path_orbits = line_point_orbits_from_automorphisms(path, [])
    star_orbits = line_point_orbits_from_automorphisms(star, [])
    left = sparse_second_round_moments(path, path_orbits)
    right = sparse_second_round_moments(star, star_orbits)
    assert left.distinguished_from(right)
    assert Counter(_literal_second_signatures(path)) != Counter(_literal_second_signatures(star))


def test_equal_moments_are_explicitly_only_a_coarsening() -> None:
    value = SecondRoundMomentResult(
        line_vertices=3,
        point_orbits=2,
        moment_orders=(1,),
        moduli=(5,),
        values=((0,),),
    )
    assert not value.distinguished_from(value)
    with pytest.raises(ValueError, match="configurations differ"):
        value.distinguished_from(
            SecondRoundMomentResult(
                line_vertices=3,
                point_orbits=2,
                moment_orders=(2,),
                moduli=(5,),
                values=((0,),),
            )
        )


def test_preflight_counts_match_brute_force_line_distances() -> None:
    root = index_graph(
        [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4)],
        nodes=range(5),
    )
    point_orbits = line_point_orbits_from_automorphisms(root, [])
    line = line_graph_once(root)
    adjacency = [set() for _ in range(line.order)]
    for left, right in line.iter_edges():
        adjacency[left].add(right)
        adjacency[right].add(left)

    def ball(start: int, radius: int) -> set[int]:
        reached = {start}
        frontier = {start}
        for _ in range(radius):
            frontier = {target for source in frontier for target in adjacency[source]} - reached
            reached.update(frontier)
        return reached

    balls_two = [ball(vertex, 2) for vertex in range(line.order)]
    balls_four = [ball(vertex, 4) for vertex in range(line.order)]
    expected_nested = sum(
        len(balls_two[middle]) for left in range(line.order) for middle in balls_two[left]
    )
    plan = preflight_sparse_second_round(
        root,
        point_orbits,
        limits=SparseSecondRoundLimits(
            workers=2,
            moduli=PUBLIC_MOMENT_MODULI[:1],
        ),
    )
    assert plan.representative_row_states == line.order**2
    assert plan.representative_deviation_entries == sum(map(len, balls_two))
    assert plan.weighted_deviation_entries == sum(map(len, balls_two))
    assert plan.nested_deviation_updates == expected_nested
    assert plan.weighted_nested_deviation_updates == expected_nested
    assert plan.radius_four_target_evaluations == sum(map(len, balls_four))
    assert plan.weighted_radius_four_targets == sum(map(len, balls_four))
    assert plan.naive_key_spill_bytes == line.order**2 * 32
    assert plan.bounded_output_bytes == 4 * 8
    assert plan.estimated_peak_payload_bytes < 512 * 1024 * 1024
    assert plan.projected_native_seconds() > 0


def test_preflight_fails_before_exceeding_declared_work_or_memory() -> None:
    root = index_graph([(0, 1), (1, 2), (2, 3)])
    point_orbits = line_point_orbits_from_automorphisms(root, [])
    with pytest.raises(LinePairSecondRoundResourceError, match="representative-row states"):
        preflight_sparse_second_round(
            root,
            point_orbits,
            limits=SparseSecondRoundLimits(max_representative_row_states=1),
        )
    with pytest.raises(LinePairSecondRoundResourceError, match="numeric payload"):
        preflight_sparse_second_round(
            root,
            point_orbits,
            limits=SparseSecondRoundLimits(memory_bytes=1),
        )
