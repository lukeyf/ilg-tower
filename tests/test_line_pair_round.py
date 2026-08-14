from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ilg_tower.graphs import IndexedGraph, index_graph, line_graph_once
from ilg_tower.line_pair_round import (
    ATOMIC_DIAGONAL,
    ATOMIC_EDGE,
    ATOMIC_NONEDGE,
    LinePairRoundLimits,
    LinePairRoundResourceError,
    compare_line_pair_round_histograms,
    line_pair_round_histogram,
    line_point_orbits_from_automorphisms,
    load_line_pair_round_histogram,
    load_line_point_orbits,
    preflight_line_pair_round,
)


def _literal_first_round(root: IndexedGraph) -> np.ndarray:
    line = line_graph_once(root)
    order = line.order
    adjacency = np.zeros((order, order), dtype=np.uint8)
    if line.edge_count:
        adjacency[line.endpoints[:, 0], line.endpoints[:, 1]] = 1
        adjacency[line.endpoints[:, 1], line.endpoints[:, 0]] = 1
    degrees = adjacency.sum(axis=1, dtype=np.uint64)
    histogram: Counter[tuple[int, int, int, int]] = Counter()
    for left in range(order):
        for right in range(order):
            atomic = (
                ATOMIC_DIAGONAL
                if left == right
                else ATOMIC_EDGE
                if adjacency[left, right]
                else ATOMIC_NONEDGE
            )
            common = int(np.count_nonzero(adjacency[left] & adjacency[right]))
            histogram[(atomic, int(degrees[left]), int(degrees[right]), common)] += 1
    rows = [(*signature, multiplicity) for signature, multiplicity in sorted(histogram.items())]
    return np.asarray(rows, dtype="<u8").reshape((-1, 5))


def _literal_fwl_count_table(
    root: IndexedGraph,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    line = line_graph_once(root)
    order = line.order
    atomic = np.full((order, order), ATOMIC_NONEDGE, dtype=np.uint8)
    np.fill_diagonal(atomic, ATOMIC_DIAGONAL)
    if line.edge_count:
        atomic[line.endpoints[:, 0], line.endpoints[:, 1]] = ATOMIC_EDGE
        atomic[line.endpoints[:, 1], line.endpoints[:, 0]] = ATOMIC_EDGE
    degrees = np.count_nonzero(atomic == ATOMIC_EDGE, axis=1)
    reduced: list[tuple[int, ...]] = []
    count_tables: list[tuple[int, ...]] = []
    for left in range(order):
        for right in range(order):
            common = int(
                np.count_nonzero((atomic[left] == ATOMIC_EDGE) & (atomic[:, right] == ATOMIC_EDGE))
            )
            reduced.append(
                (int(atomic[left, right]), int(degrees[left]), int(degrees[right]), common)
            )
            table = np.zeros((3, 3), dtype=np.uint64)
            np.add.at(table, (atomic[:, right], atomic[left, :]), 1)
            count_tables.append(
                (int(atomic[left, right]), *(int(value) for value in table.ravel()))
            )
    return reduced, count_tables


def _cycle_permutation(order: int, shift: int = 1) -> np.ndarray:
    return (np.arange(order, dtype=np.int64) + shift) % order


def test_external_histogram_matches_literal_random_graphs(tmp_path: Path) -> None:
    rng = np.random.default_rng(20260814)
    limits = LinePairRoundLimits(
        memory_bytes=8 * 1024 * 1024,
        disk_bytes=32 * 1024 * 1024,
        sort_chunk_records=3,
        update_chunk_records=2,
        event_buffer_records=2,
        radix_bits=4,
    )
    for order in range(1, 10):
        for trial in range(10):
            root = index_graph(
                (
                    (left, right)
                    for left in range(order)
                    for right in range(left + 1, order)
                    if rng.random() < 0.38
                ),
                nodes=range(order),
            )
            actual = line_pair_round_histogram(
                root,
                limits=limits,
                work_directory=tmp_path / f"{order}-{trial}",
            )
            np.testing.assert_array_equal(actual.records, _literal_first_round(root))
            assert actual.route == "external"


def test_reduced_signature_is_bijective_with_literal_fwl_count_table() -> None:
    rng = np.random.default_rng(354)
    for order in range(1, 11):
        for _ in range(12):
            root = index_graph(
                (
                    (left, right)
                    for left in range(order)
                    for right in range(left + 1, order)
                    if rng.random() < 0.42
                ),
                nodes=range(order),
            )
            reduced, tables = _literal_fwl_count_table(root)
            assert all(
                (reduced[left] == reduced[right]) == (tables[left] == tables[right])
                for left in range(len(reduced))
                for right in range(len(reduced))
            )


@pytest.mark.parametrize(
    "edges",
    [
        [(0, 1), (1, 2), (2, 3), (3, 0)],
        [(left, right) for left in range(4) for right in range(left + 1, 4)],
        [(left, right) for left in range(5) for right in range(left + 1, 5)],
    ],
)
def test_external_cross_edge_multiplicities_match_literal(
    edges: list[tuple[int, int]],
    tmp_path: Path,
) -> None:
    root = index_graph(edges)
    actual = line_pair_round_histogram(
        root,
        limits=LinePairRoundLimits(
            memory_bytes=4 * 1024 * 1024,
            disk_bytes=8 * 1024 * 1024,
            sort_chunk_records=2,
            update_chunk_records=1,
            event_buffer_records=1,
            radix_bits=1,
        ),
        work_directory=tmp_path,
    )
    np.testing.assert_array_equal(actual.records, _literal_first_round(root))
    assert actual.cross_records > 0


def test_orbit_weighted_route_matches_literal_and_external(tmp_path: Path) -> None:
    root = index_graph(
        [(vertex, (vertex + 1) % 8) for vertex in range(8)],
        nodes=range(8),
    )
    orbits = line_point_orbits_from_automorphisms(
        root,
        [_cycle_permutation(8), (-np.arange(8, dtype=np.int64)) % 8],
    )
    assert orbits.orbit_count == 1

    limits = LinePairRoundLimits(
        memory_bytes=4 * 1024 * 1024,
        disk_bytes=8 * 1024 * 1024,
        sort_chunk_records=2,
        update_chunk_records=3,
        event_buffer_records=2,
    )
    orbit_histogram = line_pair_round_histogram(root, limits=limits, point_orbits=orbits)
    external_histogram = line_pair_round_histogram(
        root,
        limits=limits,
        work_directory=tmp_path,
    )

    np.testing.assert_array_equal(orbit_histogram.records, _literal_first_round(root))
    np.testing.assert_array_equal(orbit_histogram.records, external_histogram.records)
    assert orbit_histogram.route == "orbits"
    assert orbit_histogram.orbit_count == 1
    assert orbit_histogram.digest == external_histogram.digest


def test_identity_subgroup_is_an_exact_orbit_route() -> None:
    rng = np.random.default_rng(1729)
    for order in range(2, 9):
        root = index_graph(
            (
                (left, right)
                for left in range(order)
                for right in range(left + 1, order)
                if rng.random() < 0.45
            ),
            nodes=range(order),
        )
        orbits = line_point_orbits_from_automorphisms(root, [])
        actual = line_pair_round_histogram(
            root,
            point_orbits=orbits,
            limits=LinePairRoundLimits(
                memory_bytes=4 * 1024 * 1024,
                disk_bytes=4 * 1024 * 1024,
                update_chunk_records=2,
            ),
        )
        np.testing.assert_array_equal(actual.records, _literal_first_round(root))


def test_orbit_constructor_rejects_a_nonautomorphism() -> None:
    path = index_graph([(0, 1), (1, 2), (2, 3)])
    with pytest.raises(ValueError, match="does not preserve"):
        line_point_orbits_from_automorphisms(path, [np.asarray([1, 0, 2, 3])])


def test_preflight_has_fail_closed_memory_and_disk_limits() -> None:
    complete = index_graph((left, right) for left in range(8) for right in range(left + 1, 8))
    generous = preflight_line_pair_round(
        complete,
        limits=LinePairRoundLimits(
            memory_bytes=32 * 1024 * 1024,
            disk_bytes=32 * 1024 * 1024,
        ),
    )
    assert generous.cross_record_upper_bound == 28 * 36
    assert generous.estimated_peak_disk_bytes >= 16 * generous.cross_record_upper_bound
    with pytest.raises(LinePairRoundResourceError, match="memory budget"):
        preflight_line_pair_round(
            complete,
            limits=LinePairRoundLimits(memory_bytes=1, disk_bytes=32 * 1024 * 1024),
        )
    with pytest.raises(LinePairRoundResourceError, match="disk budget"):
        preflight_line_pair_round(
            complete,
            limits=LinePairRoundLimits(memory_bytes=32 * 1024 * 1024, disk_bytes=1),
        )


def test_artifact_round_trip_and_exact_comparison(tmp_path: Path) -> None:
    triangle = index_graph([(0, 1), (1, 2), (0, 2)])
    claw = index_graph([(0, 1), (0, 2), (0, 3)])
    path = index_graph([(0, 1), (1, 2), (2, 3)])
    limits = LinePairRoundLimits(
        memory_bytes=4 * 1024 * 1024,
        disk_bytes=4 * 1024 * 1024,
    )
    triangle_histogram = line_pair_round_histogram(triangle, limits=limits)
    claw_histogram = line_pair_round_histogram(claw, limits=limits)
    path_histogram = line_pair_round_histogram(path, limits=limits)

    artifact = triangle_histogram.save(tmp_path / "triangle-first-round.npz")
    loaded = load_line_pair_round_histogram(artifact)
    np.testing.assert_array_equal(loaded.records, triangle_histogram.records)
    assert loaded.digest == triangle_histogram.digest

    equal = compare_line_pair_round_histograms(triangle_histogram, claw_histogram)
    assert not equal.distinguished
    assert equal.left_digest == equal.right_digest
    different = compare_line_pair_round_histograms(triangle_histogram, path_histogram)
    assert different.distinguished
    assert different.reason == "different exact first-round histograms"
    assert different.first_difference is not None


def test_public_limits_reject_booleans_and_invalid_radix() -> None:
    with pytest.raises(ValueError, match="memory_bytes must be an integer"):
        LinePairRoundLimits(memory_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="radix_bits must be <= 8"):
        LinePairRoundLimits(radix_bits=9)


def test_orbit_route_refuses_before_exceeding_its_work_cap() -> None:
    root = index_graph(
        ((left, right) for left in range(5) for right in range(left + 1, 5)),
        nodes=range(5),
    )
    identity = np.arange(root.order)
    point_orbits = line_point_orbits_from_automorphisms(root, (identity,))
    expected = point_orbits.orbit_count * root.edge_count
    with pytest.raises(LinePairRoundResourceError, match="row evaluations"):
        preflight_line_pair_round(
            root,
            point_orbits=point_orbits,
            limits=LinePairRoundLimits(max_orbit_row_evaluations=expected - 1),
        )


def test_point_orbit_artifact_round_trip_and_tamper_refusal(tmp_path: Path) -> None:
    root = index_graph([(0, 1), (1, 2), (2, 0)])
    rotation = np.asarray([1, 2, 0])
    expected = line_point_orbits_from_automorphisms(root, (rotation,))
    path = expected.save(tmp_path / "point-orbits.npz")
    actual = load_line_point_orbits(path)
    assert actual.digest == expected.digest
    np.testing.assert_array_equal(actual.labels, expected.labels)
    np.testing.assert_array_equal(actual.representatives, expected.representatives)
    np.testing.assert_array_equal(actual.sizes, expected.sizes)

    with np.load(path, allow_pickle=False) as payload:
        fields = {name: np.array(payload[name], copy=True) for name in payload.files}
    fields["sizes"][0] += 1
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="sizes must sum"):
        load_line_point_orbits(path)
