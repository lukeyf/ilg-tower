from __future__ import annotations

import importlib.util

import networkx as nx
import numpy as np
import pytest

from ilg_tower.graphs import IndexedGraph, index_graph, line_graph_once
from ilg_tower.line_hom_column import (
    LineHomColumnLimits,
    LineHomColumnResourceError,
    evaluate_line_hom_columns,
    preflight_line_hom_columns,
)
from ilg_tower.line_pair_round import line_point_orbits_from_automorphisms


def _indexed(graph: nx.Graph) -> IndexedGraph:
    return index_graph(graph.edges(), nodes=sorted(graph.nodes()))


def _dense_q4_circuit(predecessor: IndexedGraph, modulus: int) -> int:
    """Independent dense realization of the pinned Q4 matrix circuit."""

    line = line_graph_once(predecessor)
    order = line.order
    adjacency = np.zeros((order, order), dtype=np.uint64)
    if line.edge_count:
        left = line.endpoints[:, 0]
        right = line.endpoints[:, 1]
        adjacency[left, right] = 1
        adjacency[right, left] = 1

    modulus_word = np.uint64(modulus)

    def multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return (left @ right) % modulus_word

    kernel_two = multiply(adjacency, adjacency)
    kernel_four = multiply(kernel_two, kernel_two)
    kernel_six = multiply(kernel_four, kernel_two)
    kernel = (kernel_two * kernel_six) % modulus_word
    kernel = (kernel * kernel_six) % modulus_word
    factor_two = multiply(kernel_two, kernel)
    factor_six = multiply(kernel_six, kernel)
    summands = (factor_two * factor_six) % modulus_word
    summands = (summands * factor_six) % modulus_word
    summands = (summands * np.diag(kernel_six)[None, :]) % modulus_word
    return int(np.sum(summands, dtype=np.uint64) % modulus_word)


def _relaxed_limits(**changes: int) -> LineHomColumnLimits:
    values = {
        "max_q_matvecs": 1_000_000,
        "max_scanned_edge_records": 1_000_000_000,
        "max_edge_column_updates": 1_000_000_000,
        "max_estimated_peak_payload_bytes": 2 * 1024**3,
        "max_rss_bytes": 4 * 1024**3,
        "rss_headroom_bytes": 64 * 1024**2,
    }
    values.update(changes)
    return LineHomColumnLimits(**values)


def test_column_stream_matches_dense_q4_circuit_on_tiny_predecessors() -> None:
    modulus = 101
    hosts = [nx.empty_graph(1), nx.path_graph(2), nx.path_graph(4), nx.cycle_graph(4)]
    hosts.extend(nx.gnp_random_graph(6, 0.35, seed=seed) for seed in range(4))
    for ordinal, host in enumerate(hosts):
        predecessor = _indexed(host)
        orbits = line_point_orbits_from_automorphisms(predecessor, ())
        batch_size = (1, 4, 8, 16)[ordinal % 4]
        observed = evaluate_line_hom_columns(
            predecessor,
            orbits,
            modulus=modulus,
            batch_size=batch_size,
            limits=_relaxed_limits(),
        )
        assert observed.value == _dense_q4_circuit(predecessor, modulus)
        assert observed.scalar_equivalent_q_matvecs == 10 * orbits.orbit_count
        assert observed.q_block_matvecs == 10 * (
            (orbits.orbit_count + batch_size - 1) // batch_size
        )


def test_subgroup_orbit_weighting_and_worker_batch_parity() -> None:
    predecessor = _indexed(nx.cycle_graph(6))
    rotation = np.asarray([1, 2, 3, 4, 5, 0], dtype=np.int64)
    orbits = line_point_orbits_from_automorphisms(predecessor, (rotation,))
    assert orbits.orbit_count == 1
    assert tuple(int(value) for value in orbits.sizes) == (6,)
    expected = _dense_q4_circuit(predecessor, 101)

    baseline = None
    for batch_size in (1, 4, 8, 16):
        for workers in (1, 2, 4):
            result = evaluate_line_hom_columns(
                predecessor,
                orbits,
                modulus=101,
                workers=workers,
                batch_size=batch_size,
                limits=_relaxed_limits(),
            )
            assert result.value == expected
            record = (
                result.value,
                result.contribution_sha256,
                result.representative_contributions.tobytes(),
            )
            baseline = record if baseline is None else baseline
            assert record == baseline


def test_multiple_blocks_have_exact_one_two_four_worker_parity() -> None:
    predecessor = _indexed(nx.path_graph(12))
    reflection = np.arange(11, -1, -1, dtype=np.int64)
    orbits = line_point_orbits_from_automorphisms(predecessor, (reflection,))
    assert orbits.orbit_count == 6
    records = []
    for workers in (1, 2, 4):
        result = evaluate_line_hom_columns(
            predecessor,
            orbits,
            modulus=101,
            workers=workers,
            batch_size=4,
            limits=_relaxed_limits(),
        )
        assert result.column_batches == 2
        records.append(
            (
                result.value,
                result.contribution_sha256,
                result.representative_contributions.tobytes(),
            )
        )
    assert records[0] == records[1] == records[2]


@pytest.mark.skipif(importlib.util.find_spec("scipy") is None, reason="scipy is optional")
def test_scipy_integer_csr_matches_numpy_for_partial_column_blocks() -> None:
    predecessor = _indexed(nx.complete_bipartite_graph(2, 3))
    orbits = line_point_orbits_from_automorphisms(predecessor, ())
    numpy_result = evaluate_line_hom_columns(
        predecessor,
        orbits,
        modulus=65_537,
        backend="numpy",
        workers=2,
        batch_size=4,
        limits=_relaxed_limits(),
    )
    scipy_result = evaluate_line_hom_columns(
        predecessor,
        orbits,
        modulus=65_537,
        backend="scipy",
        workers=2,
        batch_size=4,
        limits=_relaxed_limits(),
    )
    assert scipy_result.value == numpy_result.value
    assert scipy_result.contribution_sha256 == numpy_result.contribution_sha256
    np.testing.assert_array_equal(
        scipy_result.representative_contributions,
        numpy_result.representative_contributions,
    )


def test_preflight_counts_block_scans_and_refuses_arithmetic_work() -> None:
    predecessor = _indexed(nx.path_graph(4))
    orbits = line_point_orbits_from_automorphisms(predecessor, ())
    plan = preflight_line_hom_columns(
        predecessor,
        orbits,
        modulus=101,
        batch_size=4,
        limits=_relaxed_limits(max_edge_column_updates=125),
    )
    assert plan.point_orbits == 3
    assert plan.column_batches == 1
    assert plan.q_block_matvecs == 10
    assert plan.scalar_equivalent_q_matvecs == 30
    assert plan.full_edge_scans == 14
    assert plan.scanned_edge_records == 42
    assert plan.edge_column_updates == 126
    assert not plan.admitted
    assert "126 edge-column updates exceed the cap 125" in plan.rejection_reasons
    with pytest.raises(LineHomColumnResourceError, match="edge-column updates"):
        evaluate_line_hom_columns(
            predecessor,
            orbits,
            modulus=101,
            batch_size=4,
            limits=_relaxed_limits(max_edge_column_updates=125),
        )


def test_problem_binding_prime_and_schedule_are_strict() -> None:
    predecessor = _indexed(nx.path_graph(4))
    orbits = line_point_orbits_from_automorphisms(predecessor, ())
    other = _indexed(nx.cycle_graph(4))
    with pytest.raises(ValueError, match="different predecessor"):
        preflight_line_hom_columns(other, orbits, modulus=101)
    with pytest.raises(ValueError, match="prime"):
        preflight_line_hom_columns(predecessor, orbits, modulus=100)
    with pytest.raises(ValueError, match="uint32"):
        preflight_line_hom_columns(predecessor, orbits, modulus=4_294_967_311)
    with pytest.raises(ValueError, match="batch_size"):
        preflight_line_hom_columns(predecessor, orbits, modulus=101, batch_size=2)
    with pytest.raises(ValueError, match="workers"):
        preflight_line_hom_columns(predecessor, orbits, modulus=101, workers=3)


def test_one_column_block_calls_q_exactly_ten_times(monkeypatch: pytest.MonkeyPatch) -> None:
    import ilg_tower.line_hom_column as column

    predecessor = _indexed(nx.path_graph(5))
    orbits = line_point_orbits_from_automorphisms(predecessor, ())
    calls = 0
    original = column._NumpyOperators.q_matvec

    def counted(self: object, vector: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original(self, vector)  # type: ignore[arg-type]

    monkeypatch.setattr(column._NumpyOperators, "q_matvec", counted)
    result = evaluate_line_hom_columns(
        predecessor,
        orbits,
        modulus=101,
        batch_size=4,
        limits=_relaxed_limits(),
    )
    assert orbits.orbit_count == 4
    assert result.column_batches == 1
    assert calls == 10
