from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from ilg_tower.graphs import IndexedGraph, index_graph, line_graph_once
from ilg_tower.line_hom_column import LineHomColumnLimits, evaluate_line_hom_columns
from ilg_tower.line_hom_local import (
    LineBallLimits,
    evaluate_line_hom_columns_local,
    preflight_line_radius_six_balls,
)
from ilg_tower.line_pair_round import line_point_orbits_from_automorphisms


def _indexed(graph: nx.Graph) -> IndexedGraph:
    return index_graph(graph.edges(), nodes=sorted(graph.nodes()))


def _global_limits() -> LineHomColumnLimits:
    return LineHomColumnLimits(
        max_q_matvecs=1_000_000,
        max_scanned_edge_records=1_000_000_000,
        max_edge_column_updates=1_000_000_000,
        max_estimated_peak_payload_bytes=2 * 1024**3,
        max_rss_bytes=4 * 1024**3,
    )


def _ball_limits(**changes: int) -> LineBallLimits:
    values = {
        "max_incidence_entries_visited": 1_000_000_000,
        "max_estimated_peak_payload_bytes": 2 * 1024**3,
        "max_rss_bytes": 4 * 1024**3,
    }
    values.update(changes)
    return LineBallLimits(**values)


def test_radius_six_profile_matches_explicit_line_graph_distances() -> None:
    predecessor = _indexed(nx.barbell_graph(4, 2))
    orbits = line_point_orbits_from_automorphisms(predecessor, ())
    profile = preflight_line_radius_six_balls(
        predecessor,
        orbits,
        local_ball_vertex_cap=10_000,
        limits=_ball_limits(),
    )
    line = line_graph_once(predecessor)
    explicit = nx.Graph()
    explicit.add_nodes_from(range(line.order))
    explicit.add_edges_from(line.iter_edges())
    expected = []
    for representative in orbits.representatives:
        distances = nx.single_source_shortest_path_length(
            explicit,
            int(representative),
            cutoff=6,
        )
        expected.append(len(distances))
    np.testing.assert_array_equal(profile.size_lower_bounds, expected)
    assert not np.any(profile.censored)
    assert profile.radius == 6
    assert profile.fallback_orbits == 0
    assert profile.recommended_backend == "radius-six-local"


def test_local_radius_six_evaluator_matches_batched_global_on_random_graphs() -> None:
    hosts = [nx.path_graph(5), nx.cycle_graph(5)]
    hosts.extend(nx.gnp_random_graph(7, 0.4, seed=seed) for seed in range(4))
    for host in hosts:
        predecessor = _indexed(host)
        orbits = line_point_orbits_from_automorphisms(predecessor, ())
        profile = preflight_line_radius_six_balls(
            predecessor,
            orbits,
            local_ball_vertex_cap=10_000,
            limits=_ball_limits(),
        )
        local = evaluate_line_hom_columns_local(
            predecessor,
            orbits,
            profile,
            modulus=101,
            max_rss_bytes=4 * 1024**3,
        )
        global_result = evaluate_line_hom_columns(
            predecessor,
            orbits,
            modulus=101,
            batch_size=8,
            limits=_global_limits(),
        )
        assert local.value == global_result.value
        assert local.contribution_sha256 == global_result.contribution_sha256
        np.testing.assert_array_equal(
            local.representative_contributions,
            global_result.representative_contributions,
        )


def test_local_subgroup_weighting_has_deterministic_worker_parity() -> None:
    predecessor = _indexed(nx.path_graph(10))
    reflection = np.arange(9, -1, -1, dtype=np.int64)
    orbits = line_point_orbits_from_automorphisms(predecessor, (reflection,))
    assert orbits.orbit_count == 5
    profile = preflight_line_radius_six_balls(
        predecessor,
        orbits,
        local_ball_vertex_cap=100,
        limits=_ball_limits(),
    )
    records = []
    for workers in (1, 2, 4):
        result = evaluate_line_hom_columns_local(
            predecessor,
            orbits,
            profile,
            modulus=65_537,
            workers=workers,
            max_rss_bytes=4 * 1024**3,
        )
        records.append(
            (
                result.value,
                result.contribution_sha256,
                result.representative_contributions.tobytes(),
            )
        )
    assert records[0] == records[1] == records[2]


def test_ball_profile_exposes_switching_and_work_gates() -> None:
    predecessor = _indexed(nx.path_graph(8))
    orbits = line_point_orbits_from_automorphisms(predecessor, ())
    profile = preflight_line_radius_six_balls(
        predecessor,
        orbits,
        local_ball_vertex_cap=1,
        limits=_ball_limits(),
    )
    assert profile.local_orbits == 0
    assert profile.fallback_orbits == orbits.orbit_count
    assert profile.recommended_backend == "batched-global"
    assert np.all(profile.censored)
    assert np.all(profile.size_lower_bounds == 2)
    with pytest.raises(RuntimeError, match="exceed the local cap"):
        evaluate_line_hom_columns_local(
            predecessor,
            orbits,
            profile,
            modulus=101,
            max_rss_bytes=4 * 1024**3,
        )
    with pytest.raises(RuntimeError, match="incidence visits"):
        preflight_line_radius_six_balls(
            predecessor,
            orbits,
            limits=_ball_limits(max_incidence_entries_visited=1),
        )


def test_ball_profile_is_bound_to_the_exact_graph_and_orbits() -> None:
    predecessor = _indexed(nx.path_graph(5))
    orbits = line_point_orbits_from_automorphisms(predecessor, ())
    profile = preflight_line_radius_six_balls(
        predecessor,
        orbits,
        limits=_ball_limits(),
    )
    other = _indexed(nx.cycle_graph(5))
    other_orbits = line_point_orbits_from_automorphisms(other, ())
    with pytest.raises(ValueError, match="not bound"):
        evaluate_line_hom_columns_local(
            other,
            other_orbits,
            profile,
            modulus=101,
            max_rss_bytes=4 * 1024**3,
        )


def test_local_uint64_accumulation_guard_refuses_adversarial_degree() -> None:
    from ilg_tower.line_hom_local import _validate_local_arithmetic

    modulus = 4_294_967_291  # largest prime below 2^32
    safe_degree = (np.iinfo(np.uint64).max // (modulus - 1)) // 2
    _validate_local_arithmetic(int(safe_degree), modulus)
    with pytest.raises(ValueError, match="incidence matvec"):
        _validate_local_arithmetic(int(safe_degree) + 1, modulus)
