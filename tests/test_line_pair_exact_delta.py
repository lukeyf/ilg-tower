from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from ilg_tower.graphs import IndexedGraph, index_graph
from ilg_tower.line_pair_exact_delta import (
    AggregateMessageHistogramLimits,
    ExactDeltaLimits,
    ExactDeltaResourceError,
    aggregate_round2_message_histogram_delta,
    aligned_second_signature_delta,
    decode_canonical_literal_second_key,
    encode_canonical_literal_second_key,
    exact_first_color_delta_rows,
    factorized_second_signature_delta,
    profile_exact_first_color_delta,
    profile_factorized_second_signature_delta,
    route_factorized_second_signature_delta,
)
from ilg_tower.line_pair_round import line_point_orbits_from_automorphisms
from ilg_tower.line_pair_second_round import sparse_second_round_signature


def _literal_first_colors(root: IndexedGraph) -> list[list[tuple[int, int, int, int]]]:
    count = root.edge_count
    adjacency = np.zeros((count, count), dtype=np.int64)
    endpoint_sets = [set(map(int, pair)) for pair in root.endpoints]
    for left in range(count):
        for right in range(left + 1, count):
            if endpoint_sets[left] & endpoint_sets[right]:
                adjacency[left, right] = adjacency[right, left] = 1
    degrees = adjacency.sum(axis=1)
    common = adjacency @ adjacency
    return [
        [
            (
                0 if left == right else 1 if adjacency[left, right] else 2,
                int(degrees[left]),
                int(degrees[right]),
                int(common[left, right]),
            )
            for right in range(count)
        ]
        for left in range(count)
    ]


def _cycle_vs_triangles() -> tuple[IndexedGraph, IndexedGraph]:
    left = index_graph(
        [(0, 1), (0, 5), (1, 2), (2, 3), (3, 4), (4, 5)],
        nodes=range(6),
    )
    right = index_graph(
        [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)],
        nodes=range(6),
    )
    return left, right


def _single_switch_regular_pair() -> tuple[IndexedGraph, IndexedGraph]:
    # A degree-preserving two-switch.  Row zero has an empty first-colour
    # delta, but its radius-two support intersects nine changed rows.  This
    # exercises the correction part of the baseline factorisation.
    left_edges = [
        (0, 1),
        (0, 4),
        (0, 9),
        (1, 2),
        (1, 3),
        (2, 5),
        (2, 7),
        (3, 4),
        (3, 8),
        (4, 6),
        (5, 8),
        (5, 9),
        (6, 7),
        (6, 9),
        (7, 8),
    ]
    right_edges = [
        (0, 1),
        (0, 4),
        (0, 9),
        (1, 2),
        (1, 3),
        (2, 5),
        (2, 8),
        (3, 4),
        (3, 7),
        (4, 6),
        (5, 8),
        (5, 9),
        (6, 7),
        (6, 9),
        (7, 8),
    ]
    return (
        index_graph(left_edges, nodes=range(10)),
        index_graph(right_edges, nodes=range(10)),
    )


def test_sparse_matrix_identity_finds_every_literal_first_color_delta() -> None:
    left, right = _cycle_vs_triangles()
    left_colors = _literal_first_colors(left)
    right_colors = _literal_first_colors(right)
    expected = tuple(
        tuple(
            target
            for target, (left_color, right_color) in enumerate(
                zip(left_row, right_row, strict=True)
            )
            if left_color != right_color
        )
        for left_row, right_row in zip(left_colors, right_colors, strict=True)
    )

    observed = exact_first_color_delta_rows(left, right, range(left.edge_count))
    assert observed == expected
    assert observed == (
        (1, 2, 3, 5),
        (0, 2, 4, 5),
        (0, 1, 3, 4),
        (0, 2, 4, 5),
        (1, 2, 3, 5),
        (0, 1, 3, 4),
    )

    profile = profile_exact_first_color_delta(left, right)
    assert profile.changed_endpoint_rows == 3
    assert profile.adjacency_delta_directed_nnz == 8
    assert profile.product_scalar_updates == 32
    assert profile.first_color_delta_directed_nnz == 24
    assert profile.first_color_delta_active_rows == 6
    assert profile.maximum_first_color_delta_row_nnz == 4


def test_literal_second_delta_cancels_exactly_the_unchanged_middle_vertices() -> None:
    left, right = _single_switch_regular_pair()
    for representative in range(left.edge_count):
        for target in range(left.edge_count):
            delta = aligned_second_signature_delta(left, right, representative, target)
            literal_equal = sparse_second_round_signature(
                left, representative, target
            ) == sparse_second_round_signature(right, representative, target)
            assert delta.equal is literal_equal
            assert delta.inspected_middle_vertices <= left.edge_count


def test_canonical_literal_codec_round_trips_and_is_prefix_free() -> None:
    left, right = _single_switch_regular_pair()
    keys: list[bytes] = []
    for root in (left, right):
        for representative in range(root.edge_count):
            for target in range(root.edge_count):
                signature = sparse_second_round_signature(root, representative, target)
                key = encode_canonical_literal_second_key(signature)
                assert decode_canonical_literal_second_key(key) == signature
                assert int.from_bytes(key[:8], "little") == len(key)
                keys.append(key)
    for index, key in enumerate(keys):
        assert all(
            not other.startswith(key)
            for other_index, other in enumerate(keys)
            if other_index != index and other != key
        )


def test_canonical_literal_codec_is_exactly_signature_equality() -> None:
    left, right = _cycle_vs_triangles()
    left_keys = {
        encode_canonical_literal_second_key(
            sparse_second_round_signature(left, representative, target)
        )
        for representative in range(left.edge_count)
        for target in range(left.edge_count)
    }
    right_keys = {
        encode_canonical_literal_second_key(
            sparse_second_round_signature(right, representative, target)
        )
        for representative in range(right.edge_count)
        for target in range(right.edge_count)
    }
    assert left_keys != right_keys


def test_canonical_literal_codec_retains_coordinates_above_uint8() -> None:
    signature = (
        (2, 260, 261, 0),
        (
            (((1, 300, 261, 280), (2, 260, 300, 0)), 2),
            (((2, 301, 261, 4), (1, 260, 301, 275)), 1),
        ),
    )
    key = encode_canonical_literal_second_key(signature)
    assert decode_canonical_literal_second_key(key) == signature


def test_degree_baseline_factorization_matches_literal_delta_with_corrections() -> None:
    left, right = _single_switch_regular_pair()
    profile = profile_exact_first_color_delta(left, right, representatives=(0,))
    assert profile.representative_first_color_delta_nnz == 0
    assert profile.baseline_factorization_admissible is True
    assert profile.representative_deviation_changed_rows == 9
    assert profile.representative_delta_cross_updates == 28

    saw_nontrivial_correction = False
    for target in range(left.edge_count):
        literal = aligned_second_signature_delta(left, right, 0, target)
        factorized = factorized_second_signature_delta(left, right, 0, target)
        assert factorized == literal
        saw_nontrivial_correction |= bool(factorized.message_delta)
    assert saw_nontrivial_correction


def test_factorization_refuses_a_changed_representative_row() -> None:
    left, right = _cycle_vs_triangles()
    with pytest.raises(ValueError, match="representative first-colour delta"):
        factorized_second_signature_delta(left, right, 0, 0)


def test_profile_gates_work_before_unbounded_sparse_products() -> None:
    left, right = _cycle_vs_triangles()
    with pytest.raises(ExactDeltaResourceError, match="changed endpoint"):
        profile_exact_first_color_delta(
            left,
            right,
            limits=ExactDeltaLimits(max_changed_endpoint_rows=1),
        )
    with pytest.raises(ExactDeltaResourceError, match="adjacency-delta"):
        profile_exact_first_color_delta(
            left,
            right,
            limits=ExactDeltaLimits(max_adjacency_delta_directed_nnz=1),
        )
    with pytest.raises(ExactDeltaResourceError, match="scalar updates"):
        profile_exact_first_color_delta(
            left,
            right,
            limits=ExactDeltaLimits(max_product_scalar_updates=1),
        )
    with pytest.raises(ExactDeltaResourceError, match="first-colour delta"):
        profile_exact_first_color_delta(
            left,
            right,
            limits=ExactDeltaLimits(max_first_color_delta_directed_nnz=1),
        )


def test_alignment_requires_pointwise_equal_degrees() -> None:
    path = index_graph([(0, 1), (1, 2), (2, 3)], nodes=range(4))
    star = index_graph([(0, 1), (0, 2), (0, 3)], nodes=range(4))
    with pytest.raises(ValueError, match="root degrees"):
        profile_exact_first_color_delta(path, star)


def test_profile_validates_representatives_and_selected_rows() -> None:
    left, right = _cycle_vs_triangles()
    with pytest.raises(ValueError, match="unique"):
        profile_exact_first_color_delta(left, right, representatives=(0, 0))
    with pytest.raises(ValueError, match="outside"):
        profile_exact_first_color_delta(left, right, representatives=(6,))
    with pytest.raises(ValueError, match="outside"):
        exact_first_color_delta_rows(left, right, (-1,))


def _brute_aggregate_message_histogram(
    root: IndexedGraph,
) -> Counter[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]]:
    colors = _literal_first_colors(root)
    count = root.edge_count
    result: Counter[
        tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
    ] = Counter()
    for left in range(count):
        for right in range(count):
            for middle in range(count):
                result[(colors[middle][right], colors[left][middle])] += 1
    return result


def test_aggregate_message_projection_matches_literal_triple_enumeration() -> None:
    left, right = _cycle_vs_triangles()
    left_orbits = line_point_orbits_from_automorphisms(left, ())
    right_orbits = line_point_orbits_from_automorphisms(right, ())
    result = aggregate_round2_message_histogram_delta(
        left,
        right,
        left_orbits,
        right_orbits,
    )

    expected = _brute_aggregate_message_histogram(left)
    expected.subtract(_brute_aggregate_message_histogram(right))
    expected_records = tuple(sorted((key, value) for key, value in expected.items() if value))
    assert result.delta == expected_records
    assert result.distinguished is True
    assert result.ordered_message_triples_per_side == left.edge_count**3 == 216
    assert sum(value for _, value in result.delta) == 0


def test_aggregate_message_projection_is_canonical_under_vertex_relabelling() -> None:
    left = index_graph(
        [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5)],
        nodes=range(6),
    )
    permutation = {0: 5, 1: 2, 2: 4, 3: 0, 4: 3, 5: 1}
    right = index_graph(
        [(permutation[u], permutation[v]) for u, v in left.iter_edges()],
        nodes=range(6),
    )
    result = aggregate_round2_message_histogram_delta(
        left,
        right,
        line_point_orbits_from_automorphisms(left, ()),
        line_point_orbits_from_automorphisms(right, ()),
    )
    assert result.delta == ()
    assert result.distinguished is False
    assert result.conclusion == "aggregate-message-histogram-equal-inconclusive"


def test_aggregate_message_projection_has_fail_closed_work_and_record_caps() -> None:
    left, right = _cycle_vs_triangles()
    left_orbits = line_point_orbits_from_automorphisms(left, ())
    right_orbits = line_point_orbits_from_automorphisms(right, ())
    with pytest.raises(ExactDeltaResourceError, match="outer-product"):
        aggregate_round2_message_histogram_delta(
            left,
            right,
            left_orbits,
            right_orbits,
            limits=AggregateMessageHistogramLimits(max_outer_product_updates=1),
        )
    with pytest.raises(ExactDeltaResourceError, match="live aggregate-message"):
        aggregate_round2_message_histogram_delta(
            left,
            right,
            left_orbits,
            right_orbits,
            limits=AggregateMessageHistogramLimits(max_live_delta_records=1),
        )


def test_whole_factorized_route_proves_identical_weighted_alignment_equal() -> None:
    root, _ = _cycle_vs_triangles()
    orbits = line_point_orbits_from_automorphisms(root, ())
    result = profile_factorized_second_signature_delta(root, root, orbits, orbits)
    assert result.first_color_delta_directed_nnz == 0
    assert result.aligned_literal_disagreements == 0
    assert result.aligned_literal_equalities == root.edge_count**2
    assert result.exact_histogram_conclusion == (
        "literal-c2-histogram-equal-via-weighted-alignment"
    )
    assert result.separates is False
    routing = route_factorized_second_signature_delta(root, root, orbits, orbits)
    assert routing.profile == result
    assert routing.base_changed_targets == ()
    assert routing.disagreement_references.dtype == np.dtype("<u4")
    assert routing.disagreement_references.size == 0
    assert routing.corrected_exceptions == ()


def test_whole_factorized_route_refuses_nonempty_representative_delta() -> None:
    left, right = _cycle_vs_triangles()
    with pytest.raises(ExactDeltaResourceError, match="representative first-colour"):
        profile_factorized_second_signature_delta(
            left,
            right,
            line_point_orbits_from_automorphisms(left, ()),
            line_point_orbits_from_automorphisms(right, ()),
        )
