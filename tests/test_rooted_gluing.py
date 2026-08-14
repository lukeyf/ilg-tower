from __future__ import annotations

from itertools import combinations_with_replacement, product

import numpy as np
import pytest

from experiments._provenance import canonical_sha256
from experiments.brec.audit_pair354_phc_witness_bank import build_bank
from ilg_tower.rooted_gluing import (
    CANONICAL_DEGREE_COUNTS,
    CANONICAL_TOTAL_MONOMIALS,
    RootedGluingLimits,
    RootedGluingResourceError,
    RootedGraphInput,
    degree_count,
    enumeration_record,
    evaluate_rooted_gluing_side,
    first_residue_mismatch,
    monomial_descriptor,
    one_point_union_certificate,
    preflight_rooted_gluing,
    rooted_graph_input_from_record,
    validate_canonical_pair354_plan,
    validate_rooted_graph,
)


def _rooted_graph(
    identifier: str,
    vertices: int,
    edges: tuple[tuple[int, int], ...],
    root: int,
    bags: tuple[tuple[int, ...], ...],
    tree_edges: tuple[tuple[int, int], ...],
) -> RootedGraphInput:
    return RootedGraphInput(
        identifier=identifier,
        vertices=vertices,
        edges=edges,
        root=root,
        bags=bags,
        tree_edges=tree_edges,
        graph_sha256=canonical_sha256(edges),
        decomposition_sha256=canonical_sha256({"bags": bags, "tree_edges": tree_edges}),
    )


def _rooted_count(
    graph: RootedGraphInput,
    host_edges: set[tuple[int, int]],
    host_order: int,
    root_image: int,
) -> int:
    remaining = tuple(vertex for vertex in range(graph.vertices) if vertex != graph.root)
    total = 0
    for images in product(range(host_order), repeat=len(remaining)):
        assignment = {graph.root: root_image, **dict(zip(remaining, images, strict=True))}
        if all(
            tuple(sorted((assignment[left], assignment[right]))) in host_edges
            for left, right in graph.edges
        ):
            total += 1
    return total


def _unrooted_count(edges: tuple[tuple[int, int], ...], order: int, host_order: int) -> int:
    host_edges = {(0, 1), (1, 2), (0, 2)}
    total = 0
    for assignment in product(range(host_order), repeat=order):
        if all(
            tuple(sorted((assignment[left], assignment[right]))) in host_edges
            for left, right in edges
        ):
            total += 1
    return total


def test_canonical_enumeration_counts_and_descriptors_are_pinned() -> None:
    identifiers = tuple(f"candidate_{index:02d}" for index in range(32))
    record = enumeration_record(identifiers)
    assert tuple(item["count"] for item in record["degree_records"]) == (
        528,
        5_984,
        52_360,
    )
    assert tuple(item["offset"] for item in record["degree_records"]) == (0, 528, 6_512)
    assert record["total_monomials"] == CANONICAL_TOTAL_MONOMIALS == 58_872
    assert degree_count(32, 2) == 528
    assert degree_count(32, 3) == 5_984
    assert degree_count(32, 4) == 52_360

    assert monomial_descriptor(identifiers, 0)["candidate_indices"] == [0, 0]
    assert monomial_descriptor(identifiers, 527)["candidate_indices"] == [31, 31]
    assert monomial_descriptor(identifiers, 528)["candidate_indices"] == [0, 0, 0]
    assert monomial_descriptor(identifiers, 6_511)["candidate_indices"] == [31, 31, 31]
    assert monomial_descriptor(identifiers, 6_512)["candidate_indices"] == [0, 0, 0, 0]
    assert monomial_descriptor(identifiers, 58_871)["candidate_indices"] == [31] * 4


def test_pair_sized_preflight_is_below_every_one_mib_gate() -> None:
    identifiers = tuple(f"candidate_{index:02d}" for index in range(32))
    weights = np.ones(1_061, dtype="<u8")
    plan = preflight_rooted_gluing(
        identifiers,
        weights,
        modulus=524_287,
    )
    validate_canonical_pair354_plan(plan)
    assert plan.degree_counts == CANONICAL_DEGREE_COUNTS
    assert plan.monomial_orbit_updates == 62_463_192
    assert plan.literal_modular_multiplications == 242_383_328
    assert plan.modular_multiplications == 62_497_144
    assert plan.modular_additions == 62_404_320
    assert plan.shared_subexpression_multiplications_saved == 179_886_184
    assert plan.dot_orbit_chunk == 1_061
    assert plan.input_contribution_bytes == 271_616
    assert plan.input_orbit_weight_bytes == 8_488
    assert plan.output_bytes_per_side == 470_976
    assert plan.pair_output_bytes == 941_952
    assert plan.working_tile_bytes == 36_864
    assert plan.active_side_payload_bytes == 785_288
    assert plan.working_tile_bytes < 1024**2
    assert plan.active_side_payload_bytes < 1024**2
    assert plan.pair_output_bytes < 1024**2


def test_tiled_exact_evaluator_matches_literal_multiset_loop() -> None:
    identifiers = ("a", "b", "c")
    contributions = np.asarray(
        [
            [2, 3, 5, 7],
            [11, 13, 17, 19],
            [23, 29, 31, 37],
        ],
        dtype="<u8",
    )
    weights = np.asarray([1, 2, 3, 4], dtype="<u8")
    observed: list[np.ndarray] = []
    for tile_size in (1, 3, 17):
        plan = preflight_rooted_gluing(
            identifiers,
            weights,
            modulus=101,
            tile_size=tile_size,
        )
        observed.append(evaluate_rooted_gluing_side(contributions, weights, plan))
    np.testing.assert_array_equal(observed[0], observed[1])
    np.testing.assert_array_equal(observed[0], observed[2])

    expected: list[int] = []
    for degree in (2, 3, 4):
        for indices in combinations_with_replacement(range(3), degree):
            total = 0
            for orbit, weight in enumerate(weights):
                value = 1
                for index in indices:
                    value = value * int(contributions[index, orbit]) % 101
                total = (total + int(weight) * value) % 101
            expected.append(total)
    np.testing.assert_array_equal(observed[0], np.asarray(expected, dtype="<u8"))


def test_chunked_dot_and_large_orbit_weights_remain_exact_near_uint32_limit() -> None:
    modulus = 4_294_967_291
    identifiers = ("a", "b")
    contributions = np.asarray(
        [
            [modulus - 1, modulus - 2, modulus - 3],
            [modulus - 4, modulus - 5, modulus - 6],
        ],
        dtype="<u8",
    )
    weights = np.asarray([2**63, 2**62, 7], dtype="<u8")
    plan = preflight_rooted_gluing(
        identifiers,
        weights,
        modulus=modulus,
    )
    assert plan.dot_orbit_chunk == 1
    observed = evaluate_rooted_gluing_side(contributions, weights, plan)

    expected: list[int] = []
    for degree in (2, 3, 4):
        for indices in combinations_with_replacement(range(2), degree):
            total = 0
            for orbit, weight in enumerate(weights):
                value = int(weight) % modulus
                for index in indices:
                    value = value * int(contributions[index, orbit]) % modulus
                total = (total + value) % modulus
            expected.append(total)
    np.testing.assert_array_equal(observed, np.asarray(expected, dtype="<u8"))

    with pytest.raises(ValueError, match="nonempty"):
        preflight_rooted_gluing(identifiers, np.empty(0, dtype="<u8"), modulus=101)


def test_one_point_union_certificate_matches_direct_hom_identity() -> None:
    path = _rooted_graph(
        "path",
        3,
        ((0, 1), (1, 2)),
        1,
        ((0, 1), (1, 2)),
        ((0, 1),),
    )
    triangle = _rooted_graph(
        "triangle",
        3,
        ((0, 1), (0, 2), (1, 2)),
        0,
        ((0, 1, 2),),
        (),
    )
    identifiers = ("path", "triangle")
    # Degree-three rank one is (0,0,1).
    descriptor = monomial_descriptor(identifiers, degree_count(2, 2) + 1)
    assert descriptor["candidate_indices"] == [0, 0, 1]
    certificate = one_point_union_certificate((path, path, triangle), descriptor)
    assert certificate["treewidth_upper_bound"] == 2
    assert certificate["graph"]["vertices"] == 7
    assert certificate["graph"]["edges"] == 7

    host_edges = {(0, 1), (1, 2), (0, 2)}
    rooted_product_sum = sum(
        _rooted_count(path, host_edges, 3, root_image) ** 2
        * _rooted_count(triangle, host_edges, 3, root_image)
        for root_image in range(3)
    )
    explicit_edges = tuple(map(tuple, certificate["graph"]["edge_list"]))
    assert rooted_product_sum == _unrooted_count(explicit_edges, 7, 3)


def test_frozen_candidate_records_expand_to_a_checked_width_two_union() -> None:
    _bank, records = build_bank()
    rooted = tuple(rooted_graph_input_from_record(records[index]) for index in (0, 0, 31, 31))
    for graph in rooted:
        validate_rooted_graph(graph)
    identifiers = tuple(record["candidate"]["identifier"] for record in records)
    descriptor = monomial_descriptor(identifiers, 6_512 + 31)
    selected = tuple(
        rooted_graph_input_from_record(records[index]) for index in descriptor["candidate_indices"]
    )
    certificate = one_point_union_certificate(selected, descriptor)
    assert certificate["tree_decomposition"]["width"] <= 2
    assert certificate["graph"]["cyclomatic_number"] == 36


def test_resource_dtype_and_tamper_gates_fail_closed() -> None:
    identifiers = ("a", "b", "c")
    weights = np.ones(4, dtype="<u8")
    refused = preflight_rooted_gluing(
        identifiers,
        weights,
        modulus=101,
        tile_size=100_000,
        limits=RootedGluingLimits(max_working_tile_bytes=1_000),
    )
    assert refused.admitted is False
    with pytest.raises(RootedGluingResourceError):
        evaluate_rooted_gluing_side(np.ones((3, 4), dtype="<u8"), weights, refused)

    plan = preflight_rooted_gluing(identifiers, weights, modulus=101)
    with pytest.raises(ValueError, match="little-endian uint64"):
        evaluate_rooted_gluing_side(np.ones((3, 4), dtype=np.uint32), weights, plan)
    bad = np.ones((3, 4), dtype="<u8")
    bad[0, 0] = 101
    with pytest.raises(ValueError, match="not reduced"):
        evaluate_rooted_gluing_side(bad, weights, plan)

    path = _rooted_graph(
        "path",
        3,
        ((0, 1), (1, 2)),
        1,
        ((0, 1), (1, 2)),
        ((0, 1),),
    )
    forged = RootedGraphInput(
        path.identifier,
        path.vertices,
        ((0, 2), (1, 2)),
        path.root,
        path.bags,
        path.tree_edges,
        path.graph_sha256,
        path.decomposition_sha256,
    )
    with pytest.raises(Exception, match="graph digest|decomposition misses"):
        validate_rooted_graph(forged)


def test_first_mismatch_is_tiled_and_counts_all_unequal_rows() -> None:
    left = np.asarray([1, 2, 3, 4, 5, 6], dtype="<u8")
    right = np.asarray([1, 9, 3, 8, 5, 7], dtype="<u8")
    assert first_residue_mismatch(left, right, tile_size=2) == (1, 3)
    assert first_residue_mismatch(left, left.copy(), tile_size=3) == (None, 0)
