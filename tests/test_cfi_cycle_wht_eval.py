from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments._provenance import atomic_write_json, canonical_sha256
from experiments.brec.audit_cfi_backbones import CFI_BASE_GRAPH6, decode_graph6
from experiments.brec.audit_cfi_cycle_wht import (
    PAIR_SCHEMA,
    SEQUENTIAL_PAIR_SCHEMA,
    SEQUENTIAL_REPORT_SCHEMA,
    SPAWN_COMPILED_SIDE_SCHEMA,
    SPAWN_PRIME1_STAGE_SCHEMA,
    SPAWNED_PAIR_SCHEMA,
    SPAWNED_PRIME1_PAIR_SCHEMA,
    SPAWNED_REPORT_SCHEMA,
    CycleSideModel,
    ModularGEMMSafetyError,
    _cycle_side_coordinate_sha256,
    _indexed_dataset_graph,
    _load_compiled_side_runtime,
    _load_content_addressed_array,
    _packed_weight_exponents,
    _prime1_bitset_rank_index,
    _resumable_pair_result,
    _revalidate_resumed_control,
    _revalidate_resumed_reference,
    _spawned_certificate_evidence_sha256,
    _spawned_worker_elapsed_lower_bound,
    _weighted_cycle_histogram_exponents,
    _write_bitset_rank_colors,
    _write_compiled_side_record,
    _write_content_addressed_array,
    _write_content_addressed_array_cast,
    _write_prime1_stage_streaming,
    _write_searchsorted_colors,
    atomic_orbital_colors,
    compile_character_block_layout,
    compile_character_transform_plan,
    compile_spatial_orbitals,
    compress_fingerprint_fields,
    cycle_basis_masks,
    cycle_fingerprint_compressed_keys,
    cycle_fingerprint_compressed_words,
    cycle_fingerprint_fields,
    cycle_fingerprint_prime1_word,
    cycle_joint_refinement,
    cycle_joint_refinement_rebuilding,
    cycle_refinement_preflight,
    evaluate_cycle_pair_rebuilding,
    evaluation_config,
    exact_character_block_product,
    fast_character_block_product,
    finish_cycle_fingerprint_prime1,
    forward_character_blocks,
    fourier_work,
    gf2_coset_representative,
    gf2_row_basis,
    inverse_character_blocks,
    inverse_character_blocks_accumulate,
    lift_generators,
    line_history_pairs,
    modular_matmul_two_limb,
    orbit_stabilizers,
    preflight_pair,
    prepare_cycle_fingerprint_prime1,
    reference_trace_parity,
    refinement_gate_from_preflight,
    root_cycle_permutation,
    sequential_refinement_gate_from_preflight,
    spatial_orbital_indices,
    spawned_refinement_gate_from_preflight,
    transport_root_permutation,
    transpose_spatial_values,
)
from experiments.brec.audit_cfi_cycle_wht import (
    main as cycle_wht_main,
)
from experiments.brec.audit_orbital_depth import (
    _edge_codes,
    _lookup_edges,
    preflight_orbital_model,
)
from experiments.brec.audit_streamed_orbital_depth import _fingerprints, build_stream_model
from experiments.brec.common import BREC_DEFAULT_PATH, load_brec_artifact
from ilg_tower.graphs import index_graph

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("prime", (1_000_000_007, 1_000_000_009))
@pytest.mark.parametrize("shape", ((1, 1, 1), (2, 3, 5), (7, 11, 4), (3, 0, 2)))
@pytest.mark.parametrize("row_tile", (1, 2, 512))
def test_two_limb_modular_gemm_matches_object_oracle(
    prime: int, shape: tuple[int, int, int], row_tile: int
) -> None:
    rows, inner, columns = shape
    rng = np.random.default_rng(8_021 + rows * 101 + inner * 17 + columns)
    left = rng.integers(0, prime, size=(rows, inner), dtype=np.uint64)
    right = rng.integers(0, prime, size=(inner, columns), dtype=np.uint64)
    expected = np.asarray(
        (left.astype(object) @ right.astype(object)) % prime,
        dtype=np.uint64,
    )

    observed = modular_matmul_two_limb(
        left,
        right,
        prime=prime,
        unsafe="refuse",
        row_tile=row_tile,
    )

    np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("prime", (1_000_000_007, 1_000_000_009))
def test_two_limb_modular_gemm_handles_adversarial_max_residues(prime: int) -> None:
    left = np.full((4, 9), prime - 1, dtype=np.uint64)
    right = np.full((9, 3), prime - 1, dtype=np.uint64)

    observed = modular_matmul_two_limb(left, right, prime=prime, unsafe="refuse")

    np.testing.assert_array_equal(observed, np.full((4, 3), 9, dtype=np.uint64))


def test_two_limb_modular_gemm_rejects_invalid_row_tile() -> None:
    values = np.ones((2, 2), dtype=np.uint64)
    with pytest.raises(AssertionError, match="row tile"):
        modular_matmul_two_limb(values, values, prime=1_000_000_007, row_tile=0)


def test_two_limb_modular_gemm_refuses_or_falls_back_when_bound_fails() -> None:
    prime = 1_000_000_007
    inner = 700_000
    left = np.full((1, inner), prime - 1, dtype=np.uint64)
    right = np.full((inner, 1), prime - 1, dtype=np.uint64)

    with pytest.raises(ModularGEMMSafetyError, match="exactness bound failed"):
        modular_matmul_two_limb(left, right, prime=prime, unsafe="refuse")
    observed = modular_matmul_two_limb(left, right, prime=prime, unsafe="fallback")
    np.testing.assert_array_equal(observed, np.asarray([[inner % prime]], dtype=np.uint64))


def _toy_cycle_side_model() -> CycleSideModel:
    generator = np.asarray([1, 0, 3, 2], dtype=np.int64)
    point_orbits = orbit_stabilizers((generator,), len(generator))
    orbitals = compile_spatial_orbitals((generator,), point_orbits, retain_key_index=False)
    layout = compile_character_block_layout(orbitals)
    plan = compile_character_transform_plan(orbitals, layout=layout)
    atomic = (np.arange(orbitals.orbital_count, dtype=np.uint8) % np.uint8(3)).astype(np.uint8)
    return CycleSideModel(
        side="left",
        carrier_order=len(generator),
        orbitals=orbitals,
        atomic_colors=atomic,
        character_layout=layout,
        transform_plan=plan,
        history_bytes=0,
        lifted_generator_bytes=generator.nbytes,
        build_seconds=0.0,
    )


def test_prime1_two_phase_accumulation_matches_original_function() -> None:
    model = _toy_cycle_side_model()
    colors = (np.arange(model.orbitals.orbital_count, dtype=np.uint32) * 7 + 2) % 11
    expected = cycle_fingerprint_prime1_word(
        model.orbitals,
        colors,
        carrier_order=model.carrier_order,
        layout=model.character_layout,
        plan=model.transform_plan,
    )

    prepared = prepare_cycle_fingerprint_prime1(
        model.orbitals,
        colors,
        carrier_order=model.carrier_order,
        layout=model.character_layout,
        plan=model.transform_plan,
    )
    observed = finish_cycle_fingerprint_prime1(
        model.orbitals,
        prepared,
        layout=model.character_layout,
        plan=model.transform_plan,
    )

    np.testing.assert_array_equal(observed, expected)


def test_streamed_prime1_stage_matches_in_memory_fields(tmp_path: Path) -> None:
    model = _toy_cycle_side_model()
    colors = (np.arange(model.orbitals.orbital_count, dtype=np.uint32) * 5 + 1) % 13
    expected = prepare_cycle_fingerprint_prime1(
        model.orbitals,
        colors,
        carrier_order=model.carrier_order,
        layout=model.character_layout,
        plan=model.transform_plan,
    )
    record = _write_prime1_stage_streaming(
        tmp_path,
        model.orbitals,
        colors,
        carrier_order=model.carrier_order,
        layout=model.character_layout,
        plan=model.transform_plan,
        index=333,
        side="left",
        round_index=1,
        source_sha256="source",
        config_sha256="config",
        coordinate_sha256="coordinate",
        compiled_side_sha256="compiled",
    )
    for role in (
        "words",
        "first_blocks",
        "second_blocks",
        "second_moment_base",
        "third_moment_base",
    ):
        observed = _load_content_addressed_array(tmp_path, record["arrays"][role])
        assert observed.dtype == np.dtype(np.uint32)
        np.testing.assert_array_equal(observed, getattr(expected, role))


def test_bounded_content_addressed_cast_is_exact_and_refuses_truncation(tmp_path: Path) -> None:
    values = np.asarray([0, 1, 65_535, 999_999_999], dtype=np.uint64)
    record = _write_content_addressed_array_cast(
        tmp_path,
        "packed-u32",
        values,
        dtype=np.dtype("<u4"),
        chunk_size=2,
    )
    observed = _load_content_addressed_array(tmp_path, record)
    assert observed.dtype == np.dtype(np.uint32)
    np.testing.assert_array_equal(observed, values)

    with pytest.raises(AssertionError, match="truncate"):
        _write_content_addressed_array_cast(
            tmp_path,
            "bad-u16",
            values,
            dtype=np.dtype("<u2"),
            chunk_size=2,
        )


def test_chunked_searchsorted_interning_matches_numpy_inverse(tmp_path: Path) -> None:
    rng = np.random.default_rng(441)
    left = rng.integers(0, 31, size=1_003, dtype=np.uint64)
    right = rng.integers(0, 31, size=917, dtype=np.uint64)
    joined = np.concatenate((left, right))
    unique, inverse = np.unique(joined, return_inverse=True)
    left_record, left_minimum, left_maximum = _write_searchsorted_colors(
        tmp_path,
        "left-colors",
        joined,
        unique,
        start=0,
        stop=len(left),
        chunk_size=73,
    )
    right_record, right_minimum, right_maximum = _write_searchsorted_colors(
        tmp_path,
        "right-colors",
        joined,
        unique,
        start=len(left),
        stop=len(joined),
        chunk_size=61,
    )
    observed_left = _load_content_addressed_array(tmp_path, left_record)
    observed_right = _load_content_addressed_array(tmp_path, right_record)
    np.testing.assert_array_equal(observed_left, inverse[: len(left)].astype(np.uint32))
    np.testing.assert_array_equal(observed_right, inverse[len(left) :].astype(np.uint32))
    assert (left_minimum, left_maximum) == (int(observed_left.min()), int(observed_left.max()))
    assert (right_minimum, right_maximum) == (
        int(observed_right.min()),
        int(observed_right.max()),
    )


def test_prime1_bitset_rank_interning_matches_numpy_inverse(tmp_path: Path) -> None:
    rng = np.random.default_rng(42_907)
    modulus = 257
    left = rng.integers(0, modulus, size=1_103, dtype=np.uint32)
    right = rng.integers(0, modulus, size=907, dtype=np.uint32)
    joined = np.concatenate((left, right))
    _, inverse = np.unique(joined, return_inverse=True)

    bitset, rank_prefix, color_count = _prime1_bitset_rank_index(
        (left, right), modulus=modulus, chunk_size=73
    )
    left_record, left_minimum, left_maximum = _write_bitset_rank_colors(
        tmp_path,
        "left-bitset-colors",
        left,
        bitset,
        rank_prefix,
        chunk_size=61,
    )
    right_record, right_minimum, right_maximum = _write_bitset_rank_colors(
        tmp_path,
        "right-bitset-colors",
        right,
        bitset,
        rank_prefix,
        chunk_size=67,
    )
    observed_left = _load_content_addressed_array(tmp_path, left_record)
    observed_right = _load_content_addressed_array(tmp_path, right_record)
    assert color_count == len(np.unique(joined))
    np.testing.assert_array_equal(observed_left, inverse[: len(left)].astype(np.uint32))
    np.testing.assert_array_equal(observed_right, inverse[len(left) :].astype(np.uint32))
    assert (left_minimum, left_maximum) == (int(observed_left.min()), int(observed_left.max()))
    assert (right_minimum, right_maximum) == (
        int(observed_right.min()),
        int(observed_right.max()),
    )


def test_prime1_bitset_rank_rejects_key_outside_modulus() -> None:
    with pytest.raises(AssertionError, match="outside"):
        _prime1_bitset_rank_index(
            (np.asarray([0, 17], dtype=np.uint32),),
            modulus=17,
            chunk_size=2,
        )


def test_compiled_side_roundtrip_is_read_only_and_content_bound(tmp_path: Path) -> None:
    model = _toy_cycle_side_model()
    coordinate = _cycle_side_coordinate_sha256(model)
    record = _write_compiled_side_record(
        tmp_path,
        model,
        source_sha256="source",
        config_sha256="config",
        coordinate_sha256=coordinate,
    )

    orbitals, layout, plan = _load_compiled_side_runtime(
        tmp_path,
        record,
        source_sha256="source",
        config_sha256="config",
        side="left",
        coordinate_sha256=coordinate,
        carrier_order=model.carrier_order,
        beta=model.orbitals.beta,
        spatial_orbitals=model.orbitals.orbital_count,
    )

    assert orbitals.source_point_orbits.flags.writeable is False
    assert orbitals.target_point_orbits.flags.writeable is False
    assert orbitals.weights.flags.writeable is False
    assert orbitals.weights.dtype == np.dtype(np.uint16)
    np.testing.assert_array_equal(orbitals.source_point_orbits, model.orbitals.source_point_orbits)
    np.testing.assert_array_equal(orbitals.target_point_orbits, model.orbitals.target_point_orbits)
    np.testing.assert_array_equal(orbitals.weights, model.orbitals.weights)
    assert layout.entry_count == model.character_layout.entry_count
    assert plan.planned_entries == model.transform_plan.planned_entries
    colors = (np.arange(orbitals.orbital_count, dtype=np.uint32) * 7 + 2) % 11
    prepared = prepare_cycle_fingerprint_prime1(
        orbitals,
        colors,
        carrier_order=model.carrier_order,
        layout=layout,
        plan=plan,
    )
    observed = finish_cycle_fingerprint_prime1(
        orbitals,
        prepared,
        layout=layout,
        plan=plan,
    )
    expected = cycle_fingerprint_prime1_word(
        model.orbitals,
        colors,
        carrier_order=model.carrier_order,
        layout=model.character_layout,
        plan=model.transform_plan,
    )
    np.testing.assert_array_equal(observed, expected)

    corrupted = dict(record)
    corrupted["side"] = "right"
    with pytest.raises(AssertionError, match="content digest"):
        _load_compiled_side_runtime(
            tmp_path,
            corrupted,
            source_sha256="source",
            config_sha256="config",
            side="left",
            coordinate_sha256=coordinate,
            carrier_order=model.carrier_order,
            beta=model.orbitals.beta,
            spatial_orbitals=model.orbitals.orbital_count,
        )


def test_inverse_character_accumulation_matches_materialized_inverse() -> None:
    model = _toy_cycle_side_model()
    prime = 1_000_000_007
    values = (
        np.arange(model.orbitals.orbital_count, dtype=np.uint64) * np.uint64(41) + np.uint64(17)
    ) % np.uint64(prime)
    blocks = forward_character_blocks(
        model.orbitals,
        values,
        prime=prime,
        layout=model.character_layout,
        plan=model.transform_plan,
    )
    base = (
        np.arange(model.orbitals.orbital_count, dtype=np.uint64) * np.uint64(13) + np.uint64(5)
    ) % np.uint64(prime)
    coefficient = 972_663_749
    expected = (
        base
        + inverse_character_blocks(model.orbitals, blocks, plan=model.transform_plan)
        * np.uint64(coefficient)
    ) % np.uint64(prime)
    observed = base.copy()
    inverse_character_blocks_accumulate(
        model.orbitals,
        blocks,
        observed,
        coefficient=coefficient,
        plan=model.transform_plan,
    )
    np.testing.assert_array_equal(observed, expected)


def _span(basis: tuple[int, ...]) -> set[int]:
    values = {0}
    for row in basis:
        values |= {value ^ row for value in tuple(values)}
    return values


def test_gf2_coset_representative_is_basis_independent_coset_minimum() -> None:
    supplied_bases = ((0b110, 0b011), (0b011, 0b101), (0b101, 0b110))
    expected_span = _span(gf2_row_basis(supplied_bases[0]))
    assert all(_span(gf2_row_basis(basis)) == expected_span for basis in supplied_bases)

    for word in range(8):
        expected = min(word ^ offset for offset in expected_span)
        observed = {gf2_coset_representative(word, basis) for basis in supplied_bases}
        assert observed == {expected}


def _pair_333_side(side: str):
    dataset = load_brec_artifact()
    manifest = json.loads(
        (REPO_ROOT / "results/brec_cfi_backbone_manifest.json").read_text(encoding="utf-8")
    )
    entry = next(row for row in manifest["result"]["entries"] if row["index"] == 333)
    base = decode_graph6(CFI_BASE_GRAPH6[333])
    base_edges = tuple(
        tuple(int(vertex) for vertex in edge)
        for edge in entry["coordinate_system"]["base_edges_by_index"]
    )
    basis_masks = cycle_basis_masks(base.number_of_nodes(), base_edges)
    coordinates = entry["coordinate_system"]["generated_vertex_coordinates"]
    map_name = "generated_even_to_brec_left" if side == "left" else "generated_odd_to_brec_right"
    root_generators = tuple(
        transport_root_permutation(
            root_cycle_permutation(coordinates, base_edges, edge_mask),
            entry["coordinate_bijections"][map_name],
        )
        for edge_mask in basis_masks
    )
    graph = dataset[333, 0 if side == "left" else 1]
    history = line_history_pairs(_indexed_dataset_graph(graph), depth=3)
    generators = lift_generators(root_generators, history)
    point_orbits = orbit_stabilizers(generators, len(history[-1]))
    return history, generators, point_orbits


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
@pytest.mark.parametrize("side", ("left", "right"))
def test_pair_333_sparse_orbitals_reconstruct_direct_l3_atomic_matrix(side: str) -> None:
    history, generators, point_orbits = _pair_333_side(side)
    orbitals = compile_spatial_orbitals(generators, point_orbits)
    orbital_colors = atomic_orbital_colors(orbitals, history[-1])

    order = len(history[-1])
    rows = np.repeat(np.arange(order, dtype=np.int64), order)
    columns = np.tile(np.arange(order, dtype=np.int64), order)
    labels = spatial_orbital_indices(orbitals, rows, columns)
    expanded = orbital_colors[labels].reshape(order, order)

    endpoints = history[-1]
    direct = np.full((order, order), 2, dtype=np.uint8)
    np.fill_diagonal(direct, 0)
    for row in range(order):
        incident = (
            (endpoints[row, 0] == endpoints[:, 0])
            | (endpoints[row, 0] == endpoints[:, 1])
            | (endpoints[row, 1] == endpoints[:, 0])
            | (endpoints[row, 1] == endpoints[:, 1])
        )
        direct[row, incident] = 1
        direct[row, row] = 0

    np.testing.assert_array_equal(expanded, direct)
    np.testing.assert_array_equal(
        np.bincount(labels, minlength=orbitals.orbital_count),
        orbitals.weights,
    )
    assert orbitals.orbital_count == fourier_work(len(generators), point_orbits.stabilizers)["Q_A"]


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
@pytest.mark.parametrize("side", ("left", "right"))
def test_pair_333_one_round_fields_match_streamed_orbital_fingerprints(side: str) -> None:
    history, generators, point_orbits = _pair_333_side(side)
    orbitals = compile_spatial_orbitals(generators, point_orbits)
    atomic = atomic_orbital_colors(orbitals, history[-1])
    observed = cycle_fingerprint_fields(
        orbitals,
        atomic,
        carrier_order=len(history[-1]),
    )

    predecessor = index_graph(history[-1], nodes=range(len(history[-2])))
    streamed = build_stream_model(preflight_orbital_model(side, predecessor))
    direct = _fingerprints(streamed, streamed.atomic_colors, batch_size=64)
    sources = orbitals.representative_sources.astype(np.int64, copy=False)
    targets = orbitals.representative_targets.astype(np.int64, copy=False)
    target_endpoints = predecessor.endpoints[targets]
    mapped_targets = _lookup_edges(
        predecessor,
        _edge_codes(predecessor),
        streamed.transporters[sources, target_endpoints[:, 0]],
        streamed.transporters[sources, target_endpoints[:, 1]],
    )
    source_orbits = streamed.plan.edge_orbit_labels[sources]
    streamed_orbitals = streamed.relation_by_source[source_orbits, mapped_targets]

    np.testing.assert_array_equal(observed, direct[streamed_orbitals])


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
@pytest.mark.parametrize("side", ("left", "right"))
def test_pair_333_incremental_compressed_keys_match_materialized_reference(side: str) -> None:
    history, generators, point_orbits = _pair_333_side(side)
    orbitals = compile_spatial_orbitals(generators, point_orbits)
    atomic = atomic_orbital_colors(orbitals, history[-1])
    layout = compile_character_block_layout(orbitals)
    plan = compile_character_transform_plan(orbitals, layout=layout)

    fields = cycle_fingerprint_fields(
        orbitals,
        atomic,
        carrier_order=len(history[-1]),
        layout=layout,
        plan=plan,
    )
    observed = cycle_fingerprint_compressed_keys(
        orbitals,
        atomic,
        carrier_order=len(history[-1]),
        layout=layout,
        plan=plan,
    )

    np.testing.assert_array_equal(observed, compress_fingerprint_fields(fields))
    packed = cycle_fingerprint_compressed_words(
        orbitals,
        atomic,
        carrier_order=len(history[-1]),
        layout=layout,
        plan=plan,
    )
    _, key_inverse = np.unique(observed, axis=0, return_inverse=True)
    _, packed_inverse = np.unique(packed, return_inverse=True)
    np.testing.assert_array_equal(packed_inverse, key_inverse)
    _, full_inverse = np.unique(fields, axis=0, return_inverse=True)
    for color in np.unique(full_inverse):
        assert len(np.unique(observed[full_inverse == color], axis=0)) == 1


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
def test_pair_333_four_round_trace_matches_streamed_positive_scan() -> None:
    sides = []
    for side in ("left", "right"):
        history, generators, point_orbits = _pair_333_side(side)
        orbitals = compile_spatial_orbitals(generators, point_orbits)
        sides.append((history, orbitals, atomic_orbital_colors(orbitals, history[-1])))
    progress: list[dict[str, object]] = []
    result = cycle_joint_refinement(
        (sides[0][1], sides[1][1]),
        (sides[0][2], sides[1][2]),
        carrier_orders=(len(sides[0][0][-1]), len(sides[1][0][-1])),
        round_limit=4,
        progress_callback=progress.append,
    )

    assert result["distinguished"] is True
    assert result["exact_positive_certificate"] is True
    assert result["first_coarsening_separating_round"] == 4
    assert [record["colors"] for record in result["trace"]] == [3, 84, 1694, 5151, 6744]
    assert [record["left_histogram_sha256"] for record in result["trace"]] == [
        "8387670231882fb38f2a65bc50cb73b618d6ef92fc135668df4a689d34ba37b9",
        "9976b5807a6e529375136ea5a56d52eb92516b1ea2456c7b0aa9f6b474f80df6",
        "fb7f671965572dfdb9971dc534f9e318e979a3c31044539e68bc0c7eeea34b25",
        "23f79fe1ea53eea4efd5df9b9ae767f310c4e566e5a8eb933ad5dbe75311dede",
        "48d0d243e4cb7a1a381ddf8c6866a9847cdf75ccd3bf11fcb23e1d5634dc3b1f",
    ]
    assert result["trace"][-1]["right_histogram_sha256"] == (
        "919ec7f9dfd03ce36ef8e9ea335838c7ef4d4bc7186f863a97e5d8e9b1fe8f02"
    )

    compressed = cycle_joint_refinement(
        (sides[0][1], sides[1][1]),
        (sides[0][2], sides[1][2]),
        carrier_orders=(len(sides[0][0][-1]), len(sides[1][0][-1])),
        round_limit=4,
        key_mode="compressed",
    )
    assert compressed["distinguished"] is True
    assert compressed["exact_positive_certificate"] is True
    assert compressed["first_coarsening_separating_round"] == 4

    manifest = json.loads(
        (REPO_ROOT / "results/brec_cfi_backbone_manifest.json").read_text(encoding="utf-8")
    )
    entry = next(row for row in manifest["result"]["entries"] if row["index"] == 333)
    rebuilt = cycle_joint_refinement_rebuilding(
        load_brec_artifact(),
        entry,
        round_limit=4,
    )
    assert rebuilt["mode"] == "compressed-sequential-rebuild"
    assert rebuilt["distinguished"] is True
    assert rebuilt["first_coarsening_separating_round"] == 4
    for observed, expected in zip(rebuilt["trace"], compressed["trace"], strict=True):
        assert observed["colors"] == expected["colors"]
        assert observed["left_histogram_sha256"] == expected["left_histogram_sha256"]
        assert observed["right_histogram_sha256"] == expected["right_histogram_sha256"]
    assert [record["round"] for record in progress] == [0, 1, 2, 3, 4]
    assert progress[0]["preceding_refinement_seconds"] == 0.0
    assert all(float(record["elapsed_seconds"]) >= 0 for record in progress)

    refused = cycle_refinement_preflight(
        (sides[0][1], sides[1][1]),
        round_limit=4,
        working_set_cap_bytes=1,
    )
    assert refused["within_cap"] is False


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
def test_pair_333_prebuild_gate_matches_compiled_gate() -> None:
    manifest = json.loads(
        (REPO_ROOT / "results/brec_cfi_backbone_manifest.json").read_text(encoding="utf-8")
    )
    entry = next(row for row in manifest["result"]["entries"] if row["index"] == 333)
    pair_preflight = preflight_pair(load_brec_artifact(), entry)
    prebuild = refinement_gate_from_preflight(
        pair_preflight,
        round_limit=4,
        working_set_cap_bytes=768 * 1024 * 1024,
    )
    orbitals = []
    histories = []
    for side in ("left", "right"):
        history, generators, point_orbits = _pair_333_side(side)
        histories.append(history)
        orbitals.append(compile_spatial_orbitals(generators, point_orbits))
    compiled = cycle_refinement_preflight(
        (orbitals[0], orbitals[1]),
        round_limit=4,
        working_set_cap_bytes=768 * 1024 * 1024,
    )

    assert prebuild == compiled
    four_worker_gate = cycle_refinement_preflight(
        (orbitals[0], orbitals[1]),
        round_limit=4,
        working_set_cap_bytes=768 * 1024 * 1024,
        product_workers=4,
    )
    assert four_worker_gate["product_scratch_bytes"] == 4 * compiled["product_scratch_bytes"]
    assert four_worker_gate["estimated_peak_bytes"] > compiled["estimated_peak_bytes"]
    assert compiled["estimated_launch_requirement_bytes"] == (
        compiled["estimated_peak_bytes"] + compiled["launch_memory_headroom_bytes"]
    )

    expected = spatial_orbital_indices(orbitals[0], np.asarray([0, 1, 2]), np.asarray([2, 1, 0]))
    cycle_joint_refinement(
        (orbitals[0], orbitals[1]),
        (
            atomic_orbital_colors(orbitals[0], histories[0][-1]),
            atomic_orbital_colors(orbitals[1], histories[1][-1]),
        ),
        carrier_orders=(364, 364),
        round_limit=0,
        release_spatial_index=True,
    )
    assert orbitals[0].key_to_index is None
    np.testing.assert_array_equal(
        spatial_orbital_indices(orbitals[0], np.asarray([0, 1, 2]), np.asarray([2, 1, 0])),
        expected,
    )


def test_resume_requires_content_valid_source_bound_config(tmp_path: Path) -> None:
    path = tmp_path / "pair_000333.json"
    source = {"files": {}, "sha256": canonical_sha256({})}
    config = evaluation_config(
        manifest={"content_sha256": "a" * 64},
        source=source,
        round_limit=4,
        working_set_cap_bytes=1024,
        product_term_cap=1024,
    )
    config_sha256 = canonical_sha256(config)
    payload = {
        "schema": PAIR_SCHEMA,
        "status": "resource_limit",
        "index": 333,
        "dataset_sha256": "f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208",
        "backbone_manifest_content_sha256": "a" * 64,
        "source": source,
        "source_sha256": source["sha256"],
        "config": config,
        "config_sha256": config_sha256,
        "launch_gate": {"within_cap": False},
    }
    atomic_write_json(path, payload)

    assert _resumable_pair_result(path, index=333, config_sha256=config_sha256)
    assert not _resumable_pair_result(path, index=333, config_sha256="config-b")
    document = json.loads(path.read_text(encoding="utf-8"))
    document["config"]["round_limit"] = 3
    atomic_write_json(path, document)
    assert not _resumable_pair_result(path, index=333, config_sha256=config_sha256)


def test_resume_rejects_rehashed_comparison_claim_not_derived_from_trace(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pair_000333.json"
    source = {"files": {}, "sha256": canonical_sha256({})}
    config = evaluation_config(
        manifest={"content_sha256": "a" * 64},
        source=source,
        round_limit=1,
        working_set_cap_bytes=1024,
        product_term_cap=1024,
        fingerprint_key_mode="compressed",
        execution_mode="sequential-rebuild",
    )
    config_sha256 = canonical_sha256(config)
    trace = [
        {
            "round": round_index,
            "colors": 3,
            "distinguished": False,
            "left_histogram_sha256": "a" * 64,
            "right_histogram_sha256": "a" * 64,
        }
        for round_index in range(2)
    ]
    payload = {
        "schema": SEQUENTIAL_PAIR_SCHEMA,
        "status": "completed",
        "index": 333,
        "dataset_sha256": "f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208",
        "backbone_manifest_content_sha256": "a" * 64,
        "source": source,
        "source_sha256": source["sha256"],
        "config": config,
        "config_sha256": config_sha256,
        "comparison": {
            "mode": "compressed-sequential-rebuild",
            "distinguished": None,
            "exact_positive_certificate": False,
            "first_coarsening_separating_round": None,
            "exact_separating_round_upper_bound": None,
            "trace": trace,
        },
    }
    atomic_write_json(path, payload)
    assert _resumable_pair_result(
        path,
        index=333,
        config_sha256=config_sha256,
        expected_schema=SEQUENTIAL_PAIR_SCHEMA,
    )

    document = json.loads(path.read_text(encoding="utf-8"))
    document["comparison"].update(
        {
            "distinguished": True,
            "exact_positive_certificate": True,
            "first_coarsening_separating_round": 1,
            "exact_separating_round_upper_bound": 1,
        }
    )
    atomic_write_json(path, document)
    assert not _resumable_pair_result(
        path,
        index=333,
        config_sha256=config_sha256,
        expected_schema=SEQUENTIAL_PAIR_SCHEMA,
    )

    document = dict(payload)
    document["comparison"] = dict(payload["comparison"])
    document["comparison"]["trace"] = trace[:1]
    atomic_write_json(path, document)
    assert not _resumable_pair_result(
        path,
        index=333,
        config_sha256=config_sha256,
        expected_schema=SEQUENTIAL_PAIR_SCHEMA,
    )

    atomic_write_json(path, payload)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["source"]["files"]["unexpected.py"] = "b" * 64
    atomic_write_json(path, document)
    assert not _resumable_pair_result(path, index=333, config_sha256=config_sha256)

    atomic_write_json(path, payload)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["status"] = "tampered"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert not _resumable_pair_result(path, index=333, config_sha256=config_sha256)


def _synthetic_array_audit(role: str, dtype: str, length: int) -> dict[str, object]:
    itemsize = {"|u1": 1, "<u4": 4, "<u8": 8}[dtype]
    return {
        "file_sha256": canonical_sha256({"array": role}),
        "dtype": dtype,
        "shape": [length],
        "array_nbytes": itemsize * length,
        "npy_bytes": itemsize * length + 128,
        "ephemeral_ipc_not_persisted_in_final_artifact": True,
    }


def _synthetic_bound_audit(record: dict[str, object]) -> dict[str, object]:
    return {**record, "audit_sha256": canonical_sha256(record)}


def _synthetic_compiled_side_audit(
    *,
    side: str,
    source_sha256: str,
    config_sha256: str,
    coordinate_sha256: str,
) -> dict[str, object]:
    q_value = 2
    carrier_order = 2
    beta = 1
    arrays = {
        "source_point_orbits": _synthetic_array_audit(f"{side}-compiled-sources", "<u4", q_value),
        "target_point_orbits": _synthetic_array_audit(f"{side}-compiled-targets", "<u4", q_value),
        "weights": _synthetic_array_audit(f"{side}-compiled-weights", "<u4", q_value),
        "layout_offsets": _synthetic_array_audit(
            f"{side}-compiled-layout-offsets", "<u8", (1 << beta) + 1
        ),
        "support_offsets": _synthetic_array_audit(
            f"{side}-compiled-support-offsets", "<u8", (1 << beta) + 1
        ),
        "supports": _synthetic_array_audit(f"{side}-compiled-supports", "<u4", carrier_order),
        "spatial_starts": _synthetic_array_audit(f"{side}-compiled-spatial", "<u4", 1),
        "packed_indices": _synthetic_array_audit(f"{side}-compiled-packed", "<u4", q_value),
    }
    record: dict[str, object] = {
        "schema": SPAWN_COMPILED_SIDE_SCHEMA,
        "content_sha256": canonical_sha256({"compiled-side": side}),
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "side": side,
        "coordinate_sha256": coordinate_sha256,
        "carrier_order": carrier_order,
        "beta": beta,
        "spatial_orbitals": q_value,
        "point_sizes": [carrier_order],
        "stabilizers": [[]],
        "bucket_metadata": [{"quotient_order": q_value, "segment_count": 1}],
        "arrays": arrays,
    }
    return _synthetic_bound_audit(record)


def _synthetic_prime1_stage_audit(
    *,
    side: str,
    source_sha256: str,
    config_sha256: str,
    coordinate_sha256: str,
    compiled_side_sha256: str,
) -> dict[str, object]:
    q_value = 2
    arrays = {
        role: _synthetic_array_audit(f"{side}-stage-{role}", "<u4", q_value)
        for role in (
            "words",
            "first_blocks",
            "second_blocks",
            "second_moment_base",
            "third_moment_base",
        )
    }
    record: dict[str, object] = {
        "schema": SPAWN_PRIME1_STAGE_SCHEMA,
        "content_sha256": canonical_sha256({"prime1-stage": side}),
        "index": 333,
        "side": side,
        "round": 1,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "coordinate_sha256": coordinate_sha256,
        "compiled_side_sha256": compiled_side_sha256,
        "arrays": arrays,
    }
    return _synthetic_bound_audit(record)


def _synthetic_completed_spawned_prime1_payload(
    *, simultaneous_control_dir: Path | None = None
) -> dict[str, object]:
    source = {"files": {}, "sha256": canonical_sha256({})}
    config = evaluation_config(
        manifest={"content_sha256": "a" * 64},
        source=source,
        round_limit=1,
        working_set_cap_bytes=1 << 30,
        product_term_cap=1 << 30,
        ipc_disk_cap_bytes=1 << 30,
        fingerprint_key_mode="compressed",
        execution_mode="spawned-rebuild",
        spawned_fingerprint_profile="prime1-one-word",
        require_reference_parity=False,
        simultaneous_control_dir=simultaneous_control_dir,
    )
    config_sha256 = canonical_sha256(config)
    preflight: dict[str, object] = {
        "index": 333,
        "cycle_dimension": 1,
        "execution_mode": "spawned-preflight",
        "left": {
            "Q_A": 2,
            "P_A": 1,
            "character_support_max": 1,
            "depth_three_carrier_order": 2,
        },
        "right": {
            "Q_A": 2,
            "P_A": 1,
            "character_support_max": 1,
            "depth_three_carrier_order": 2,
        },
    }
    gate = spawned_refinement_gate_from_preflight(
        preflight,
        round_limit=1,
        working_set_cap_bytes=1 << 30,
        product_term_cap=1 << 30,
        ipc_disk_cap_bytes=1 << 30,
        fingerprint_profile="prime1-one-word",
    )
    coordinates = {"left": "b" * 64, "right": "c" * 64}
    initial_colors = {
        side: _synthetic_array_audit(f"{side}-initial-colors", "<u4", 2)
        for side in ("left", "right")
    }
    initial_weights = {
        side: _synthetic_array_audit(f"{side}-initial-exponents", "|u1", 2)
        for side in ("left", "right")
    }
    final_colors = {
        side: _synthetic_array_audit(f"{side}-final-colors", "<u4", 2) for side in ("left", "right")
    }
    compiled = {
        side: _synthetic_compiled_side_audit(
            side=side,
            source_sha256=source["sha256"],
            config_sha256=config_sha256,
            coordinate_sha256=coordinates[side],
        )
        for side in ("left", "right")
    }
    packed_state = {
        side: {
            "carrier_order": 2,
            "beta": 1,
            "coordinate_sha256": coordinates[side],
            "colors": final_colors[side],
            "weight_exponents": initial_weights[side],
            "compiled_side": compiled[side],
        }
        for side in ("left", "right")
    }

    def state_audit(
        round_index: int,
        color_count: int,
        colors: dict[str, dict[str, object]],
    ) -> dict[str, object]:
        record: dict[str, object] = {
            "schema": "ilg-tower-brec-cfi-cycle-wht-joint-state-audit-v1",
            "index": 333,
            "round": round_index,
            "color_count": color_count,
            "source_sha256": source["sha256"],
            "config_sha256": config_sha256,
            "namespace": "left then right, joint ascending unsigned-integer interning",
            "sides": {
                side: {
                    "carrier_order": 2,
                    "beta": 1,
                    "coordinate_sha256": coordinates[side],
                    "colors": colors[side],
                    "weight_exponents": initial_weights[side],
                    "compiled_side_content_sha256": compiled[side]["content_sha256"],
                }
                for side in ("left", "right")
            },
        }
        return _synthetic_bound_audit(record)

    initial_state_audit = state_audit(0, 3, initial_colors)
    final_state_audit = state_audit(1, 4, final_colors)
    trace = [
        {
            "round": 0,
            "colors": 3,
            "distinguished": False,
            "left_histogram_sha256": "d" * 64,
            "right_histogram_sha256": "d" * 64,
            "left_nonzero_colors": 3,
            "right_nonzero_colors": 3,
            "preceding_refinement_seconds": 0.0,
            "elapsed_seconds": 0.1,
        },
        {
            "round": 1,
            "colors": 4,
            "distinguished": True,
            "left_histogram_sha256": "e" * 64,
            "right_histogram_sha256": "f" * 64,
            "left_nonzero_colors": 4,
            "right_nonzero_colors": 4,
            "preceding_refinement_seconds": 0.5,
            "elapsed_seconds": 0.6,
        },
    ]
    workers: list[dict[str, object]] = []

    def resources(pid: int) -> dict[str, object]:
        return {
            "pid": pid,
            "elapsed_seconds": 0.1,
            "peak_rss_bytes": 1_000,
            "rss_cap_bytes": 1 << 30,
            "ipc_npy_bytes_after": 10_000,
        }

    for ordinal, side in enumerate(("left", "right"), start=1):
        workers.append(
            {
                "content_sha256": canonical_sha256({"worker": ordinal}),
                "request_content_sha256": canonical_sha256({"request": ordinal}),
                "side": side,
                "operation": "initialize",
                "round": 0,
                "fingerprint_profile": "prime1-one-word",
                "coordinate_sha256": coordinates[side],
                "resources": resources(100 + ordinal),
                "arrays": {
                    "colors": initial_colors[side],
                    "weight_exponents": initial_weights[side],
                },
                "color_audit": {"minimum": 0, "maximum": 2, "unique_count": 3},
                "weight_audit": {
                    "minimum_exponent": 0,
                    "maximum_exponent": 1,
                    "decoded_weight_sum": 4,
                },
                "compiled_side": compiled[side],
            }
        )
    ordinal = len(workers)
    for side in ("left", "right"):
        stage = _synthetic_prime1_stage_audit(
            side=side,
            source_sha256=source["sha256"],
            config_sha256=config_sha256,
            coordinate_sha256=coordinates[side],
            compiled_side_sha256=compiled[side]["content_sha256"],
        )
        ordinal += 1
        workers.append(
            {
                "content_sha256": canonical_sha256({"worker": ordinal}),
                "request_content_sha256": canonical_sha256({"request": ordinal}),
                "side": side,
                "operation": "prime1-prepare",
                "round": 1,
                "fingerprint_profile": "prime1-one-word",
                "coordinate_sha256": coordinates[side],
                "compiled_side_content_sha256": compiled[side]["content_sha256"],
                "input_colors": initial_colors[side],
                "input_joint_state_audit_sha256": initial_state_audit["audit_sha256"],
                "resources": resources(100 + ordinal),
                "prime1_stage": stage,
            }
        )
        ordinal += 1
        workers.append(
            {
                "content_sha256": canonical_sha256({"worker": ordinal}),
                "request_content_sha256": canonical_sha256({"request": ordinal}),
                "side": side,
                "operation": "prime1-finish",
                "round": 1,
                "fingerprint_profile": "prime1-one-word",
                "coordinate_sha256": coordinates[side],
                "compiled_side_content_sha256": compiled[side]["content_sha256"],
                "prime1_stage_content_sha256": stage["content_sha256"],
                "input_colors": initial_colors[side],
                "input_joint_state_audit_sha256": initial_state_audit["audit_sha256"],
                "resources": resources(100 + ordinal),
                "arrays": {"words": _synthetic_array_audit(f"{side}-words", "<u4", 2)},
            }
        )
    ordinal += 1
    initial_joint_state_sha256 = "1" * 64
    output_joint_state_sha256 = "2" * 64
    words_by_side = {
        row["side"]: dict(row["arrays"]["words"])
        for row in workers
        if row["operation"] == "prime1-finish"
    }
    workers.append(
        {
            "content_sha256": canonical_sha256({"worker": ordinal}),
            "request_content_sha256": canonical_sha256({"request": ordinal}),
            "side": "joint",
            "operation": "intern",
            "round": 1,
            "fingerprint_profile": "prime1-one-word",
            "joint_state_sha256": initial_joint_state_sha256,
            "output_joint_state_sha256": output_joint_state_sha256,
            "input_joint_state_audit": initial_state_audit,
            "output_joint_state_audit": final_state_audit,
            "color_count": 4,
            "color_audit": {
                "minimum": 0,
                "maximum": 3,
                "unique_count": 4,
                "left_minimum": 0,
                "left_maximum": 2,
                "right_minimum": 1,
                "right_maximum": 3,
            },
            "input_words": words_by_side,
            "resources": resources(100 + ordinal),
            "arrays": {
                "left_colors": final_colors["left"],
                "right_colors": final_colors["right"],
                "joined_words": _synthetic_array_audit("joined-words", "<u8", 4),
            },
        }
    )
    elapsed_sum = sum(float(row["resources"]["elapsed_seconds"]) for row in workers)
    comparison = {
        "mode": "compressed-spawned-rebuild-prime1-one-word",
        "distinguished": True,
        "exact_positive_certificate": True,
        "first_coarsening_separating_round": 1,
        "exact_separating_round_upper_bound": 1,
        "trace": trace,
        "preflight": gate,
        "coordinate_sha256": coordinates,
        "packed_state": packed_state,
        "packed_state_sha256": canonical_sha256(packed_state),
        "initial_joint_state_sha256": initial_joint_state_sha256,
        "final_joint_state_sha256": output_joint_state_sha256,
        "initial_joint_state_audit": initial_state_audit,
        "final_joint_state_audit": final_state_audit,
        "worker_audit": workers,
        "worker_audit_sha256": canonical_sha256(workers),
        "worker_invocations": len(workers),
        "worker_elapsed_seconds_sum": elapsed_sum,
        "max_child_peak_rss_bytes": 1_000,
        "max_ipc_npy_bytes": 10_000,
        "parent_peak_rss_bytes": 2_000,
        "elapsed_seconds": elapsed_sum + 0.1,
    }
    payload: dict[str, object] = {
        "schema": SPAWNED_PRIME1_PAIR_SCHEMA,
        "status": "completed",
        "index": 333,
        "dataset_sha256": config["dataset_sha256"],
        "backbone_manifest_content_sha256": "a" * 64,
        "source": source,
        "source_sha256": source["sha256"],
        "config": config,
        "config_sha256": config_sha256,
        "preflight": preflight,
        "launch_gate": gate,
        "postbuild_gate": gate,
        "comparison": comparison,
        "simultaneous_control_trace_parity": (
            {
                "available": False,
                "identical": None,
                "reason": "no control configured",
            }
            if simultaneous_control_dir is None
            else {
                "available": False,
                "identical": None,
                "path": str((simultaneous_control_dir / "pairs/pair_000333.json").resolve()),
            }
        ),
        "reference_trace_parity": {
            "available": False,
            "identical": None,
            "reason": "compressed namespace",
        },
        "resources": {
            "estimated_peak_bytes": gate["estimated_peak_bytes"],
            "estimated_launch_requirement_bytes": gate["estimated_launch_requirement_bytes"],
            "persistent_parent_peak_rss_bytes_before_pair": 2_000,
            "persistent_parent_peak_rss_bytes_after_pair": 2_000,
            "max_fresh_child_peak_rss_bytes": 1_000,
            "max_ipc_npy_bytes": 10_000,
            "pair_wall_seconds": elapsed_sum + 0.2,
        },
        "exactness": {
            "claim": (
                "deterministic one-sided exact-positive certificate for ordered-pair "
                "2-FWL on L^3(G)"
            ),
            "execution_mode": "spawned-rebuild",
            "initial_colors": "ordinary diagonal/edge/nonedge only",
            "namespace": "joint ascending uint64 namespace, left then right every round",
            "fingerprint_key_mode": "compressed",
            "spawned_fingerprint_profile": "prime1-one-word",
            "compressed_key_implication": (
                "equal full fingerprints imply equal compressed keys; collisions only merge"
            ),
            "fresh_process_isolation": (
                "os.posix_spawn worker per side/phase; parent retains mmap state only"
            ),
            "packed_weights": ("lossless uint8 log2 encoding of power-of-two orbital weights"),
            "ipc_binding": (
                "content-addressed NPY arrays plus request/result/joint-state SHA-256 manifests"
            ),
            "worker_receipts": (
                "worker/request content SHA-256 values are opaque receipts; retained semantic "
                "array, state, stage, schedule, and resource evidence is independently bound"
            ),
        },
    }
    payload["certificate_evidence_sha256"] = _spawned_certificate_evidence_sha256(payload)
    return payload


def _write_synthetic_spawned_payload(path: Path, payload: dict[str, object]) -> None:
    payload["certificate_evidence_sha256"] = _spawned_certificate_evidence_sha256(payload)
    atomic_write_json(path, payload)


def test_spawned_prime1_resume_accepts_fully_bound_synthetic_evidence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pair_000333.json"
    payload = _synthetic_completed_spawned_prime1_payload()
    _write_synthetic_spawned_payload(path, payload)

    assert _resumable_pair_result(
        path,
        index=333,
        config_sha256=payload["config_sha256"],
        expected_schema=SPAWNED_PRIME1_PAIR_SCHEMA,
    )


def test_spawned_prime1_resume_rejects_equal_histograms_claimed_distinguished(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pair_000333.json"
    payload = _synthetic_completed_spawned_prime1_payload()
    trace = payload["comparison"]["trace"]
    trace[-1]["right_histogram_sha256"] = trace[-1]["left_histogram_sha256"]
    _write_synthetic_spawned_payload(path, payload)

    assert not _resumable_pair_result(
        path,
        index=333,
        config_sha256=payload["config_sha256"],
        expected_schema=SPAWNED_PRIME1_PAIR_SCHEMA,
    )


@pytest.mark.parametrize("field", ("launch_gate", "postbuild_gate"))
def test_spawned_prime1_resume_rejects_missing_or_forged_gate_evidence(
    tmp_path: Path,
    field: str,
) -> None:
    path = tmp_path / "pair_000333.json"
    payload = _synthetic_completed_spawned_prime1_payload()
    payload[field] = {}
    _write_synthetic_spawned_payload(path, payload)

    assert not _resumable_pair_result(
        path,
        index=333,
        config_sha256=payload["config_sha256"],
        expected_schema=SPAWNED_PRIME1_PAIR_SCHEMA,
    )


@pytest.mark.parametrize("field", ("worker_audit", "resources", "exactness"))
def test_spawned_prime1_resume_rejects_missing_certificate_evidence(
    tmp_path: Path,
    field: str,
) -> None:
    path = tmp_path / "pair_000333.json"
    payload = _synthetic_completed_spawned_prime1_payload()
    if field == "worker_audit":
        payload["comparison"][field] = []
        payload["comparison"]["worker_audit_sha256"] = canonical_sha256([])
    else:
        payload[field] = {}
    _write_synthetic_spawned_payload(path, payload)

    assert not _resumable_pair_result(
        path,
        index=333,
        config_sha256=payload["config_sha256"],
        expected_schema=SPAWNED_PRIME1_PAIR_SCHEMA,
    )


def test_spawned_prime1_resume_rejects_rehashed_stage_binding_forgery(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pair_000333.json"
    payload = _synthetic_completed_spawned_prime1_payload()
    workers = payload["comparison"]["worker_audit"]
    stage = workers[2]["prime1_stage"]
    stage["compiled_side_sha256"] = "0" * 64
    stage["audit_sha256"] = canonical_sha256(
        {key: value for key, value in stage.items() if key != "audit_sha256"}
    )
    payload["comparison"]["worker_audit_sha256"] = canonical_sha256(workers)
    _write_synthetic_spawned_payload(path, payload)

    assert not _resumable_pair_result(
        path,
        index=333,
        config_sha256=payload["config_sha256"],
        expected_schema=SPAWNED_PRIME1_PAIR_SCHEMA,
    )


@pytest.mark.parametrize(
    "forgery",
    (
        "final_color_lifecycle",
        "child_rss_over_cap",
        "parent_rss_over_cap",
        "forged_control_parity",
        "round_zero_color_count",
        "intern_color_count",
        "finish_word_lifecycle",
        "oversized_stage_npy",
        "undersized_npy_header",
        "inflated_ipc_peak",
        "raw_joint_state_chain",
    ),
)
def test_spawned_prime1_resume_rejects_rehashed_lifecycle_and_resource_forgeries(
    tmp_path: Path,
    forgery: str,
) -> None:
    path = tmp_path / "pair_000333.json"
    payload = _synthetic_completed_spawned_prime1_payload()
    comparison = payload["comparison"]
    workers = comparison["worker_audit"]

    if forgery == "final_color_lifecycle":
        comparison["packed_state"]["left"]["colors"]["file_sha256"] = "0" * 64
        comparison["packed_state_sha256"] = canonical_sha256(comparison["packed_state"])
    elif forgery == "child_rss_over_cap":
        for row in workers:
            row["resources"]["peak_rss_bytes"] = 2 << 30
            row["resources"]["rss_cap_bytes"] = 2 << 30
        comparison["max_child_peak_rss_bytes"] = 2 << 30
        payload["resources"]["max_fresh_child_peak_rss_bytes"] = 2 << 30
    elif forgery == "parent_rss_over_cap":
        comparison["parent_peak_rss_bytes"] = 3 << 30
        payload["resources"]["persistent_parent_peak_rss_bytes_before_pair"] = 3 << 30
        payload["resources"]["persistent_parent_peak_rss_bytes_after_pair"] = 3 << 30
    elif forgery == "forged_control_parity":
        observed = canonical_sha256(
            [
                {
                    key: row[key]
                    for key in (
                        "round",
                        "colors",
                        "left_histogram_sha256",
                        "right_histogram_sha256",
                    )
                }
                for row in comparison["trace"]
            ]
        )
        payload["simultaneous_control_trace_parity"] = {
            "available": True,
            "identical": True,
            "path": str(tmp_path / "pairs/pair_000333.json"),
            "control_content_sha256": "1" * 64,
            "observed_trace_sha256": observed,
            "control_trace_sha256": observed,
        }
    elif forgery == "round_zero_color_count":
        comparison["trace"][0]["colors"] = 99
    elif forgery == "intern_color_count":
        comparison["trace"][-1]["colors"] = 9
        intern = workers[-1]
        intern["color_count"] = 9
        intern["color_audit"].update(
            {
                "maximum": 8,
                "unique_count": 9,
                "left_maximum": 7,
                "right_maximum": 8,
            }
        )
        output_state = intern["output_joint_state_audit"]
        output_state["color_count"] = 9
        output_state["audit_sha256"] = canonical_sha256(
            {key: value for key, value in output_state.items() if key != "audit_sha256"}
        )
        comparison["final_joint_state_audit"] = output_state
    elif forgery == "finish_word_lifecycle":
        workers[3]["arrays"]["words"]["file_sha256"] = "3" * 64
    elif forgery == "oversized_stage_npy":
        stage = workers[2]["prime1_stage"]
        stage["arrays"]["words"]["npy_bytes"] = 10 << 30
        stage["audit_sha256"] = canonical_sha256(
            {key: value for key, value in stage.items() if key != "audit_sha256"}
        )
    elif forgery == "undersized_npy_header":
        stage = workers[2]["prime1_stage"]
        words = stage["arrays"]["words"]
        words["npy_bytes"] = words["array_nbytes"] + 1
        stage["audit_sha256"] = canonical_sha256(
            {key: value for key, value in stage.items() if key != "audit_sha256"}
        )
    elif forgery == "inflated_ipc_peak":
        comparison["max_ipc_npy_bytes"] = payload["config"]["ipc_disk_cap_bytes"]
        payload["resources"]["max_ipc_npy_bytes"] = comparison["max_ipc_npy_bytes"]
    else:
        workers[-1]["joint_state_sha256"] = "4" * 64

    comparison["worker_audit_sha256"] = canonical_sha256(workers)
    _write_synthetic_spawned_payload(path, payload)

    assert not _resumable_pair_result(
        path,
        index=333,
        config_sha256=payload["config_sha256"],
        expected_schema=SPAWNED_PRIME1_PAIR_SCHEMA,
    )


def test_spawned_prime1_resume_rejects_negative_trace_elapsed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pair_000333.json"
    payload = _synthetic_completed_spawned_prime1_payload()
    payload["comparison"]["trace"][0]["elapsed_seconds"] = -0.5
    _write_synthetic_spawned_payload(path, payload)

    assert not _resumable_pair_result(
        path,
        index=333,
        config_sha256=payload["config_sha256"],
        expected_schema=SPAWNED_PRIME1_PAIR_SCHEMA,
    )


def test_spawned_prime1_resume_rejects_stale_optional_control_evidence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pair_000333.json"
    control_dir = tmp_path / "missing-control"
    payload = _synthetic_completed_spawned_prime1_payload(simultaneous_control_dir=control_dir)
    trace_sha256 = canonical_sha256(
        [
            {
                key: row[key]
                for key in (
                    "round",
                    "colors",
                    "left_histogram_sha256",
                    "right_histogram_sha256",
                )
            }
            for row in payload["comparison"]["trace"]
        ]
    )
    payload["simultaneous_control_trace_parity"] = {
        "available": True,
        "identical": True,
        "path": str((control_dir / "pairs/pair_000333.json").resolve()),
        "control_content_sha256": "1" * 64,
        "observed_trace_sha256": trace_sha256,
        "control_trace_sha256": trace_sha256,
    }
    _write_synthetic_spawned_payload(path, payload)
    assert _resumable_pair_result(
        path,
        index=333,
        config_sha256=payload["config_sha256"],
        expected_schema=SPAWNED_PRIME1_PAIR_SCHEMA,
    )

    with pytest.raises(AssertionError, match="control evidence is stale"):
        _revalidate_resumed_control(
            path,
            index=333,
            execution_mode="spawned-rebuild",
            control_dir=control_dir,
            require_control_parity=False,
        )


@pytest.fixture
def reference_certificate(tmp_path):
    """Compute a tiny reference trace; pair 333 is only a fixture identifier."""
    from experiments.brec.audit_streamed_orbital_depth import (
        FINGERPRINT_MOMENTS,
        FINGERPRINT_PARAMETERS,
        SCHEMA,
        streamed_joint_refinement,
    )
    from experiments.brec.common import BREC_ARTIFACT_SHA256

    # C4 remains C4 at each line depth, so this is also a depth-three carrier.
    graph = index_graph([(0, 1), (1, 2), (2, 3), (3, 0)])
    models = [
        build_stream_model(preflight_orbital_model(side, graph)) for side in ("left", "right")
    ]
    comparison = streamed_joint_refinement(
        *models,
        mode="positive-scan",
        batch_size=4,
        signature_cap_bytes=2**20,
        round_limit=1,
    )
    source = {"files": {}, "sha256": canonical_sha256({})}
    payload = {
        "schema": SCHEMA,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "source": source,
        "source_sha256": source["sha256"],
        "settings": {
            "depth": 3,
            "mode": "positive-scan",
            "fingerprint_parameters": [
                {"prime": prime, "base": base, "moments": list(FINGERPRINT_MOMENTS)}
                for prime, base in FINGERPRINT_PARAMETERS
            ],
        },
        "exactness": {
            "initial_colors": "ordinary diagonal/edge/nonedge only",
            "namespace": "joint between both graphs",
        },
        "result": {"index": 333, "comparison": comparison},
    }
    directory = tmp_path / "reference"
    atomic_write_json(directory / "pair_000333.json", payload)
    return directory, payload


def test_pair_333_reference_trace_parity_detects_mutation(reference_certificate) -> None:
    reference_dir, payload = reference_certificate
    reference_trace = payload["result"]["comparison"]["trace"]
    observed = [
        {
            "round": record["round"],
            "colors": record["colors"],
            "left_histogram_sha256": record["left_histogram"]["sha256"],
            "right_histogram_sha256": record["right_histogram"]["sha256"],
        }
        for record in reference_trace
    ]

    assert reference_trace_parity(333, observed, reference_dir=reference_dir)["identical"] is True
    observed[-1]["right_histogram_sha256"] = "0" * 64
    assert reference_trace_parity(333, observed, reference_dir=reference_dir)["identical"] is False


def test_reference_trace_rejects_wrong_dataset_binding(
    tmp_path: Path, reference_certificate
) -> None:
    _, document = reference_certificate
    document["dataset_sha256"] = "0" * 64
    atomic_write_json(tmp_path / "pair_000333.json", document)
    with pytest.raises(AssertionError, match="dataset digest mismatch"):
        reference_trace_parity(333, [], reference_dir=tmp_path)


def test_resumed_reference_is_revalidated_against_current_evidence(
    tmp_path: Path, reference_certificate
) -> None:
    reference_dir, reference = reference_certificate
    reference_trace = reference["result"]["comparison"]["trace"]
    observed = [
        {
            "round": record["round"],
            "colors": record["colors"],
            "left_histogram_sha256": record["left_histogram"]["sha256"],
            "right_histogram_sha256": record["right_histogram"]["sha256"],
        }
        for record in reference_trace
    ]
    path = tmp_path / "pair_000333.json"
    atomic_write_json(
        path,
        {
            "schema": PAIR_SCHEMA,
            "status": "completed",
            "index": 333,
            "comparison": {"trace": observed},
        },
    )
    parity = _revalidate_resumed_reference(
        path,
        index=333,
        fingerprint_key_mode="legacy",
        reference_dir=reference_dir,
        require_reference_parity=True,
    )
    assert parity is not None and parity["identical"] is True

    document = json.loads(path.read_text(encoding="utf-8"))
    document["comparison"]["trace"][-1]["right_histogram_sha256"] = "0" * 64
    atomic_write_json(path, document)
    with pytest.raises(AssertionError, match="resumed cycle-WHT trace differs"):
        _revalidate_resumed_reference(
            path,
            index=333,
            fingerprint_key_mode="legacy",
            reference_dir=reference_dir,
            require_reference_parity=True,
        )


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
def test_evaluation_cli_writes_atomic_resource_record_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = [
        "audit_cfi_cycle_wht.py",
        "--evaluate",
        "--indices",
        "333",
        "--max-working-set-mb",
        "1",
        "--output-dir",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    cycle_wht_main()
    first_output = capsys.readouterr().out
    pair_path = tmp_path / "pairs/pair_000333.json"
    report_path = tmp_path / "report.json"
    pair = json.loads(pair_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert '"event": "pair_resource_limited"' in first_output
    assert pair["status"] == "resource_limit"
    assert pair["content_sha256"]
    assert pair["launch_gate"]["within_cap"] is False
    assert report["summary"]["resource_limited_pairs"] == 1

    monkeypatch.setattr(sys, "argv", arguments)
    cycle_wht_main()
    resumed_output = capsys.readouterr().out
    assert '"event": "pair_resumed"' in resumed_output


def test_sequential_gate_accounts_for_one_active_side_and_retained_joint_state() -> None:
    pair_preflight = {
        "left": {"Q_A": 10_000, "P_A": 20_000, "character_support_max": 17},
        "right": {"Q_A": 12_000, "P_A": 24_000, "character_support_max": 19},
    }
    gate = sequential_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=4,
        working_set_cap_bytes=1 << 30,
        product_term_cap=10_000_000,
        product_workers=3,
    )

    assert gate["execution_mode"] == "sequential-rebuild"
    assert gate["active_side_spatial_orbitals"] == 12_000
    assert gate["joint_spatial_orbitals"] == 22_000
    assert gate["estimated_active_side_bytes"] == 800 * 12_000
    assert gate["estimated_retained_cross_side_bytes"] == 48 * 22_000
    assert gate["product_scratch_bytes"] == 64 * 19 * 19 * 3
    assert gate["estimated_peak_bytes"] == (
        gate["estimated_active_side_bytes"]
        + gate["estimated_retained_cross_side_bytes"]
        + gate["product_scratch_bytes"]
    )
    assert gate["within_cap"] is True


def test_packed_weight_exponents_preserve_exact_histogram() -> None:
    colors = np.asarray([0, 1, 0, 2, 1, 2], dtype=np.uint32)
    weights = np.asarray([1, 2, 4, 8, 65_536, 16], dtype=np.uint32)
    exponents = _packed_weight_exponents(weights)

    assert exponents.dtype == np.uint8
    np.testing.assert_array_equal(
        _weighted_cycle_histogram_exponents(colors, exponents, 3),
        np.asarray([5, 65_538, 24], dtype=np.int64),
    )
    with pytest.raises(AssertionError, match="powers of two"):
        _packed_weight_exponents(np.asarray([3], dtype=np.uint32))
    with pytest.raises(AssertionError, match="cycle group"):
        _packed_weight_exponents(weights, beta=8)
    with pytest.raises(AssertionError, match="ordered pairs"):
        _packed_weight_exponents(weights, beta=16, carrier_order=257)


def test_content_addressed_npy_rejects_mutation_and_path_escape(tmp_path: Path) -> None:
    reference = _write_content_addressed_array(
        tmp_path,
        "colors",
        np.arange(32, dtype=np.uint32),
    )
    observed = _load_content_addressed_array(tmp_path, reference)
    np.testing.assert_array_equal(observed, np.arange(32, dtype=np.uint32))
    del observed

    escaped = dict(reference)
    escaped["path"] = "../outside.npy"
    with pytest.raises(AssertionError, match="relative IPC path"):
        _load_content_addressed_array(tmp_path, escaped)

    path = tmp_path / reference["path"]
    document = bytearray(path.read_bytes())
    document[-1] ^= 1
    path.write_bytes(document)
    with pytest.raises(AssertionError, match="digest mismatch"):
        _load_content_addressed_array(tmp_path, reference)


def test_spawned_gate_separates_child_parent_intern_and_disk_phases() -> None:
    pair_preflight = {
        "left": {"Q_A": 10_000, "P_A": 20_000, "character_support_max": 17},
        "right": {"Q_A": 12_000, "P_A": 24_000, "character_support_max": 19},
    }
    gate = spawned_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=4,
        working_set_cap_bytes=1 << 30,
        product_term_cap=10_000_000,
        ipc_disk_cap_bytes=1 << 30,
    )
    assert gate["execution_mode"] == "spawned-rebuild"
    assert gate["estimated_retained_parent_bytes"] == 5 * 22_000
    assert gate["estimated_intern_worker_bytes"] == 64 * 22_000
    assert gate["estimated_ipc_disk_peak_bytes"] == 49 * 22_000
    assert gate["estimated_ipc_disk_requirement_bytes"] == (
        gate["estimated_ipc_disk_peak_bytes"] + gate["ipc_disk_headroom_bytes"]
    )
    assert gate["estimated_peak_bytes"] == max(
        gate["estimated_child_phase_bytes"], gate["estimated_intern_worker_bytes"]
    )
    assert gate["within_cap"] is True
    prime_one = spawned_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=4,
        working_set_cap_bytes=1 << 30,
        product_term_cap=10_000_000,
        ipc_disk_cap_bytes=1 << 30,
        fingerprint_profile="prime1-one-word",
    )
    assert prime_one["product_terms"] * 2 == gate["product_terms"]
    assert prime_one["active_fingerprint_primes"] == 1
    # Source-bound pair333/pair343 staged controls calibrate the prime-one
    # admission coefficient; the live worker watchdog remains authoritative.
    assert prime_one["child_bytes_per_orbital"] == 288
    assert prime_one["candidate_prime1_bytes_per_orbital"] == 288
    assert prime_one["prime1_affine_bytes_per_orbital"] == 32
    assert prime_one["prime1_affine_base_bytes"] == 512 * 1024**2
    assert prime_one["candidate_prime1_is_admission_bound"] is True
    assert prime_one["candidate_estimated_child_active_bytes"] == 288 * 12_000
    assert (
        prime_one["candidate_estimated_launch_requirement_bytes"]
        == prime_one["estimated_launch_requirement_bytes"]
    )
    assert prime_one["estimated_ipc_disk_peak_bytes"] == max(
        49 * 22_000,
        (24 + 5) * 22_000 + 24 * 10_000,
        (24 + 5) * 22_000 + 4 * 10_000 + 24 * 12_000,
    )


def test_spawned_gate_charges_parallel_initialization_and_scopes_config() -> None:
    q = 56_755_970
    pair_preflight = {
        side: {
            "Q_A": q,
            "P_A": 75_577_262_640,
            "character_support_max": 1_639,
        }
        for side in ("left", "right")
    }
    gate = spawned_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=4,
        working_set_cap_bytes=16 * 1024**3,
        product_term_cap=2_000_000_000_000,
        ipc_disk_cap_bytes=8 * 1024**3,
        fingerprint_profile="prime1-one-word",
        initialize_workers=2,
    )
    expected_concurrent_initialize = 40 * q + 2 * 1024**3 + 5 * (2 * q)
    assert gate["initialize_workers"] == 2
    assert gate["estimated_concurrent_initialize_bytes"] == expected_concurrent_initialize
    assert gate["estimated_concurrent_initialize_bytes"] > 2 * 2_160_000_000
    assert gate["estimated_peak_bytes"] == max(
        gate["estimated_child_phase_bytes"],
        gate["estimated_intern_worker_bytes"],
        expected_concurrent_initialize,
    )

    config = evaluation_config(
        manifest={"content_sha256": "manifest"},
        source={"sha256": "source"},
        round_limit=4,
        working_set_cap_bytes=16 * 1024**3,
        product_term_cap=2_000_000_000_000,
        fingerprint_key_mode="compressed",
        execution_mode="spawned-rebuild",
        spawned_fingerprint_profile="prime1-one-word",
        spawned_initialize_workers=2,
    )
    assert config["spawned_initialize_workers"] == 2
    with pytest.raises(AssertionError, match="parallel initialization"):
        evaluation_config(
            manifest={"content_sha256": "manifest"},
            source={"sha256": "source"},
            round_limit=4,
            working_set_cap_bytes=16 * 1024**3,
            product_term_cap=2_000_000_000_000,
            spawned_initialize_workers=2,
        )


def test_spawned_worker_elapsed_lower_bound_accounts_only_for_initialize_overlap() -> None:
    audit = [
        {"operation": "initialize", "resources": {"elapsed_seconds": 11.0}},
        {"operation": "initialize", "resources": {"elapsed_seconds": 13.0}},
        {"operation": "prime1-prepare", "resources": {"elapsed_seconds": 5.0}},
        {"operation": "prime1-finish", "resources": {"elapsed_seconds": 7.0}},
        {"operation": "intern", "resources": {"elapsed_seconds": 3.0}},
    ]
    assert _spawned_worker_elapsed_lower_bound(audit, initialize_workers=1) == 39.0
    assert _spawned_worker_elapsed_lower_bound(audit, initialize_workers=2) == 28.0
    with pytest.raises(AssertionError, match="incomplete"):
        _spawned_worker_elapsed_lower_bound(audit[1:], initialize_workers=2)


@pytest.mark.parametrize(
    ("q", "p", "expected_requirement", "expected_terms"),
    [
        (2_520_568, 1_007_108_638, 795_684_080, 24_170_607_312),
        (2_523_952, 1_010_341_490, 795_826_208, 24_248_195_760),
    ],
)
def test_calibrated_prime1_gate_keeps_work_raise_explicit(
    q: int, p: int, expected_requirement: int, expected_terms: int
) -> None:
    pair_preflight = {
        side: {"Q_A": q, "P_A": p, "character_support_max": 541} for side in ("left", "right")
    }
    default_work = spawned_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=4,
        working_set_cap_bytes=896 * 1024**2,
        product_term_cap=20_000_000_000,
        ipc_disk_cap_bytes=1 << 30,
        fingerprint_profile="prime1-one-word",
    )
    assert default_work["estimated_launch_requirement_bytes"] == expected_requirement
    assert default_work["product_terms"] == expected_terms
    assert default_work["estimated_launch_requirement_bytes"] < 896 * 1024**2
    assert default_work["within_cap"] is False

    explicit_work_raise = spawned_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=4,
        working_set_cap_bytes=896 * 1024**2,
        product_term_cap=25_000_000_000,
        ipc_disk_cap_bytes=1 << 30,
        fingerprint_profile="prime1-one-word",
    )
    assert explicit_work_raise["within_cap"] is True


def test_large_prime1_gate_uses_affine_envelope_and_keeps_phase_margins() -> None:
    q = 56_755_970
    pair_preflight = {
        side: {
            "Q_A": q,
            "P_A": 75_577_262_640,
            "character_support_max": 1_639,
        }
        for side in ("left", "right")
    }
    gate = spawned_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=4,
        working_set_cap_bytes=7_200 * 1024**2,
        product_term_cap=2_000_000_000_000,
        ipc_disk_cap_bytes=8 * 1024**3,
        fingerprint_profile="prime1-one-word",
    )

    assert gate["linear_estimated_child_active_bytes"] == 288 * q
    assert gate["affine_estimated_child_active_bytes"] == 32 * q + 512 * 1024**2
    assert gate["estimated_child_active_bytes"] == gate["affine_estimated_child_active_bytes"]
    assert gate["estimated_peak_bytes"] == gate["estimated_child_phase_bytes"]
    assert gate["estimated_intern_worker_bytes"] == 12 * (2 * q) + 512 * 1024**2
    assert gate["estimated_launch_requirement_bytes"] < 7_200 * 1024**2
    assert gate["estimated_ipc_disk_requirement_bytes"] < 8 * 1024**3
    assert gate["within_cap"] is True


@pytest.mark.parametrize(
    ("q", "observed_peak", "support"),
    [
        (2_520_568, 402_194_432, 541),
        (5_769_408, 955_416_576, 1_037),
        (8_664_372, 877_101_056, 1_324),
    ],
)
def test_prime1_gate_envelope_exceeds_source_bound_observed_controls(
    q: int, observed_peak: int, support: int
) -> None:
    gate = spawned_refinement_gate_from_preflight(
        {
            side: {"Q_A": q, "P_A": 1, "character_support_max": support}
            for side in ("left", "right")
        },
        round_limit=0,
        working_set_cap_bytes=32 * 1024**3,
        product_term_cap=1,
        ipc_disk_cap_bytes=32 * 1024**3,
        fingerprint_profile="prime1-one-word",
    )
    assert gate["estimated_launch_requirement_bytes"] > observed_peak


def test_required_simultaneous_control_is_checked_before_refinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    def forbidden_refinement(*args: object, **kwargs: object) -> None:
        nonlocal called
        called = True
        raise AssertionError("refinement must not start")

    monkeypatch.setattr(
        "experiments.brec.audit_cfi_cycle_wht.cycle_joint_refinement_rebuilding",
        forbidden_refinement,
    )
    with pytest.raises(AssertionError, match="required simultaneous control is unavailable"):
        evaluate_cycle_pair_rebuilding(
            object(),
            {"index": 333},
            pair_preflight={},
            launch_gate={"within_cap": True},
            source={"sha256": "source"},
            config={"execution_mode": "sequential-rebuild", "fingerprint_key_mode": "compressed"},
            config_sha256="config",
            simultaneous_control_dir=tmp_path,
            require_simultaneous_control_parity=True,
        )
    assert called is False


def test_cli_rejects_control_output_pair_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_cfi_cycle_wht.py",
            "--evaluate",
            "--indices",
            "333",
            "--execution-mode",
            "sequential-rebuild",
            "--fingerprint-key-mode",
            "compressed",
            "--simultaneous-control-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit):
        cycle_wht_main()
    assert "resolve to the same pair path" in capsys.readouterr().err


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
def test_sequential_cli_matches_simultaneous_control_and_revalidates_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    control_dir = tmp_path / "simultaneous"
    sequential_dir = tmp_path / "sequential"
    common = [
        "--evaluate",
        "--indices",
        "333",
        "--round-limit",
        "4",
        "--fingerprint-key-mode",
        "compressed",
        "--max-working-set-mb",
        "896",
        "--no-resume",
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit_cfi_cycle_wht.py", *common, "--output-dir", str(control_dir)],
    )
    cycle_wht_main()
    capsys.readouterr()

    sequential_arguments = [
        "audit_cfi_cycle_wht.py",
        *common,
        "--execution-mode",
        "sequential-rebuild",
        "--simultaneous-control-dir",
        str(control_dir),
        "--require-simultaneous-control-parity",
        "--output-dir",
        str(sequential_dir),
    ]
    monkeypatch.setattr(sys, "argv", sequential_arguments)
    cycle_wht_main()
    output = capsys.readouterr().out

    control = json.loads((control_dir / "pairs/pair_000333.json").read_text(encoding="utf-8"))
    sequential_path = sequential_dir / "pairs/pair_000333.json"
    sequential = json.loads(sequential_path.read_text(encoding="utf-8"))
    report = json.loads((sequential_dir / "report.json").read_text(encoding="utf-8"))
    assert sequential["schema"] == SEQUENTIAL_PAIR_SCHEMA
    assert sequential["config"]["execution_mode"] == "sequential-rebuild"
    assert sequential["comparison"]["mode"] == "compressed-sequential-rebuild"
    assert sequential["comparison"]["model_build_count"] == 10
    assert sequential["comparison"]["first_coarsening_separating_round"] == 4
    assert sequential["simultaneous_control_trace_parity"]["identical"] is True
    assert [
        (
            row["colors"],
            row["left_histogram_sha256"],
            row["right_histogram_sha256"],
        )
        for row in sequential["comparison"]["trace"]
    ] == [
        (
            row["colors"],
            row["left_histogram_sha256"],
            row["right_histogram_sha256"],
        )
        for row in control["comparison"]["trace"]
    ]
    assert report["schema"] == SEQUENTIAL_REPORT_SCHEMA
    assert report["summary"]["simultaneous_control_trace_identical_pairs"] == 1
    assert '"event": "side_build_started"' in output
    assert '"event": "side_build_completed"' in output

    resumed_arguments = [argument for argument in sequential_arguments if argument != "--no-resume"]
    monkeypatch.setattr(sys, "argv", resumed_arguments)
    cycle_wht_main()
    resumed_output = capsys.readouterr().out
    assert '"event": "pair_resumed"' in resumed_output
    assert '"simultaneous_control_trace_identical": true' in resumed_output

    spawned_dir = tmp_path / "spawned"
    spawned_arguments = [
        "audit_cfi_cycle_wht.py",
        *common,
        "--execution-mode",
        "spawned-rebuild",
        "--simultaneous-control-dir",
        str(control_dir),
        "--require-simultaneous-control-parity",
        "--output-dir",
        str(spawned_dir),
    ]
    monkeypatch.setattr(sys, "argv", spawned_arguments)
    cycle_wht_main()
    spawned_output = capsys.readouterr().out
    spawned_path = spawned_dir / "pairs/pair_000333.json"
    spawned = json.loads(spawned_path.read_text(encoding="utf-8"))
    spawned_report = json.loads((spawned_dir / "report.json").read_text(encoding="utf-8"))
    assert spawned["schema"] == SPAWNED_PAIR_SCHEMA
    assert spawned["config"]["execution_mode"] == "spawned-rebuild"
    assert spawned["comparison"]["mode"] == "compressed-spawned-rebuild-two-prime"
    assert spawned["comparison"]["worker_invocations"] == 14
    assert len({row["resources"]["pid"] for row in spawned["comparison"]["worker_audit"]}) == 14
    assert spawned["comparison"]["first_coarsening_separating_round"] == 4
    assert spawned["simultaneous_control_trace_parity"]["identical"] is True
    assert [
        (
            row["colors"],
            row["left_histogram_sha256"],
            row["right_histogram_sha256"],
        )
        for row in spawned["comparison"]["trace"]
    ] == [
        (
            row["colors"],
            row["left_histogram_sha256"],
            row["right_histogram_sha256"],
        )
        for row in control["comparison"]["trace"]
    ]
    assert spawned_report["schema"] == SPAWNED_REPORT_SCHEMA
    assert spawned_report["summary"]["simultaneous_control_trace_identical_pairs"] == 1
    assert '"event": "side_worker_started"' in spawned_output
    assert '"event": "side_worker_completed"' in spawned_output

    spawned_resume = [argument for argument in spawned_arguments if argument != "--no-resume"]
    monkeypatch.setattr(sys, "argv", spawned_resume)
    cycle_wht_main()
    spawned_resumed_output = capsys.readouterr().out
    assert '"event": "pair_resumed"' in spawned_resumed_output
    assert '"simultaneous_control_trace_identical": true' in spawned_resumed_output


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
@pytest.mark.parametrize("side", ("left", "right"))
@pytest.mark.parametrize("prime", (1_000_000_007, 1_000_000_009))
def test_pair_333_character_blocks_round_trip_atomic_and_arbitrary_values(
    side: str, prime: int
) -> None:
    history, generators, point_orbits = _pair_333_side(side)
    orbitals = compile_spatial_orbitals(generators, point_orbits)
    layout = compile_character_block_layout(orbitals)
    plan = compile_character_transform_plan(orbitals, layout=layout)
    atomic = atomic_orbital_colors(orbitals, history[-1])
    arbitrary = (
        np.arange(orbitals.orbital_count, dtype=np.uint64) * np.uint64(104_729)
        + orbitals.source_point_orbits.astype(np.uint64) * np.uint64(65_537)
        + orbitals.relative_cosets.astype(np.uint64) * np.uint64(257)
        + np.uint64(17)
    ) % np.uint64(prime)

    assert layout.entry_count == orbitals.orbital_count
    assert plan.planned_entries == orbitals.orbital_count
    expected_plan_bytes = np.dtype(np.uint32).itemsize * (
        orbitals.orbital_count + sum(bucket.segment_count for bucket in plan.buckets)
    )
    assert plan.retained_numpy_bytes == expected_plan_bytes
    spatial_indices = np.concatenate(
        [
            (
                bucket.spatial_starts[:, np.newaxis]
                + np.arange(bucket.quotient_order, dtype=np.uint32)[np.newaxis, :]
            ).ravel()
            for bucket in plan.buckets
        ]
    )
    packed_indices = np.concatenate([bucket.packed_indices.ravel() for bucket in plan.buckets])
    np.testing.assert_array_equal(np.sort(spatial_indices), np.arange(orbitals.orbital_count))
    np.testing.assert_array_equal(np.sort(packed_indices), np.arange(orbitals.orbital_count))
    # Production can release the large Python orbital dictionary once the two
    # exact permutations have been audited and compiled.
    assert orbitals.key_to_index is not None
    orbitals.key_to_index.clear()
    for original in (atomic, arbitrary):
        blocks = forward_character_blocks(
            orbitals,
            original,
            prime=prime,
            layout=layout,
            plan=plan,
        )
        restored = inverse_character_blocks(orbitals, blocks, plan=plan)
        np.testing.assert_array_equal(
            restored,
            np.asarray(original, dtype=np.uint64) % np.uint64(prime),
        )


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
@pytest.mark.parametrize("side", ("left", "right"))
def test_pair_333_index_free_spatial_orbitals_match_reference_lookup(side: str) -> None:
    history, generators, point_orbits = _pair_333_side(side)
    reference = compile_spatial_orbitals(generators, point_orbits)
    compact = compile_spatial_orbitals(generators, point_orbits, retain_key_index=False)

    assert reference.key_to_index is not None
    assert compact.key_to_index is None
    np.testing.assert_array_equal(compact.point_pair_offsets, reference.point_pair_offsets)
    for name in (
        "source_point_orbits",
        "target_point_orbits",
        "relative_cosets",
        "representative_sources",
        "representative_targets",
        "weights",
    ):
        np.testing.assert_array_equal(getattr(compact, name), getattr(reference, name))
    order = len(history[-1])
    rng = np.random.default_rng(333)
    rows = rng.integers(0, order, size=4096)
    columns = rng.integers(0, order, size=4096)
    np.testing.assert_array_equal(
        spatial_orbital_indices(compact, rows, columns),
        spatial_orbital_indices(reference, rows, columns),
    )


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
def test_pair_333_constant_matrix_has_only_trivial_character() -> None:
    _, generators, point_orbits = _pair_333_side("left")
    orbitals = compile_spatial_orbitals(generators, point_orbits)
    blocks = forward_character_blocks(
        orbitals,
        np.ones(orbitals.orbital_count, dtype=np.uint8),
        prime=1_000_000_007,
    )

    np.testing.assert_array_equal(
        blocks.block(0),
        np.full(blocks.block(0).shape, 1 << orbitals.beta, dtype=np.uint64),
    )
    for character in range(1, 1 << orbitals.beta):
        assert not np.any(blocks.block(character))


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
@pytest.mark.parametrize("bad_modulus", (2, 10, 1 << 63, (1 << 63) + 1))
def test_character_transform_rejects_unsafe_modulus(bad_modulus: int) -> None:
    _, generators, point_orbits = _pair_333_side("left")
    orbitals = compile_spatial_orbitals(generators, point_orbits)
    with pytest.raises(AssertionError, match="modulus"):
        forward_character_blocks(
            orbitals,
            np.zeros(orbitals.orbital_count, dtype=np.uint8),
            prime=bad_modulus,
        )


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
@pytest.mark.parametrize("side", ("left", "right"))
@pytest.mark.parametrize("prime", (1_000_000_007, 1_000_000_009))
def test_pair_333_exact_character_product_matches_literal_dense_product(
    side: str, prime: int
) -> None:
    history, generators, point_orbits = _pair_333_side(side)
    orbitals = compile_spatial_orbitals(generators, point_orbits)
    layout = compile_character_block_layout(orbitals)
    indices = np.arange(orbitals.orbital_count, dtype=np.uint64)
    left_values = (indices * np.uint64(17) + np.uint64(3)) % np.uint64(29)
    right_values = (
        indices * np.uint64(23)
        + orbitals.target_point_orbits.astype(np.uint64) * np.uint64(5)
        + np.uint64(11)
    ) % np.uint64(31)
    left_blocks = forward_character_blocks(orbitals, left_values, prime=prime, layout=layout)
    right_blocks = forward_character_blocks(orbitals, right_values, prime=prime, layout=layout)
    product_blocks = exact_character_block_product(orbitals, left_blocks, right_blocks)
    for workers in (1, 2, 4):
        fast_product_blocks = fast_character_block_product(
            orbitals,
            left_blocks,
            right_blocks,
            unsafe="refuse",
            workers=workers,
        )
        np.testing.assert_array_equal(fast_product_blocks.values, product_blocks.values)

    order = len(history[-1])
    rows = np.repeat(np.arange(order, dtype=np.int64), order)
    columns = np.tile(np.arange(order, dtype=np.int64), order)
    orbital_labels = spatial_orbital_indices(orbitals, rows, columns).reshape(order, order)
    left_dense = left_values[orbital_labels]
    right_dense = right_values[orbital_labels]
    # Every literal dot product is below 364 * 28 * 30 < 2^53, so this
    # uint64 matrix multiplication is an exact independent oracle.
    dense_product = (left_dense @ right_dense) % np.uint64(prime)
    expected_spatial = dense_product[
        orbitals.representative_sources,
        orbitals.representative_targets,
    ]
    observed_spatial = inverse_character_blocks(orbitals, product_blocks)
    np.testing.assert_array_equal(observed_spatial, expected_spatial)

    expected_blocks = forward_character_blocks(
        orbitals, expected_spatial, prime=prime, layout=layout
    )
    np.testing.assert_array_equal(product_blocks.values, expected_blocks.values)


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
def test_pair_333_spatial_transpose_matches_literal_transpose_and_character_blocks() -> None:
    history, generators, point_orbits = _pair_333_side("left")
    orbitals = compile_spatial_orbitals(generators, point_orbits)
    values = (
        np.arange(orbitals.orbital_count, dtype=np.uint64) * np.uint64(37) + np.uint64(19)
    ) % np.uint64(101)
    transposed = transpose_spatial_values(orbitals, values)
    order = len(history[-1])
    rows = np.repeat(np.arange(order, dtype=np.int64), order)
    columns = np.tile(np.arange(order, dtype=np.int64), order)
    labels = spatial_orbital_indices(orbitals, rows, columns).reshape(order, order)
    np.testing.assert_array_equal(transposed[labels], values[labels].T)

    prime = 1_000_000_007
    layout = compile_character_block_layout(orbitals)
    original_blocks = forward_character_blocks(orbitals, values, prime=prime, layout=layout)
    transposed_blocks = forward_character_blocks(orbitals, transposed, prime=prime, layout=layout)
    for character in range(1 << orbitals.beta):
        np.testing.assert_array_equal(
            transposed_blocks.block(character),
            original_blocks.block(character).T,
        )
