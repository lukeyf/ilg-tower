"""Pair-354 inventory for reusing literal ``c2`` keys in exact ``c3``.

This module is deliberately a preflight, not an evaluator.  The exact-delta
run proves equality of the weighted ``c2`` histogram and can assign canonical
IDs to its routed literal keys.  A third pair-refinement round needs more: for
every middle vertex ``z`` it must query the two *coordinate-coherent* values
``c2(z, y)`` and ``c2(x, z)``.  Equality of a color histogram does not provide
that coherent table or its intersection numbers.

The inventory below separates the cheap, safe reuse (retaining routed IDs)
from the missing complete route.  All byte counts are numeric lower envelopes:
container, allocator, sorting, output-histogram, and parent-process memory are
intentionally excluded.  Consequently a lower envelope crossing a cap is a
proof of infeasibility, while fitting below it is not an admission to run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from ilg_tower.line_pair_third_screen import (
    PAIR354_LINE_VERTICES,
    PAIR354_PAIR_ORBITALS,
    PAIR354_POINT_ORBITS,
    PAIR354_RADIUS_FOUR_TARGETS,
    PAIR354_REPRESENTATIVE_STATES,
    PAIR354_TRIPLE_ORBITS,
    PAIR354_WEIGHTED_RADIUS_FOUR_TARGETS,
)

PAIR354_ROUTED_C2_REFERENCES: Final = 374_396
PAIR354_ROUTED_C2_WEIGHTED_MASS: Final = 141_069_504
PAIR354_ROUTED_LITERAL_KEY_BYTES_BOTH: Final = 431_385_428
PAIR354_LITERAL_EVALUATOR_NUMERIC_PAYLOAD: Final = 456_489_896
PAIR354_MAX_REPRESENTATIVE_C1_SUPPORT: Final = 2_603
PAIR354_FULL_AUT_GENERATORS: Final = 12
PAIR354_LIFTED_ACTION_CELLS: Final = 4_801_320
PAIR354_OBSERVED_LIFTED_ACTION_MISMATCHES: Final = 241_350
PAIR354_OBSERVED_POINT_LABEL_MISMATCHES: Final = 6_106
PAIR354_LEFT_FULL_AUT_ARTIFACT_SHA256: Final = (
    "d31198c29d9c85026e69ad8b0ac4e71bdabf1147af36f6ec65f90d3d6ec5d2a5"
)
PAIR354_RIGHT_FULL_AUT_ARTIFACT_SHA256: Final = (
    "14ea703486598207cdd1da74cfcfe8611d390372b07782a936bed2099a99a374"
)


@dataclass(frozen=True, slots=True)
class AlignedTransportDiagnostic:
    """Recomputed diagnostic under the pinned, current coordinate alignment."""

    left_file_sha256: str
    right_file_sha256: str
    generators: int
    l3_action_cells: int
    l3_action_mismatches: int
    lifted_action_cells: int
    lifted_action_mismatches: int
    identical_lifted_generator_rows: int
    point_label_cells: int
    point_label_mismatches: int
    representatives_equal: bool
    orbit_weights_equal: bool


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(archive: np.lib.npyio.NpzFile) -> dict[str, object]:
    raw = np.asarray(archive["metadata_utf8"], dtype=np.uint8)
    value = json.loads(raw.tobytes().decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("full-automorphism metadata must be a JSON object")
    return value


def _lifted_action(
    action: np.ndarray, endpoints: np.ndarray, edge_keys: np.ndarray, l3_order: int
) -> np.ndarray:
    mapped_left = action[endpoints[:, 0]]
    mapped_right = action[endpoints[:, 1]]
    low = np.minimum(mapped_left, mapped_right).astype(np.uint64, copy=False)
    high = np.maximum(mapped_left, mapped_right).astype(np.uint64, copy=False)
    mapped_keys = low * l3_order + high
    positions = np.searchsorted(edge_keys, mapped_keys)
    if np.any(positions >= len(edge_keys)) or np.any(
        edge_keys[positions] != mapped_keys
    ):
        raise ValueError("an L3 generator does not lift to the stored L4 edges")
    return positions.astype(np.uint32, copy=False)


def audit_pair354_aligned_transport_actions(
    left_artifact: str | Path, right_artifact: str | Path
) -> AlignedTransportDiagnostic:
    """Recompute the pinned cross-mate action mismatch diagnostic.

    This comparison concerns only the supplied coordinate alignment and the
    supplied common ordering of the 12 normalized generators.  A mismatch
    prevents direct coordinatewise transporter cancellation; it does not prove
    that no different coherent conjugacy exists.
    """

    left_path = Path(left_artifact)
    right_path = Path(right_artifact)
    left_sha256 = _file_sha256(left_path)
    right_sha256 = _file_sha256(right_path)
    if left_sha256 != PAIR354_LEFT_FULL_AUT_ARTIFACT_SHA256:
        raise ValueError("left full-automorphism artifact is not pinned")
    if right_sha256 != PAIR354_RIGHT_FULL_AUT_ARTIFACT_SHA256:
        raise ValueError("right full-automorphism artifact is not pinned")

    with (
        np.load(left_path, allow_pickle=False) as left,
        np.load(right_path, allow_pickle=False) as right,
    ):
        left_metadata = _metadata(left)
        right_metadata = _metadata(right)
        if left_metadata.get("side") != "left" or right_metadata.get("side") != "right":
            raise ValueError("full-automorphism artifact sides are reversed")
        if left_metadata.get("config_sha256") != right_metadata.get("config_sha256"):
            raise ValueError("full-automorphism configurations differ")

        left_actions = np.asarray(left["l3_full_generator_actions"], dtype=np.uint32)
        right_actions = np.asarray(right["l3_full_generator_actions"], dtype=np.uint32)
        left_endpoints = np.asarray(left["l4_vertex_endpoints_in_L3"], dtype=np.uint32)
        right_endpoints = np.asarray(
            right["l4_vertex_endpoints_in_L3"], dtype=np.uint32
        )
        left_labels = np.asarray(left["l4_orbit_labels"], dtype=np.uint32)
        right_labels = np.asarray(right["l4_orbit_labels"], dtype=np.uint32)
        expected_action_shape = (PAIR354_FULL_AUT_GENERATORS, 19_926)
        expected_endpoint_shape = (PAIR354_LINE_VERTICES, 2)
        if (
            left_actions.shape != expected_action_shape
            or right_actions.shape != expected_action_shape
            or left_endpoints.shape != expected_endpoint_shape
            or right_endpoints.shape != expected_endpoint_shape
            or left_labels.shape != (PAIR354_LINE_VERTICES,)
            or right_labels.shape != (PAIR354_LINE_VERTICES,)
        ):
            raise ValueError("full-automorphism artifact dimensions changed")

        l3_order = left_actions.shape[1]
        left_keys = (
            left_endpoints[:, 0].astype(np.uint64) * l3_order
            + left_endpoints[:, 1]
        )
        right_keys = (
            right_endpoints[:, 0].astype(np.uint64) * l3_order
            + right_endpoints[:, 1]
        )
        if np.any(left_keys[1:] <= left_keys[:-1]) or np.any(
            right_keys[1:] <= right_keys[:-1]
        ):
            raise ValueError("stored L4 edge coordinates are not strictly sorted")

        lifted_mismatches = 0
        identical_rows = 0
        for generator in range(PAIR354_FULL_AUT_GENERATORS):
            left_lift = _lifted_action(
                left_actions[generator], left_endpoints, left_keys, l3_order
            )
            right_lift = _lifted_action(
                right_actions[generator], right_endpoints, right_keys, l3_order
            )
            mismatch = int(np.count_nonzero(left_lift != right_lift))
            lifted_mismatches += mismatch
            identical_rows += int(mismatch == 0)

        return AlignedTransportDiagnostic(
            left_file_sha256=left_sha256,
            right_file_sha256=right_sha256,
            generators=PAIR354_FULL_AUT_GENERATORS,
            l3_action_cells=int(left_actions.size),
            l3_action_mismatches=int(np.count_nonzero(left_actions != right_actions)),
            lifted_action_cells=(
                PAIR354_FULL_AUT_GENERATORS * PAIR354_LINE_VERTICES
            ),
            lifted_action_mismatches=lifted_mismatches,
            identical_lifted_generator_rows=identical_rows,
            point_label_cells=PAIR354_LINE_VERTICES,
            point_label_mismatches=int(np.count_nonzero(left_labels != right_labels)),
            representatives_equal=bool(
                np.array_equal(
                    left["l4_orbit_representatives"],
                    right["l4_orbit_representatives"],
                )
            ),
            orbit_weights_equal=bool(
                np.array_equal(left["l4_orbit_sizes"], right["l4_orbit_sizes"])
            ),
        )


@dataclass(frozen=True, slots=True)
class ExactC3ReuseLimits:
    """Numeric widths and the strict in-process memory budget."""

    memory_cap_bytes: int = 960 * 1024**2
    color_id_bytes: int = 4
    target_id_bytes: int = 4
    row_offset_bytes: int = 8
    transporter_record_bytes: int = 8

    def __post_init__(self) -> None:
        for name in (
            "memory_cap_bytes",
            "color_id_bytes",
            "target_id_bytes",
            "row_offset_bytes",
            "transporter_record_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.memory_cap_bytes >= 1024**3:
            raise ValueError("the numeric memory cap must be strictly below 1 GiB")
        if self.color_id_bytes != 4 or self.target_id_bytes != 4:
            raise ValueError("pair-354 c3 reuse v1 fixes uint32 IDs")
        if self.row_offset_bytes != 8:
            raise ValueError("pair-354 c3 reuse v1 fixes uint64 row offsets")
        if self.transporter_record_bytes < 5:
            raise ValueError("a packed transporter record needs at least five bytes")


@dataclass(frozen=True, slots=True)
class ExactC3ReuseInventory:
    """Exact arithmetic and fail-closed readiness status for pair 354."""

    memory_cap_bytes: int
    line_vertices: int
    point_orbits: int
    representative_states: int
    routed_references: int
    routed_weighted_mass: int
    routed_reference_bytes: int
    routed_color_ids_one_side_bytes: int
    routed_color_ids_both_sides_bytes: int
    retained_routed_bundle_bytes: int
    streamed_literal_key_bytes_both_sides: int
    full_representative_ids_one_side_bytes: int
    full_representative_ids_both_sides_bytes: int
    pair_orbital_ids_one_side_bytes: int
    pair_orbital_ids_both_sides_bytes: int
    point_pair_baseline_ids_bytes: int
    optimistic_touched_records_one_side_bytes: int
    representative_row_offsets_bytes: int
    optimistic_implicit_table_one_side_bytes: int
    optimistic_shared_table_plus_routed_bundle_bytes: int
    lifted_actions_both_sides_bytes: int
    point_labels_both_sides_bytes: int
    packed_transporters_both_sides_bytes: int
    optimistic_query_numeric_bytes: int
    optimistic_query_plus_literal_evaluator_bytes: int
    literal_evaluator_numeric_payload_bytes: int
    touched_literal_correction_update_upper_one_side: int
    c2_delta_outgoing_fanout_upper: int
    c2_delta_incoming_fanout_upper: int
    c2_delta_total_fanout_upper_before_overlap: int
    direct_round3_correction_update_upper: int
    orbit_factored_cross_update_upper: int
    triple_orbits: int
    lifted_action_cells: int
    lifted_action_mismatches: int
    point_label_mismatches: int
    routed_id_retention_within_cap: bool
    dense_representative_ids_within_cap: bool
    paired_orbital_ids_plus_evaluator_within_cap: bool
    optimistic_shared_query_within_cap: bool
    optimistic_shared_build_within_cap: bool
    aligned_transport_actions_identical: bool
    routed_ids_sufficient_for_exact_c3: bool
    complete_exact_c3_admitted: bool


def pair354_exact_c3_reuse_inventory(
    *, limits: ExactC3ReuseLimits | None = None
) -> ExactC3ReuseInventory:
    """Return the bounded pair-354 exact-``c3`` reuse inventory.

    The optimistic implicit table stores one uint32 baseline ID for each
    ordered point-orbit pair and one ``(target, color_id)`` uint32 pair for
    every radius-four candidate.  It assumes the left aligned table is shared
    and the routed bundle supplies the right-side overrides.  This is a useful
    lower envelope, not a completed data structure: canonicalizing all common
    entries, constructing transporters, and emitting the exact ``c3``
    histogram remain unimplemented.
    """

    limits = limits or ExactC3ReuseLimits()
    routed_reference_bytes = PAIR354_ROUTED_C2_REFERENCES * limits.target_id_bytes
    routed_ids_one = PAIR354_ROUTED_C2_REFERENCES * limits.color_id_bytes
    routed_ids_both = 2 * routed_ids_one
    retained_bundle = routed_reference_bytes + routed_ids_both

    full_representative_one = PAIR354_REPRESENTATIVE_STATES * limits.color_id_bytes
    full_representative_both = 2 * full_representative_one
    pair_orbital_one = PAIR354_PAIR_ORBITALS * limits.color_id_bytes
    pair_orbital_both = 2 * pair_orbital_one

    point_pair_baselines = PAIR354_POINT_ORBITS**2 * limits.color_id_bytes
    touched_records = PAIR354_RADIUS_FOUR_TARGETS * (
        limits.target_id_bytes + limits.color_id_bytes
    )
    row_offsets = (PAIR354_POINT_ORBITS + 1) * limits.row_offset_bytes
    implicit_one = point_pair_baselines + touched_records + row_offsets
    shared_plus_route = implicit_one + retained_bundle

    lifted_actions_both = (
        2
        * PAIR354_FULL_AUT_GENERATORS
        * PAIR354_LINE_VERTICES
        * limits.target_id_bytes
    )
    point_labels_both = 2 * PAIR354_LINE_VERTICES * limits.target_id_bytes
    transporters_both = (
        2 * PAIR354_LINE_VERTICES * limits.transporter_record_bytes
    )
    optimistic_query = (
        shared_plus_route
        + lifted_actions_both
        + point_labels_both
        + transporters_both
    )
    optimistic_build = optimistic_query + PAIR354_LITERAL_EVALUATOR_NUMERIC_PAYLOAD

    direct_updates = PAIR354_POINT_ORBITS * PAIR354_WEIGHTED_RADIUS_FOUR_TARGETS
    factored_updates = PAIR354_RADIUS_FOUR_TARGETS * 100_997
    touched_literal_updates = (
        PAIR354_RADIUS_FOUR_TARGETS * PAIR354_MAX_REPRESENTATIVE_C1_SUPPORT
    )
    outgoing_fanout = PAIR354_ROUTED_C2_REFERENCES * PAIR354_LINE_VERTICES
    incoming_fanout = PAIR354_POINT_ORBITS * PAIR354_ROUTED_C2_WEIGHTED_MASS
    return ExactC3ReuseInventory(
        memory_cap_bytes=limits.memory_cap_bytes,
        line_vertices=PAIR354_LINE_VERTICES,
        point_orbits=PAIR354_POINT_ORBITS,
        representative_states=PAIR354_REPRESENTATIVE_STATES,
        routed_references=PAIR354_ROUTED_C2_REFERENCES,
        routed_weighted_mass=PAIR354_ROUTED_C2_WEIGHTED_MASS,
        routed_reference_bytes=routed_reference_bytes,
        routed_color_ids_one_side_bytes=routed_ids_one,
        routed_color_ids_both_sides_bytes=routed_ids_both,
        retained_routed_bundle_bytes=retained_bundle,
        streamed_literal_key_bytes_both_sides=PAIR354_ROUTED_LITERAL_KEY_BYTES_BOTH,
        full_representative_ids_one_side_bytes=full_representative_one,
        full_representative_ids_both_sides_bytes=full_representative_both,
        pair_orbital_ids_one_side_bytes=pair_orbital_one,
        pair_orbital_ids_both_sides_bytes=pair_orbital_both,
        point_pair_baseline_ids_bytes=point_pair_baselines,
        optimistic_touched_records_one_side_bytes=touched_records,
        representative_row_offsets_bytes=row_offsets,
        optimistic_implicit_table_one_side_bytes=implicit_one,
        optimistic_shared_table_plus_routed_bundle_bytes=shared_plus_route,
        lifted_actions_both_sides_bytes=lifted_actions_both,
        point_labels_both_sides_bytes=point_labels_both,
        packed_transporters_both_sides_bytes=transporters_both,
        optimistic_query_numeric_bytes=optimistic_query,
        optimistic_query_plus_literal_evaluator_bytes=optimistic_build,
        literal_evaluator_numeric_payload_bytes=(
            PAIR354_LITERAL_EVALUATOR_NUMERIC_PAYLOAD
        ),
        touched_literal_correction_update_upper_one_side=touched_literal_updates,
        c2_delta_outgoing_fanout_upper=outgoing_fanout,
        c2_delta_incoming_fanout_upper=incoming_fanout,
        c2_delta_total_fanout_upper_before_overlap=(
            outgoing_fanout + incoming_fanout
        ),
        direct_round3_correction_update_upper=direct_updates,
        orbit_factored_cross_update_upper=factored_updates,
        triple_orbits=PAIR354_TRIPLE_ORBITS,
        lifted_action_cells=PAIR354_LIFTED_ACTION_CELLS,
        lifted_action_mismatches=PAIR354_OBSERVED_LIFTED_ACTION_MISMATCHES,
        point_label_mismatches=PAIR354_OBSERVED_POINT_LABEL_MISMATCHES,
        routed_id_retention_within_cap=retained_bundle < limits.memory_cap_bytes,
        dense_representative_ids_within_cap=(
            full_representative_one < limits.memory_cap_bytes
        ),
        paired_orbital_ids_plus_evaluator_within_cap=(
            pair_orbital_both + PAIR354_LITERAL_EVALUATOR_NUMERIC_PAYLOAD
            < limits.memory_cap_bytes
        ),
        optimistic_shared_query_within_cap=(
            optimistic_query < limits.memory_cap_bytes
        ),
        optimistic_shared_build_within_cap=(
            optimistic_build < limits.memory_cap_bytes
        ),
        aligned_transport_actions_identical=(
            PAIR354_OBSERVED_LIFTED_ACTION_MISMATCHES == 0
            and PAIR354_OBSERVED_POINT_LABEL_MISMATCHES == 0
        ),
        routed_ids_sufficient_for_exact_c3=False,
        complete_exact_c3_admitted=False,
    )
