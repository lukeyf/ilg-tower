"""Bounded routing primitives for exact literal second-round comparison.

The production second-round engine maps every literal pair-refinement
signature to public residues.  A difference between the weighted residue
histograms is already an exact positive separation certificate: equal literal
histograms have equal images under every deterministic map.  Equal residue
histograms remain inconclusive and must eventually be resolved with the
collision-free literal signatures.

This module fixes the accounting and small-graph controls for an adaptive
route that never spills a full literal key for every state:

* compare a dense histogram for the first public channel;
* route stronger joint fingerprints using packed uint32 state references;
* on equality, regenerate collision-free literal keys within bounded fibers.

It is deliberately a reference/preflight module.  It does not read BREC,
compile a native backend, or evaluate pair 354.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np

from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_pair_second_round import sparse_second_round_signature

UINT32_MAX = np.iinfo(np.uint32).max
INT64_MAX = np.iinfo(np.int64).max
PAIR354_LINE_VERTICES = 400_110
PAIR354_POINT_ORBITS = 1_061
PAIR354_SHARED_LINE_VERTICES = 396_526
PAIR354_MAX_DEVIATION_SUPPORT = 2_603
PAIR354_JOINT_FIRST_COLOR_PALETTE_UPPER_BOUND = 7_237_642
PAIR354_ONE_CHANNEL_PAYLOAD_BYTES = 192_233_836
PAIR354_FUSED_THREE_CHANNEL_PAYLOAD_BYTES = 292_188_444
FIRST_CHANNEL_MODULUS = 524_287
PUBLIC_JOINT_MODULI = (524_287, 131_071, 65_521)
PUBLIC_JOINT_KEY_SPACE = math.prod(PUBLIC_JOINT_MODULI)


class ExactRoutingConclusion(StrEnum):
    """Logical status of one stage in the adaptive comparison."""

    FINGERPRINT_DISTINGUISHED = "fingerprint-histogram-distinguished"
    FINGERPRINT_EQUAL_INCONCLUSIVE = "equal-fingerprint-histograms-inconclusive"
    LITERAL_DISTINGUISHED = "literal-second-round-distinguished"
    LITERAL_EQUAL = "literal-second-round-equal"


@dataclass(frozen=True, slots=True)
class ExactLiteralRoutingLimits:
    """Hard numeric limits for reference routing and literal resolution."""

    memory_cap_bytes: int = 960 * 1024**2
    disk_cap_bytes: int = 8 * 1024**3
    engine_payload_including_dense_histogram_bytes: int = PAIR354_FUSED_THREE_CHANNEL_PAYLOAD_BYTES
    dense_modulus: int = FIRST_CHANNEL_MODULUS
    joint_hash_bits: int = PUBLIC_JOINT_KEY_SPACE.bit_length()
    radix_bits: int = 12
    active_bucket_state_cap: int = 500_000
    literal_group_state_cap: int = 1_024
    reference_bytes: int = 4
    exact_delta_entry_bytes: int = 12
    exact_key_header_bytes: int = 8
    first_color_palette_upper_bound: int = PAIR354_JOINT_FIRST_COLOR_PALETTE_UPPER_BOUND

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.memory_cap_bytes >= 1024**3:
            raise ValueError("the exact-routing memory cap must be below 1 GiB")
        if not 1 <= self.radix_bits <= 20:
            raise ValueError("radix_bits must lie in [1,20]")
        if self.reference_bytes != 4:
            raise ValueError("routing v1 fixes one little-endian uint32 per state")
        if self.exact_delta_entry_bytes != 12 or self.exact_key_header_bytes != 8:
            raise ValueError("routing v1 fixes the packed literal-key widths")
        if self.first_color_palette_upper_bound > UINT32_MAX:
            raise ValueError("first-color palette identifiers do not fit uint32")


@dataclass(frozen=True, slots=True)
class ExactLiteralRoutingPlan:
    """Exact work, memory, and disk inventory for one aligned comparison."""

    line_vertices: int
    point_orbits: int
    aligned_states_per_side: int
    weighted_ordered_states_per_side: int
    aligned_joint_fingerprint_disagreements: int
    packed_state_id_bits: int
    dense_histogram_bytes: int
    radix_buckets: int
    joint_hash_bits: int
    maximum_joint_radix_passes: int
    candidate_reference_bytes: int
    full_reference_level_bytes: int
    atomic_peak_reference_disk_bytes: int
    maximum_deviation_support: int
    maximum_changed_middle_indices: int
    maximum_literal_delta_entries: int
    maximum_literal_key_bytes: int
    first_color_palette_upper_bound: int
    dense_phase_payload_bytes: int
    radix_phase_payload_bytes: int
    literal_phase_payload_bytes: int
    estimated_peak_memory_bytes: int
    joint_route_write_upper_bytes: int
    literal_fiber_route_write_upper_bytes: int
    exact_trie_write_upper_bytes: int
    complete_literal_fallback_write_upper_bytes: int
    within_memory_cap: bool
    within_disk_cap: bool

    @property
    def candidate_fraction(self) -> float:
        if self.aligned_states_per_side == 0:
            return 0.0
        return self.aligned_joint_fingerprint_disagreements / self.aligned_states_per_side


@dataclass(frozen=True, slots=True)
class PairedLiteralCancellationPlan:
    """Exact inventory for optional pointwise literal cancellation.

    Equal aligned literal keys may be discarded before external routing.  If
    ``C`` of the aligned states differ, the retained two-side reference level
    is exactly ``8 C`` bytes.  This optimization is collision-free because it
    compares complete literal keys; a public fingerprint is not sufficient.

    The remaining fields expose why endpoint overlap alone is not a cheap
    equality algorithm.  A direct two-side sparse-signature comparison can
    perform up to ``8 D_max`` baseline-correction updates per aligned state.
    Even for a state whose two anchors are physically shared, scanning every
    unmatched middle edge costs two times the per-side unique-edge count.
    """

    line_vertices: int
    point_orbits: int
    shared_line_vertices: int
    aligned_states_per_side: int
    shared_target_states: int
    unshared_target_states: int
    unique_middle_vertices_per_side: int
    unmatched_middle_evaluations_per_shared_state: int
    unmatched_middle_evaluations_for_shared_states: int
    maximum_two_side_correction_updates_per_state: int
    paired_literal_scan_update_upper: int
    aligned_literal_disagreements: int
    retained_reference_level_bytes: int
    atomic_peak_reference_disk_bytes: int
    exact_trie_write_upper_bytes: int
    within_disk_cap: bool


def preflight_exact_literal_routing(
    *,
    line_vertices: int,
    point_orbits: int,
    aligned_joint_fingerprint_disagreements: int,
    maximum_deviation_support: int,
    limits: ExactLiteralRoutingLimits | None = None,
) -> ExactLiteralRoutingPlan:
    """Return a fail-closed exact inventory without touching graph data.

    A state is ``orbit_index * line_vertices + target``.  The pair-354 state
    space fits in uint32, so a radix partition needs only four bytes per side
    and state.  The weight is recovered from the validated outer point orbit.

    ``atomic_peak_reference_disk_bytes`` assumes that an old radix level and
    the children of one active parent coexist until the parent is durably
    replaced.  It is twice one complete two-side reference level in the
    worst-skew case.  Exact-trie capacity is therefore bounded even though its
    pessimistic rewrite volume can be very large.
    """

    limits = limits or ExactLiteralRoutingLimits()
    for name, value in (
        ("line_vertices", line_vertices),
        ("point_orbits", point_orbits),
        ("aligned_joint_fingerprint_disagreements", aligned_joint_fingerprint_disagreements),
        ("maximum_deviation_support", maximum_deviation_support),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if line_vertices == 0 and point_orbits != 0:
        raise ValueError("an empty carrier cannot have point orbits")
    if line_vertices != 0 and point_orbits == 0:
        raise ValueError("a nonempty carrier needs point orbits")

    aligned_states = line_vertices * point_orbits
    if aligned_states > UINT32_MAX:
        raise ValueError("aligned states do not fit the routing-v1 uint32 reference")
    if aligned_joint_fingerprint_disagreements > aligned_states:
        raise ValueError("fingerprint disagreements exceed aligned states")
    weighted_states = line_vertices**2
    if weighted_states > INT64_MAX:
        raise ValueError("weighted dense-histogram counts exceed signed int64")

    dense_histogram_bytes = limits.dense_modulus * np.dtype("<i8").itemsize
    radix_buckets = 1 << limits.radix_bits
    radix_passes = math.ceil(limits.joint_hash_bits / limits.radix_bits)
    candidate_reference_bytes = 2 * aligned_joint_fingerprint_disagreements * limits.reference_bytes
    full_reference_level_bytes = 2 * aligned_states * limits.reference_bytes
    atomic_peak_disk = 2 * full_reference_level_bytes

    # For one state, |D_e union D_f| <= |D_e| + |D_f| <= 2 D_max.
    # Every changed middle removes one baseline message and adds one actual
    # message, hence at most four D_max nonzero pre-aggregation updates.
    maximum_changed_middle_indices = 2 * maximum_deviation_support
    maximum_literal_delta_entries = 2 * maximum_changed_middle_indices
    maximum_literal_key_bytes = (
        limits.exact_key_header_bytes
        + maximum_literal_delta_entries * limits.exact_delta_entry_bytes
    )

    # Canonical v2 reports a complete envelope that already includes its
    # per-worker, result, and caller dense-histogram buffers.
    dense_phase = limits.engine_payload_including_dense_histogram_bytes
    # Per active state and side: uint32 reference, uint64 regenerated joint
    # fingerprint, uint32 sort/index lane, and uint64 exact weight/count lane.
    radix_workspace = (
        2 * limits.active_bucket_state_cap * (4 + 8 + 4 + 8)
        + radix_buckets * 4 * np.dtype("<u8").itemsize
    )
    radix_phase = limits.engine_payload_including_dense_histogram_bytes + radix_workspace
    literal_workspace = (
        2
        * limits.literal_group_state_cap
        * (maximum_literal_key_bytes + limits.reference_bytes + 8)
    )
    literal_phase = limits.engine_payload_including_dense_histogram_bytes + literal_workspace
    estimated_peak_memory = max(dense_phase, radix_phase, literal_phase)

    joint_route_write_upper = candidate_reference_bytes * radix_passes
    literal_fiber_route_write_upper = full_reference_level_bytes * radix_passes
    # A collision-free prefix trie rewrites a reference at most once per
    # canonical key byte along its path.  This is intentionally pessimistic;
    # it exposes the equality-case work obstruction rather than hiding it.
    exact_trie_write_upper = full_reference_level_bytes * (maximum_literal_key_bytes + 1)
    complete_literal_fallback_write_upper = literal_fiber_route_write_upper + exact_trie_write_upper
    return ExactLiteralRoutingPlan(
        line_vertices=line_vertices,
        point_orbits=point_orbits,
        aligned_states_per_side=aligned_states,
        weighted_ordered_states_per_side=weighted_states,
        aligned_joint_fingerprint_disagreements=(aligned_joint_fingerprint_disagreements),
        packed_state_id_bits=max(1, (aligned_states - 1).bit_length()),
        dense_histogram_bytes=dense_histogram_bytes,
        radix_buckets=radix_buckets,
        joint_hash_bits=limits.joint_hash_bits,
        maximum_joint_radix_passes=radix_passes,
        candidate_reference_bytes=candidate_reference_bytes,
        full_reference_level_bytes=full_reference_level_bytes,
        atomic_peak_reference_disk_bytes=atomic_peak_disk,
        maximum_deviation_support=maximum_deviation_support,
        maximum_changed_middle_indices=maximum_changed_middle_indices,
        maximum_literal_delta_entries=maximum_literal_delta_entries,
        maximum_literal_key_bytes=maximum_literal_key_bytes,
        first_color_palette_upper_bound=limits.first_color_palette_upper_bound,
        dense_phase_payload_bytes=dense_phase,
        radix_phase_payload_bytes=radix_phase,
        literal_phase_payload_bytes=literal_phase,
        estimated_peak_memory_bytes=estimated_peak_memory,
        joint_route_write_upper_bytes=joint_route_write_upper,
        literal_fiber_route_write_upper_bytes=literal_fiber_route_write_upper,
        exact_trie_write_upper_bytes=exact_trie_write_upper,
        complete_literal_fallback_write_upper_bytes=(complete_literal_fallback_write_upper),
        within_memory_cap=estimated_peak_memory < limits.memory_cap_bytes,
        within_disk_cap=atomic_peak_disk <= limits.disk_cap_bytes,
    )


def preflight_paired_literal_cancellation(
    *,
    line_vertices: int,
    point_orbits: int,
    shared_line_vertices: int,
    aligned_literal_disagreements: int,
    maximum_deviation_support: int,
    limits: ExactLiteralRoutingLimits | None = None,
) -> PairedLiteralCancellationPlan:
    """Inventory an exact compare-before-spill pass for aligned states.

    The alignment may be any validated bijection of targets, provided the
    representative rows and their orbit weights align.  Complete literal-key
    equality permits termwise cancellation.  A differing aligned pair emits
    one uint32 reference per side for later canonical histogram comparison.

    ``shared_line_vertices`` is used only to inventory the natural physical
    edge-overlap route.  It never licenses a skip: unmatched middle vertices
    and changed common-neighbour features must still be charged explicitly.
    """

    limits = limits or ExactLiteralRoutingLimits()
    for name, value in (
        ("line_vertices", line_vertices),
        ("point_orbits", point_orbits),
        ("shared_line_vertices", shared_line_vertices),
        ("aligned_literal_disagreements", aligned_literal_disagreements),
        ("maximum_deviation_support", maximum_deviation_support),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if shared_line_vertices > line_vertices:
        raise ValueError("shared line vertices exceed the carrier")
    aligned_states = line_vertices * point_orbits
    if aligned_states > UINT32_MAX:
        raise ValueError("aligned states do not fit the routing-v1 uint32 reference")
    if aligned_literal_disagreements > aligned_states:
        raise ValueError("literal disagreements exceed aligned states")

    shared_target_states = shared_line_vertices * point_orbits
    unshared_target_states = aligned_states - shared_target_states
    unique_per_side = line_vertices - shared_line_vertices
    unmatched_per_shared_state = 2 * unique_per_side
    unmatched_for_shared = shared_target_states * unmatched_per_shared_state

    # Each side changes at most 2 D_max middle indices.  Removing its baseline
    # pair and adding its actual pair costs two updates, hence 4 D_max per side
    # and 8 D_max for a direct two-side comparison.
    two_side_updates = 8 * maximum_deviation_support
    scan_update_upper = aligned_states * two_side_updates
    retained_level = 2 * aligned_literal_disagreements * limits.reference_bytes
    atomic_peak_disk = 2 * retained_level
    maximum_literal_key_bytes = (
        limits.exact_key_header_bytes
        + 4 * maximum_deviation_support * limits.exact_delta_entry_bytes
    )
    exact_trie_write_upper = retained_level * (maximum_literal_key_bytes + 1)
    return PairedLiteralCancellationPlan(
        line_vertices=line_vertices,
        point_orbits=point_orbits,
        shared_line_vertices=shared_line_vertices,
        aligned_states_per_side=aligned_states,
        shared_target_states=shared_target_states,
        unshared_target_states=unshared_target_states,
        unique_middle_vertices_per_side=unique_per_side,
        unmatched_middle_evaluations_per_shared_state=unmatched_per_shared_state,
        unmatched_middle_evaluations_for_shared_states=unmatched_for_shared,
        maximum_two_side_correction_updates_per_state=two_side_updates,
        paired_literal_scan_update_upper=scan_update_upper,
        aligned_literal_disagreements=aligned_literal_disagreements,
        retained_reference_level_bytes=retained_level,
        atomic_peak_reference_disk_bytes=atomic_peak_disk,
        exact_trie_write_upper_bytes=exact_trie_write_upper,
        within_disk_cap=atomic_peak_disk <= limits.disk_cap_bytes,
    )


def pack_state_reference(
    orbit_index: int,
    target: int,
    *,
    line_vertices: int,
    point_orbits: int,
) -> int:
    """Pack one representative-row coordinate into routing-v1 uint32."""

    for name, value in (
        ("orbit_index", orbit_index),
        ("target", target),
        ("line_vertices", line_vertices),
        ("point_orbits", point_orbits),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if orbit_index >= point_orbits or target >= line_vertices:
        raise ValueError("state coordinate lies outside the representative rows")
    reference = orbit_index * line_vertices + target
    if reference > UINT32_MAX:
        raise ValueError("state reference exceeds uint32")
    return reference


def unpack_state_reference(
    reference: int,
    *,
    line_vertices: int,
    point_orbits: int,
) -> tuple[int, int]:
    """Invert :func:`pack_state_reference` with exact range validation."""

    for name, value in (
        ("reference", reference),
        ("line_vertices", line_vertices),
        ("point_orbits", point_orbits),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if reference > UINT32_MAX or line_vertices == 0:
        raise ValueError("state reference or carrier is invalid")
    orbit_index, target = divmod(reference, line_vertices)
    if orbit_index >= point_orbits:
        raise ValueError("state reference lies outside the representative rows")
    return orbit_index, target


def pack_joint_fingerprint(
    residues: Sequence[int],
    *,
    moduli: Sequence[int] = PUBLIC_JOINT_MODULI,
) -> int:
    """Injectively pack an ordered residue tuple by mixed radix."""

    if len(residues) != len(moduli) or not moduli:
        raise ValueError("one residue is required per nonempty modulus")
    key = 0
    multiplier = 1
    for residue, modulus in zip(residues, moduli, strict=True):
        if type(modulus) is not int or modulus < 2:
            raise ValueError("joint moduli must be integers >= 2")
        if type(residue) is not int or not 0 <= residue < modulus:
            raise ValueError("a residue lies outside its modulus")
        key += residue * multiplier
        multiplier *= modulus
    if multiplier > 1 << 64:
        raise ValueError("the mixed-radix key space exceeds uint64")
    return key


def unpack_joint_fingerprint(
    key: int,
    *,
    moduli: Sequence[int] = PUBLIC_JOINT_MODULI,
) -> tuple[int, ...]:
    """Invert :func:`pack_joint_fingerprint` with exact range checks."""

    if not moduli:
        raise ValueError("joint moduli must not be empty")
    key_space = 1
    for modulus in moduli:
        if type(modulus) is not int or modulus < 2:
            raise ValueError("joint moduli must be integers >= 2")
        key_space *= modulus
    if key_space > 1 << 64:
        raise ValueError("the mixed-radix key space exceeds uint64")
    if type(key) is not int or not 0 <= key < key_space:
        raise ValueError("joint key lies outside its mixed-radix space")

    remaining = key
    residues = []
    for modulus in moduli:
        residues.append(remaining % modulus)
        remaining //= modulus
    if remaining:
        raise AssertionError("validated mixed-radix key did not decode fully")
    return tuple(residues)


def weighted_fingerprint_histogram_delta(
    left: Sequence[Sequence[int]],
    right: Sequence[Sequence[int]],
    orbit_weights: Sequence[int],
    *,
    key_space: int,
) -> tuple[tuple[int, int], ...]:
    """Return the exact sparse left-minus-right fingerprint histogram.

    Equal aligned fingerprints cancel before insertion.  This optimization is
    exact for the *fingerprint* histogram even when two unequal literal
    signatures collide.  Consequently a nonempty result proves literal
    separation, while an empty result remains inconclusive.
    """

    if type(key_space) is not int or key_space < 1:
        raise ValueError("key_space must be a positive integer")
    if len(left) != len(right) or len(left) != len(orbit_weights):
        raise ValueError("fingerprint rows and orbit weights have different lengths")
    delta: Counter[int] = Counter()
    row_width: int | None = None
    total_weight = 0
    for left_row, right_row, raw_weight in zip(
        left,
        right,
        orbit_weights,
        strict=True,
    ):
        if len(left_row) != len(right_row):
            raise ValueError("aligned fingerprint rows have different widths")
        if row_width is None:
            row_width = len(left_row)
        elif len(left_row) != row_width:
            raise ValueError("fingerprint rows are ragged")
        if type(raw_weight) is not int or raw_weight < 1:
            raise ValueError("orbit weights must be positive integers")
        total_weight += raw_weight
        for raw_left, raw_right in zip(left_row, right_row, strict=True):
            if (
                type(raw_left) is not int
                or type(raw_right) is not int
                or not 0 <= raw_left < key_space
                or not 0 <= raw_right < key_space
            ):
                raise ValueError("a fingerprint lies outside its key space")
            if raw_left != raw_right:
                delta[raw_left] += raw_weight
                delta[raw_right] -= raw_weight
    width = 0 if row_width is None else row_width
    if total_weight * width > INT64_MAX:
        raise ValueError("weighted fingerprint histogram exceeds signed int64")
    return tuple(sorted((key, value) for key, value in delta.items() if value))


def fingerprint_conclusion(
    delta: Sequence[tuple[int, int]],
) -> ExactRoutingConclusion:
    """Interpret an exact routed fingerprint-histogram difference."""

    return (
        ExactRoutingConclusion.FINGERPRINT_DISTINGUISHED
        if delta
        else ExactRoutingConclusion.FINGERPRINT_EQUAL_INCONCLUSIVE
    )


LiteralSecondKey = tuple[object, object]


def canonical_literal_second_key(
    root: IndexedGraph,
    left: int,
    right: int,
) -> LiteralSecondKey:
    """Return the collision-free literal signature used by exact controls."""

    old_color, messages = sparse_second_round_signature(root, left, right)
    return old_color, messages


def weighted_literal_histogram_delta(
    left: Sequence[Sequence[Hashable]],
    right: Sequence[Sequence[Hashable]],
    orbit_weights: Sequence[int],
) -> tuple[tuple[Hashable, int], ...]:
    """Return an exact weighted difference of literal signature histograms."""

    if len(left) != len(right) or len(left) != len(orbit_weights):
        raise ValueError("literal rows and orbit weights have different lengths")
    delta: Counter[Hashable] = Counter()
    row_width: int | None = None
    for left_row, right_row, raw_weight in zip(
        left,
        right,
        orbit_weights,
        strict=True,
    ):
        if len(left_row) != len(right_row):
            raise ValueError("literal rows have different widths")
        if row_width is None:
            row_width = len(left_row)
        elif len(left_row) != row_width:
            raise ValueError("literal rows are ragged")
        if type(raw_weight) is not int or raw_weight < 1:
            raise ValueError("orbit weights must be positive integers")
        for left_key, right_key in zip(left_row, right_row, strict=True):
            delta[left_key] += raw_weight
            delta[right_key] -= raw_weight
    # ``repr`` is used only to provide a deterministic order for heterogeneous
    # small-graph controls; production canonical bytes define their own order.
    return tuple(sorted(((key, value) for key, value in delta.items() if value), key=repr))


def literal_conclusion(
    delta: Sequence[tuple[Hashable, int]],
) -> ExactRoutingConclusion:
    """Interpret a collision-free literal histogram comparison."""

    return (
        ExactRoutingConclusion.LITERAL_DISTINGUISHED
        if delta
        else ExactRoutingConclusion.LITERAL_EQUAL
    )


def pair354_worst_case_routing_plan(
    *,
    limits: ExactLiteralRoutingLimits | None = None,
) -> ExactLiteralRoutingPlan:
    """Return the source-only worst-case pair-354 routing inventory."""

    return preflight_exact_literal_routing(
        line_vertices=PAIR354_LINE_VERTICES,
        point_orbits=PAIR354_POINT_ORBITS,
        aligned_joint_fingerprint_disagreements=(PAIR354_LINE_VERTICES * PAIR354_POINT_ORBITS),
        maximum_deviation_support=PAIR354_MAX_DEVIATION_SUPPORT,
        limits=limits,
    )


def pair354_paired_literal_cancellation_plan(
    *,
    aligned_literal_disagreements: int = PAIR354_LINE_VERTICES * PAIR354_POINT_ORBITS,
    limits: ExactLiteralRoutingLimits | None = None,
) -> PairedLiteralCancellationPlan:
    """Return the pair-354 compare-before-spill inventory.

    The default is deliberately worst case.  Production may substitute an
    observed disagreement count only after a collision-free paired literal
    scan has completed and its receipt has been validated.
    """

    return preflight_paired_literal_cancellation(
        line_vertices=PAIR354_LINE_VERTICES,
        point_orbits=PAIR354_POINT_ORBITS,
        shared_line_vertices=PAIR354_SHARED_LINE_VERTICES,
        aligned_literal_disagreements=aligned_literal_disagreements,
        maximum_deviation_support=PAIR354_MAX_DEVIATION_SUPPORT,
        limits=limits,
    )
