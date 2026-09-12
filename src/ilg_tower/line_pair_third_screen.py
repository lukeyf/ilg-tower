"""Contracted positive screens for a third pair-refinement round.

Let ``kappa(x, y)`` be the deterministic three-residue fingerprint produced
by the canonical second-round engine.  It is a coarsening of the literal
second-round color.  A fixed public map ``tau_c`` binds the complete tuple to
one token modulo ``p_c``.  For powers ``a,b``, this module evaluates

``T[c,a,b] = sum_z (sum_y tau_c(kappa(z,y))^a)``
``                         (sum_x tau_c(kappa(x,z))^b) mod p_c``.

Equivalently, ``T[c,a,b]`` is the sum of ``left^a right^b`` over every
replacement message ``(kappa(z,y), kappa(x,z))`` in every third-round state
``(x,y)``.  It is therefore a deterministic projection of the literal
third-round color histogram.  A mismatch is an exact positive certificate;
equality remains inconclusive.

Full-automorphism point orbits make the contraction especially small.  Only
one outgoing row moment and one weighted incoming moment are needed per point
orbit.  The pair-354 preflight additionally charges the baseline-plus-touched
implementation that can be fused into the existing v2 row reduction.  This
file is source-only: it does not read BREC inputs or run pair 354.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np

from ilg_tower.line_pair_second_round import MASK64, PUBLIC_TOKEN_SEEDS, _splitmix64

PUBLIC_MODULI: Final = (524_287, 131_071, 65_521)
PUBLIC_ORDERS: Final = (1, 2, 3, 4)
PAIR354_LINE_VERTICES: Final = 400_110
PAIR354_POINT_ORBITS: Final = 1_061
PAIR354_LINE_DEGREE_CLASSES: Final = 27
PAIR354_REPRESENTATIVE_STATES: Final = 424_516_710
PAIR354_RADIUS_FOUR_TARGETS: Final = 69_240_429
PAIR354_WEIGHTED_RADIUS_FOUR_TARGETS: Final = 29_381_477_814
PAIR354_MAX_RADIUS_FOUR_BALL: Final = 100_997
PAIR354_PAIR_ORBITALS: Final = 100_668_625
PAIR354_TRIPLE_ORBITS: Final = 17_952_289_299_350
PAIR354_V2_FUSED_PAYLOAD_BYTES: Final = 317_798_076
PAIR354_V2_FUSED_WORKERS: Final = 4
# The native schedule contributes 128 shared bytes per worker in addition to
# the exact 17,784,484-byte channels-three worker payload.
PAIR354_V2_FUSED_WORKER_INCREMENT_BYTES: Final = 17_784_612
THIRD_SCREEN_TOKEN_DOMAIN: Final = 4
THIRD_SCREEN_TOKEN_VERSION: Final = 1
JOINT_HISTOGRAM_SKETCH_LANES: Final = 3
_THIRD_SCREEN_SALTS: Final = tuple(
    _splitmix64(seed ^ _splitmix64(THIRD_SCREEN_TOKEN_DOMAIN) ^ _splitmix64(len(PUBLIC_MODULI)))
    for seed in PUBLIC_TOKEN_SEEDS[: len(PUBLIC_MODULI)]
)


class ThirdScreenConclusion(StrEnum):
    """One-way logical status of a contracted third-round comparison."""

    DISTINGUISHED = "contracted-third-round-distinguished"
    EQUAL_INCONCLUSIVE = "equal-contracted-third-round-screen-inconclusive"


@dataclass(frozen=True, slots=True)
class ContractedThirdScreenLimits:
    """Fixed numeric widths and resource limits for the fused screen.

    ``base_v2_payload_bytes`` is the audited four-worker channels-three
    baseline; preflight adjusts it exactly when ``workers`` changes.
    """

    memory_cap_bytes: int = 960 * 1024**2
    workers: int = 4
    value_bytes: int = 4
    base_v2_payload_bytes: int = PAIR354_V2_FUSED_PAYLOAD_BYTES
    moduli: tuple[int, ...] = PUBLIC_MODULI
    orders: tuple[int, ...] = PUBLIC_ORDERS
    persist_orbit_block_evidence: bool = True

    def __post_init__(self) -> None:
        for name in (
            "memory_cap_bytes",
            "workers",
            "value_bytes",
            "base_v2_payload_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.memory_cap_bytes >= 1024**3:
            raise ValueError("the numeric memory cap must be strictly below 1 GiB")
        if self.workers > 64:
            raise ValueError("workers must lie in [1,64]")
        if self.value_bytes != 4:
            raise ValueError("screen v1 fixes uint32 modular evidence")
        if type(self.persist_orbit_block_evidence) is not bool:
            raise ValueError("persist_orbit_block_evidence must be a bool")
        if not self.moduli or any(type(value) is not int or value < 2 for value in self.moduli):
            raise ValueError("moduli must be nonempty integers >= 2")
        if not self.orders or tuple(sorted(set(self.orders))) != self.orders:
            raise ValueError("orders must be nonempty and strictly increasing")
        if any(type(value) is not int or value < 1 for value in self.orders):
            raise ValueError("orders must be positive integers")


@dataclass(frozen=True, slots=True)
class ContractedThirdScreenPlan:
    """Exact source-only work and numeric-payload inventory."""

    line_vertices: int
    point_orbits: int
    line_degree_classes: int
    channels: int
    orders: int
    lanes: int
    orbit_pair_cells: int
    representative_states: int
    touched_replacement_cap: int
    joint_token_evaluation_upper: int
    baseline_lane_initializations: int
    touched_signed_lane_replacement_upper: int
    touched_modular_accumulator_update_upper: int
    total_modular_accumulator_update_upper: int
    orbit_block_evidence_values: int
    orbit_block_evidence_bytes: int
    incoming_values: int
    per_worker_incoming_bytes: int
    all_worker_incoming_bytes: int
    native_result_bytes: int
    caller_output_bytes: int
    contraction_output_bytes: int
    completion_counter_bytes: int
    joint_histogram_sketch_values: int
    joint_histogram_sketch_bytes: int
    base_v2_payload_bytes: int
    added_numeric_payload_bytes: int
    estimated_peak_numeric_bytes: int
    full_dense_second_color_bytes: int
    representative_state_output_bytes: int
    pair_orbital_color_bytes: int
    pair_orbital_plus_v2_bytes: int
    direct_round3_correction_update_upper: int
    orbit_factored_cross_update_upper: int
    orbit_factored_lane_update_upper: int
    triple_orbits: int
    cache_reducible_from_orbit_blocks: bool
    within_memory_cap: bool


@dataclass(frozen=True, slots=True)
class ContractedThirdScreenResult:
    """Public channel-by-left-order-by-right-order contractions."""

    moduli: tuple[int, ...]
    orders: tuple[int, ...]
    values: tuple[tuple[tuple[int, ...], ...], ...]

    def __post_init__(self) -> None:
        if len(self.moduli) != len(self.values):
            raise ValueError("one contraction matrix is required per modulus")
        width = len(self.orders)
        for modulus, matrix in zip(self.moduli, self.values, strict=True):
            if len(matrix) != width or any(len(row) != width for row in matrix):
                raise ValueError("every contraction matrix must be orders by orders")
            if any(
                type(value) is not int or not 0 <= value < modulus
                for row in matrix
                for value in row
            ):
                raise ValueError("a contraction residue lies outside its modulus")

    def conclusion_from(self, other: ContractedThirdScreenResult) -> ThirdScreenConclusion:
        """Return the one-way interpretation of a cross-graph comparison."""

        if self.moduli != other.moduli or self.orders != other.orders:
            raise ValueError("contracted third-round configurations differ")
        return (
            ThirdScreenConclusion.DISTINGUISHED
            if self.values != other.values
            else ThirdScreenConclusion.EQUAL_INCONCLUSIVE
        )


def preflight_contracted_third_screen(
    *,
    line_vertices: int,
    point_orbits: int,
    line_degree_classes: int,
    representative_states: int,
    touched_replacement_cap: int,
    weighted_touched_replacement_cap: int,
    maximum_touched_row: int,
    pair_orbitals: int,
    triple_orbits: int,
    limits: ContractedThirdScreenLimits | None = None,
) -> ContractedThirdScreenPlan:
    """Return a fail-closed inventory without reading graph data.

    The fused joint-token orbit blocks provide both outgoing and incoming
    moments.  Each outer representative contributes its exact orbit weight to
    incoming bins indexed by the target point orbit.  Baseline values are
    accumulated once per ordered point-orbit pair; only observed v2 touched
    targets need a signed replacement.  The source plan charges the full
    radius-four admission cap because it has no execution receipt.  No
    pair-orbital table or second-color matrix is retained.
    """

    limits = limits or ContractedThirdScreenLimits()
    values = {
        "line_vertices": line_vertices,
        "point_orbits": point_orbits,
        "line_degree_classes": line_degree_classes,
        "representative_states": representative_states,
        "touched_replacement_cap": touched_replacement_cap,
        "weighted_touched_replacement_cap": weighted_touched_replacement_cap,
        "maximum_touched_row": maximum_touched_row,
        "pair_orbitals": pair_orbitals,
        "triple_orbits": triple_orbits,
    }
    for name, value in values.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if line_vertices * point_orbits != representative_states:
        raise ValueError("representative-state count does not match dimensions")
    if (line_vertices == 0) != (point_orbits == 0):
        raise ValueError("carrier and point-orbit emptiness differ")
    if line_vertices != 0 and line_degree_classes == 0:
        raise ValueError("a nonempty carrier needs line degree classes")
    if line_degree_classes > point_orbits:
        raise ValueError("line degree classes exceed point orbits")
    if touched_replacement_cap > representative_states:
        raise ValueError("touched replacement cap exceeds representative states")
    if maximum_touched_row > line_vertices:
        raise ValueError("a touched row exceeds the carrier")
    if weighted_touched_replacement_cap < touched_replacement_cap:
        raise ValueError("weighted touched cap is smaller than representative cap")

    channels = len(limits.moduli)
    order_count = len(limits.orders)
    lanes = channels * order_count
    orbit_pair_cells = point_orbits**2
    baseline_initializations = orbit_pair_cells * lanes
    touched_signed_replacements = touched_replacement_cap * lanes
    # A conservative primitive inventory charges the baseline subtraction and
    # actual-value addition separately.  A native kernel may fuse them into
    # one signed modular delta without changing the logical replacement count.
    touched_accumulator_updates = 2 * touched_signed_replacements
    total_accumulator_updates = baseline_initializations + touched_accumulator_updates
    # The dense v2 row correction depends on the complete outer point orbit,
    # not only its degree class.  Consequently every ordered point-orbit pair
    # has its own joint baseline token.
    joint_token_evaluation_upper = (
        orbit_pair_cells + touched_replacement_cap
    ) * channels

    orbit_block_values = orbit_pair_cells * lanes
    orbit_block_bytes = orbit_block_values * limits.value_bytes
    incoming_values = point_orbits * lanes
    # The fused native kernel retains baseline powers as uint32, signed raw
    # replacement deltas as int64, and one full-width public token per channel
    # for every target orbit in each worker.
    # Orbit-block rows are caller-owned and written directly; there is no
    # native staging copy.
    per_worker_bytes = (
        point_orbits
        * lanes
        * (limits.value_bytes + np.dtype("<i8").itemsize)
        + point_orbits * channels * np.dtype("<u8").itemsize
        + channels * np.dtype("<u8").itemsize
    )
    all_worker_bytes = limits.workers * per_worker_bytes
    output_values = orbit_block_values if limits.persist_orbit_block_evidence else incoming_values
    native_result_bytes = 0
    caller_output_bytes = output_values * limits.value_bytes
    contraction_output_bytes = channels * order_count**2 * limits.value_bytes
    completion_counter_bytes = limits.workers * np.dtype("<u8").itemsize
    joint_histogram_sketch_values = channels
    # One native result array and one caller-owned output array coexist while
    # the C ABI copies the opt-in sketch.
    joint_histogram_sketch_bytes = (
        2 * joint_histogram_sketch_values * np.dtype("<u8").itemsize
    )
    added_payload = (
        all_worker_bytes
        + native_result_bytes
        + caller_output_bytes
        + contraction_output_bytes
        + completion_counter_bytes
        + joint_histogram_sketch_bytes
    )
    base_v2_payload_bytes = (
        limits.base_v2_payload_bytes
        + (limits.workers - PAIR354_V2_FUSED_WORKERS)
        * PAIR354_V2_FUSED_WORKER_INCREMENT_BYTES
    )
    if base_v2_payload_bytes < 1:
        raise ValueError("worker-adjusted base v2 payload is not positive")
    estimated_peak = base_v2_payload_bytes + added_payload

    full_dense_bytes = line_vertices**2 * np.dtype("<u8").itemsize
    representative_output_bytes = representative_states * channels * limits.value_bytes
    orbital_bytes = pair_orbitals * np.dtype("<u8").itemsize
    direct_updates = point_orbits * weighted_touched_replacement_cap
    factored_cross = touched_replacement_cap * maximum_touched_row
    factored_lanes = factored_cross * lanes
    return ContractedThirdScreenPlan(
        line_vertices=line_vertices,
        point_orbits=point_orbits,
        line_degree_classes=line_degree_classes,
        channels=channels,
        orders=order_count,
        lanes=lanes,
        orbit_pair_cells=orbit_pair_cells,
        representative_states=representative_states,
        touched_replacement_cap=touched_replacement_cap,
        joint_token_evaluation_upper=joint_token_evaluation_upper,
        baseline_lane_initializations=baseline_initializations,
        touched_signed_lane_replacement_upper=touched_signed_replacements,
        touched_modular_accumulator_update_upper=touched_accumulator_updates,
        total_modular_accumulator_update_upper=total_accumulator_updates,
        orbit_block_evidence_values=orbit_block_values,
        orbit_block_evidence_bytes=orbit_block_bytes,
        incoming_values=incoming_values,
        per_worker_incoming_bytes=per_worker_bytes,
        all_worker_incoming_bytes=all_worker_bytes,
        native_result_bytes=native_result_bytes,
        caller_output_bytes=caller_output_bytes,
        contraction_output_bytes=contraction_output_bytes,
        completion_counter_bytes=completion_counter_bytes,
        joint_histogram_sketch_values=joint_histogram_sketch_values,
        joint_histogram_sketch_bytes=joint_histogram_sketch_bytes,
        base_v2_payload_bytes=base_v2_payload_bytes,
        added_numeric_payload_bytes=added_payload,
        estimated_peak_numeric_bytes=estimated_peak,
        full_dense_second_color_bytes=full_dense_bytes,
        representative_state_output_bytes=representative_output_bytes,
        pair_orbital_color_bytes=orbital_bytes,
        pair_orbital_plus_v2_bytes=orbital_bytes + base_v2_payload_bytes,
        direct_round3_correction_update_upper=direct_updates,
        orbit_factored_cross_update_upper=factored_cross,
        orbit_factored_lane_update_upper=factored_lanes,
        triple_orbits=triple_orbits,
        cache_reducible_from_orbit_blocks=limits.persist_orbit_block_evidence,
        within_memory_cap=estimated_peak < limits.memory_cap_bytes,
    )


def pair354_contracted_third_screen_plan(
    *, limits: ContractedThirdScreenLimits | None = None
) -> ContractedThirdScreenPlan:
    """Return the frozen-dimension pair-354 source-only inventory."""

    return preflight_contracted_third_screen(
        line_vertices=PAIR354_LINE_VERTICES,
        point_orbits=PAIR354_POINT_ORBITS,
        line_degree_classes=PAIR354_LINE_DEGREE_CLASSES,
        representative_states=PAIR354_REPRESENTATIVE_STATES,
        touched_replacement_cap=PAIR354_RADIUS_FOUR_TARGETS,
        weighted_touched_replacement_cap=PAIR354_WEIGHTED_RADIUS_FOUR_TARGETS,
        maximum_touched_row=PAIR354_MAX_RADIUS_FOUR_BALL,
        pair_orbitals=PAIR354_PAIR_ORBITALS,
        triple_orbits=PAIR354_TRIPLE_ORBITS,
        limits=limits,
    )


def _validated_fingerprint_array(
    raw: object,
    *,
    expected_rows: int | None,
    moduli: tuple[int, ...],
    maximum_states: int,
) -> np.ndarray:
    array = np.asarray(raw)
    if array.ndim != 3 or array.shape[2] != len(moduli):
        raise ValueError("fingerprints must have shape (rows, vertices, channels)")
    if expected_rows is not None and array.shape[0] != expected_rows:
        raise ValueError("fingerprint row count does not match point orbits")
    if array.shape[0] * array.shape[1] > maximum_states:
        raise ValueError("reference control state cap exceeded")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("fingerprints must be integers")
    result = np.asarray(array, dtype=np.int64)
    for channel, modulus in enumerate(moduli):
        values = result[:, :, channel]
        if np.any(values < 0) or np.any(values >= modulus):
            raise ValueError("a fingerprint lies outside its public modulus")
    return result


def _powers(value: int, *, modulus: int, orders: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(pow(value, order, modulus) for order in orders)


def public_third_screen_tokens(
    joint_fingerprint: object,
    *,
    moduli: tuple[int, ...] = PUBLIC_MODULI,
) -> tuple[int, ...]:
    """Map the complete v2 residue tuple to fixed public round-three tokens."""

    moduli = tuple(moduli)
    try:
        raw_values = tuple(joint_fingerprint)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError("joint_fingerprint must be an integer sequence") from error
    if len(raw_values) != len(moduli) or not moduli:
        raise ValueError("one joint residue is required per nonempty modulus")
    if len(moduli) > 3:
        raise ValueError("only three fixed public token channels are defined")
    values = []
    for raw_value, modulus in zip(raw_values, moduli, strict=True):
        if type(modulus) is not int or modulus < 2:
            raise ValueError("public moduli must be integers >= 2")
        if type(raw_value) is not int or not 0 <= raw_value < modulus:
            raise ValueError("a joint residue lies outside its modulus")
    if moduli != PUBLIC_MODULI[: len(moduli)]:
        raise ValueError("third-screen tokens require a fixed public modulus prefix")
    if len(raw_values) != len(PUBLIC_MODULI):
        raise ValueError("third-screen tokens require all three public residues")
    key = joint_fingerprint_key(raw_values)
    if not 0 <= key <= MASK64:
        raise ValueError("joint residue key exceeds uint64")
    for channel, modulus in enumerate(moduli):
        values.append(_splitmix64(_THIRD_SCREEN_SALTS[channel] ^ key) % modulus)
    return tuple(values)


def joint_fingerprint_key(joint_fingerprint: object) -> int:
    """Return the injective mixed-radix key for one fixed v2 residue triple."""

    try:
        values = tuple(joint_fingerprint)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError("joint_fingerprint must be an integer sequence") from error
    if len(values) != len(PUBLIC_MODULI):
        raise ValueError("one residue is required per public modulus")
    if any(
        type(value) is not int or not 0 <= value < modulus
        for value, modulus in zip(values, PUBLIC_MODULI, strict=True)
    ):
        raise ValueError("a joint residue lies outside its public modulus")
    key = ((values[0] * PUBLIC_MODULI[1] + values[1]) * PUBLIC_MODULI[2] + values[2])
    if not 0 <= key <= MASK64:
        raise ValueError("joint residue key exceeds uint64")
    return key


def joint_histogram_sketch_from_representative_rows(
    representative_fingerprints: object,
    *,
    orbit_weights: object,
    maximum_states: int = 1_000_000,
) -> tuple[int, ...]:
    """Reference the three-lane mod-2^64 pushforward of a joint histogram."""

    rows = _validated_fingerprint_array(
        representative_fingerprints,
        expected_rows=None,
        moduli=PUBLIC_MODULI,
        maximum_states=maximum_states,
    )
    weights = np.asarray(orbit_weights)
    if (
        weights.shape != (rows.shape[0],)
        or not np.issubdtype(weights.dtype, np.integer)
        or np.any(weights < 1)
    ):
        raise ValueError("one positive integer weight is required per representative row")
    result = [0] * JOINT_HISTOGRAM_SKETCH_LANES
    for outer in range(rows.shape[0]):
        multiplicity = int(weights[outer])
        for target in range(rows.shape[1]):
            key = joint_fingerprint_key(
                tuple(int(value) for value in rows[outer, target])
            )
            for channel, salt in enumerate(_THIRD_SCREEN_SALTS):
                token = _splitmix64(salt ^ key)
                result[channel] = (
                    result[channel] + multiplicity * token
                ) & MASK64
    return tuple(result)


def contracted_third_screen_from_orbit_blocks(
    orbit_blocks: object,
    *,
    orbit_weights: object,
    moduli: tuple[int, ...] = PUBLIC_MODULI,
    orders: tuple[int, ...] = PUBLIC_ORDERS,
    maximum_values: int = 20_000_000,
    line_vertices: int | None = None,
) -> ContractedThirdScreenResult:
    """Reduce physical outer-orbit by target-orbit power-sum evidence.

    ``orbit_blocks[i,j,c,k]`` is the unweighted sum of power ``orders[k]``
    of channel ``c`` over targets in point orbit ``j`` for representative row
    ``i``.  Persisting these blocks lets a small independent reducer recompute
    outgoing moments, exact orbit weighting, and every contraction.
    """

    if type(maximum_values) is not int or maximum_values < 1:
        raise ValueError("maximum_values must be a positive integer")
    if line_vertices is not None and (type(line_vertices) is not int or line_vertices < 0):
        raise ValueError("line_vertices must be a nonnegative integer")
    moduli = tuple(moduli)
    orders = tuple(orders)
    limits = ContractedThirdScreenLimits(moduli=moduli, orders=orders)
    blocks = np.asarray(orbit_blocks)
    weights = np.asarray(orbit_weights)
    if blocks.ndim != 4:
        raise ValueError("orbit blocks must have four dimensions")
    outer_orbits, target_orbits, channels, order_count = blocks.shape
    if outer_orbits != target_orbits:
        raise ValueError("orbit block outer and target dimensions differ")
    if channels != len(limits.moduli) or order_count != len(limits.orders):
        raise ValueError("orbit block channel or order dimensions differ")
    if blocks.size > maximum_values:
        raise ValueError("reference orbit-block value cap exceeded")
    if weights.shape != (outer_orbits,) or not np.issubdtype(weights.dtype, np.integer):
        raise ValueError("one integer weight is required per point orbit")
    if not np.issubdtype(blocks.dtype, np.integer):
        raise ValueError("orbit block evidence must be integer residues")
    weights = np.asarray(weights, dtype=np.int64)
    if np.issubdtype(blocks.dtype, np.signedinteger) and np.any(blocks < 0):
        raise ValueError("orbit block evidence must be nonnegative")
    if np.any(weights < 1):
        raise ValueError("orbit weights must be positive")
    physical_order = sum(int(weight) for weight in weights)
    if line_vertices is not None and physical_order != line_vertices:
        raise ValueError("orbit weights do not sum to the carrier")
    channel_results = []
    for channel, modulus in enumerate(limits.moduli):
        values = blocks[:, :, channel, :]
        if np.any(values >= modulus):
            raise ValueError("an orbit-block residue lies outside its modulus")
        uint64_max = np.iinfo(np.uint64).max
        if (
            target_orbits * (modulus - 1) > uint64_max
            or physical_order * (modulus - 1) > uint64_max
            or outer_orbits * (modulus - 1) ** 2 > uint64_max
        ):
            raise ValueError("orbit-block contraction exceeds exact uint64 bounds")

        # These axes are small enough that all pre-modular totals are provably
        # below 2^64.  Chunking the weighted reduction avoids both object-array
        # arithmetic and a full 64-bit copy of the 54 MiB evidence payload.
        outgoing = np.sum(values, axis=1, dtype=np.uint64) % modulus
        incoming = np.zeros((target_orbits, order_count), dtype=np.uint64)
        chunk_rows = max(1, min(64, outer_orbits))
        for begin in range(0, outer_orbits, chunk_rows):
            end = min(begin + chunk_rows, outer_orbits)
            # Own the weighted chunk. ``asarray`` aliases uint64 evidence and
            # would otherwise mutate a caller's block in place.
            chunk = np.array(
                values[begin:end], dtype=np.uint64, order="C", copy=True
            )
            chunk *= weights[begin:end, None, None].astype(np.uint64, copy=False)
            incoming += np.sum(chunk, axis=0, dtype=np.uint64)
            incoming %= modulus
        contractions = (outgoing.T @ incoming) % modulus
        channel_results.append(
            tuple(tuple(int(value) for value in row) for row in contractions)
        )
    return ContractedThirdScreenResult(
        moduli=limits.moduli,
        orders=limits.orders,
        values=tuple(channel_results),
    )


def contracted_third_screen_from_representative_rows(
    representative_rows: object,
    *,
    orbit_labels: object,
    representatives: object,
    orbit_weights: object,
    moduli: tuple[int, ...] = PUBLIC_MODULI,
    orders: tuple[int, ...] = PUBLIC_ORDERS,
    maximum_states: int = 1_000_000,
) -> ContractedThirdScreenResult:
    """Evaluate the contraction from exact point-orbit token rows.

    This is a bounded reference oracle for controls.  Production can compute
    the same incoming accumulators from v2 baselines and touched replacements.
    Each input channel is the result of :func:`public_third_screen_tokens`, not
    an independently interpreted v2 component.
    """

    if type(maximum_states) is not int or maximum_states < 1:
        raise ValueError("maximum_states must be a positive integer")
    moduli = tuple(moduli)
    orders = tuple(orders)
    limits = ContractedThirdScreenLimits(
        moduli=moduli,
        orders=orders,
    )
    labels = np.asarray(orbit_labels)
    reps = np.asarray(representatives)
    weights = np.asarray(orbit_weights)
    if labels.ndim != 1 or reps.ndim != 1 or weights.ndim != 1:
        raise ValueError("orbit arrays must be one-dimensional")
    orbit_count = len(reps)
    if len(weights) != orbit_count:
        raise ValueError("one weight is required per representative")
    rows = _validated_fingerprint_array(
        representative_rows,
        expected_rows=orbit_count,
        moduli=limits.moduli,
        maximum_states=maximum_states,
    )
    if rows.shape[1] != len(labels):
        raise ValueError("orbit labels and fingerprint carrier differ")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("orbit labels must be integers")
    if not np.issubdtype(reps.dtype, np.integer) or not np.issubdtype(weights.dtype, np.integer):
        raise ValueError("representatives and weights must be integers")
    labels = np.asarray(labels, dtype=np.int64)
    reps = np.asarray(reps, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.int64)
    if np.any(labels < 0) or np.any(labels >= orbit_count):
        raise ValueError("an orbit label lies outside the representative list")
    if np.any(reps < 0) or np.any(reps >= len(labels)):
        raise ValueError("a representative lies outside the carrier")
    if np.any(weights < 1):
        raise ValueError("orbit weights must be positive")
    if not np.array_equal(labels[reps], np.arange(orbit_count)):
        raise ValueError("representatives are not in canonical orbit order")
    observed_weights = np.bincount(labels, minlength=orbit_count)
    if not np.array_equal(observed_weights, weights):
        raise ValueError("orbit weights do not match the labels")

    channel_results: list[tuple[tuple[int, ...], ...]] = []
    for channel, modulus in enumerate(limits.moduli):
        outgoing = [[0 for _ in limits.orders] for _ in range(orbit_count)]
        incoming = [[0 for _ in limits.orders] for _ in range(orbit_count)]
        for outer in range(orbit_count):
            weight = int(weights[outer])
            for target, target_orbit_raw in enumerate(labels):
                target_orbit = int(target_orbit_raw)
                powers = _powers(
                    int(rows[outer, target, channel]),
                    modulus=modulus,
                    orders=limits.orders,
                )
                for order_index, value in enumerate(powers):
                    outgoing[outer][order_index] = (outgoing[outer][order_index] + value) % modulus
                    incoming[target_orbit][order_index] = (
                        incoming[target_orbit][order_index] + weight * value
                    ) % modulus

        matrix = []
        for left_order in range(len(limits.orders)):
            result_row = []
            for right_order in range(len(limits.orders)):
                value = (
                    sum(
                        outgoing[orbit][left_order] * incoming[orbit][right_order]
                        for orbit in range(orbit_count)
                    )
                    % modulus
                )
                result_row.append(value)
            matrix.append(tuple(result_row))
        channel_results.append(tuple(matrix))
    return ContractedThirdScreenResult(
        moduli=limits.moduli,
        orders=limits.orders,
        values=tuple(channel_results),
    )


def contracted_third_screen_from_full_matrix(
    fingerprints: object,
    *,
    moduli: tuple[int, ...] = PUBLIC_MODULI,
    orders: tuple[int, ...] = PUBLIC_ORDERS,
    maximum_states: int = 1_000_000,
) -> ContractedThirdScreenResult:
    """Evaluate the same contraction from a small full token matrix."""

    moduli = tuple(moduli)
    orders = tuple(orders)
    limits = ContractedThirdScreenLimits(moduli=moduli, orders=orders)
    matrix = _validated_fingerprint_array(
        fingerprints,
        expected_rows=None,
        moduli=limits.moduli,
        maximum_states=maximum_states,
    )
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("a full fingerprint matrix must be square")
    order = matrix.shape[0]
    channel_results = []
    for channel, modulus in enumerate(limits.moduli):
        outgoing = [[0 for _ in limits.orders] for _ in range(order)]
        incoming = [[0 for _ in limits.orders] for _ in range(order)]
        for left in range(order):
            for right in range(order):
                powers = _powers(
                    int(matrix[left, right, channel]),
                    modulus=modulus,
                    orders=limits.orders,
                )
                for order_index, value in enumerate(powers):
                    outgoing[left][order_index] = (outgoing[left][order_index] + value) % modulus
                    incoming[right][order_index] = (incoming[right][order_index] + value) % modulus
        channel_results.append(
            tuple(
                tuple(
                    sum(
                        outgoing[middle][left_order] * incoming[middle][right_order]
                        for middle in range(order)
                    )
                    % modulus
                    for right_order in range(len(limits.orders))
                )
                for left_order in range(len(limits.orders))
            )
        )
    return ContractedThirdScreenResult(
        moduli=limits.moduli,
        orders=limits.orders,
        values=tuple(channel_results),
    )
