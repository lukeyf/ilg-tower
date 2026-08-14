"""Sparse exact identities and bounded screens for a second pair-WL round.

Let ``G = L(H)`` and let vertices of ``G`` be edge identifiers of ``H``.  The
first folklore-2-WL color of ``(e, g)`` has the collision-free literal form

``(atomic(e, g), degree_G(e), degree_G(g), common_G(e, g))``.

For a fixed anchor ``e``, remove the constant second coordinate and write

``F_e(g) = (atomic(e, g), degree_G(g), common_G(e, g))``.

Its baseline is ``B(g) = (nonedge, degree_G(g), 0)``.  The deviation support
``D_e = {g: F_e(g) != B(g)}`` is exactly the closed radius-two ball of ``e``
in ``G``.  Consequently, the complete second-round message multiset for
``(e, f)`` is the contingency table of ``F_f`` and ``F_e`` and can be rebuilt
from the global degree histogram and only ``D_e union D_f``.  The functions
below expose that identity without constructing ``G`` or an ``|G|^2`` color
matrix.

The modular moment helper is deliberately a *positive screen*, not a claim of
canonical equality.  It applies a fixed public deterministic map to each
literal second-round signature and aggregates powers of the mapped values.
Different moments rigorously imply different literal signature histograms.
Equal moments remain inconclusive until every collision bucket is resolved by
literal signatures.  Hashes are never used as evidence for equality.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .graphs import IndexedGraph
from .line_pair_round import (
    ATOMIC_DIAGONAL,
    ATOMIC_EDGE,
    ATOMIC_NONEDGE,
    UINT32_MAX,
    LinePointOrbits,
)

MASK64 = (1 << 64) - 1
PUBLIC_MOMENT_MODULI = (524_287, 131_071, 65_521)
PUBLIC_TOKEN_SEEDS = (
    0x243F6A8885A308D3,
    0x13198A2E03707344,
    0xA4093822299F31D0,
)

FirstColor = tuple[int, int, int, int]
AnchorFeature = tuple[int, int, int]
Message = tuple[FirstColor, FirstColor]
SparseSecondSignature = tuple[FirstColor, tuple[tuple[Message, int], ...]]


class LinePairSecondRoundResourceError(RuntimeError):
    """A sparse second-round preflight exceeds a declared hard cap."""


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _endpoint_digest(root: IndexedGraph) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray([root.order, root.edge_count], dtype="<u8").tobytes())
    digest.update(np.asarray(root.endpoints, dtype="<i8").tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class SparseSecondRoundLimits:
    """Hard caps for the endpoint-native sparse second-round plan.

    ``memory_bytes`` is a numeric-payload budget for a native implementation;
    it is not a promise about Python object overhead.  Fingerprint channels
    are evaluated sequentially, so the memory bound is independent of the
    number of public moduli.
    """

    memory_bytes: int = 512 * 1024 * 1024
    max_representative_row_states: int = 1_000_000_000
    max_nested_deviation_updates: int = 10_000_000_000
    max_radius_four_targets: int = 250_000_000
    workers: int = 4
    moment_orders: tuple[int, ...] = (1, 2, 3, 4)
    moduli: tuple[int, ...] = PUBLIC_MOMENT_MODULI

    def __post_init__(self) -> None:
        _require_int("memory_bytes", self.memory_bytes, minimum=1)
        _require_int(
            "max_representative_row_states",
            self.max_representative_row_states,
            minimum=1,
        )
        _require_int(
            "max_nested_deviation_updates",
            self.max_nested_deviation_updates,
            minimum=1,
        )
        _require_int("max_radius_four_targets", self.max_radius_four_targets, minimum=1)
        _require_int("workers", self.workers, minimum=1)
        if not self.moment_orders:
            raise ValueError("moment_orders must not be empty")
        if tuple(sorted(set(self.moment_orders))) != self.moment_orders:
            raise ValueError("moment_orders must be strictly increasing")
        for order in self.moment_orders:
            _require_int("moment order", order, minimum=1)
        if not self.moduli:
            raise ValueError("moduli must not be empty")
        for modulus in self.moduli:
            _require_int("modulus", modulus, minimum=2)
        if len(self.moduli) > len(PUBLIC_TOKEN_SEEDS):
            raise ValueError("at most three public fingerprint channels are defined")


@dataclass(frozen=True, slots=True)
class SparseSecondRoundPreflight:
    """Exact work counts and conservative native payload for one side.

    ``nested_deviation_updates`` is the exact number of innermost correction
    records in the sparse fingerprint identity, summed over point-orbit row
    representatives.  ``radius_four_target_evaluations`` counts target pairs
    whose two deviation supports can intersect.  Neither value is multiplied
    by row-orbit weights because the implementation evaluates one row per
    point orbit and applies the weight only to its final global moments.
    """

    root_vertices: int
    line_vertices: int
    line_degree_classes: int
    point_orbits: int
    ordered_pair_states: int
    representative_row_states: int
    representative_deviation_entries: int
    weighted_deviation_entries: int
    nested_deviation_updates: int
    weighted_nested_deviation_updates: int
    radius_four_target_evaluations: int
    weighted_radius_four_targets: int
    max_deviation_support: int
    max_radius_four_ball: int
    workers: int
    moment_orders: tuple[int, ...]
    moduli: tuple[int, ...]
    input_payload_bytes: int
    shared_working_payload_bytes: int
    per_worker_payload_bytes: int
    estimated_peak_payload_bytes: int
    naive_key_spill_record_bytes: int
    naive_key_spill_bytes: int
    bounded_output_bytes: int

    def to_dict(self) -> dict[str, int | tuple[int, ...]]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}

    def projected_native_seconds(
        self,
        *,
        deviation_updates_per_second: int = 250_000_000,
        row_states_per_second: int = 150_000_000,
    ) -> float:
        """Return a conservative arithmetic-only projection for one side.

        The defaults are planning assumptions, not benchmark observations.
        They charge each public channel once for its nested corrections and
        once for initialization plus every requested global-moment pass.
        Graph indexing, process startup, and orchestration are excluded.
        """

        _require_int(
            "deviation_updates_per_second",
            deviation_updates_per_second,
            minimum=1,
        )
        _require_int("row_states_per_second", row_states_per_second, minimum=1)
        channels = len(self.moduli)
        row_passes = 1 + len(self.moment_orders)
        return channels * (
            self.nested_deviation_updates / deviation_updates_per_second
            + row_passes * self.representative_row_states / row_states_per_second
        )


@dataclass(frozen=True, slots=True)
class SecondRoundMomentResult:
    """Fixed public modular moments of literal second-round signatures.

    A mismatch between two results is an exact positive separation
    certificate.  Equality is only a coarsening equality and is inconclusive.
    """

    line_vertices: int
    point_orbits: int
    moment_orders: tuple[int, ...]
    moduli: tuple[int, ...]
    values: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if len(self.moduli) != len(self.values):
            raise ValueError("one moment row is required per modulus")
        if any(len(row) != len(self.moment_orders) for row in self.values):
            raise ValueError("every modulus row must contain every requested moment")

    def distinguished_from(self, other: SecondRoundMomentResult) -> bool:
        """Whether the public pushforward moments prove literal separation."""

        if self.moment_orders != other.moment_orders or self.moduli != other.moduli:
            raise ValueError("moment configurations differ")
        return self.line_vertices != other.line_vertices or self.values != other.values


class _LinePairIndex:
    """Reusable endpoint-native incidence and first-color queries."""

    def __init__(self, root: IndexedGraph) -> None:
        if not isinstance(root, IndexedGraph):
            raise TypeError("root must be an IndexedGraph")
        self.root = root
        self.root_degrees = root.degrees.astype(np.int64, copy=False)
        endpoints = root.endpoints
        self.line_degrees = (
            self.root_degrees[endpoints[:, 0]] + self.root_degrees[endpoints[:, 1]] - 2
            if root.edge_count
            else np.empty(0, dtype=np.int64)
        )
        offsets = np.empty(root.order + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(self.root_degrees, out=offsets[1:])
        edge_dtype = np.uint32 if root.edge_count <= UINT32_MAX else np.uint64
        edge_ids = np.repeat(np.arange(root.edge_count, dtype=edge_dtype), 2)
        order = np.argsort(endpoints.ravel(), kind="stable")
        self.offsets = offsets
        self.incidence = np.asarray(edge_ids[order], dtype=edge_dtype)
        if root.order and root.order**2 > np.iinfo(np.uint64).max:
            raise LinePairSecondRoundResourceError("root endpoint codes exceed uint64")
        if root.edge_count:
            endpoint_u64 = endpoints.astype(np.uint64, copy=False)
            self.edge_codes = endpoint_u64[:, 0] * np.uint64(root.order) + endpoint_u64[:, 1]
        else:
            self.edge_codes = np.empty(0, dtype=np.uint64)
        values, counts = np.unique(self.line_degrees, return_counts=True)
        self.degree_histogram = {
            int(value): int(count) for value, count in zip(values, counts, strict=True)
        }

    def incident(self, vertex: int) -> np.ndarray:
        return self.incidence[self.offsets[vertex] : self.offsets[vertex + 1]]

    def adjacent_in_root(self, left: int, right: int) -> bool:
        if left == right:
            return False
        minimum, maximum = sorted((left, right))
        code = np.uint64(minimum) * np.uint64(self.root.order) + np.uint64(maximum)
        position = int(np.searchsorted(self.edge_codes, code))
        return bool(position < len(self.edge_codes) and self.edge_codes[position] == code)

    def radius_members(self, anchor: int, radius: int) -> np.ndarray:
        """Return the exact closed radius-``radius`` edge ball in ``L(H)``."""

        _require_int("anchor", anchor)
        _require_int("radius", radius)
        if anchor >= self.root.edge_count:
            raise ValueError("anchor lies outside the line graph")
        if radius == 0:
            return np.asarray([anchor], dtype=np.int64)

        endpoints = self.root.endpoints
        reached = set(int(value) for value in endpoints[anchor])
        frontier = set(reached)
        for _ in range(radius - 1):
            if not frontier:
                break
            incident = np.unique(
                np.concatenate([self.incident(vertex) for vertex in sorted(frontier)])
            )
            vertices = set(int(value) for value in endpoints[incident].ravel())
            frontier = vertices - reached
            reached.update(vertices)
        if not reached:
            return np.empty(0, dtype=np.int64)
        members = np.unique(np.concatenate([self.incident(vertex) for vertex in sorted(reached)]))
        return members.astype(np.int64, copy=False)

    def common_neighbors(self, left_edge: int, right_edge: int) -> int:
        endpoints = self.root.endpoints
        if left_edge == right_edge:
            return int(self.line_degrees[left_edge])
        left = tuple(int(value) for value in endpoints[left_edge])
        right = tuple(int(value) for value in endpoints[right_edge])
        shared = set(left).intersection(right)
        if shared:
            center = shared.pop()
            left_leaf = left[0] + left[1] - center
            right_leaf = right[0] + right[1] - center
            return (
                int(self.root_degrees[center])
                - 2
                + int(self.adjacent_in_root(left_leaf, right_leaf))
            )
        return sum(self.adjacent_in_root(u, v) for u in left for v in right)

    def atomic(self, left_edge: int, right_edge: int) -> int:
        if left_edge == right_edge:
            return ATOMIC_DIAGONAL
        left = self.root.endpoints[left_edge]
        right = self.root.endpoints[right_edge]
        return ATOMIC_EDGE if left[0] in right or left[1] in right else ATOMIC_NONEDGE

    def feature(self, anchor: int, target: int) -> AnchorFeature:
        return (
            self.atomic(anchor, target),
            int(self.line_degrees[target]),
            self.common_neighbors(anchor, target),
        )

    def first_color(self, left: int, right: int) -> FirstColor:
        feature = self.feature(left, right)
        return (feature[0], int(self.line_degrees[left]), feature[1], feature[2])

    def deviation_map(self, anchor: int) -> dict[int, AnchorFeature]:
        result: dict[int, AnchorFeature] = {}
        for target_value in self.radius_members(anchor, 2):
            target = int(target_value)
            feature = self.feature(anchor, target)
            baseline = (ATOMIC_NONEDGE, int(self.line_degrees[target]), 0)
            if feature != baseline:
                result[target] = feature
        return result


def _validate_orbits(root: IndexedGraph, point_orbits: LinePointOrbits) -> None:
    if (
        point_orbits.root_order != root.order
        or point_orbits.line_order != root.edge_count
        or point_orbits.root_endpoints_sha256 != _endpoint_digest(root)
    ):
        raise ValueError("point_orbits were constructed for a different root graph")


def _sparse_second_round_signature(
    index: _LinePairIndex,
    left: int,
    right: int,
) -> SparseSecondSignature:
    root = index.root
    _require_int("left", left)
    _require_int("right", right)
    if left >= root.edge_count or right >= root.edge_count:
        raise ValueError("a pair endpoint lies outside the line graph")
    left_degree = int(index.line_degrees[left])
    right_degree = int(index.line_degrees[right])
    messages: Counter[Message] = Counter()
    for middle_degree, multiplicity in index.degree_histogram.items():
        left_message = (ATOMIC_NONEDGE, middle_degree, right_degree, 0)
        right_message = (ATOMIC_NONEDGE, left_degree, middle_degree, 0)
        messages[(left_message, right_message)] = multiplicity

    left_deviations = index.deviation_map(left)
    right_deviations = index.deviation_map(right)
    for middle in sorted(left_deviations.keys() | right_deviations.keys()):
        middle_degree = int(index.line_degrees[middle])
        baseline_pair = (
            (ATOMIC_NONEDGE, middle_degree, right_degree, 0),
            (ATOMIC_NONEDGE, left_degree, middle_degree, 0),
        )
        messages[baseline_pair] -= 1
        if messages[baseline_pair] == 0:
            del messages[baseline_pair]

        left_feature = left_deviations.get(
            middle,
            (ATOMIC_NONEDGE, middle_degree, 0),
        )
        right_feature = right_deviations.get(
            middle,
            (ATOMIC_NONEDGE, middle_degree, 0),
        )
        actual_pair = (
            (right_feature[0], middle_degree, right_degree, right_feature[2]),
            (left_feature[0], left_degree, middle_degree, left_feature[2]),
        )
        messages[actual_pair] += 1

    return index.first_color(left, right), tuple(sorted(messages.items()))


def sparse_second_round_signature(
    root: IndexedGraph,
    left: int,
    right: int,
) -> SparseSecondSignature:
    """Return the complete collision-free literal second-round signature.

    This reference implementation is intended for controls and collision
    resolution.  It starts from the global degree baseline and modifies only
    ``D_left union D_right``.  It never materializes the line graph adjacency
    or its quadratic pair-color matrix.
    """

    return _sparse_second_round_signature(_LinePairIndex(root), left, right)


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return value ^ (value >> 31)


def public_signature_token(
    values: Iterable[int],
    *,
    modulus: int,
    channel: int,
    domain: int,
) -> int:
    """Map an integer tuple to one fixed, portable public residue."""

    _require_int("modulus", modulus, minimum=2)
    _require_int("channel", channel)
    _require_int("domain", domain)
    if channel >= len(PUBLIC_TOKEN_SEEDS):
        raise ValueError("channel has no public seed")
    state = _splitmix64(PUBLIC_TOKEN_SEEDS[channel] ^ _splitmix64(domain))
    length = 0
    for length, raw_value in enumerate(values, start=1):
        value = _require_int("token coordinate", raw_value)
        state = _splitmix64(state ^ _splitmix64(value ^ (length << 32)))
    state = _splitmix64(state ^ length)
    return state % modulus


def second_signature_fingerprint(
    signature: SparseSecondSignature,
    *,
    modulus: int,
    channel: int,
) -> int:
    """Return a deterministic modular pushforward of a literal signature."""

    old_color, messages = signature
    value = public_signature_token(old_color, modulus=modulus, channel=channel, domain=1)
    for (left_color, right_color), multiplicity in messages:
        left_token = public_signature_token(
            left_color,
            modulus=modulus,
            channel=channel,
            domain=2,
        )
        right_token = public_signature_token(
            right_color,
            modulus=modulus,
            channel=channel,
            domain=3,
        )
        token = left_token * right_token % modulus
        value = (value + multiplicity * token) % modulus
    return value


def sparse_second_round_moments(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    moment_orders: tuple[int, ...] = (1, 2, 3, 4),
    moduli: tuple[int, ...] = PUBLIC_MOMENT_MODULI,
) -> SecondRoundMomentResult:
    """Evaluate public moments with the exact nested-deviation schedule.

    This implementation is a scalar small-graph oracle for the proposed
    native schedule, not a production kernel.  It precomputes every deviation
    map and uses Python dictionaries.  The native route must instead generate
    supports into bounded thread-local arrays, but must return these residues
    bit for bit.
    """

    _validate_orbits(root, point_orbits)
    limits = SparseSecondRoundLimits(moment_orders=moment_orders, moduli=moduli)
    index = _LinePairIndex(root)
    line_vertices = root.edge_count
    degree_values = tuple(sorted(index.degree_histogram))
    deviations = [index.deviation_map(anchor) for anchor in range(line_vertices)]
    values: list[tuple[int, ...]] = []

    for channel, modulus in enumerate(limits.moduli):
        token_cache: dict[tuple[int, FirstColor], int] = {}

        def color_token(
            color: FirstColor,
            domain: int,
            *,
            cache: dict[tuple[int, FirstColor], int] = token_cache,
            active_modulus: int = modulus,
            active_channel: int = channel,
        ) -> int:
            key = (domain, color)
            value = cache.get(key)
            if value is None:
                value = public_signature_token(
                    color,
                    modulus=active_modulus,
                    channel=active_channel,
                    domain=domain,
                )
                cache[key] = value
            return value

        channel_moments = [0 for _ in limits.moment_orders]
        for representative_value, weight_value in zip(
            point_orbits.representatives,
            point_orbits.sizes,
            strict=True,
        ):
            representative = int(representative_value)
            weight = int(weight_value)
            representative_degree = int(index.line_degrees[representative])
            representative_deviations = deviations[representative]
            accumulator = [0 for _ in range(line_vertices)]

            # Exact old-color part:
            #   tau_old(b_e(f))
            # + 1[f in D_e] * (tau_old(c1(e,f))-tau_old(b_e(f))).
            # The message base is separate and caches by
            # (degree(e), point_orbit(f)); old color cannot use that cache
            # because c1(e,f) is not determined by those two coordinates.
            for target in range(line_vertices):
                target_degree = int(index.line_degrees[target])
                old_baseline: FirstColor = (
                    ATOMIC_NONEDGE,
                    representative_degree,
                    target_degree,
                    0,
                )
                target_feature = representative_deviations.get(target)
                old_color = (
                    old_baseline
                    if target_feature is None
                    else (
                        target_feature[0],
                        representative_degree,
                        target_degree,
                        target_feature[2],
                    )
                )
                value = color_token(old_color, 1)
                for middle_degree, multiplicity in index.degree_histogram.items():
                    left_baseline: FirstColor = (
                        ATOMIC_NONEDGE,
                        middle_degree,
                        target_degree,
                        0,
                    )
                    right_baseline: FirstColor = (
                        ATOMIC_NONEDGE,
                        representative_degree,
                        middle_degree,
                        0,
                    )
                    value += (
                        multiplicity
                        * color_token(left_baseline, 2)
                        * color_token(right_baseline, 3)
                    )
                for middle, target_deviation in deviations[target].items():
                    middle_degree = int(index.line_degrees[middle])
                    left_baseline = (
                        ATOMIC_NONEDGE,
                        middle_degree,
                        target_degree,
                        0,
                    )
                    left_actual = (
                        target_deviation[0],
                        middle_degree,
                        target_degree,
                        target_deviation[2],
                    )
                    right_baseline = (
                        ATOMIC_NONEDGE,
                        representative_degree,
                        middle_degree,
                        0,
                    )
                    value += (
                        color_token(left_actual, 2) - color_token(left_baseline, 2)
                    ) * color_token(right_baseline, 3)
                accumulator[target] = value % modulus

            # Replace the right baseline b_e(g) for g in D_e.  Its dense
            # contribution is constant on target-degree bins; only f in D_g
            # needs the nested residual correction.
            dense_by_degree = dict.fromkeys(degree_values, 0)
            for middle, representative_deviation in representative_deviations.items():
                middle_degree = int(index.line_degrees[middle])
                right_baseline = (
                    ATOMIC_NONEDGE,
                    representative_degree,
                    middle_degree,
                    0,
                )
                right_actual = (
                    representative_deviation[0],
                    representative_degree,
                    middle_degree,
                    representative_deviation[2],
                )
                right_delta = (
                    color_token(right_actual, 3) - color_token(right_baseline, 3)
                ) % modulus
                for target_degree in degree_values:
                    left_baseline = (
                        ATOMIC_NONEDGE,
                        middle_degree,
                        target_degree,
                        0,
                    )
                    dense_by_degree[target_degree] += color_token(left_baseline, 2) * right_delta
                for target, target_deviation in deviations[middle].items():
                    target_degree = int(index.line_degrees[target])
                    left_baseline = (
                        ATOMIC_NONEDGE,
                        middle_degree,
                        target_degree,
                        0,
                    )
                    left_actual = (
                        target_deviation[0],
                        middle_degree,
                        target_degree,
                        target_deviation[2],
                    )
                    accumulator[target] += (
                        color_token(left_actual, 2) - color_token(left_baseline, 2)
                    ) * right_delta

            for target, raw_value in enumerate(accumulator):
                fingerprint = (
                    raw_value + dense_by_degree[int(index.line_degrees[target])]
                ) % modulus
                for moment_index, order in enumerate(limits.moment_orders):
                    channel_moments[moment_index] = (
                        channel_moments[moment_index] + weight * pow(fingerprint, order, modulus)
                    ) % modulus
        values.append(tuple(channel_moments))
    return SecondRoundMomentResult(
        line_vertices=root.edge_count,
        point_orbits=point_orbits.orbit_count,
        moment_orders=limits.moment_orders,
        moduli=limits.moduli,
        values=tuple(values),
    )


def preflight_sparse_second_round(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    limits: SparseSecondRoundLimits | None = None,
) -> SparseSecondRoundPreflight:
    """Compute exact sparse work counts before any second-round evaluation.

    The plan deliberately avoids a pair-orbital table and any key spill.  One
    fingerprint channel is retained at a time, its global moments are reduced
    immediately with the point-orbit row weight, and the row accumulator is
    reused.  Therefore output size is constant in ``|L(H)|``.
    """

    limits = limits or SparseSecondRoundLimits()
    _validate_orbits(root, point_orbits)
    index = _LinePairIndex(root)
    line_vertices = root.edge_count
    orbit_count = point_orbits.orbit_count
    representative_row_states = orbit_count * line_vertices
    if representative_row_states > limits.max_representative_row_states:
        raise LinePairSecondRoundResourceError(
            "representative-row states exceed the configured cap: "
            f"{representative_row_states:,} > {limits.max_representative_row_states:,}"
        )

    deviation_members: list[np.ndarray] = []
    deviation_sizes = np.empty(orbit_count, dtype=np.uint64)
    radius_four_sizes = np.empty(orbit_count, dtype=np.uint64)
    for orbit, representative_value in enumerate(point_orbits.representatives):
        representative = int(representative_value)
        members = index.radius_members(representative, 2)
        deviation_members.append(members)
        deviation_sizes[orbit] = len(members)
        radius_four_sizes[orbit] = len(index.radius_members(representative, 4))

    labels = point_orbits.labels.astype(np.int64, copy=False)
    all_deviation_sizes = deviation_sizes[labels]
    nested_by_orbit = np.asarray(
        [all_deviation_sizes[members].sum(dtype=np.uint64) for members in deviation_members],
        dtype=np.uint64,
    )
    representative_deviations = int(deviation_sizes.sum(dtype=np.uint64))
    nested_updates = int(nested_by_orbit.sum(dtype=np.uint64))
    radius_four_targets = int(radius_four_sizes.sum(dtype=np.uint64))
    if nested_updates > limits.max_nested_deviation_updates:
        raise LinePairSecondRoundResourceError(
            "nested deviation updates exceed the configured cap: "
            f"{nested_updates:,} > {limits.max_nested_deviation_updates:,}"
        )
    if radius_four_targets > limits.max_radius_four_targets:
        raise LinePairSecondRoundResourceError(
            "radius-four target evaluations exceed the configured cap: "
            f"{radius_four_targets:,} > {limits.max_radius_four_targets:,}"
        )

    orbit_sizes = point_orbits.sizes.astype(object)
    weighted_deviations = int(np.dot(deviation_sizes.astype(object), orbit_sizes))
    weighted_nested = int(np.dot(nested_by_orbit.astype(object), orbit_sizes))
    weighted_radius_four = int(np.dot(radius_four_sizes.astype(object), orbit_sizes))

    index_bytes = 4 if line_vertices <= UINT32_MAX else 8
    input_payload = (
        root.endpoints.nbytes
        + point_orbits.labels.nbytes
        + point_orbits.representatives.nbytes
        + point_orbits.sizes.nbytes
    )
    incidence_payload = (root.order + 1) * 8 + 2 * line_vertices * index_bytes
    shared_working = (
        incidence_payload
        + root.order * 8
        + line_vertices * 4  # line degrees
        + line_vertices * 4  # orbit-expanded deviation sizes
        + orbit_count * 16  # representative support and update counts
    )
    per_worker = (
        line_vertices * 4  # one modular row accumulator
        + line_vertices * 4  # generation-stamped edge membership
        + line_vertices * index_bytes  # touched-edge queue
        + line_vertices * 4  # common-neighbour multiplicity, including diagonal/edge states
        + root.order * 4  # generation-stamped root-vertex frontier
    )
    estimated_peak = input_payload + shared_working + limits.workers * per_worker
    if estimated_peak > limits.memory_bytes:
        raise LinePairSecondRoundResourceError(
            "estimated native numeric payload exceeds the configured memory cap: "
            f"{estimated_peak:,} > {limits.memory_bytes:,} bytes"
        )

    # A materialized two-word fingerprint, old-color lane, and multiplicity
    # occupy four uint64 lanes.  This is reported only as the avoided spill.
    naive_record_bytes = 4 * 8
    naive_spill_bytes = representative_row_states * naive_record_bytes
    bounded_output = len(limits.moduli) * len(limits.moment_orders) * 8
    return SparseSecondRoundPreflight(
        root_vertices=root.order,
        line_vertices=line_vertices,
        line_degree_classes=len(index.degree_histogram),
        point_orbits=orbit_count,
        ordered_pair_states=line_vertices**2,
        representative_row_states=representative_row_states,
        representative_deviation_entries=representative_deviations,
        weighted_deviation_entries=weighted_deviations,
        nested_deviation_updates=nested_updates,
        weighted_nested_deviation_updates=weighted_nested,
        radius_four_target_evaluations=radius_four_targets,
        weighted_radius_four_targets=weighted_radius_four,
        max_deviation_support=int(deviation_sizes.max(initial=0)),
        max_radius_four_ball=int(radius_four_sizes.max(initial=0)),
        workers=limits.workers,
        moment_orders=limits.moment_orders,
        moduli=limits.moduli,
        input_payload_bytes=int(input_payload),
        shared_working_payload_bytes=int(shared_working),
        per_worker_payload_bytes=int(per_worker),
        estimated_peak_payload_bytes=int(estimated_peak),
        naive_key_spill_record_bytes=naive_record_bytes,
        naive_key_spill_bytes=naive_spill_bytes,
        bounded_output_bytes=bounded_output,
    )
