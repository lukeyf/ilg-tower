"""Memory-bounded Burnside moments for induced line-graph actions.

The routines in this module never construct point, pair, or triple orbits.
They enumerate a permutation group only on the usually small root carrier,
lift a bounded generator set through an endpoint-native line tower, and use
conjugacy classes to evaluate Burnside's lemma on the final vertex carrier.

For a group ``G`` acting on a finite set ``X``, the returned first three
moments are the exact numbers of orbits on ``X``, ``X**2``, and ``X**3``::

    |X**k / G| = (1 / |G|) * sum(g in G) fix_X(g)**k.

These are structural action statistics.  In particular, the triple-orbit
count is *not* the Fourier block-multiplication work
``sum(character_multiplicity**3)``; even for an abelian regular action those
quantities differ.  This module does not perform refinement and its results
are not separation certificates.

The optional cross-carrier matrix counts orbits on ``X_i * X_j``.  Those
entries are dimensions of invariant mixed representation spaces; they too
are not matrix-product operation counts.
"""

from __future__ import annotations

import gc
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .graphs import CompactUpperGraph, LineGraphLevel

COMPACT_VALIDATION_EDGE_CHUNK = 1 << 18


class BurnsideError(RuntimeError):
    """Base class for exact line-action Burnside failures."""


class BurnsideResourceError(BurnsideError):
    """A hard memory, group-order, carrier, or work gate was exceeded."""


class BurnsideActionError(BurnsideError):
    """The supplied permutations do not induce the requested line action."""


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class BurnsideLimits:
    """Hard admission limits for :func:`line_action_burnside_moments`.

    ``max_estimated_peak_payload_bytes`` covers all input NumPy payload and a
    conservative estimate of simultaneously live arrays and group-table key
    storage.  It is deliberately stricter than a workspace-only bound, but it
    is not an operating-system RSS guarantee.  Large production calls should
    still run in a fresh process with an external RSS watchdog.
    """

    max_group_order: int = 100_000
    max_generators: int = 128
    max_tower_depth: int = 16
    max_target_order: int = 2_000_000
    max_estimated_peak_payload_bytes: int = 256 * 1024 * 1024
    max_lifted_action_entries: int = 2_000_000_000

    def __post_init__(self) -> None:
        for name, value in (
            ("max_group_order", self.max_group_order),
            ("max_generators", self.max_generators),
            ("max_tower_depth", self.max_tower_depth),
            ("max_target_order", self.max_target_order),
            ("max_estimated_peak_payload_bytes", self.max_estimated_peak_payload_bytes),
            ("max_lifted_action_entries", self.max_lifted_action_entries),
        ):
            _require_int(name, value, minimum=1)


@dataclass(frozen=True, slots=True)
class BurnsidePreflight:
    """Source-independent carrier sizes and conservative payload accounting."""

    root_order: int
    target_depth: int
    target_order: int
    carrier_orders: tuple[int, ...]
    normalized_generators: int
    reserved_group_order: int
    input_payload_bytes: int
    target_validation_workspace_bytes: int
    reserved_group_phase_bytes: int
    maximum_lift_phase_bytes: int
    representative_phase_bytes: int
    estimated_peak_payload_bytes: int

    def to_dict(self) -> dict[str, int | list[int]]:
        return {
            "root_order": self.root_order,
            "target_depth": self.target_depth,
            "target_order": self.target_order,
            "carrier_orders": list(self.carrier_orders),
            "normalized_generators": self.normalized_generators,
            "reserved_group_order": self.reserved_group_order,
            "input_payload_bytes": self.input_payload_bytes,
            "target_validation_workspace_bytes": self.target_validation_workspace_bytes,
            "reserved_group_phase_bytes": self.reserved_group_phase_bytes,
            "maximum_lift_phase_bytes": self.maximum_lift_phase_bytes,
            "representative_phase_bytes": self.representative_phase_bytes,
            "estimated_peak_payload_bytes": self.estimated_peak_payload_bytes,
        }


@dataclass(frozen=True, slots=True)
class BurnsideClassRecord:
    """One conjugacy class and its induced fixed-point count."""

    class_size: int
    representative_word_length: int
    fixed_points_by_depth: tuple[int, ...]

    @property
    def fixed_points(self) -> int:
        """Fixed points on the final target carrier."""

        return self.fixed_points_by_depth[-1]

    def to_dict(self) -> dict[str, int | list[int]]:
        return {
            "class_size": self.class_size,
            "representative_word_length": self.representative_word_length,
            "fixed_points": self.fixed_points,
            "fixed_points_by_depth": list(self.fixed_points_by_depth),
        }


@dataclass(frozen=True, slots=True)
class BurnsideMoments:
    """Exact tuple-orbit counts through arity three for an induced line action."""

    root_order: int
    target_depth: int
    target_order: int
    carrier_orders: tuple[int, ...]
    input_generators: int
    normalized_generators: int
    group_order: int
    conjugacy_classes: int
    point_orbits_by_depth: tuple[int, ...]
    direct_point_orbits_by_depth: tuple[int, ...]
    point_orbits: int
    direct_point_orbits: int
    pair_orbits: int
    triple_orbits: int
    cross_orbits: tuple[tuple[int, ...], ...]
    fixed_count_distribution: tuple[tuple[int, int], ...]
    class_records: tuple[BurnsideClassRecord, ...]
    group_multiplications: int
    lifted_action_entries: int
    coordinate_sha256: str
    target_graph_sha256: str | None
    preflight: BurnsidePreflight

    def to_dict(self) -> dict[str, object]:
        return {
            "root_order": self.root_order,
            "target_depth": self.target_depth,
            "target_order": self.target_order,
            "carrier_orders": list(self.carrier_orders),
            "input_generators": self.input_generators,
            "normalized_generators": self.normalized_generators,
            "group_order": self.group_order,
            "conjugacy_classes": self.conjugacy_classes,
            "point_orbits_by_depth": list(self.point_orbits_by_depth),
            "direct_point_orbits_by_depth": list(self.direct_point_orbits_by_depth),
            "point_orbits": self.point_orbits,
            "direct_point_orbits": self.direct_point_orbits,
            "pair_orbits": self.pair_orbits,
            "triple_orbits": self.triple_orbits,
            "cross_orbits": [list(row) for row in self.cross_orbits],
            "fixed_count_distribution": [
                {"fixed_points": fixed, "elements": multiplicity}
                for fixed, multiplicity in self.fixed_count_distribution
            ],
            "class_records": [record.to_dict() for record in self.class_records],
            "group_multiplications": self.group_multiplications,
            "lifted_action_entries": self.lifted_action_entries,
            "coordinate_sha256": self.coordinate_sha256,
            "target_graph_sha256": self.target_graph_sha256,
            "preflight": self.preflight.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class LiftedGeneratorActions:
    """A deterministic normalized generator action on one tower carrier."""

    depth: int
    carrier_order: int
    actions: np.ndarray
    action_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "depth": self.depth,
            "carrier_order": self.carrier_order,
            "generator_count": int(self.actions.shape[0]),
            "dtype": self.actions.dtype.str,
            "shape": list(self.actions.shape),
            "action_sha256": self.action_sha256,
        }


@dataclass(frozen=True, slots=True)
class LineActionPointOrbits:
    """Canonical point-orbit labels and selected lifted generator actions.

    Orbit IDs are assigned by increasing least carrier vertex.  Therefore the
    representatives are strictly increasing and the labels do not depend on
    generator input order.  ``sizes[label]`` is the size of that orbit.
    """

    target_depth: int
    target_order: int
    orbit_count: int
    labels: np.ndarray
    representatives: np.ndarray
    sizes: np.ndarray
    generator_actions: tuple[LiftedGeneratorActions, ...]
    normalized_generators: int
    lifted_action_entries: int
    estimated_peak_payload_bytes: int
    coordinate_sha256: str
    target_graph_sha256: str | None
    partition_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "target_depth": self.target_depth,
            "target_order": self.target_order,
            "orbit_count": self.orbit_count,
            "normalized_generators": self.normalized_generators,
            "lifted_action_entries": self.lifted_action_entries,
            "estimated_peak_payload_bytes": self.estimated_peak_payload_bytes,
            "coordinate_sha256": self.coordinate_sha256,
            "target_graph_sha256": self.target_graph_sha256,
            "partition_sha256": self.partition_sha256,
            "labels": {
                "dtype": self.labels.dtype.str,
                "shape": list(self.labels.shape),
            },
            "representatives": {
                "dtype": self.representatives.dtype.str,
                "shape": list(self.representatives.shape),
            },
            "sizes": {
                "dtype": self.sizes.dtype.str,
                "shape": list(self.sizes.shape),
            },
            "generator_actions": [record.to_dict() for record in self.generator_actions],
        }


def _permutation_dtype(order: int) -> np.dtype:
    if order <= 1 << 8:
        return np.dtype("<u1")
    if order <= 1 << 16:
        return np.dtype("<u2")
    if order <= 1 << 32:
        return np.dtype("<u4")
    if order <= 1 << 64:
        return np.dtype("<u8")
    raise BurnsideResourceError("a permutation carrier exceeds the uint64 index range")


def _inverse(permutation: np.ndarray) -> np.ndarray:
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(len(permutation), dtype=permutation.dtype)
    return inverse


def _validate_permutation(value: object, *, order: int, dtype: np.dtype) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or len(raw) != order:
        raise ValueError(f"every root generator must have shape ({order},)")
    if not np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.bool_):
        raise ValueError("root generators must contain integer indices")
    if np.issubdtype(raw.dtype, np.signedinteger) and raw.size and int(raw.min()) < 0:
        raise ValueError("a root generator contains a negative index")
    if raw.size and int(raw.max()) >= order:
        raise ValueError("a root generator index lies outside the root carrier")
    permutation = np.asarray(raw, dtype=dtype)
    if not np.array_equal(
        np.sort(permutation),
        np.arange(order, dtype=dtype),
    ):
        raise ValueError("a root generator is not a permutation")
    permutation = np.array(permutation, dtype=dtype, order="C", copy=True)
    permutation.flags.writeable = False
    return permutation


def _normalize_generators(
    generators: Sequence[object],
    *,
    root_order: int,
    limits: BurnsideLimits,
) -> tuple[np.ndarray, ...]:
    if len(generators) > limits.max_generators:
        raise BurnsideResourceError(
            f"{len(generators):,} input generators exceed the limit {limits.max_generators:,}"
        )
    dtype = _permutation_dtype(root_order)
    identity = np.arange(root_order, dtype=dtype)
    unique: dict[bytes, np.ndarray] = {}
    for value in generators:
        permutation = _validate_permutation(value, order=root_order, dtype=dtype)
        for candidate in (permutation, _inverse(permutation)):
            if np.array_equal(candidate, identity):
                continue
            candidate.flags.writeable = False
            unique.setdefault(candidate.tobytes(), candidate)
    normalized = tuple(unique[key] for key in sorted(unique))
    if len(normalized) > 2 * limits.max_generators:
        raise AssertionError("inverse closure exceeded the public generator bound")
    return normalized


def _materialize_generators(
    generators: Iterable[object],
    *,
    maximum: int,
) -> tuple[object, ...]:
    materialized: list[object] = []
    for generator in generators:
        if len(materialized) == maximum:
            raise BurnsideResourceError(f"more than {maximum:,} input generators were supplied")
        materialized.append(generator)
    return tuple(materialized)


def _validated_tower(
    levels: Iterable[LineGraphLevel],
    *,
    maximum_depth: int,
) -> tuple[LineGraphLevel, ...]:
    materialized: list[LineGraphLevel] = []
    for level in levels:
        if len(materialized) == maximum_depth:
            raise BurnsideResourceError(f"target depth exceeds the limit {maximum_depth:,}")
        materialized.append(level)
    tower = tuple(materialized)
    if not tower:
        raise ValueError("at least the root LineGraphLevel is required")
    for expected_depth, level in enumerate(tower):
        if not isinstance(level, LineGraphLevel):
            raise TypeError("levels must contain LineGraphLevel objects")
        if level.depth != expected_depth:
            raise ValueError("line levels must start at zero and be consecutive")
        if expected_depth == 0:
            continue
        previous = tower[expected_depth - 1]
        if level.vertex_endpoints is None or not np.array_equal(
            level.vertex_endpoints,
            previous.graph.endpoints,
        ):
            raise ValueError("a line level is not bound to its predecessor endpoint table")
    return tower


def _unique_array_payload(arrays: Iterable[np.ndarray]) -> int:
    seen: set[int] = set()
    total = 0
    for array in arrays:
        identity = id(array)
        if identity not in seen:
            seen.add(identity)
            total += int(array.nbytes)
    return total


def _predicted_line_edges(level: LineGraphLevel) -> int:
    return sum(int(degree) * (int(degree) - 1) // 2 for degree in level.graph.degrees)


def _validate_compact_target(
    level: LineGraphLevel,
    target: CompactUpperGraph,
) -> None:
    """Stream an exact check that ``target`` is the line graph of ``level``.

    Every compact target edge must join two parent edges with a common
    endpoint.  The compact representation is already simple, so this subset
    check plus the exact predicted edge count proves equality with the full
    line graph without materializing a second target graph.
    """

    parent = level.graph
    expected_edges = _predicted_line_edges(level)
    if target.edge_count != expected_edges:
        raise ValueError(
            f"the compact target has {target.edge_count:,} edges; "
            f"the final line graph requires {expected_edges:,}"
        )
    endpoints = parent.endpoints
    offsets = target.row_offsets
    neighbors = target.upper_neighbors
    for start in range(0, target.edge_count, COMPACT_VALIDATION_EDGE_CHUNK):
        stop = min(start + COMPACT_VALIDATION_EDGE_CHUNK, target.edge_count)
        positions = np.arange(start, stop, dtype=np.uint64)
        left = np.searchsorted(offsets, positions, side="right") - 1
        right = neighbors[start:stop].astype(np.int64, copy=False)
        left_parents = endpoints[left]
        right_parents = endpoints[right]
        intersects = (
            (left_parents[:, 0] == right_parents[:, 0])
            | (left_parents[:, 0] == right_parents[:, 1])
            | (left_parents[:, 1] == right_parents[:, 0])
            | (left_parents[:, 1] == right_parents[:, 1])
        )
        if not np.all(intersects):
            first = int(np.flatnonzero(~intersects)[0])
            raise ValueError(
                "the compact target contains a non-line edge between parent edges "
                f"{int(left[first])} and {int(right[first])}"
            )


def _preflight(
    tower: tuple[LineGraphLevel, ...],
    *,
    input_generator_count: int,
    normalized_generator_count: int,
    group_capacity: int,
    target_graph: CompactUpperGraph | None,
) -> BurnsidePreflight:
    root_order = tower[0].graph.order
    target_order = tower[-1].graph.edge_count
    carrier_orders = (root_order, *(level.graph.edge_count for level in tower))
    root_bytes = _permutation_dtype(root_order).itemsize
    input_arrays = [level.graph.endpoints for level in tower]
    if target_graph is not None:
        input_arrays.extend((target_graph.row_offsets, target_graph.upper_neighbors))
    input_payload = _unique_array_payload(input_arrays)
    # Charge caller-owned generator coordinates conservatively as int64 even
    # when the actual arrays use narrower indices.
    input_payload += input_generator_count * root_order * 8
    target_validation_workspace = 0
    if target_graph is not None:
        validation_entries = min(target_graph.edge_count, COMPACT_VALIDATION_EDGE_CHUNK)
        # Positions, row IDs, cast neighbors, two gathered endpoint tables,
        # four comparison masks plus their union, and degree/count scratch.
        target_validation_workspace = 64 * validation_entries
        target_validation_workspace += 24 * tower[-1].graph.order

    generator_root_bytes = normalized_generator_count * root_order * root_bytes
    group_table_bytes = group_capacity * root_order * root_bytes
    # The dictionary owns one byte key per enumerated permutation.  Charge a
    # deliberately generous 256 bytes/element for the dict table, key object,
    # integer value, BFS metadata, class marks, and queues beyond key payload.
    group_bookkeeping = group_capacity * 256
    group_phase = input_payload + generator_root_bytes
    group_phase += 2 * group_table_bytes + group_bookkeeping + 4 * root_order * root_bytes

    maximum_lift_phase = input_payload
    current_action_bytes = normalized_generator_count * root_order * root_bytes
    retained_action_bytes = current_action_bytes
    for level in tower:
        graph = level.graph
        child_order = graph.edge_count
        child_bytes = _permutation_dtype(child_order).itemsize
        next_action_bytes = normalized_generator_count * child_order * child_bytes
        edge_count = graph.edge_count
        # Sorted uint64 edge codes; mapped endpoints; mapped codes; intp
        # search results; a validation mask; and one cast child row.
        scratch = edge_count * (
            8 + 2 * _permutation_dtype(graph.order).itemsize + 8 + 8 + 1 + child_bytes
        )
        maximum_lift_phase = max(
            maximum_lift_phase,
            input_payload + retained_action_bytes + next_action_bytes + scratch,
        )
        current_action_bytes = next_action_bytes
        retained_action_bytes += next_action_bytes

    # Retain the final lifted generators and three target permutations while
    # reconstructing one conjugacy-class representative.  Root BFS-parent
    # metadata survives the earlier group-table release.
    representative_phase = input_payload + retained_action_bytes
    maximum_carrier_permutation_bytes = max(
        order * _permutation_dtype(order).itemsize for order in carrier_orders
    )
    representative_phase += 3 * maximum_carrier_permutation_bytes + group_capacity * 16
    estimated_peak = max(
        input_payload + target_validation_workspace,
        group_phase,
        maximum_lift_phase,
        representative_phase,
    )
    return BurnsidePreflight(
        root_order=root_order,
        target_depth=len(tower),
        target_order=target_order,
        carrier_orders=carrier_orders,
        normalized_generators=normalized_generator_count,
        reserved_group_order=group_capacity,
        input_payload_bytes=input_payload,
        target_validation_workspace_bytes=target_validation_workspace,
        reserved_group_phase_bytes=group_phase,
        maximum_lift_phase_bytes=maximum_lift_phase,
        representative_phase_bytes=representative_phase,
        estimated_peak_payload_bytes=estimated_peak,
    )


def preflight_line_action_burnside(
    generators: Iterable[object],
    levels: Iterable[LineGraphLevel],
    *,
    target_graph: CompactUpperGraph | None = None,
    expected_group_order: int | None = None,
    limits: BurnsideLimits | None = None,
) -> BurnsidePreflight:
    """Validate and size a line-action Burnside computation without enumeration."""

    limits = limits or BurnsideLimits()
    tower = _validated_tower(levels, maximum_depth=limits.max_tower_depth)
    root_order = tower[0].graph.order
    target_order = tower[-1].graph.edge_count
    if target_order > limits.max_target_order:
        raise BurnsideResourceError(
            f"target order {target_order:,} exceeds the limit {limits.max_target_order:,}"
        )
    if target_graph is not None and target_graph.order != target_order:
        raise ValueError("the compact target order does not match the final line carrier")
    materialized_generators = _materialize_generators(
        generators,
        maximum=limits.max_generators,
    )
    preliminary_input_payload = _unique_array_payload(
        [level.graph.endpoints for level in tower]
        + (
            [target_graph.row_offsets, target_graph.upper_neighbors]
            if target_graph is not None
            else []
        )
    )
    preliminary_input_payload += len(materialized_generators) * root_order * 8
    preliminary_normalization_peak = preliminary_input_payload
    preliminary_normalization_peak += (
        (2 * len(materialized_generators) + 3)
        * root_order
        * int(_permutation_dtype(root_order).itemsize)
    )
    if preliminary_normalization_peak > limits.max_estimated_peak_payload_bytes:
        raise BurnsideResourceError(
            "generator-normalization payload "
            f"{preliminary_normalization_peak:,} bytes exceeds the limit "
            f"{limits.max_estimated_peak_payload_bytes:,}"
        )
    normalized = _normalize_generators(
        materialized_generators,
        root_order=root_order,
        limits=limits,
    )
    if expected_group_order is not None:
        _require_int("expected_group_order", expected_group_order, minimum=1)
        if expected_group_order > limits.max_group_order:
            raise BurnsideResourceError(
                f"expected group order {expected_group_order:,} exceeds the limit "
                f"{limits.max_group_order:,}"
            )
        group_capacity = expected_group_order
    else:
        group_capacity = limits.max_group_order
    preflight = _preflight(
        tower,
        input_generator_count=len(materialized_generators),
        normalized_generator_count=len(normalized),
        group_capacity=group_capacity,
        target_graph=target_graph,
    )
    if preflight.estimated_peak_payload_bytes > limits.max_estimated_peak_payload_bytes:
        raise BurnsideResourceError(
            "estimated peak NumPy/key payload "
            f"{preflight.estimated_peak_payload_bytes:,} bytes exceeds the limit "
            f"{limits.max_estimated_peak_payload_bytes:,}"
        )
    if target_graph is not None:
        _validate_compact_target(tower[-1], target_graph)
    return preflight


@dataclass(slots=True)
class _EnumeratedGroup:
    elements: np.ndarray
    parents: np.ndarray
    parent_generators: np.ndarray
    index_by_bytes: dict[bytes, int]
    multiplication_count: int


def _enumerate_group(
    generators: tuple[np.ndarray, ...],
    *,
    order: int,
    capacity: int,
) -> _EnumeratedGroup:
    dtype = _permutation_dtype(order)
    elements = np.empty((capacity, order), dtype=dtype)
    parents = np.full(capacity, -1, dtype=np.int64)
    parent_generators = np.full(capacity, -1, dtype=np.int32)
    identity = np.arange(order, dtype=dtype)
    elements[0] = identity
    identity_key = identity.tobytes()
    index_by_bytes = {identity_key: 0}
    scratch = np.empty(order, dtype=dtype)
    count = 1
    cursor = 0
    multiplication_count = 0
    while cursor < count:
        current = elements[cursor]
        for generator_index, generator in enumerate(generators):
            np.take(current, generator, out=scratch)
            multiplication_count += 1
            key = scratch.tobytes()
            if key in index_by_bytes:
                continue
            if count == capacity:
                raise BurnsideResourceError(
                    f"generated group order exceeds the reserved limit {capacity:,}"
                )
            elements[count] = scratch
            parents[count] = cursor
            parent_generators[count] = generator_index
            index_by_bytes[key] = count
            count += 1
        cursor += 1
    return _EnumeratedGroup(
        elements=elements[:count],
        parents=parents[:count],
        parent_generators=parent_generators[:count],
        index_by_bytes=index_by_bytes,
        multiplication_count=multiplication_count,
    )


def _conjugacy_classes(
    group: _EnumeratedGroup,
    generators: tuple[np.ndarray, ...],
) -> tuple[tuple[int, int], ...]:
    group_order, root_order = group.elements.shape
    unassigned = np.ones(group_order, dtype=np.bool_)
    scratch = np.empty(root_order, dtype=group.elements.dtype)
    conjugate = np.empty(root_order, dtype=group.elements.dtype)
    inverse_generators = tuple(_inverse(generator) for generator in generators)
    classes: list[tuple[int, int]] = []
    for representative in range(group_order):
        if not unassigned[representative]:
            continue
        unassigned[representative] = False
        queue = [representative]
        cursor = 0
        while cursor < len(queue):
            element = group.elements[queue[cursor]]
            cursor += 1
            for generator, inverse in zip(generators, inverse_generators, strict=True):
                # generator ∘ element ∘ generator^-1
                np.take(element, inverse, out=scratch)
                np.take(generator, scratch, out=conjugate)
                index = group.index_by_bytes.get(conjugate.tobytes())
                if index is None:
                    raise AssertionError("conjugation escaped the enumerated group")
                if unassigned[index]:
                    unassigned[index] = False
                    queue.append(index)
        class_size = len(queue)
        if group_order % class_size:
            raise AssertionError("a conjugacy-class size does not divide the group order")
        classes.append((representative, class_size))
    if sum(size for _, size in classes) != group_order or np.any(unassigned):
        raise AssertionError("conjugacy classes do not partition the group")
    return tuple(classes)


def _edge_codes(level: LineGraphLevel) -> np.ndarray:
    graph = level.graph
    if graph.order and graph.order * graph.order > 1 << 64:
        raise BurnsideResourceError("packed edge codes would overflow uint64")
    endpoints = graph.endpoints
    codes = endpoints[:, 0].astype(np.uint64, copy=True)
    codes *= np.uint64(graph.order)
    codes += endpoints[:, 1].astype(np.uint64, copy=False)
    if len(codes) > 1 and np.any(codes[1:] <= codes[:-1]):
        raise AssertionError("indexed graph endpoints are not in packed-code order")
    return codes


def _lift_once(
    permutation: np.ndarray,
    level: LineGraphLevel,
    edge_codes: np.ndarray,
) -> np.ndarray:
    graph = level.graph
    if permutation.shape != (graph.order,):
        raise AssertionError("line-action lift received the wrong carrier")
    endpoints = graph.endpoints
    mapped = permutation[endpoints]
    mapped.sort(axis=1)
    mapped_codes = mapped[:, 0].astype(np.uint64, copy=True)
    mapped_codes *= np.uint64(graph.order)
    mapped_codes += mapped[:, 1].astype(np.uint64, copy=False)
    positions = np.searchsorted(edge_codes, mapped_codes)
    if np.any(positions == len(edge_codes)):
        raise BurnsideActionError("a root generator maps an edge outside the line tower")
    if not np.array_equal(edge_codes[positions], mapped_codes):
        raise BurnsideActionError("a root generator does not preserve a tower graph")
    child = positions.astype(_permutation_dtype(graph.edge_count), copy=False)
    child = np.array(child, order="C", copy=True)
    child.flags.writeable = False
    return child


def _lift_generators_by_depth(
    generators: tuple[np.ndarray, ...],
    tower: tuple[LineGraphLevel, ...],
) -> tuple[tuple[np.ndarray, ...], ...]:
    lifted = generators
    by_depth = [lifted]
    for level in tower:
        codes = _edge_codes(level)
        lifted = tuple(_lift_once(generator, level, codes) for generator in lifted)
        by_depth.append(lifted)
    return tuple(by_depth)


def _word_length(index: int, parents: np.ndarray) -> int:
    length = 0
    while index:
        index = int(parents[index])
        if index < 0:
            raise AssertionError("a nonidentity group word lost its BFS parent")
        length += 1
    return length


def _representative_fixed_points_by_depth(
    representative: int,
    *,
    parents: np.ndarray,
    parent_generators: np.ndarray,
    lifted_generators_by_depth: tuple[tuple[np.ndarray, ...], ...],
    carrier_orders: tuple[int, ...],
) -> tuple[int, tuple[int, ...]]:
    word: list[int] = []
    cursor = representative
    while cursor:
        generator_index = int(parent_generators[cursor])
        if generator_index < 0:
            raise AssertionError("a nonidentity group word lost its generator label")
        word.append(generator_index)
        cursor = int(parents[cursor])
    fixed_points: list[int] = []
    for carrier_order, lifted_generators in zip(
        carrier_orders,
        lifted_generators_by_depth,
        strict=True,
    ):
        dtype = _permutation_dtype(carrier_order)
        identity = np.arange(carrier_order, dtype=dtype)
        current = identity.copy()
        scratch = np.empty_like(current)
        for generator_index in reversed(word):
            np.take(current, lifted_generators[generator_index], out=scratch)
            current, scratch = scratch, current
        fixed_points.append(int(np.count_nonzero(current == identity)))
    return len(word), tuple(fixed_points)


def _direct_point_orbits(
    generators: tuple[np.ndarray, ...],
    *,
    target_order: int,
) -> int:
    """Count generator-orbits directly as an independent first-moment check."""

    if any(generator.shape != (target_order,) for generator in generators):
        raise AssertionError("a lifted generator has the wrong target carrier")
    visited = np.zeros(target_order, dtype=np.bool_)
    queue = np.empty(target_order, dtype=_permutation_dtype(target_order))
    orbit_count = 0
    for seed in range(target_order):
        if visited[seed]:
            continue
        orbit_count += 1
        visited[seed] = True
        queue[0] = seed
        read = 0
        write = 1
        while read < write:
            vertex = int(queue[read])
            read += 1
            for generator in generators:
                image = int(generator[vertex])
                if not visited[image]:
                    visited[image] = True
                    queue[write] = image
                    write += 1
    if not np.all(visited):
        raise AssertionError("direct point-orbit traversal missed a target vertex")
    return orbit_count


def _canonical_point_orbit_partition(
    generators: tuple[np.ndarray, ...],
    *,
    target_order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return least-representative-ordered orbit labels, reps, and sizes."""

    if any(generator.shape != (target_order,) for generator in generators):
        raise AssertionError("a lifted generator has the wrong target carrier")
    index_dtype = _permutation_dtype(target_order)
    labels = np.empty(target_order, dtype=index_dtype)
    visited = np.zeros(target_order, dtype=np.bool_)
    queue = np.empty(target_order, dtype=index_dtype)
    representatives: list[int] = []
    sizes: list[int] = []
    for seed in range(target_order):
        if visited[seed]:
            continue
        label = len(representatives)
        representatives.append(seed)
        visited[seed] = True
        labels[seed] = label
        queue[0] = seed
        read = 0
        write = 1
        while read < write:
            vertex = int(queue[read])
            read += 1
            for generator in generators:
                image = int(generator[vertex])
                if visited[image]:
                    continue
                visited[image] = True
                labels[image] = label
                queue[write] = image
                write += 1
        sizes.append(write)
    reps = np.asarray(representatives, dtype=index_dtype)
    orbit_sizes = np.asarray(sizes, dtype=np.uint64)
    if int(orbit_sizes.sum(dtype=np.uint64)) != target_order:
        raise AssertionError("point-orbit sizes do not cover the carrier")
    if target_order:
        if np.any(reps[1:] <= reps[:-1]) or not np.array_equal(
            labels[reps],
            np.arange(len(reps), dtype=index_dtype),
        ):
            raise AssertionError("point-orbit representatives are not canonical")
        observed_sizes = np.bincount(
            labels,
            minlength=len(reps),
        )
        if not np.array_equal(observed_sizes.astype(np.uint64, copy=False), orbit_sizes):
            raise AssertionError("point-orbit labels disagree with orbit sizes")
        for generator in generators:
            if not np.array_equal(labels[generator], labels):
                raise AssertionError("a generator crosses point-orbit labels")
    for array in (labels, reps, orbit_sizes):
        array.flags.writeable = False
    return labels, reps, orbit_sizes


def _update_array_digest(digest: object, array: np.ndarray) -> None:
    if not hasattr(digest, "update"):
        raise TypeError("digest does not provide update")
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(len(array.shape).to_bytes(2, "little"))
    for dimension in array.shape:
        digest.update(int(dimension).to_bytes(8, "little"))
    if array.nbytes:
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))


def _coordinate_sha256(
    tower: tuple[LineGraphLevel, ...],
    generators: tuple[np.ndarray, ...],
) -> str:
    digest = sha256(b"ilg-tower-line-action-burnside-coordinate-v1\0")
    for level in tower:
        digest.update(level.depth.to_bytes(4, "little"))
        digest.update(level.graph.order.to_bytes(8, "little"))
        _update_array_digest(digest, level.graph.endpoints)
    for generator in generators:
        _update_array_digest(digest, generator)
    return digest.hexdigest()


def _compact_graph_sha256(graph: CompactUpperGraph | None) -> str | None:
    if graph is None:
        return None
    digest = sha256(b"ilg-tower-compact-upper-graph-v1\0")
    digest.update(graph.order.to_bytes(8, "little"))
    _update_array_digest(digest, graph.row_offsets)
    _update_array_digest(digest, graph.upper_neighbors)
    return digest.hexdigest()


def _arrays_sha256(domain: bytes, *arrays: np.ndarray) -> str:
    digest = sha256(domain + b"\0")
    for array in arrays:
        _update_array_digest(digest, array)
    return digest.hexdigest()


def line_action_point_orbits(
    generators: Iterable[object],
    levels: Iterable[LineGraphLevel],
    *,
    target_graph: CompactUpperGraph | None = None,
    expected_group_order: int | None = None,
    action_depths: Iterable[int] = (),
    limits: BurnsideLimits | None = None,
) -> LineActionPointOrbits:
    """Return canonical target point orbits without enumerating the group.

    The target is the next line carrier after ``levels``.  Only normalized
    generator actions are lifted, so the cost is linear in the tower carriers
    and generator count.  ``expected_group_order`` is used solely for the
    shared conservative memory preflight; this routine does not verify group
    order.  Call :func:`line_action_burnside_moments` when that verification is
    required.

    ``action_depths`` selects carrier actions to retain in the result, where
    zero is the root and ``len(levels)`` is the target.  Retaining the
    predecessor action together with its edge endpoint table is enough to
    regenerate the target action exactly.
    """

    limits = limits or BurnsideLimits()
    tower = _validated_tower(levels, maximum_depth=limits.max_tower_depth)
    materialized_generators = _materialize_generators(
        generators,
        maximum=limits.max_generators,
    )
    preflight = preflight_line_action_burnside(
        materialized_generators,
        tower,
        target_graph=target_graph,
        expected_group_order=expected_group_order,
        limits=limits,
    )
    normalized = _normalize_generators(
        materialized_generators,
        root_order=tower[0].graph.order,
        limits=limits,
    )
    selected_depths: set[int] = set()
    for depth in action_depths:
        selected_depths.add(_require_int("action depth", depth))
    if selected_depths and max(selected_depths) > len(tower):
        raise ValueError(f"action depth must lie in range(0, {len(tower) + 1})")

    lifted_action_entries = len(normalized) * sum(preflight.carrier_orders)
    if lifted_action_entries > limits.max_lifted_action_entries:
        raise BurnsideResourceError(
            f"{lifted_action_entries:,} lifted action entries exceed the limit "
            f"{limits.max_lifted_action_entries:,}"
        )
    lifted_action_bytes = len(normalized) * sum(
        order * int(_permutation_dtype(order).itemsize) for order in preflight.carrier_orders
    )
    exported_action_bytes = len(normalized) * sum(
        preflight.carrier_orders[depth]
        * int(_permutation_dtype(preflight.carrier_orders[depth]).itemsize)
        for depth in selected_depths
    )
    target_index_bytes = int(_permutation_dtype(preflight.target_order).itemsize)
    # visited, queue, labels, worst-case representatives, uint64 sizes and
    # validation scratch (one gathered label vector plus one bincount).
    partition_workspace = preflight.target_order * (1 + 4 * target_index_bytes + 16)
    estimated_peak = max(
        preflight.estimated_peak_payload_bytes,
        preflight.input_payload_bytes
        + lifted_action_bytes
        + exported_action_bytes
        + partition_workspace,
    )
    if estimated_peak > limits.max_estimated_peak_payload_bytes:
        raise BurnsideResourceError(
            "estimated point-orbit payload "
            f"{estimated_peak:,} bytes exceeds the limit "
            f"{limits.max_estimated_peak_payload_bytes:,}"
        )

    lifted_by_depth = _lift_generators_by_depth(normalized, tower)
    labels, representatives, sizes = _canonical_point_orbit_partition(
        lifted_by_depth[-1],
        target_order=preflight.target_order,
    )
    action_records: list[LiftedGeneratorActions] = []
    for depth in sorted(selected_depths):
        carrier_order = preflight.carrier_orders[depth]
        actions_at_depth = lifted_by_depth[depth]
        if actions_at_depth:
            actions = np.stack(actions_at_depth)
        else:
            actions = np.empty(
                (0, carrier_order),
                dtype=_permutation_dtype(carrier_order),
            )
        actions.flags.writeable = False
        action_records.append(
            LiftedGeneratorActions(
                depth=depth,
                carrier_order=carrier_order,
                actions=actions,
                action_sha256=_arrays_sha256(
                    f"ilg-tower-line-action-generators-depth-{depth}-v1".encode(),
                    actions,
                ),
            )
        )
    partition_sha256 = _arrays_sha256(
        b"ilg-tower-line-action-point-orbits-v1",
        labels,
        representatives,
        sizes,
    )
    return LineActionPointOrbits(
        target_depth=len(tower),
        target_order=preflight.target_order,
        orbit_count=len(representatives),
        labels=labels,
        representatives=representatives,
        sizes=sizes,
        generator_actions=tuple(action_records),
        normalized_generators=len(normalized),
        lifted_action_entries=lifted_action_entries,
        estimated_peak_payload_bytes=estimated_peak,
        coordinate_sha256=_coordinate_sha256(tower, normalized),
        target_graph_sha256=_compact_graph_sha256(target_graph),
        partition_sha256=partition_sha256,
    )


def line_action_burnside_moments(
    generators: Iterable[object],
    levels: Iterable[LineGraphLevel],
    *,
    target_graph: CompactUpperGraph | None = None,
    expected_group_order: int | None = None,
    limits: BurnsideLimits | None = None,
) -> BurnsideMoments:
    """Return exact orbit counts on the next line carrier through degree three.

    ``levels`` must be the endpoint-native levels ``G, ..., L^(r-1)(G)``.
    The target carrier is their next line level ``L^r(G)``; only its vertices
    (the edges of the final supplied level) are needed.  A compact target may
    be supplied to bind an artifact to the materialized final graph, but its
    adjacency is not used by Burnside's lemma.

    The generators are closed under inverses and enumerated on the root only.
    After conjugacy classes are known, the large root group table is released.
    Each class representative is reconstructed on every tower carrier from
    its BFS generator word, so no table of ``|G| * |L^r(G)|`` images is
    allocated.  The resulting cross-carrier orbit matrix is exact but is not
    a Fourier product-work estimate.
    """

    limits = limits or BurnsideLimits()
    tower = _validated_tower(levels, maximum_depth=limits.max_tower_depth)
    materialized_generators = _materialize_generators(
        generators,
        maximum=limits.max_generators,
    )
    preflight = preflight_line_action_burnside(
        materialized_generators,
        tower,
        target_graph=target_graph,
        expected_group_order=expected_group_order,
        limits=limits,
    )
    normalized = _normalize_generators(
        materialized_generators,
        root_order=tower[0].graph.order,
        limits=limits,
    )
    group = _enumerate_group(
        normalized,
        order=tower[0].graph.order,
        capacity=preflight.reserved_group_order,
    )
    group_order = len(group.elements)
    if expected_group_order is not None and group_order != expected_group_order:
        raise BurnsideActionError(
            f"generated group order {group_order:,} does not match the expected "
            f"order {expected_group_order:,}"
        )
    classes = _conjugacy_classes(group, normalized)
    class_word_lengths = tuple(_word_length(rep, group.parents) for rep, _ in classes)
    lifted_action_entries = len(normalized) * sum(level.graph.edge_count for level in tower)
    lifted_action_entries += sum(preflight.carrier_orders) * sum(class_word_lengths)
    if lifted_action_entries > limits.max_lifted_action_entries:
        raise BurnsideResourceError(
            f"{lifted_action_entries:,} lifted action entries exceed the limit "
            f"{limits.max_lifted_action_entries:,}"
        )

    # Retain only the compact BFS words and class metadata before constructing
    # target-sized generator actions.  In a fresh worker this also releases
    # the Python byte-key table's high-water allocation back to the process.
    parents = np.array(group.parents, copy=True)
    parent_generators = np.array(group.parent_generators, copy=True)
    group_multiplications = group.multiplication_count
    del group
    gc.collect()

    lifted_generators_by_depth = _lift_generators_by_depth(normalized, tower)
    records: list[BurnsideClassRecord] = []
    distribution: Counter[int] = Counter()
    for (representative, class_size), expected_word_length in zip(
        classes,
        class_word_lengths,
        strict=True,
    ):
        word_length, fixed_points = _representative_fixed_points_by_depth(
            representative,
            parents=parents,
            parent_generators=parent_generators,
            lifted_generators_by_depth=lifted_generators_by_depth,
            carrier_orders=preflight.carrier_orders,
        )
        if word_length != expected_word_length:
            raise AssertionError("representative word length changed after group release")
        records.append(
            BurnsideClassRecord(
                class_size=class_size,
                representative_word_length=word_length,
                fixed_points_by_depth=fixed_points,
            )
        )
        distribution[fixed_points[-1]] += class_size

    if sum(distribution.values()) != group_order:
        raise AssertionError("fixed-count distribution does not cover the group")
    point_orbits_by_depth: list[int] = []
    for depth in range(len(preflight.carrier_orders)):
        numerator = sum(
            record.class_size * record.fixed_points_by_depth[depth] for record in records
        )
        quotient, remainder = divmod(numerator, group_order)
        if remainder:
            raise AssertionError("Burnside numerator is not divisible by the group order")
        point_orbits_by_depth.append(quotient)

    cross_rows: list[tuple[int, ...]] = []
    for left_depth in range(len(preflight.carrier_orders)):
        row: list[int] = []
        for right_depth in range(len(preflight.carrier_orders)):
            numerator = sum(
                record.class_size
                * record.fixed_points_by_depth[left_depth]
                * record.fixed_points_by_depth[right_depth]
                for record in records
            )
            quotient, remainder = divmod(numerator, group_order)
            if remainder:
                raise AssertionError(
                    "cross-carrier Burnside numerator is not divisible by the group order"
                )
            row.append(quotient)
        cross_rows.append(tuple(row))
    cross_orbits = tuple(cross_rows)

    triple_numerator = sum(multiplicity * fixed**3 for fixed, multiplicity in distribution.items())
    triple_orbits, triple_remainder = divmod(triple_numerator, group_order)
    if triple_remainder:
        raise AssertionError("arity-three Burnside numerator is not divisible by group order")
    direct_point_orbits_by_depth = tuple(
        _direct_point_orbits(generators_at_depth, target_order=carrier_order)
        for generators_at_depth, carrier_order in zip(
            lifted_generators_by_depth,
            preflight.carrier_orders,
            strict=True,
        )
    )
    if direct_point_orbits_by_depth != tuple(point_orbits_by_depth):
        raise AssertionError("direct generator orbits disagree with the first Burnside moments")
    if (
        cross_orbits[-1][-1]
        != sum(multiplicity * fixed**2 for fixed, multiplicity in distribution.items())
        // group_order
    ):
        raise AssertionError("target pair-orbit count changed across exact formulas")

    return BurnsideMoments(
        root_order=preflight.root_order,
        target_depth=preflight.target_depth,
        target_order=preflight.target_order,
        carrier_orders=preflight.carrier_orders,
        input_generators=len(materialized_generators),
        normalized_generators=len(normalized),
        group_order=group_order,
        conjugacy_classes=len(classes),
        point_orbits_by_depth=tuple(point_orbits_by_depth),
        direct_point_orbits_by_depth=direct_point_orbits_by_depth,
        point_orbits=point_orbits_by_depth[-1],
        direct_point_orbits=direct_point_orbits_by_depth[-1],
        pair_orbits=cross_orbits[-1][-1],
        triple_orbits=triple_orbits,
        cross_orbits=cross_orbits,
        fixed_count_distribution=tuple(sorted(distribution.items())),
        class_records=tuple(records),
        group_multiplications=group_multiplications,
        lifted_action_entries=lifted_action_entries,
        coordinate_sha256=_coordinate_sha256(tower, normalized),
        target_graph_sha256=_compact_graph_sha256(target_graph),
        preflight=preflight,
    )
