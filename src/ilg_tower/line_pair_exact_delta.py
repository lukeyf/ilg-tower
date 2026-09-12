"""Exact cross-mate cancellation through a sparse first-colour delta.

Let ``G_L = L(H_L)`` and ``G_R = L(H_R)`` have the same aligned vertex
coordinates.  Write ``A_L`` and ``A_R`` for their adjacency matrices and

``E = A_L - A_R``.

When the degrees agree pointwise, the first folklore-2-WL colours can differ
only in their atomic or common-neighbour coordinates.  Their complete support
is therefore

``supp(E) union supp(A_L E + E A_R)``,

because ``A_L**2 - A_R**2 = A_L E + E A_R``.  This module evaluates that
identity with sparse signed rows.  It does not use a hash and never treats an
empty coarsening as evidence.

For an aligned pair ``(e, f)``, a second-round message indexed by ``g`` can
differ only when the first-colour row of ``e`` or ``f`` differs at ``g``.
The small-graph oracle below cancels every other message literally.  If the
representative rows themselves have empty first-colour delta, the remaining
messages admit a stronger degree-baseline factorisation: every changed
first-colour entry is visited once globally, and only intersections with a
representative's radius-two deviation support need a row-specific correction.

The implementation is a bounded Python reference and pair-shaped preflight,
not a production native kernel.  Its numeric accounting intentionally excludes
Python ``dict``/``set`` object overhead; a production implementation should use
the reported CSR sizes and update counts.
"""

from __future__ import annotations

import hashlib
import struct
from collections import Counter
from collections.abc import Iterable, Sequence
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

FirstColor = tuple[int, int, int, int]
Message = tuple[FirstColor, FirstColor]
LiteralSecondSignature = tuple[
    FirstColor,
    tuple[tuple[Message, int], ...],
]

_LITERAL_KEY_MAGIC = 0x324B324C  # ASCII ``L2K2`` in little-endian storage.
_LITERAL_KEY_PREFIX = struct.Struct("<QI")


class ExactDeltaResourceError(RuntimeError):
    """An exact sparse-delta profile exceeds a declared hard cap."""


def _validate_first_color(color: FirstColor) -> None:
    if len(color) != 4:
        raise ValueError("a first colour must contain four coordinates")
    atomic, left_degree, right_degree, common = color
    if type(atomic) is not int or not 0 <= atomic <= ATOMIC_NONEDGE:
        raise ValueError("first-colour atomic coordinate lies outside [0,2]")
    for name, value in (
        ("left degree", left_degree),
        ("right degree", right_degree),
        ("common-neighbour count", common),
    ):
        if type(value) is not int or not 0 <= value <= UINT32_MAX:
            raise ValueError(f"first-colour {name} lies outside uint32")


def _append_uvarint(output: bytearray, value: int) -> None:
    if type(value) is not int or not 0 <= value <= np.iinfo(np.uint64).max:
        raise ValueError("literal-key unsigned integer lies outside uint64")
    while value >= 0x80:
        output.append((value & 0x7F) | 0x80)
        value >>= 7
    output.append(value)


def _read_uvarint(payload: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while offset < len(payload) and shift < 70:
        byte = payload[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            if value > np.iinfo(np.uint64).max or (shift and byte == 0):
                raise ValueError("literal key contains a noncanonical uint64 varint")
            return value, offset
        shift += 7
    raise ValueError("literal key contains a truncated or oversized uint64 varint")


def _append_first_color(output: bytearray, color: FirstColor) -> None:
    _validate_first_color(color)
    for coordinate in color:
        _append_uvarint(output, coordinate)


def _read_first_color(payload: bytes, offset: int) -> tuple[FirstColor, int]:
    coordinates: list[int] = []
    for _ in range(4):
        value, offset = _read_uvarint(payload, offset)
        if value > UINT32_MAX:
            raise ValueError("literal first-colour coordinate exceeds uint32")
        coordinates.append(value)
    color: FirstColor = tuple(coordinates)  # type: ignore[assignment]
    _validate_first_color(color)
    return color, offset


def encode_canonical_literal_second_key(
    signature: LiteralSecondSignature,
) -> bytes:
    """Encode a complete literal round-two signature collision-free.

    For a message ``(a,b)``, let

    ``pi(a,b) = (a, (nonedge, b.left_degree, b.right_degree, 0))``.

    The key stores ``pi(M)`` and the signed correction ``M-pi(M)`` for the
    literal message multiset ``M``.  This is a canonical bijective transform:
    ``M`` is recovered by adding the two stored counters.  On valid folklore
    2-WL signatures the projected second colour is determined by the old
    colour and ``a``, so the baseline needs only ``(a,count)`` records.

    The first uint64 is the complete byte length.  Both record counts are
    explicit and every integer has a minimal unsigned-LEB128 representation,
    so no valid key is a strict prefix of another valid key.  Colour
    coordinates retain their complete uint32 range and do not depend on a
    graph-specific palette or radix.
    """

    if not isinstance(signature, tuple) or len(signature) != 2:
        raise TypeError("signature must be an (old_colour, messages) tuple")
    old_color, message_records = signature
    _validate_first_color(old_color)
    baseline: Counter[FirstColor] = Counter()
    correction: Counter[Message] = Counter()
    message_mass = 0
    previous_message: Message | None = None
    for message, multiplicity in message_records:
        if (
            type(multiplicity) is not int
            or not 1 <= multiplicity <= np.iinfo(np.uint64).max
        ):
            raise ValueError("literal message multiplicities must be positive uint64")
        if previous_message is not None and message <= previous_message:
            raise ValueError("literal message records must be strictly increasing")
        previous_message = message
        first, second = message
        _validate_first_color(first)
        _validate_first_color(second)
        if (
            first[1] != second[2]
            or first[2] != old_color[2]
            or second[1] != old_color[1]
        ):
            raise ValueError("message degrees are inconsistent with the old colour")
        projected_second: FirstColor = (
            ATOMIC_NONEDGE,
            second[1],
            second[2],
            0,
        )
        baseline[first] += multiplicity
        correction[(first, second)] += multiplicity
        correction[(first, projected_second)] -= multiplicity
        message_mass += multiplicity

    if message_mass > np.iinfo(np.uint64).max:
        raise ValueError("literal message mass exceeds uint64")
    baseline_records = tuple(sorted(baseline.items()))
    correction_records = tuple(
        sorted((message, value) for message, value in correction.items() if value)
    )
    if any(
        abs(value) > np.iinfo(np.uint64).max
        for _, value in correction_records
    ):
        raise ValueError("a literal correction magnitude exceeds uint64")
    output = bytearray(_LITERAL_KEY_PREFIX.pack(0, _LITERAL_KEY_MAGIC))
    _append_first_color(output, old_color)
    _append_uvarint(output, len(baseline_records))
    _append_uvarint(output, len(correction_records))
    for first, multiplicity in baseline_records:
        _append_first_color(output, first)
        _append_uvarint(output, multiplicity)
    for (first, second), multiplicity in correction_records:
        _append_first_color(output, first)
        _append_first_color(output, second)
        output.append(1 if multiplicity > 0 else 0)
        _append_uvarint(output, abs(multiplicity))
    total_bytes = len(output)
    if total_bytes > np.iinfo(np.uint64).max:
        raise ValueError("canonical literal key exceeds uint64 byte length")
    struct.pack_into("<Q", output, 0, total_bytes)
    if len(output) != total_bytes:
        raise AssertionError("literal key encoder produced the wrong byte length")
    return bytes(output)


def decode_canonical_literal_second_key(payload: bytes) -> LiteralSecondSignature:
    """Invert :func:`encode_canonical_literal_second_key` exactly."""

    if not isinstance(payload, bytes) or len(payload) < _LITERAL_KEY_PREFIX.size:
        raise ValueError("literal key payload is truncated")
    total_bytes, magic = _LITERAL_KEY_PREFIX.unpack_from(payload)
    if total_bytes != len(payload):
        raise ValueError("literal key length prefix disagrees with payload")
    if magic != _LITERAL_KEY_MAGIC:
        raise ValueError("literal key has an unknown format marker")
    offset = _LITERAL_KEY_PREFIX.size
    old_color, offset = _read_first_color(payload, offset)
    baseline_count, offset = _read_uvarint(payload, offset)
    correction_count, offset = _read_uvarint(payload, offset)
    messages: Counter[Message] = Counter()
    previous_first: FirstColor | None = None
    baseline_mass = 0
    for _ in range(baseline_count):
        first, offset = _read_first_color(payload, offset)
        multiplicity, offset = _read_uvarint(payload, offset)
        if (previous_first is not None and first <= previous_first) or multiplicity == 0:
            raise ValueError("literal baseline records are not canonical")
        previous_first = first
        if first[2] != old_color[2]:
            raise ValueError("literal baseline target degree disagrees with old colour")
        projected_second: FirstColor = (
            ATOMIC_NONEDGE,
            old_color[1],
            first[1],
            0,
        )
        messages[(first, projected_second)] += multiplicity
        baseline_mass += multiplicity

    previous_message: Message | None = None
    correction_mass = 0
    for _ in range(correction_count):
        first, offset = _read_first_color(payload, offset)
        second, offset = _read_first_color(payload, offset)
        if offset >= len(payload):
            raise ValueError("literal correction sign is truncated")
        sign = payload[offset]
        offset += 1
        magnitude, offset = _read_uvarint(payload, offset)
        if sign not in (0, 1) or magnitude == 0:
            raise ValueError("literal correction records are not canonical")
        message = (first, second)
        if previous_message is not None and message <= previous_message:
            raise ValueError("literal correction records are not canonical")
        previous_message = message
        if (
            first[1] != second[2]
            or first[2] != old_color[2]
            or second[1] != old_color[1]
        ):
            raise ValueError("literal correction degrees are inconsistent")
        multiplicity = magnitude if sign else -magnitude
        messages[message] += multiplicity
        correction_mass += multiplicity
    if offset != len(payload) or correction_mass != 0:
        raise ValueError("literal correction does not preserve message mass")
    records = tuple(
        sorted((message, count) for message, count in messages.items() if count)
    )
    if any(count <= 0 for _, count in records) or sum(
        count for _, count in records
    ) != baseline_mass:
        raise ValueError("literal correction reconstructs a non-multiset")
    return old_color, records


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _endpoint_digest(graph: IndexedGraph) -> str:
    digest = hashlib.sha256(b"ilg-tower/aligned-line-endpoints/v1\0")
    digest.update(np.asarray([graph.order, graph.edge_count], dtype="<u8").tobytes())
    digest.update(np.asarray(graph.endpoints, dtype="<i8").tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ExactDeltaLimits:
    """Hard gates for the reference sparse product.

    ``max_numeric_payload_bytes`` applies to fixed-width arrays only.  Python
    container overhead is deliberately not represented as a safe RSS bound.
    """

    max_line_vertices: int = 500_000
    max_changed_endpoint_rows: int = 100_000
    max_adjacency_delta_directed_nnz: int = 10_000_000
    max_product_scalar_updates: int = 500_000_000
    max_first_color_delta_directed_nnz: int = 100_000_000
    max_factorized_second_delta_updates: int = 100_000_000
    max_factorized_correction_updates: int = 1_000_000
    max_numeric_payload_bytes: int = 512 * 1024**2

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _require_int(name, getattr(self, name), minimum=1)


@dataclass(frozen=True, slots=True)
class ExactDeltaProfile:
    """Exact sparsity and work inventory for one aligned pair of line graphs."""

    root_vertices: int
    line_vertices: int
    left_endpoint_sha256: str
    right_endpoint_sha256: str
    changed_endpoint_rows: int
    adjacency_delta_directed_nnz: int
    adjacency_delta_active_rows: int
    product_candidate_rows: int
    product_scalar_updates: int
    first_color_delta_directed_nnz: int
    first_color_delta_active_rows: int
    maximum_first_color_delta_row_nnz: int
    representative_rows: int
    representative_first_color_delta_nnz: int
    representative_deviation_entries: int
    maximum_representative_deviation: int
    representative_deviation_changed_rows: int
    representative_delta_cross_updates: int
    naive_second_delta_message_updates: int
    factorized_second_delta_message_updates: int
    input_endpoint_bytes: int
    incidence_payload_bytes: int
    adjacency_delta_csr_bytes: int
    first_color_delta_count_bytes: int
    projected_first_color_delta_csr_bytes: int
    estimated_profile_numeric_bytes: int
    estimated_retained_delta_numeric_bytes: int
    baseline_factorization_admissible: bool

    def to_dict(self) -> dict[str, int | str | bool]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class AlignedSecondSignatureDelta:
    """Literal left-minus-right delta for one aligned second-round state."""

    old_left: FirstColor
    old_right: FirstColor
    message_delta: tuple[tuple[Message, int], ...]
    inspected_middle_vertices: int

    @property
    def equal(self) -> bool:
        return self.old_left == self.old_right and not self.message_delta


@dataclass(frozen=True, slots=True)
class FactorizedSecondDeltaProfile:
    """Exact aligned-cancellation profile after degree-baseline reduction.

    ``aligned_literal_disagreements`` is a routing count, not a graph
    invariant.  A positive value only says that the chosen coordinate
    alignment does not cancel those states term by term; their complete
    literal keys must still be histogrammed canonically.  Zero disagreements,
    on the other hand, proves equality of the two literal histograms because
    every aligned state is then identical with the same row weight.
    """

    line_vertices: int
    representative_rows: int
    aligned_states_per_side: int
    first_color_delta_directed_nnz: int
    base_changed_targets: int
    base_equal_targets: int
    correction_states: int
    correction_updates: int
    aligned_literal_disagreements: int
    aligned_literal_equalities: int
    retained_reference_level_bytes: int
    atomic_peak_reference_disk_bytes: int
    exact_histogram_conclusion: str
    separates: bool

    def to_dict(self) -> dict[str, int | str | bool]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class FactorizedSecondDeltaRouting:
    """Exact compact routing output for collision-free histogram resolution."""

    profile: FactorizedSecondDeltaProfile
    base_changed_targets: tuple[int, ...]
    disagreement_references: np.ndarray
    corrected_exceptions: tuple[tuple[int, bool, bool], ...]

    def __post_init__(self) -> None:
        references = np.asarray(self.disagreement_references)
        if references.ndim != 1 or references.dtype != np.dtype("<u4"):
            raise ValueError("disagreement references must be little-endian uint32")
        if len(references) != self.profile.aligned_literal_disagreements:
            raise ValueError("disagreement reference count disagrees with profile")
        if references.size and np.any(references[1:] <= references[:-1]):
            raise ValueError("disagreement references must be strictly increasing")
        normalized = np.array(references, dtype="<u4", order="C", copy=True)
        normalized.flags.writeable = False
        object.__setattr__(self, "disagreement_references", normalized)


@dataclass(frozen=True, slots=True)
class AggregateMessageHistogramLimits:
    """Hard gates for the canonical aggregate round-two projection."""

    max_orbit_rows: int = 10_000
    max_outer_product_updates: int = 100_000_000
    max_live_delta_records: int = 5_000_000
    max_fixed_record_payload_bytes: int = 512 * 1024**2

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _require_int(name, getattr(self, name), minimum=1)


@dataclass(frozen=True, slots=True)
class AggregateMessageHistogramResult:
    """Exact left-minus-right aggregate of literal round-two messages.

    A nonempty ``delta`` is a canonical positive certificate: equal literal
    second-round signature histograms necessarily have equal aggregate message
    histograms.  An empty delta is only a miss for this projection.
    """

    line_vertices: int
    left_orbit_rows: int
    right_orbit_rows: int
    left_row_color_entries: int
    right_row_color_entries: int
    left_maximum_row_colors: int
    right_maximum_row_colors: int
    left_outer_product_updates: int
    right_outer_product_updates: int
    ordered_message_triples_per_side: int
    delta: tuple[tuple[Message, int], ...]
    fixed_record_payload_bytes: int

    @property
    def distinguished(self) -> bool:
        return bool(self.delta)

    @property
    def conclusion(self) -> str:
        return (
            "literal-c2-aggregate-message-histogram-distinguished"
            if self.distinguished
            else "aggregate-message-histogram-equal-inconclusive"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "line_vertices": self.line_vertices,
            "left_orbit_rows": self.left_orbit_rows,
            "right_orbit_rows": self.right_orbit_rows,
            "left_row_color_entries": self.left_row_color_entries,
            "right_row_color_entries": self.right_row_color_entries,
            "left_maximum_row_colors": self.left_maximum_row_colors,
            "right_maximum_row_colors": self.right_maximum_row_colors,
            "left_outer_product_updates": self.left_outer_product_updates,
            "right_outer_product_updates": self.right_outer_product_updates,
            "ordered_message_triples_per_side": self.ordered_message_triples_per_side,
            "delta_records": len(self.delta),
            "fixed_record_payload_bytes": self.fixed_record_payload_bytes,
            "distinguished": self.distinguished,
            "conclusion": self.conclusion,
            "first_delta": None if not self.delta else self.delta[0],
        }


class _LineIndex:
    """Endpoint-native adjacency and first-colour queries for ``L(H)``."""

    def __init__(self, root: IndexedGraph) -> None:
        self.root = root
        self.root_degrees = root.degrees.astype(np.int64, copy=False)
        endpoints = root.endpoints
        if root.edge_count:
            self.line_degrees = (
                self.root_degrees[endpoints[:, 0]]
                + self.root_degrees[endpoints[:, 1]]
                - 2
            ).astype(np.int64, copy=False)
        else:
            self.line_degrees = np.empty(0, dtype=np.int64)

        self.offsets = np.empty(root.order + 1, dtype=np.int64)
        self.offsets[0] = 0
        np.cumsum(self.root_degrees, out=self.offsets[1:])
        index_dtype = np.uint32 if root.edge_count <= UINT32_MAX else np.uint64
        edge_ids = np.repeat(np.arange(root.edge_count, dtype=index_dtype), 2)
        endpoint_order = np.argsort(endpoints.ravel(), kind="stable")
        self.incidence = np.asarray(edge_ids[endpoint_order], dtype=index_dtype)
        if root.order and root.order**2 > np.iinfo(np.uint64).max:
            raise ExactDeltaResourceError("root endpoint codes exceed uint64")
        endpoint_u64 = endpoints.astype(np.uint64, copy=False)
        self.edge_codes = (
            endpoint_u64[:, 0] * np.uint64(root.order) + endpoint_u64[:, 1]
            if root.edge_count
            else np.empty(0, dtype=np.uint64)
        )

    @property
    def payload_bytes(self) -> int:
        return int(
            self.root_degrees.nbytes
            + self.line_degrees.nbytes
            + self.offsets.nbytes
            + self.incidence.nbytes
            + self.edge_codes.nbytes
        )

    def incident(self, vertex: int) -> np.ndarray:
        return self.incidence[self.offsets[vertex] : self.offsets[vertex + 1]]

    def neighbors(self, edge: int) -> np.ndarray:
        left, right = (int(value) for value in self.root.endpoints[edge])
        values = np.concatenate((self.incident(left), self.incident(right)))
        # The two incidence rows overlap exactly in ``edge`` because H is
        # simple.  Removing it therefore also removes the only duplicate.
        return values[values != edge]

    def neighbor_set(self, edge: int) -> set[int]:
        return set(int(value) for value in self.neighbors(edge))

    def adjacent_in_root(self, left: int, right: int) -> bool:
        if left == right:
            return False
        minimum, maximum = sorted((left, right))
        code = np.uint64(minimum) * np.uint64(self.root.order) + np.uint64(maximum)
        position = int(np.searchsorted(self.edge_codes, code))
        return bool(position < len(self.edge_codes) and self.edge_codes[position] == code)

    def atomic(self, left: int, right: int) -> int:
        if left == right:
            return ATOMIC_DIAGONAL
        left_endpoints = self.root.endpoints[left]
        right_endpoints = self.root.endpoints[right]
        return (
            ATOMIC_EDGE
            if left_endpoints[0] in right_endpoints or left_endpoints[1] in right_endpoints
            else ATOMIC_NONEDGE
        )

    def common_neighbors(self, left: int, right: int) -> int:
        if left == right:
            return int(self.line_degrees[left])
        left_pair = tuple(int(value) for value in self.root.endpoints[left])
        right_pair = tuple(int(value) for value in self.root.endpoints[right])
        shared = set(left_pair).intersection(right_pair)
        if shared:
            center = shared.pop()
            left_leaf = left_pair[0] + left_pair[1] - center
            right_leaf = right_pair[0] + right_pair[1] - center
            return (
                int(self.root_degrees[center])
                - 2
                + int(self.adjacent_in_root(left_leaf, right_leaf))
            )
        return sum(
            self.adjacent_in_root(u, v) for u in left_pair for v in right_pair
        )

    def first_color(self, left: int, right: int) -> FirstColor:
        return (
            self.atomic(left, right),
            int(self.line_degrees[left]),
            int(self.line_degrees[right]),
            self.common_neighbors(left, right),
        )

    def radius_two(self, edge: int) -> np.ndarray:
        vertices = set(int(value) for value in self.root.endpoints[edge])
        for neighbor in self.neighbors(edge):
            vertices.update(int(value) for value in self.root.endpoints[int(neighbor)])
        pieces = [self.incident(vertex) for vertex in sorted(vertices)]
        if not pieces:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(pieces)).astype(np.int64, copy=False)


@dataclass(frozen=True, slots=True)
class _SignedCSR:
    offsets: np.ndarray
    targets: np.ndarray
    values: np.ndarray

    @property
    def directed_nnz(self) -> int:
        return len(self.targets)

    @property
    def payload_bytes(self) -> int:
        return int(self.offsets.nbytes + self.targets.nbytes + self.values.nbytes)

    def row(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        start = int(self.offsets[index])
        stop = int(self.offsets[index + 1])
        return self.targets[start:stop], self.values[start:stop]


def _validate_aligned(left: IndexedGraph, right: IndexedGraph) -> tuple[_LineIndex, _LineIndex]:
    if not isinstance(left, IndexedGraph) or not isinstance(right, IndexedGraph):
        raise TypeError("left and right must be IndexedGraph instances")
    if left.order != right.order or left.edge_count != right.edge_count:
        raise ValueError("aligned roots must have equal orders and edge counts")
    left_index = _LineIndex(left)
    right_index = _LineIndex(right)
    if not np.array_equal(left_index.root_degrees, right_index.root_degrees):
        raise ValueError("aligned roots must have pointwise-equal root degrees")
    if not np.array_equal(left_index.line_degrees, right_index.line_degrees):
        raise ValueError("aligned line vertices must have pointwise-equal degrees")
    return left_index, right_index


def _adjacency_delta(
    left: _LineIndex,
    right: _LineIndex,
    limits: ExactDeltaLimits,
) -> tuple[_SignedCSR, np.ndarray]:
    count = left.root.edge_count
    changed = np.any(left.root.endpoints != right.root.endpoints, axis=1)
    changed_rows = np.flatnonzero(changed)
    if len(changed_rows) > limits.max_changed_endpoint_rows:
        raise ExactDeltaResourceError(
            "changed endpoint rows exceed cap: "
            f"{len(changed_rows):,} > {limits.max_changed_endpoint_rows:,}"
        )

    rows: list[int] = []
    targets: list[int] = []
    values: list[int] = []
    for raw_row in changed_rows:
        row = int(raw_row)
        left_neighbors = left.neighbor_set(row)
        right_neighbors = right.neighbor_set(row)
        for target in left_neighbors ^ right_neighbors:
            # Every changed line adjacency has a changed endpoint row.  When
            # both endpoints changed, emit the unordered pair only once.
            if changed[target] and target < row:
                continue
            sign = 1 if target in left_neighbors else -1
            rows.extend((row, target))
            targets.extend((target, row))
            values.extend((sign, sign))
            if len(rows) > limits.max_adjacency_delta_directed_nnz:
                raise ExactDeltaResourceError(
                    "adjacency-delta directed nnz exceeds cap: "
                    f"> {limits.max_adjacency_delta_directed_nnz:,}"
                )

    index_dtype = np.uint32 if count <= UINT32_MAX else np.uint64
    row_array = np.asarray(rows, dtype=index_dtype)
    target_array = np.asarray(targets, dtype=index_dtype)
    value_array = np.asarray(values, dtype=np.int8)
    if len(row_array):
        order = np.lexsort((target_array, row_array))
        row_array = row_array[order]
        target_array = target_array[order]
        value_array = value_array[order]
        if len(row_array) > 1 and np.any(
            (row_array[1:] == row_array[:-1])
            & (target_array[1:] == target_array[:-1])
        ):
            raise AssertionError("adjacency delta contains a duplicate coordinate")
    offsets = np.empty(count + 1, dtype="<u8")
    offsets[0] = 0
    np.cumsum(
        np.bincount(row_array.astype(np.int64, copy=False), minlength=count),
        out=offsets[1:],
    )
    return (
        _SignedCSR(
            offsets=offsets,
            targets=np.asarray(target_array, dtype="<u4" if count <= UINT32_MAX else "<u8"),
            values=value_array,
        ),
        changed,
    )


def _add(accumulator: dict[int, int], target: int, value: int) -> None:
    updated = accumulator.get(target, 0) + value
    if updated:
        accumulator[target] = updated
    else:
        accumulator.pop(target, None)


def _first_color_delta_targets(
    left: _LineIndex,
    right: _LineIndex,
    adjacency_delta: _SignedCSR,
    row: int,
) -> tuple[int, ...]:
    """Return one exact row of ``supp(E) union supp(A_L E + E A_R)``."""

    square_delta: dict[int, int] = {}
    for middle_value in left.neighbors(row):
        middle = int(middle_value)
        targets, values = adjacency_delta.row(middle)
        for target_value, sign_value in zip(targets, values, strict=True):
            _add(square_delta, int(target_value), int(sign_value))

    changed_middle, changed_sign = adjacency_delta.row(row)
    for middle_value, sign_value in zip(changed_middle, changed_sign, strict=True):
        middle = int(middle_value)
        sign = int(sign_value)
        for target_value in right.neighbors(middle):
            _add(square_delta, int(target_value), sign)

    square_delta.update(
        (int(target), square_delta.get(int(target), 1)) for target in changed_middle
    )
    return tuple(sorted(square_delta))


def exact_first_color_delta_rows(
    left: IndexedGraph,
    right: IndexedGraph,
    rows: Iterable[int],
    *,
    limits: ExactDeltaLimits | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Materialize selected exact first-colour delta rows.

    This is intended for small-graph controls and selected production
    diagnostics.  The whole pair-shaped profile uses a count-only pass below.
    """

    limits = limits or ExactDeltaLimits()
    left_index, right_index = _validate_aligned(left, right)
    count = left.edge_count
    requested = tuple(rows)
    for row in requested:
        if type(row) is not int or not 0 <= row < count:
            raise ValueError("a requested row lies outside the line graph")
    adjacency_delta, _ = _adjacency_delta(left_index, right_index, limits)
    return tuple(
        _first_color_delta_targets(left_index, right_index, adjacency_delta, row)
        for row in requested
    )


def profile_exact_first_color_delta(
    left: IndexedGraph,
    right: IndexedGraph,
    *,
    representatives: Sequence[int] = (),
    limits: ExactDeltaLimits | None = None,
) -> ExactDeltaProfile:
    """Return an exact count-only sparse-delta profile.

    The scan visits only rows that can occur in ``A_L E + E A_R``.  It retains
    one uint32 delta count per row rather than the full first-colour CSR.
    """

    limits = limits or ExactDeltaLimits()
    if left.edge_count > limits.max_line_vertices:
        raise ExactDeltaResourceError(
            f"line vertices exceed cap: {left.edge_count:,} > {limits.max_line_vertices:,}"
        )
    left_index, right_index = _validate_aligned(left, right)
    count = left.edge_count
    requested = tuple(representatives)
    if len(set(requested)) != len(requested):
        raise ValueError("representatives must be unique")
    for representative in requested:
        if type(representative) is not int or not 0 <= representative < count:
            raise ValueError("a representative lies outside the line graph")

    adjacency_delta, changed = _adjacency_delta(left_index, right_index, limits)
    adjacency_row_nnz = np.diff(adjacency_delta.offsets).astype(np.uint64, copy=False)
    product_updates = int(
        np.dot(
            adjacency_row_nnz.astype(object),
            (left_index.line_degrees + right_index.line_degrees).astype(object),
        )
    )
    if product_updates > limits.max_product_scalar_updates:
        raise ExactDeltaResourceError(
            "sparse-product scalar updates exceed cap: "
            f"{product_updates:,} > {limits.max_product_scalar_updates:,}"
        )

    active = adjacency_row_nnz != 0
    active_root_vertices = np.zeros(left.order, dtype=bool)
    if np.any(active):
        active_root_vertices[left.endpoints[active].ravel()] = True
    candidate_mask = active.copy()
    if count:
        candidate_mask |= active_root_vertices[left.endpoints[:, 0]]
        candidate_mask |= active_root_vertices[left.endpoints[:, 1]]
    candidate_rows = np.flatnonzero(candidate_mask)

    delta_counts = np.zeros(count, dtype="<u4")
    total_delta = 0
    maximum_delta = 0
    active_delta_rows = 0
    for raw_row in candidate_rows:
        row = int(raw_row)
        row_nnz = len(
            _first_color_delta_targets(left_index, right_index, adjacency_delta, row)
        )
        total_delta += row_nnz
        if total_delta > limits.max_first_color_delta_directed_nnz:
            raise ExactDeltaResourceError(
                "first-colour delta directed nnz exceeds cap: "
                f"> {limits.max_first_color_delta_directed_nnz:,}"
            )
        delta_counts[row] = row_nnz
        maximum_delta = max(maximum_delta, row_nnz)
        active_delta_rows += int(row_nnz != 0)

    representative_delta = int(
        delta_counts[np.asarray(requested, dtype=np.int64)].sum(dtype=np.uint64)
    )
    deviation_entries = 0
    maximum_deviation = 0
    changed_deviation_rows = 0
    cross_updates = 0
    for representative in requested:
        support = left_index.radius_two(representative)
        deviation_entries += len(support)
        maximum_deviation = max(maximum_deviation, len(support))
        support_counts = delta_counts[support]
        changed_deviation_rows += int(np.count_nonzero(support_counts))
        cross_updates += int(support_counts.astype(np.uint64).sum(dtype=np.uint64))

    # For arbitrary representative rows, inspecting every union is bounded by
    # |V| sum_e |Delta(e)| + |R| sum_f |Delta(f)|.  Empty representative
    # delta rows collapse this to |R| * nnz(Delta).
    naive_second_updates = count * representative_delta + len(requested) * total_delta
    factorized_updates = total_delta + cross_updates

    input_bytes = int(left.endpoints.nbytes + right.endpoints.nbytes)
    incidence_bytes = int(left_index.payload_bytes + right_index.payload_bytes)
    delta_count_bytes = int(delta_counts.nbytes)
    index_bytes = 4 if count <= UINT32_MAX else 8
    projected_delta_csr = (count + 1) * 8 + total_delta * index_bytes
    profile_numeric = (
        input_bytes + incidence_bytes + adjacency_delta.payload_bytes + delta_count_bytes
    )
    retained_numeric = profile_numeric + projected_delta_csr
    if profile_numeric > limits.max_numeric_payload_bytes:
        raise ExactDeltaResourceError(
            "estimated profile numeric payload exceeds cap: "
            f"{profile_numeric:,} > {limits.max_numeric_payload_bytes:,}"
        )

    return ExactDeltaProfile(
        root_vertices=left.order,
        line_vertices=count,
        left_endpoint_sha256=_endpoint_digest(left),
        right_endpoint_sha256=_endpoint_digest(right),
        changed_endpoint_rows=int(np.count_nonzero(changed)),
        adjacency_delta_directed_nnz=adjacency_delta.directed_nnz,
        adjacency_delta_active_rows=int(np.count_nonzero(active)),
        product_candidate_rows=len(candidate_rows),
        product_scalar_updates=product_updates,
        first_color_delta_directed_nnz=total_delta,
        first_color_delta_active_rows=active_delta_rows,
        maximum_first_color_delta_row_nnz=maximum_delta,
        representative_rows=len(requested),
        representative_first_color_delta_nnz=representative_delta,
        representative_deviation_entries=deviation_entries,
        maximum_representative_deviation=maximum_deviation,
        representative_deviation_changed_rows=changed_deviation_rows,
        representative_delta_cross_updates=cross_updates,
        naive_second_delta_message_updates=naive_second_updates,
        factorized_second_delta_message_updates=factorized_updates,
        input_endpoint_bytes=input_bytes,
        incidence_payload_bytes=incidence_bytes,
        adjacency_delta_csr_bytes=adjacency_delta.payload_bytes,
        first_color_delta_count_bytes=delta_count_bytes,
        projected_first_color_delta_csr_bytes=projected_delta_csr,
        estimated_profile_numeric_bytes=profile_numeric,
        estimated_retained_delta_numeric_bytes=retained_numeric,
        baseline_factorization_admissible=representative_delta == 0,
    )


def _point_orbit_endpoint_digest(root: IndexedGraph) -> str:
    """Reproduce the public :class:`LinePointOrbits` endpoint binding."""

    digest = hashlib.sha256()
    digest.update(np.asarray([root.order, root.edge_count], dtype="<u8").tobytes())
    digest.update(np.asarray(root.endpoints, dtype="<i8").tobytes(order="C"))
    return digest.hexdigest()


def _validate_point_orbits(root: IndexedGraph, point_orbits: LinePointOrbits) -> None:
    if not isinstance(point_orbits, LinePointOrbits):
        raise TypeError("point_orbits must be a LinePointOrbits instance")
    if (
        point_orbits.root_order != root.order
        or point_orbits.line_order != root.edge_count
        or point_orbits.root_endpoints_sha256 != _point_orbit_endpoint_digest(root)
    ):
        raise ValueError("point_orbits were constructed for a different root graph")


def _row_first_color_histogram(
    index: _LineIndex,
    representative: int,
) -> tuple[tuple[FirstColor, int], ...]:
    """Build one literal first-colour row from its degree baseline."""

    representative_degree = int(index.line_degrees[representative])
    degree_values, degree_counts = np.unique(index.line_degrees, return_counts=True)
    histogram: Counter[FirstColor] = Counter(
        {
            (ATOMIC_NONEDGE, representative_degree, int(degree), 0): int(count)
            for degree, count in zip(degree_values, degree_counts, strict=True)
        }
    )
    for raw_target in index.radius_two(representative):
        target = int(raw_target)
        target_degree = int(index.line_degrees[target])
        baseline: FirstColor = (
            ATOMIC_NONEDGE,
            representative_degree,
            target_degree,
            0,
        )
        actual = index.first_color(representative, target)
        histogram[baseline] -= 1
        if histogram[baseline] == 0:
            del histogram[baseline]
        histogram[actual] += 1
    if sum(histogram.values()) != index.root.edge_count:
        raise AssertionError("first-colour row histogram has the wrong mass")
    if any(multiplicity <= 0 for multiplicity in histogram.values()):
        raise AssertionError("first-colour row histogram is not positive")
    return tuple(sorted(histogram.items()))


def _reverse_first_color(color: FirstColor) -> FirstColor:
    return color[0], color[2], color[1], color[3]


def _root_edges_present(
    index: _LineIndex,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    left_values = np.asarray(left, dtype=np.int64)
    right_values = np.asarray(right, dtype=np.int64)
    if left_values.shape != right_values.shape:
        raise ValueError("root-edge query arrays have different shapes")
    valid = left_values != right_values
    minimum = np.minimum(left_values, right_values).astype(np.uint64, copy=False)
    maximum = np.maximum(left_values, right_values).astype(np.uint64, copy=False)
    codes = minimum * np.uint64(index.root.order) + maximum
    positions = np.searchsorted(index.edge_codes, codes)
    result = np.zeros(left_values.shape, dtype=bool)
    inside = valid & (positions < len(index.edge_codes))
    if np.any(inside):
        result[inside] = index.edge_codes[positions[inside]] == codes[inside]
    return result


def _first_key_arrays(
    index: _LineIndex,
    left_vertices: np.ndarray,
    right_vertex: int,
    *,
    common_base: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``c1(left_vertices, right_vertex)`` without losing equality."""

    left_values = np.asarray(left_vertices, dtype=np.int64)
    pairs = index.root.endpoints[left_values]
    target_left, target_right = (
        int(value) for value in index.root.endpoints[right_vertex]
    )
    first = pairs[:, 0]
    second = pairs[:, 1]
    diagonal = left_values == right_vertex
    share_left = (first == target_left) | (second == target_left)
    share_right = (first == target_right) | (second == target_right)
    incident = (share_left | share_right) & ~diagonal

    atomic = np.full(len(left_values), ATOMIC_NONEDGE, dtype=np.int64)
    atomic[incident] = ATOMIC_EDGE
    atomic[diagonal] = ATOMIC_DIAGONAL
    common = np.zeros(len(left_values), dtype=np.int64)
    common[diagonal] = index.line_degrees[left_values[diagonal]]

    if np.any(incident):
        center = np.where(share_left[incident], target_left, target_right)
        incident_first = first[incident]
        incident_second = second[incident]
        left_leaf = np.where(incident_first == center, incident_second, incident_first)
        right_leaf = np.where(center == target_left, target_right, target_left)
        common[incident] = (
            index.root_degrees[center]
            - 2
            + _root_edges_present(index, left_leaf, right_leaf).astype(np.int64)
        )

    disjoint = ~(diagonal | incident)
    if np.any(disjoint):
        disjoint_first = first[disjoint]
        disjoint_second = second[disjoint]
        common[disjoint] = sum(
            _root_edges_present(index, left_part, right_part).astype(np.int64)
            for left_part, right_part in (
                (disjoint_first, np.full(np.count_nonzero(disjoint), target_left)),
                (disjoint_first, np.full(np.count_nonzero(disjoint), target_right)),
                (disjoint_second, np.full(np.count_nonzero(disjoint), target_left)),
                (disjoint_second, np.full(np.count_nonzero(disjoint), target_right)),
            )
        )

    degrees = index.line_degrees[left_values].astype(np.int64, copy=False)
    keys = ((degrees * 3 + atomic) * common_base + common).astype(np.uint64)
    return keys, degrees


def _factorized_second_signature_delta(
    left: IndexedGraph,
    right: IndexedGraph,
    left_orbits: LinePointOrbits,
    right_orbits: LinePointOrbits,
    *,
    limits: ExactDeltaLimits | None = None,
    collect_references: bool,
) -> tuple[
    FactorizedSecondDeltaProfile,
    tuple[int, ...],
    np.ndarray,
    tuple[tuple[int, bool, bool], ...],
]:
    """Count aligned literal second-signature disagreements exactly.

    This is the executable degree-baseline fallback.  It requires identical
    representative coordinates and orbit weights and proves that every such
    representative has an empty first-colour delta.  It then builds one
    signed degree-baseline message multiset per target and applies only the
    exact ``D_e`` intersections.

    A positive disagreement count is *not* a graph-level separation: complete
    literal keys may permute between aligned states.  The count only sizes the
    subsequent canonical histogram route.  Zero disagreements does prove
    literal histogram equality under the validated weighted alignment.
    """

    limits = limits or ExactDeltaLimits()
    _validate_point_orbits(left, left_orbits)
    _validate_point_orbits(right, right_orbits)
    if not np.array_equal(left_orbits.representatives, right_orbits.representatives):
        raise ValueError("factorized route requires identical representative coordinates")
    if not np.array_equal(left_orbits.sizes, right_orbits.sizes):
        raise ValueError("factorized route requires identical representative weights")
    left_index, right_index = _validate_aligned(left, right)
    count = left.edge_count
    representatives = tuple(int(value) for value in left_orbits.representatives)
    adjacency_delta, _ = _adjacency_delta(left_index, right_index, limits)

    adjacency_row_nnz = np.diff(adjacency_delta.offsets)
    active = adjacency_row_nnz != 0
    active_root_vertices = np.zeros(left.order, dtype=bool)
    if np.any(active):
        active_root_vertices[left.endpoints[active].ravel()] = True
    candidate_mask = active.copy()
    if count:
        candidate_mask |= active_root_vertices[left.endpoints[:, 0]]
        candidate_mask |= active_root_vertices[left.endpoints[:, 1]]
    candidate_rows = np.flatnonzero(candidate_mask)

    delta_counts = np.zeros(count, dtype="<u4")
    total_delta = 0
    for raw_row in candidate_rows:
        row = int(raw_row)
        row_nnz = len(
            _first_color_delta_targets(left_index, right_index, adjacency_delta, row)
        )
        delta_counts[row] = row_nnz
        total_delta += row_nnz
        if total_delta > limits.max_first_color_delta_directed_nnz:
            raise ExactDeltaResourceError("first-colour delta exceeds factorized-route cap")
    if np.any(delta_counts[np.asarray(representatives, dtype=np.int64)]):
        raise ExactDeltaResourceError(
            "a representative first-colour delta is nonempty; baseline factorization refused"
        )

    owners: dict[int, tuple[int, ...]] = {}
    mutable_owners: dict[int, list[int]] = {}
    correction_updates = 0
    for orbit, representative in enumerate(representatives):
        representative_degree = int(left_index.line_degrees[representative])
        support = left_index.radius_two(representative)
        for raw_middle in support[delta_counts[support] != 0]:
            middle = int(raw_middle)
            middle_degree = int(left_index.line_degrees[middle])
            baseline = (
                ATOMIC_NONEDGE,
                representative_degree,
                middle_degree,
                0,
            )
            actual = left_index.first_color(representative, middle)
            if actual == baseline:
                continue
            if actual != right_index.first_color(representative, middle):
                raise AssertionError("validated representative delta changed during correction")
            mutable_owners.setdefault(middle, []).append(orbit)
            correction_updates += int(delta_counts[middle])
    owners = {middle: tuple(rows) for middle, rows in mutable_owners.items()}
    if correction_updates > limits.max_factorized_correction_updates:
        raise ExactDeltaResourceError(
            "factorized correction updates exceed cap: "
            f"{correction_updates:,} > {limits.max_factorized_correction_updates:,}"
        )
    if total_delta + correction_updates > limits.max_factorized_second_delta_updates:
        raise ExactDeltaResourceError("factorized second-delta updates exceed cap")

    owner_mask = np.zeros(count, dtype=bool)
    if owners:
        owner_mask[np.fromiter(owners, dtype=np.int64)] = True
    common_base = int(left_index.line_degrees.max(initial=0)) + 1
    tag_block = 1 + 3 * common_base
    second_space = common_base * tag_block
    base_changed_targets = 0
    base_changed_target_ids: list[int] = []
    correction_states = 0
    disagreements = 0
    disagreement_references: list[int] = []
    corrected_exceptions: list[tuple[int, bool, bool]] = []

    for raw_target in candidate_rows:
        target = int(raw_target)
        support = np.asarray(
            _first_color_delta_targets(left_index, right_index, adjacency_delta, target),
            dtype=np.int64,
        )
        if not len(support):
            continue
        left_first, degrees = _first_key_arrays(
            left_index, support, target, common_base=common_base
        )
        right_first, right_degrees = _first_key_arrays(
            right_index, support, target, common_base=common_base
        )
        if not np.array_equal(degrees, right_degrees):
            raise AssertionError("pointwise-equal line degrees changed during routing")
        baseline_tags = degrees.astype(np.uint64) * np.uint64(tag_block)
        left_messages = left_first * np.uint64(second_space) + baseline_tags
        right_messages = right_first * np.uint64(second_space) + baseline_tags
        base_nonzero = not np.array_equal(np.sort(left_messages), np.sort(right_messages))
        base_changed_targets += int(base_nonzero)
        if base_nonzero:
            base_changed_target_ids.append(target)
        disagreements += len(representatives) * int(base_nonzero)
        target_status = (
            np.full(len(representatives), base_nonzero, dtype=bool)
            if collect_references
            else None
        )

        relevant = support[owner_mask[support]]
        if not len(relevant):
            if target_status is not None:
                for raw_orbit in np.flatnonzero(target_status):
                    disagreement_references.append(int(raw_orbit) * count + target)
            continue
        by_orbit: dict[int, list[int]] = {}
        for raw_middle in relevant:
            middle = int(raw_middle)
            for orbit in owners[middle]:
                by_orbit.setdefault(orbit, []).append(middle)
        correction_states += len(by_orbit)

        base_counter: Counter[int] = Counter(int(value) for value in left_messages)
        base_counter.subtract(int(value) for value in right_messages)
        for orbit, middles in by_orbit.items():
            counter = base_counter.copy()
            representative = representatives[orbit]
            for middle in middles:
                left_color = left_index.first_color(middle, target)
                right_color = right_index.first_color(middle, target)
                middle_degree = int(left_index.line_degrees[middle])
                left_first_key = (
                    (middle_degree * 3 + left_color[0]) * common_base + left_color[3]
                )
                right_first_key = (
                    (middle_degree * 3 + right_color[0]) * common_base + right_color[3]
                )
                baseline_tag = middle_degree * tag_block
                actual = left_index.first_color(representative, middle)
                if actual != right_index.first_color(representative, middle):
                    raise AssertionError("representative correction is not shared")
                actual_tag = (
                    middle_degree * tag_block
                    + 1
                    + actual[0] * common_base
                    + actual[3]
                )
                baseline_left = left_first_key * second_space + baseline_tag
                baseline_right = right_first_key * second_space + baseline_tag
                actual_left = left_first_key * second_space + actual_tag
                actual_right = right_first_key * second_space + actual_tag
                counter[baseline_left] -= 1
                counter[baseline_right] += 1
                counter[actual_left] += 1
                counter[actual_right] -= 1
            final_nonzero = any(value for value in counter.values())
            disagreements += int(final_nonzero) - int(base_nonzero)
            if target_status is not None:
                target_status[orbit] = final_nonzero
                if final_nonzero != base_nonzero:
                    corrected_exceptions.append(
                        (orbit * count + target, base_nonzero, final_nonzero)
                    )

        if target_status is not None:
            for raw_orbit in np.flatnonzero(target_status):
                disagreement_references.append(int(raw_orbit) * count + target)

    aligned_states = count * len(representatives)
    if not 0 <= disagreements <= aligned_states:
        raise AssertionError("factorized disagreement count lies outside state range")
    retained = 2 * disagreements * 4
    conclusion = (
        "literal-c2-histogram-equal-via-weighted-alignment"
        if disagreements == 0
        else "aligned-literal-disagreements-require-canonical-routing"
    )
    profile = FactorizedSecondDeltaProfile(
        line_vertices=count,
        representative_rows=len(representatives),
        aligned_states_per_side=aligned_states,
        first_color_delta_directed_nnz=total_delta,
        base_changed_targets=base_changed_targets,
        base_equal_targets=count - base_changed_targets,
        correction_states=correction_states,
        correction_updates=correction_updates,
        aligned_literal_disagreements=disagreements,
        aligned_literal_equalities=aligned_states - disagreements,
        retained_reference_level_bytes=retained,
        atomic_peak_reference_disk_bytes=2 * retained,
        exact_histogram_conclusion=conclusion,
        separates=False,
    )
    references = np.asarray(sorted(disagreement_references), dtype="<u4")
    return (
        profile,
        tuple(base_changed_target_ids),
        references,
        tuple(sorted(corrected_exceptions)),
    )


def profile_factorized_second_signature_delta(
    left: IndexedGraph,
    right: IndexedGraph,
    left_orbits: LinePointOrbits,
    right_orbits: LinePointOrbits,
    *,
    limits: ExactDeltaLimits | None = None,
) -> FactorizedSecondDeltaProfile:
    """Return the exact count-only factorized routing profile."""

    return _factorized_second_signature_delta(
        left,
        right,
        left_orbits,
        right_orbits,
        limits=limits,
        collect_references=False,
    )[0]


def route_factorized_second_signature_delta(
    left: IndexedGraph,
    right: IndexedGraph,
    left_orbits: LinePointOrbits,
    right_orbits: LinePointOrbits,
    *,
    limits: ExactDeltaLimits | None = None,
) -> FactorizedSecondDeltaRouting:
    """Return every noncancelling state for canonical exact-key routing."""

    profile, targets, references, exceptions = _factorized_second_signature_delta(
        left,
        right,
        left_orbits,
        right_orbits,
        limits=limits,
        collect_references=True,
    )
    return FactorizedSecondDeltaRouting(
        profile=profile,
        base_changed_targets=targets,
        disagreement_references=references,
        corrected_exceptions=exceptions,
    )


def aggregate_round2_message_histogram_delta(
    left: IndexedGraph,
    right: IndexedGraph,
    left_orbits: LinePointOrbits,
    right_orbits: LinePointOrbits,
    *,
    limits: AggregateMessageHistogramLimits | None = None,
) -> AggregateMessageHistogramResult:
    """Compare a canonical exact projection of the second-round histogram.

    For a line graph ``G`` with literal first colour ``c1``, define

    ``R_z[a] = |{y : c1(z,y)=a}|`` and
    ``C_z[b] = |{x : c1(x,z)=b}|``.

    The returned sparse delta is left minus right for

    ``H_G[a,b] = sum_z R_z[a] C_z[b]``.

    This is exactly the aggregate multiplicity of message ``(a,b)`` across
    all literal second-round signatures.  Consequently a nonzero delta proves
    that the complete signature histograms differ.  Equality remains
    inconclusive because state boundaries have been forgotten.
    """

    limits = limits or AggregateMessageHistogramLimits()
    if not isinstance(left, IndexedGraph) or not isinstance(right, IndexedGraph):
        raise TypeError("left and right must be IndexedGraph instances")
    if left.edge_count != right.edge_count:
        # Different state counts already distinguish the graphs, but this
        # helper intentionally has one fixed descriptor and refuses to mix it.
        raise ValueError("line graphs must have equal orders for comparison")
    _validate_point_orbits(left, left_orbits)
    _validate_point_orbits(right, right_orbits)
    if left_orbits.orbit_count > limits.max_orbit_rows:
        raise ExactDeltaResourceError("left orbit rows exceed aggregate-message cap")
    if right_orbits.orbit_count > limits.max_orbit_rows:
        raise ExactDeltaResourceError("right orbit rows exceed aggregate-message cap")

    delta: Counter[Message] = Counter()
    side_statistics: list[tuple[int, int, int]] = []
    for sign, root, point_orbits in (
        (1, left, left_orbits),
        (-1, right, right_orbits),
    ):
        index = _LineIndex(root)
        row_color_entries = 0
        maximum_row_colors = 0
        outer_updates = 0
        for raw_representative, raw_weight in zip(
            point_orbits.representatives,
            point_orbits.sizes,
            strict=True,
        ):
            representative = int(raw_representative)
            weight = int(raw_weight)
            row = _row_first_color_histogram(index, representative)
            column = tuple((_reverse_first_color(color), count) for color, count in row)
            row_color_entries += len(row)
            maximum_row_colors = max(maximum_row_colors, len(row))
            outer_updates += len(row) * len(column)
            if outer_updates > limits.max_outer_product_updates:
                raise ExactDeltaResourceError(
                    "aggregate-message outer-product updates exceed cap: "
                    f"> {limits.max_outer_product_updates:,}"
                )
            for left_color, left_count in row:
                left_factor = sign * weight * left_count
                for right_color, right_count in column:
                    key = (left_color, right_color)
                    updated = delta.get(key, 0) + left_factor * right_count
                    if updated:
                        delta[key] = updated
                    else:
                        delta.pop(key, None)
            if len(delta) > limits.max_live_delta_records:
                raise ExactDeltaResourceError(
                    "live aggregate-message delta records exceed cap: "
                    f"{len(delta):,} > {limits.max_live_delta_records:,}"
                )
        side_statistics.append((row_color_entries, maximum_row_colors, outer_updates))

    # Each of |V| middle vertices contributes |V|^2 messages.  The signed
    # delta must therefore have zero total mass even when it is nonempty.
    if sum(delta.values()) != 0:
        raise AssertionError("aggregate-message delta has nonzero total mass")
    records = tuple(sorted(delta.items()))
    # A portable fixed record uses eight uint32 colour coordinates and one
    # signed int64 multiplicity.  Python object overhead is not represented.
    fixed_payload = len(records) * (8 * 4 + 8)
    if fixed_payload > limits.max_fixed_record_payload_bytes:
        raise ExactDeltaResourceError(
            "aggregate-message fixed record payload exceeds cap: "
            f"{fixed_payload:,} > {limits.max_fixed_record_payload_bytes:,}"
        )
    left_stats, right_stats = side_statistics
    line_vertices = left.edge_count
    return AggregateMessageHistogramResult(
        line_vertices=line_vertices,
        left_orbit_rows=left_orbits.orbit_count,
        right_orbit_rows=right_orbits.orbit_count,
        left_row_color_entries=left_stats[0],
        right_row_color_entries=right_stats[0],
        left_maximum_row_colors=left_stats[1],
        right_maximum_row_colors=right_stats[1],
        left_outer_product_updates=left_stats[2],
        right_outer_product_updates=right_stats[2],
        ordered_message_triples_per_side=line_vertices**3,
        delta=records,
        fixed_record_payload_bytes=fixed_payload,
    )


def _counter_records(counter: Counter[Message]) -> tuple[tuple[Message, int], ...]:
    return tuple(sorted((key, value) for key, value in counter.items() if value))


def aligned_second_signature_delta(
    left: IndexedGraph,
    right: IndexedGraph,
    representative: int,
    target: int,
) -> AlignedSecondSignatureDelta:
    """Compare one aligned second-round signature by literal cancellation.

    Only middle vertices in ``Delta(representative) union Delta(target)`` are
    inspected.  This scalar implementation deliberately recomputes the
    first-colour support and is intended as a correctness oracle.
    """

    left_index, right_index = _validate_aligned(left, right)
    count = left.edge_count
    for name, value in (("representative", representative), ("target", target)):
        if type(value) is not int or not 0 <= value < count:
            raise ValueError(f"{name} lies outside the line graph")

    changed_middle = []
    for middle in range(count):
        if (
            left_index.first_color(representative, middle)
            != right_index.first_color(representative, middle)
            or left_index.first_color(middle, target)
            != right_index.first_color(middle, target)
        ):
            changed_middle.append(middle)

    delta: Counter[Message] = Counter()
    for middle in changed_middle:
        left_message = (
            left_index.first_color(middle, target),
            left_index.first_color(representative, middle),
        )
        right_message = (
            right_index.first_color(middle, target),
            right_index.first_color(representative, middle),
        )
        delta[left_message] += 1
        delta[right_message] -= 1
    return AlignedSecondSignatureDelta(
        old_left=left_index.first_color(representative, target),
        old_right=right_index.first_color(representative, target),
        message_delta=_counter_records(delta),
        inspected_middle_vertices=len(changed_middle),
    )


def factorized_second_signature_delta(
    left: IndexedGraph,
    right: IndexedGraph,
    representative: int,
    target: int,
) -> AlignedSecondSignatureDelta:
    """Apply the degree-baseline factorisation for one scalar control.

    The representative's complete first-colour row must agree between mates.
    The result is literal and must match :func:`aligned_second_signature_delta`.
    """

    left_index, right_index = _validate_aligned(left, right)
    count = left.edge_count
    for name, value in (("representative", representative), ("target", target)):
        if type(value) is not int or not 0 <= value < count:
            raise ValueError(f"{name} lies outside the line graph")
    for middle in range(count):
        if left_index.first_color(representative, middle) != right_index.first_color(
            representative, middle
        ):
            raise ValueError("representative first-colour delta is not empty")

    representative_degree = int(left_index.line_degrees[representative])
    delta: Counter[Message] = Counter()
    inspected = 0
    for middle in range(count):
        left_changed = left_index.first_color(middle, target)
        right_changed = right_index.first_color(middle, target)
        if left_changed == right_changed:
            continue
        inspected += 1
        middle_degree = int(left_index.line_degrees[middle])
        baseline: FirstColor = (
            ATOMIC_NONEDGE,
            representative_degree,
            middle_degree,
            0,
        )
        # Global degree-baseline delta.
        delta[(left_changed, baseline)] += 1
        delta[(right_changed, baseline)] -= 1

        actual = left_index.first_color(representative, middle)
        if actual != baseline:
            # Replace, rather than append to, the shared baseline term.
            delta[(left_changed, baseline)] -= 1
            delta[(right_changed, baseline)] += 1
            delta[(left_changed, actual)] += 1
            delta[(right_changed, actual)] -= 1

    return AlignedSecondSignatureDelta(
        old_left=left_index.first_color(representative, target),
        old_right=right_index.first_color(representative, target),
        message_delta=_counter_records(delta),
        inspected_middle_vertices=inspected,
    )


__all__ = [
    "AggregateMessageHistogramLimits",
    "AggregateMessageHistogramResult",
    "AlignedSecondSignatureDelta",
    "ExactDeltaLimits",
    "ExactDeltaProfile",
    "ExactDeltaResourceError",
    "FactorizedSecondDeltaProfile",
    "FactorizedSecondDeltaRouting",
    "aligned_second_signature_delta",
    "aggregate_round2_message_histogram_delta",
    "decode_canonical_literal_second_key",
    "encode_canonical_literal_second_key",
    "exact_first_color_delta_rows",
    "factorized_second_signature_delta",
    "profile_exact_first_color_delta",
    "profile_factorized_second_signature_delta",
    "route_factorized_second_signature_delta",
]
