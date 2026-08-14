"""Exact first pair-refinement histograms on an implicit line graph.

For ``G = L(H)``, the first folklore-2-WL signature of an ordered pair
``(e, f)`` is determined by

``(atomic(e, f), degree_G(e), degree_G(f), |N_G(e) intersect N_G(f)|)``.

This module computes the histogram of those signatures without constructing
the quadratic pair-state matrix.  Two exact routes are available:

* an orbit-weighted route evaluates one row per point orbit of ``G``; and
* a symmetry-free route externally radix-partitions the only potentially
  large relation, namely disjoint pairs of edges of ``H`` joined by one or
  more cross edges.

Both routes emit the same lexicographically sorted, little-endian uint64
artifact.  Resource limits are checked against conservative upper bounds
before external work starts; temporary external-sort storage is private and
is removed on success or failure.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .graphs import IndexedGraph

ATOMIC_DIAGONAL = 0
ATOMIC_EDGE = 1
ATOMIC_NONEDGE = 2

UINT32_MAX = int(np.iinfo(np.uint32).max)
UINT64_MAX = int(np.iinfo(np.uint64).max)
INT64_MAX = int(np.iinfo(np.int64).max)
HISTOGRAM_COLUMN_COUNT = 5
HISTOGRAM_COLUMNS = (
    "atomic",
    "left_degree",
    "right_degree",
    "common_neighbors",
    "multiplicity",
)

PairRoundRoute = Literal["external", "orbits"]


class LinePairRoundResourceError(RuntimeError):
    """The requested exact first-round screen exceeds a hard resource cap."""


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _readonly_u64_matrix(values: object) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind not in {"i", "u"}:
        raise ValueError("histogram records must have integer dtype")
    if raw.dtype.kind == "i" and raw.size and int(raw.min()) < 0:
        raise ValueError("histogram records must be nonnegative")
    array = raw.astype("<u8", copy=False)
    if array.size == 0:
        array = np.empty((0, HISTOGRAM_COLUMN_COUNT), dtype="<u8")
    if array.ndim != 2 or array.shape[1] != HISTOGRAM_COLUMN_COUNT:
        raise ValueError("histogram records must have shape (record_count, 5)")
    array = np.array(array, dtype="<u8", order="C", copy=True)
    if len(array) > 1:
        signature = array[:, :4]
        order = np.lexsort(tuple(signature[:, column] for column in range(3, -1, -1)))
        if not np.array_equal(order, np.arange(len(array))):
            raise ValueError("histogram signatures must be lexicographically sorted")
        if np.any(np.all(signature[1:] == signature[:-1], axis=1)):
            raise ValueError("histogram signatures must be unique")
    if np.any(array[:, 4] == 0):
        raise ValueError("histogram multiplicities must be positive")
    if np.any(array[:, 0] > ATOMIC_NONEDGE):
        raise ValueError("atomic values must be diagonal, edge, or nonedge")
    array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True)
class LinePairRoundLimits:
    """Hard memory and disk limits for an exact implicit-line first round.

    Budgets are payload bounds rather than observations of process RSS.  The
    implementation derives sort and update chunk sizes from ``memory_bytes``.
    ``radix_bits`` controls the maximum number of deterministic child files in
    one external partition pass.
    """

    memory_bytes: int = 512 * 1024 * 1024
    disk_bytes: int = 64 * 1024 * 1024 * 1024
    radix_bits: int = 8
    sort_chunk_records: int | None = None
    update_chunk_records: int = 262_144
    event_buffer_records: int = 262_144
    max_orbit_row_evaluations: int = 2_000_000_000

    def __post_init__(self) -> None:
        _require_int("memory_bytes", self.memory_bytes, minimum=1)
        _require_int("disk_bytes", self.disk_bytes)
        _require_int("radix_bits", self.radix_bits, minimum=1)
        if self.radix_bits > 8:
            raise ValueError("radix_bits must be <= 8")
        if self.sort_chunk_records is not None:
            _require_int("sort_chunk_records", self.sort_chunk_records, minimum=1)
        _require_int("update_chunk_records", self.update_chunk_records, minimum=1)
        _require_int("event_buffer_records", self.event_buffer_records, minimum=1)
        _require_int(
            "max_orbit_row_evaluations",
            self.max_orbit_row_evaluations,
            minimum=1,
        )


@dataclass(frozen=True, slots=True)
class LinePointOrbits:
    """A point-orbit partition of ``L(H)`` bound to one endpoint table.

    Construct instances with :func:`line_point_orbits_from_automorphisms`.
    That constructor validates automorphisms of ``H``, lifts them to its edge
    set, and computes subgroup orbits.  A subgroup is sufficient: smaller
    orbits only perform less compression and cannot change the histogram.
    """

    root_order: int
    line_order: int
    root_endpoints_sha256: str
    labels: np.ndarray
    representatives: np.ndarray
    sizes: np.ndarray

    def __post_init__(self) -> None:
        _require_int("root_order", self.root_order)
        _require_int("line_order", self.line_order)
        if len(self.root_endpoints_sha256) != 64:
            raise ValueError("root_endpoints_sha256 must be a SHA-256 hex digest")
        try:
            bytes.fromhex(self.root_endpoints_sha256)
        except ValueError as error:
            raise ValueError("root_endpoints_sha256 must be hexadecimal") from error

        labels = np.asarray(self.labels)
        representatives = np.asarray(self.representatives)
        sizes = np.asarray(self.sizes)
        for name, array in (
            ("labels", labels),
            ("representatives", representatives),
            ("sizes", sizes),
        ):
            if array.ndim != 1 or array.dtype.kind not in {"i", "u"}:
                raise ValueError(f"{name} must be a one-dimensional integer array")
            if array.dtype.kind == "i" and array.size and int(array.min()) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if len(labels) != self.line_order:
            raise ValueError("one orbit label is required per line-graph vertex")
        if len(representatives) != len(sizes):
            raise ValueError("representatives and sizes must have equal length")
        orbit_count = len(representatives)
        if labels.size and (orbit_count == 0 or int(labels.max()) >= orbit_count):
            raise ValueError("orbit labels must lie in range(orbit_count)")
        if orbit_count and not np.array_equal(np.unique(labels), np.arange(orbit_count)):
            raise ValueError("orbit labels must be contiguous from zero")
        if np.any(sizes == 0):
            raise ValueError("orbit sizes must be positive")
        if int(sizes.astype(object).sum()) != self.line_order:
            raise ValueError("orbit sizes must sum to line_order")
        if orbit_count:
            if np.any(representatives >= self.line_order):
                raise ValueError("an orbit representative lies outside range(line_order)")
            if not np.array_equal(labels[representatives.astype(np.int64)], np.arange(orbit_count)):
                raise ValueError("each representative must belong to its indexed orbit")
            if not np.array_equal(
                np.bincount(labels.astype(np.int64), minlength=orbit_count),
                sizes.astype(np.int64),
            ):
                raise ValueError("orbit sizes disagree with labels")

        normalized: list[np.ndarray] = []
        index_dtype = "<u4" if self.line_order <= UINT32_MAX else "<u8"
        for array in (labels, representatives, sizes):
            value = np.array(array, dtype=index_dtype, order="C", copy=True)
            value.flags.writeable = False
            normalized.append(value)
        object.__setattr__(self, "labels", normalized[0])
        object.__setattr__(self, "representatives", normalized[1])
        object.__setattr__(self, "sizes", normalized[2])

    @property
    def orbit_count(self) -> int:
        return len(self.representatives)

    @property
    def digest(self) -> str:
        descriptor = np.asarray([self.root_order, self.line_order], dtype="<u8")
        digest = hashlib.sha256(b"ilg-tower/line-point-orbits/v1\0")
        digest.update(descriptor.tobytes())
        digest.update(bytes.fromhex(self.root_endpoints_sha256))
        for array in (self.labels, self.representatives, self.sizes):
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
            digest.update(array.tobytes(order="C"))
        return digest.hexdigest()

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Atomically persist the exact point partition and its endpoint binding."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp.npz")
        try:
            np.savez(
                temporary,
                format=np.asarray(["ilg-tower/line-point-orbits/v1"]),
                descriptor=np.asarray([self.root_order, self.line_order], dtype="<u8"),
                root_endpoints_sha256=np.asarray([self.root_endpoints_sha256]),
                labels=self.labels,
                representatives=self.representatives,
                sizes=self.sizes,
                sha256=np.asarray([self.digest]),
            )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target


@dataclass(frozen=True, slots=True)
class LinePairRoundPreflight:
    """A conservative, deterministic resource plan for one histogram."""

    route: PairRoundRoute
    root_vertices: int
    root_edges: int
    line_vertices: int
    line_edges: int
    ordered_states: int
    line_degree_classes: int
    max_line_degree: int
    orbit_count: int | None
    row_evaluations: int
    cross_record_upper_bound: int
    histogram_cells: int
    histogram_payload_bytes: int
    retained_working_bytes: int
    sort_chunk_records: int
    update_chunk_records: int
    estimated_peak_memory_bytes: int
    estimated_peak_disk_bytes: int

    def to_dict(self) -> dict[str, int | str | None]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class LinePairRoundHistogram:
    """Canonical sorted first-round signature histogram for ``L(H)``."""

    root_order: int
    line_order: int
    route: PairRoundRoute
    records: np.ndarray
    cross_records: int = 0
    orbit_count: int | None = None

    def __post_init__(self) -> None:
        _require_int("root_order", self.root_order)
        _require_int("line_order", self.line_order)
        if self.route not in {"external", "orbits"}:
            raise ValueError("route must be 'external' or 'orbits'")
        _require_int("cross_records", self.cross_records)
        if self.orbit_count is not None:
            _require_int("orbit_count", self.orbit_count)
        records = _readonly_u64_matrix(self.records)
        if int(records[:, 4].astype(object).sum()) != self.line_order**2:
            raise ValueError("histogram multiplicities must sum to line_order**2")
        object.__setattr__(self, "records", records)

    @property
    def signature_count(self) -> int:
        return len(self.records)

    @property
    def digest(self) -> str:
        header = np.asarray([self.line_order], dtype="<u8")
        digest = hashlib.sha256()
        digest.update(b"ilg-tower/line-pair-round/v1\0")
        digest.update(header.tobytes())
        digest.update(self.records.tobytes(order="C"))
        return digest.hexdigest()

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Atomically save a portable ``.npz`` artifact with named metadata."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor = np.asarray(
            [self.root_order, self.line_order, self.cross_records],
            dtype="<u8",
        )
        orbit = np.asarray(
            [UINT64_MAX if self.orbit_count is None else self.orbit_count],
            dtype="<u8",
        )
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp.npz")
        try:
            np.savez(
                temporary,
                format=np.asarray(["ilg-tower/line-pair-round/v1"]),
                columns=np.asarray(HISTOGRAM_COLUMNS),
                route=np.asarray([self.route]),
                descriptor=descriptor,
                orbit_count=orbit,
                records=self.records,
                sha256=np.asarray([self.digest]),
            )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target


@dataclass(frozen=True, slots=True)
class LinePairRoundComparison:
    """Exact comparison of two canonical first-round histograms."""

    distinguished: bool
    reason: str
    left_digest: str | None
    right_digest: str | None
    first_difference: tuple[tuple[int, ...] | None, tuple[int, ...] | None] | None


def load_line_pair_round_histogram(path: str | os.PathLike[str]) -> LinePairRoundHistogram:
    """Load and content-validate a saved histogram artifact."""

    with np.load(Path(path), allow_pickle=False) as payload:
        format_name = str(payload["format"][0])
        columns = tuple(str(value) for value in payload["columns"])
        route = str(payload["route"][0])
        descriptor = np.asarray(payload["descriptor"], dtype="<u8")
        orbit = int(np.asarray(payload["orbit_count"], dtype="<u8")[0])
        records = np.asarray(payload["records"], dtype="<u8")
        expected_digest = str(payload["sha256"][0])
    if format_name != "ilg-tower/line-pair-round/v1":
        raise ValueError("unsupported line-pair-round artifact format")
    if columns != HISTOGRAM_COLUMNS:
        raise ValueError("line-pair-round artifact columns are not canonical")
    if descriptor.shape != (3,):
        raise ValueError("line-pair-round artifact descriptor must have shape (3,)")
    histogram = LinePairRoundHistogram(
        root_order=int(descriptor[0]),
        line_order=int(descriptor[1]),
        route=route,  # type: ignore[arg-type]
        records=records,
        cross_records=int(descriptor[2]),
        orbit_count=None if orbit == UINT64_MAX else orbit,
    )
    if histogram.digest != expected_digest:
        raise ValueError("line-pair-round artifact digest mismatch")
    return histogram


def load_line_point_orbits(path: str | os.PathLike[str]) -> LinePointOrbits:
    """Load and content-validate a saved line-point orbit partition."""

    with np.load(Path(path), allow_pickle=False) as payload:
        format_name = str(payload["format"][0])
        descriptor = np.asarray(payload["descriptor"], dtype="<u8")
        endpoint_digest = str(payload["root_endpoints_sha256"][0])
        labels = np.asarray(payload["labels"])
        representatives = np.asarray(payload["representatives"])
        sizes = np.asarray(payload["sizes"])
        expected_digest = str(payload["sha256"][0])
    if format_name != "ilg-tower/line-point-orbits/v1":
        raise ValueError("unsupported line-point-orbit artifact format")
    if descriptor.shape != (2,):
        raise ValueError("line-point-orbit artifact descriptor must have shape (2,)")
    orbits = LinePointOrbits(
        root_order=int(descriptor[0]),
        line_order=int(descriptor[1]),
        root_endpoints_sha256=endpoint_digest,
        labels=labels,
        representatives=representatives,
        sizes=sizes,
    )
    if orbits.digest != expected_digest:
        raise ValueError("line-point-orbit artifact digest mismatch")
    return orbits


def _endpoint_digest(graph: IndexedGraph) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray([graph.order, graph.edge_count], dtype="<u8").tobytes())
    digest.update(np.asarray(graph.endpoints, dtype="<i8").tobytes(order="C"))
    return digest.hexdigest()


def _edge_codes(graph: IndexedGraph) -> np.ndarray:
    if graph.order and graph.order**2 > UINT64_MAX:
        raise LinePairRoundResourceError("root endpoint codes do not fit in uint64")
    if not graph.edge_count:
        return np.empty(0, dtype="<u8")
    endpoints = graph.endpoints.astype(np.uint64, copy=False)
    return endpoints[:, 0] * np.uint64(graph.order) + endpoints[:, 1]


def _validate_vertex_permutation(value: object, order: int) -> np.ndarray:
    permutation = np.asarray(value)
    if permutation.ndim != 1 or len(permutation) != order:
        raise ValueError("an automorphism generator must have shape (root.order,)")
    if permutation.dtype.kind not in {"i", "u"}:
        raise ValueError("automorphism generators must have integer dtype")
    if permutation.dtype.kind == "i" and permutation.size and int(permutation.min()) < 0:
        raise ValueError("automorphism generators must be nonnegative")
    permutation = permutation.astype(np.int64, copy=False)
    if permutation.size and (
        int(permutation.max()) >= order or len(np.unique(permutation)) != order
    ):
        raise ValueError("an automorphism generator must be a permutation")
    return permutation


def line_point_orbits_from_automorphisms(
    root: IndexedGraph,
    generators: Iterable[np.ndarray],
) -> LinePointOrbits:
    """Lift validated automorphisms of ``H`` and return their edge orbits.

    The generated group need not be the full automorphism group.  Every
    subgroup orbit is a sound row-compression block for the histogram.
    """

    edge_codes = _edge_codes(root)
    actions: list[np.ndarray] = []
    for value in generators:
        permutation = _validate_vertex_permutation(value, root.order)
        if root.edge_count:
            mapped = permutation[root.endpoints]
            mapped.sort(axis=1)
            mapped_codes = mapped[:, 0].astype(np.uint64) * np.uint64(root.order) + mapped[
                :, 1
            ].astype(np.uint64)
            positions = np.searchsorted(edge_codes, mapped_codes)
            valid = positions < root.edge_count
            if np.any(valid):
                valid[valid] &= edge_codes[positions[valid]] == mapped_codes[valid]
            if not np.all(valid):
                raise ValueError("a supplied generator does not preserve the root graph")
            action_dtype = np.uint32 if root.edge_count <= UINT32_MAX else np.uint64
            action = positions.astype(action_dtype, copy=False)
        else:
            action = np.empty(0, dtype=np.uint32)
        actions.append(action)

    edge_count = root.edge_count
    label_dtype = np.uint32 if edge_count <= UINT32_MAX else np.uint64
    unseen = np.iinfo(label_dtype).max
    labels = np.full(edge_count, unseen, dtype=label_dtype)
    representatives: list[int] = []
    sizes: list[int] = []
    for start in range(edge_count):
        if labels[start] != unseen:
            continue
        orbit_index = len(representatives)
        representatives.append(start)
        labels[start] = orbit_index
        stack = [start]
        size = 0
        while stack:
            point = stack.pop()
            size += 1
            # Positive words in finite permutations already contain every
            # inverse power, so the generators alone reach the full subgroup
            # orbit without retaining equally large inverse arrays.
            for action in actions:
                image = int(action[point])
                if labels[image] == unseen:
                    labels[image] = orbit_index
                    stack.append(image)
        sizes.append(size)

    return LinePointOrbits(
        root_order=root.order,
        line_order=edge_count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=labels,
        representatives=np.asarray(representatives, dtype=np.uint64),
        sizes=np.asarray(sizes, dtype=np.uint64),
    )


def _root_and_line_degrees(root: IndexedGraph) -> tuple[np.ndarray, np.ndarray]:
    root_degrees = root.degrees.astype(np.uint64, copy=False)
    if root.edge_count:
        endpoints = root.endpoints
        line_degrees = root_degrees[endpoints[:, 0]] + root_degrees[endpoints[:, 1]] - 2
    else:
        line_degrees = np.empty(0, dtype=np.uint64)
    return root_degrees, line_degrees


def _line_edge_count(root_degrees: np.ndarray) -> int:
    return sum(int(degree) * (int(degree) - 1) // 2 for degree in root_degrees)


def _cross_record_upper_bound(root: IndexedGraph, root_degrees: np.ndarray) -> int:
    return sum(
        (int(root_degrees[left]) - 1) * (int(root_degrees[right]) - 1)
        for left, right in root.endpoints
    )


def preflight_line_pair_round(
    root: IndexedGraph,
    *,
    limits: LinePairRoundLimits | None = None,
    point_orbits: LinePointOrbits | None = None,
) -> LinePairRoundPreflight:
    """Return a fail-closed resource plan before constructing a histogram."""

    limits = limits or LinePairRoundLimits()
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    root_degrees, line_degrees = _root_and_line_degrees(root)
    line_order = root.edge_count
    ordered_states = line_order**2
    if ordered_states > UINT64_MAX:
        raise LinePairRoundResourceError("line_order**2 does not fit in uint64")
    degree_values = np.unique(line_degrees)
    degree_classes = len(degree_values)
    max_line_degree = int(line_degrees.max(initial=0))
    line_edges = _line_edge_count(root_degrees)
    cross_upper = _cross_record_upper_bound(root, root_degrees)

    if point_orbits is not None:
        if (
            point_orbits.root_order != root.order
            or point_orbits.line_order != line_order
            or point_orbits.root_endpoints_sha256 != _endpoint_digest(root)
        ):
            raise ValueError("point_orbits were constructed for a different root graph")
        route: PairRoundRoute = "orbits"
        orbit_count: int | None = point_orbits.orbit_count
        row_evaluations = point_orbits.orbit_count * line_order
        if row_evaluations > limits.max_orbit_row_evaluations:
            raise LinePairRoundResourceError(
                "orbit-compressed row evaluations exceed the configured work cap: "
                f"{row_evaluations:,} > {limits.max_orbit_row_evaluations:,}"
            )
    else:
        route = "external"
        orbit_count = None
        row_evaluations = ordered_states

    # The split representation stores only realizable common-count ranges:
    # one diagonal cell per degree, (Delta+1) edge planes, and five nonedge
    # planes because two disjoint simple edges have at most four cross edges.
    histogram_cells = degree_classes + degree_classes**2 * (max_line_degree + 1 + 5)
    histogram_payload_bytes = histogram_cells * np.dtype("<u8").itemsize
    histogram_output_upper = histogram_cells * HISTOGRAM_COLUMN_COUNT * 8
    index_bytes = 4 if line_order <= UINT32_MAX else 8
    retained_working = (
        root.order * 8
        + line_order * 8
        + line_order * index_bytes
        + (root.order + 1) * 8
        + 2 * line_order * index_bytes
        + line_order * 8
        + histogram_payload_bytes
    )
    construction_scratch = root.order * 8 + line_order * 8
    local_relation_scratch = max(1, root.max_degree**2) * 80

    available = limits.memory_bytes - retained_working - histogram_output_upper
    if available <= 0:
        raise LinePairRoundResourceError(
            "histogram and retained arrays exceed the configured memory budget: "
            f"need at least {retained_working + histogram_output_upper:,} bytes"
        )

    if limits.sort_chunk_records is None:
        sort_chunk_records = max(1, available // 80)
    else:
        sort_chunk_records = limits.sort_chunk_records
    possible_sort_records = cross_upper if route == "external" else line_order
    sort_chunk_records = min(sort_chunk_records, max(1, possible_sort_records))
    update_chunk_records = min(limits.update_chunk_records, sort_chunk_records)

    if route == "orbits":
        # One fixed representative row is consumed in bounded target chunks.
        row_chunk_bytes = update_chunk_records * 64 + 3 * root.order
        phase_scratch = max(construction_scratch, row_chunk_bytes)
        estimated_disk = histogram_output_upper
    else:
        sort_scratch = sort_chunk_records * 8 + update_chunk_records * 64
        phase_scratch = max(
            construction_scratch,
            local_relation_scratch,
            sort_scratch,
            limits.event_buffer_records * 8,
        )
        # A radix pass can temporarily retain one complete parent stream and
        # all of its children.  Two raw copies are therefore a strict bound.
        estimated_disk = 2 * cross_upper * 8 + histogram_output_upper

    estimated_memory = retained_working + histogram_output_upper + phase_scratch
    if estimated_memory > limits.memory_bytes:
        raise LinePairRoundResourceError(
            "estimated peak payload exceeds the configured memory budget: "
            f"{estimated_memory:,} > {limits.memory_bytes:,} bytes"
        )
    if estimated_disk > limits.disk_bytes:
        raise LinePairRoundResourceError(
            "estimated peak temporary storage exceeds the configured disk budget: "
            f"{estimated_disk:,} > {limits.disk_bytes:,} bytes"
        )

    return LinePairRoundPreflight(
        route=route,
        root_vertices=root.order,
        root_edges=root.edge_count,
        line_vertices=line_order,
        line_edges=line_edges,
        ordered_states=ordered_states,
        line_degree_classes=degree_classes,
        max_line_degree=max_line_degree,
        orbit_count=orbit_count,
        row_evaluations=row_evaluations,
        cross_record_upper_bound=cross_upper,
        histogram_cells=histogram_cells,
        histogram_payload_bytes=histogram_payload_bytes,
        retained_working_bytes=retained_working,
        sort_chunk_records=sort_chunk_records,
        update_chunk_records=update_chunk_records,
        estimated_peak_memory_bytes=estimated_memory,
        estimated_peak_disk_bytes=estimated_disk,
    )


def _incidence_edge_ids(
    root: IndexedGraph,
    root_degrees: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.empty(root.order + 1, dtype="<u8")
    offsets[0] = 0
    np.cumsum(root_degrees, out=offsets[1:])
    dtype = np.dtype("<u4") if root.edge_count <= UINT32_MAX else np.dtype("<u8")
    incidence = np.empty(2 * root.edge_count, dtype=dtype)
    cursor = offsets[:-1].copy()
    for edge, (left, right) in enumerate(root.endpoints):
        left_index = int(cursor[left])
        right_index = int(cursor[right])
        incidence[left_index] = edge
        incidence[right_index] = edge
        cursor[left] += 1
        cursor[right] += 1
    return offsets, incidence


def _incident_edges(offsets: np.ndarray, incidence: np.ndarray, vertex: int) -> np.ndarray:
    return incidence[int(offsets[vertex]) : int(offsets[vertex + 1])]


def _other_endpoints(root: IndexedGraph, edge_ids: np.ndarray, vertex: int) -> np.ndarray:
    endpoints = root.endpoints[edge_ids.astype(np.int64, copy=False)]
    return endpoints[:, 0] + endpoints[:, 1] - vertex


def _adjacent_codes(
    edge_codes: np.ndarray,
    order: int,
    left: np.ndarray | int,
    right: np.ndarray,
) -> np.ndarray:
    left_array = np.broadcast_to(np.asarray(left, dtype=np.int64), right.shape)
    minimum = np.minimum(left_array, right).astype(np.uint64, copy=False)
    maximum = np.maximum(left_array, right).astype(np.uint64, copy=False)
    codes = minimum * np.uint64(order) + maximum
    positions = np.searchsorted(edge_codes, codes)
    result = positions < len(edge_codes)
    if np.any(result):
        result[result] &= edge_codes[positions[result]] == codes[result]
    result &= minimum != maximum
    return result


def _degree_bins(line_degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.unique(line_degrees)
    if not len(line_degrees):
        return values, np.empty(0, dtype="<u4")
    bins = np.searchsorted(values, line_degrees)
    dtype = np.dtype("<u4") if len(values) <= UINT32_MAX else np.dtype("<u8")
    return values, bins.astype(dtype)


def _empty_count_tables(
    degree_classes: int,
    max_line_degree: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    diagonal = np.zeros(degree_classes, dtype="<u8")
    edge = np.zeros(
        (degree_classes, degree_classes, max_line_degree + 1),
        dtype="<u8",
    )
    nonedge = np.zeros((degree_classes, degree_classes, 5), dtype="<u8")
    return diagonal, edge, nonedge


def _histogram_records(
    degree_values: np.ndarray,
    diagonal: np.ndarray,
    edge: np.ndarray,
    nonedge: np.ndarray,
) -> np.ndarray:
    rows: list[tuple[int, int, int, int, int]] = []
    for degree_bin, multiplicity in enumerate(diagonal):
        if multiplicity:
            degree = int(degree_values[degree_bin])
            rows.append((ATOMIC_DIAGONAL, degree, degree, degree, int(multiplicity)))
    for atomic, table in ((ATOMIC_EDGE, edge), (ATOMIC_NONEDGE, nonedge)):
        for left_bin, right_bin, common in np.argwhere(table != 0):
            rows.append(
                (
                    atomic,
                    int(degree_values[left_bin]),
                    int(degree_values[right_bin]),
                    int(common),
                    int(table[left_bin, right_bin, common]),
                )
            )
    rows.sort(key=lambda row: row[:4])
    return np.asarray(rows, dtype="<u8").reshape((-1, HISTOGRAM_COLUMN_COUNT))


def _validate_total(
    line_order: int,
    diagonal: np.ndarray,
    edge: np.ndarray,
    nonedge: np.ndarray,
) -> None:
    total = (
        int(diagonal.astype(object).sum())
        + int(edge.astype(object).sum())
        + int(nonedge.astype(object).sum())
    )
    if total != line_order**2:
        raise ArithmeticError(
            f"implicit first-round histogram covers {total} states, expected {line_order**2}"
        )


def _orbit_histogram(
    root: IndexedGraph,
    root_degrees: np.ndarray,
    line_degrees: np.ndarray,
    degree_values: np.ndarray,
    degree_bins: np.ndarray,
    point_orbits: LinePointOrbits,
    plan: LinePairRoundPreflight,
    offsets: np.ndarray,
    incidence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    degree_classes = len(degree_values)
    diagonal, edge, nonedge = _empty_count_tables(
        degree_classes,
        plan.max_line_degree,
    )
    endpoints = root.endpoints
    mark_left = np.zeros(root.order, dtype=np.uint8)
    mark_right = np.zeros(root.order, dtype=np.uint8)
    target_chunk = plan.update_chunk_records

    for representative_value, orbit_size_value in zip(
        point_orbits.representatives,
        point_orbits.sizes,
        strict=True,
    ):
        representative = int(representative_value)
        orbit_size = np.uint64(orbit_size_value)
        left, right = (int(value) for value in endpoints[representative])
        left_incident = _incident_edges(offsets, incidence, left)
        right_incident = _incident_edges(offsets, incidence, right)
        left_neighbors = _other_endpoints(root, left_incident, left)
        right_neighbors = _other_endpoints(root, right_incident, right)
        mark_left[left_neighbors] = 1
        mark_right[right_neighbors] = 1
        left_degree_bin = int(degree_bins[representative])

        for start in range(0, root.edge_count, target_chunk):
            stop = min(root.edge_count, start + target_chunk)
            target_ids = np.arange(start, stop, dtype=np.int64)
            target_endpoints = endpoints[start:stop]
            first = target_endpoints[:, 0]
            second = target_endpoints[:, 1]
            target_degree_bins = degree_bins[start:stop].astype(np.int64, copy=False)
            diagonal_mask = target_ids == representative
            shares_left = (first == left) | (second == left)
            shares_right = (first == right) | (second == right)
            adjacent_mask = (shares_left | shares_right) & ~diagonal_mask
            nonedge_mask = ~(diagonal_mask | adjacent_mask)

            common = (
                mark_left[first] + mark_left[second] + mark_right[first] + mark_right[second]
            ).astype(np.uint64)
            if np.any(shares_left & adjacent_mask):
                mask = shares_left & adjacent_mask
                other = first[mask] + second[mask] - left
                common[mask] = np.uint64(int(root_degrees[left]) - 2) + mark_right[other]
            if np.any(shares_right & adjacent_mask):
                mask = shares_right & adjacent_mask
                other = first[mask] + second[mask] - right
                common[mask] = np.uint64(int(root_degrees[right]) - 2) + mark_left[other]
            common[diagonal_mask] = line_degrees[representative]

            if np.any(diagonal_mask):
                diagonal[left_degree_bin] += orbit_size * np.uint64(np.count_nonzero(diagonal_mask))
            if np.any(adjacent_mask):
                packed = target_degree_bins[adjacent_mask] * (plan.max_line_degree + 1) + common[
                    adjacent_mask
                ].astype(np.int64)
                counts = np.bincount(
                    packed,
                    minlength=degree_classes * (plan.max_line_degree + 1),
                ).reshape(degree_classes, plan.max_line_degree + 1)
                edge[left_degree_bin] += counts.astype(np.uint64) * orbit_size
            if np.any(nonedge_mask):
                if np.any(common[nonedge_mask] > 4):
                    raise ArithmeticError("a disjoint edge pair has more than four cross edges")
                packed = target_degree_bins[nonedge_mask] * 5 + common[nonedge_mask].astype(
                    np.int64
                )
                counts = np.bincount(
                    packed,
                    minlength=degree_classes * 5,
                ).reshape(degree_classes, 5)
                nonedge[left_degree_bin] += counts.astype(np.uint64) * orbit_size

        mark_left[left_neighbors] = 0
        mark_right[right_neighbors] = 0

    return diagonal, edge, nonedge


def _wedge_tables(
    root: IndexedGraph,
    root_degrees: np.ndarray,
    line_degrees: np.ndarray,
    degree_values: np.ndarray,
    degree_bins: np.ndarray,
    edge_codes: np.ndarray,
    offsets: np.ndarray,
    incidence: np.ndarray,
    max_line_degree: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    degree_classes = len(degree_values)
    diagonal, edge, nonedge = _empty_count_tables(degree_classes, max_line_degree)
    degree_histogram = np.bincount(
        degree_bins.astype(np.int64),
        minlength=degree_classes,
    ).astype(np.uint64)
    diagonal[:] = degree_histogram
    all_degree_pairs = degree_histogram[:, None] * degree_histogram[None, :]
    excluded = np.zeros((degree_classes, degree_classes), dtype="<u8")
    for degree_bin, count in enumerate(degree_histogram):
        excluded[degree_bin, degree_bin] += count

    for center in range(root.order):
        incident = _incident_edges(offsets, incidence, center)
        if len(incident) < 2:
            continue
        leaves = _other_endpoints(root, incident, center)
        for position in range(len(incident) - 1):
            left_edge = int(incident[position])
            right_edges = incident[position + 1 :].astype(np.int64, copy=False)
            left_bin = int(degree_bins[left_edge])
            right_bins = degree_bins[right_edges].astype(np.int64, copy=False)
            triangles = _adjacent_codes(
                edge_codes,
                root.order,
                int(leaves[position]),
                leaves[position + 1 :],
            ).astype(np.int64)
            common = int(root_degrees[center]) - 2 + triangles
            np.add.at(edge, (left_bin, right_bins, common), 1)
            np.add.at(edge, (right_bins, left_bin, common), 1)
            np.add.at(excluded, (left_bin, right_bins), 1)
            np.add.at(excluded, (right_bins, left_bin), 1)

    if np.any(excluded > all_degree_pairs):
        raise ArithmeticError("diagonal/edge exclusions exceed all ordered degree pairs")
    nonedge[:, :, 0] = all_degree_pairs - excluded
    return diagonal, edge, nonedge


class _RawEventWriter:
    def __init__(self, path: Path, capacity: int) -> None:
        self.path = path
        self.buffer = np.empty(capacity, dtype="<u8")
        self.used = 0
        self.count = 0
        self.handle = path.open("wb")

    def append(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype="<u8")
        start = 0
        while start < len(values):
            take = min(len(values) - start, len(self.buffer) - self.used)
            self.buffer[self.used : self.used + take] = values[start : start + take]
            self.used += take
            start += take
            if self.used == len(self.buffer):
                self.flush()
        self.count += len(values)

    def flush(self) -> None:
        if self.used:
            self.buffer[: self.used].tofile(self.handle)
            self.used = 0

    def close(self) -> None:
        self.flush()
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()


def _write_cross_events(
    root: IndexedGraph,
    offsets: np.ndarray,
    incidence: np.ndarray,
    path: Path,
    *,
    buffer_records: int,
    upper_bound: int,
) -> int:
    line_order = root.edge_count
    writer = _RawEventWriter(path, buffer_records)
    try:
        for cross_edge, (left_value, right_value) in enumerate(root.endpoints):
            left = int(left_value)
            right = int(right_value)
            left_incident = _incident_edges(offsets, incidence, left)
            right_incident = _incident_edges(offsets, incidence, right)
            left_incident = left_incident[left_incident != cross_edge]
            right_incident = right_incident[right_incident != cross_edge]
            if not len(left_incident) or not len(right_incident):
                continue
            left_leaves = _other_endpoints(root, left_incident, left)
            right_leaves = _other_endpoints(root, right_incident, right)
            left_ids = np.repeat(left_incident, len(right_incident)).astype(np.uint64)
            right_ids = np.tile(right_incident, len(left_incident)).astype(np.uint64)
            valid = np.repeat(left_leaves, len(right_incident)) != np.tile(
                right_leaves,
                len(left_incident),
            )
            left_ids = left_ids[valid]
            right_ids = right_ids[valid]
            minimum = np.minimum(left_ids, right_ids)
            maximum = np.maximum(left_ids, right_ids)
            keys = minimum * np.uint64(line_order) + maximum
            writer.append(keys)
        writer.close()
    except BaseException:
        writer.handle.close()
        raise
    if writer.count > upper_bound:
        raise ArithmeticError("cross-event generation exceeded its proven upper bound")
    return writer.count


def _consume_sorted_events(
    values: np.ndarray,
    *,
    line_order: int,
    degree_bins: np.ndarray,
    nonedge_positive: np.ndarray,
    update_chunk_records: int,
) -> None:
    if not len(values):
        return
    start = 0
    while start < len(values):
        stop = min(len(values), start + update_chunk_records)
        while stop < len(values) and values[stop] == values[stop - 1]:
            stop += 1
        block = values[start:stop]
        boundaries = np.flatnonzero(block[1:] != block[:-1]) + 1
        starts = np.concatenate((np.asarray([0]), boundaries))
        ends = np.concatenate((boundaries, np.asarray([len(block)])))
        keys = block[starts]
        common = ends - starts
        if np.any(common > 4):
            raise ArithmeticError("a disjoint edge pair received more than four cross edges")
        left_ids = (keys // np.uint64(line_order)).astype(np.int64)
        right_ids = (keys % np.uint64(line_order)).astype(np.int64)
        left_bins = degree_bins[left_ids].astype(np.int64, copy=False)
        right_bins = degree_bins[right_ids].astype(np.int64, copy=False)
        np.add.at(nonedge_positive, (left_bins, right_bins, common), 1)
        np.add.at(nonedge_positive, (right_bins, left_bins, common), 1)
        start = stop


def _partition_digit(
    source: Path,
    count: int,
    shift: int,
    directory: Path,
    depth: int,
    bucket_id: int,
    *,
    radix_bits: int,
    io_records: int,
) -> list[tuple[int, int, Path, int]]:
    mask = (1 << radix_bits) - 1
    handles: dict[int, object] = {}
    paths: dict[int, Path] = {}
    counts: dict[int, int] = {}
    try:
        with source.open("rb") as handle:
            remaining = count
            while remaining:
                values = np.fromfile(handle, dtype="<u8", count=min(io_records, remaining))
                if not len(values):
                    raise OSError("external event stream ended before its declared count")
                remaining -= len(values)
                digits = ((values >> np.uint64(shift)) & np.uint64(mask)).astype(np.uint16)
                for digit_value in np.unique(digits):
                    digit = int(digit_value)
                    selected = values[digits == digit]
                    if digit not in handles:
                        child_id = bucket_id * (1 << radix_bits) + digit
                        path = directory / f"bucket-{depth + 1:02d}-{child_id:016x}.bin"
                        paths[digit] = path
                        handles[digit] = path.open("wb")
                        counts[digit] = 0
                    selected.tofile(handles[digit])  # type: ignore[arg-type]
                    counts[digit] += len(selected)
    finally:
        for handle in handles.values():
            handle.close()  # type: ignore[union-attr]
    return [
        (
            digit,
            bucket_id * (1 << radix_bits) + digit,
            paths[digit],
            counts[digit],
        )
        for digit in sorted(paths)
    ]


def _radix_consume_file(
    path: Path,
    count: int,
    shift: int,
    directory: Path,
    depth: int,
    bucket_id: int,
    *,
    plan: LinePairRoundPreflight,
    limits: LinePairRoundLimits,
    line_order: int,
    degree_bins: np.ndarray,
    nonedge_positive: np.ndarray,
) -> None:
    if count <= plan.sort_chunk_records:
        values = np.fromfile(path, dtype="<u8", count=count)
        if len(values) != count:
            raise OSError("external event bucket ended before its declared count")
        values.sort(kind="quicksort")
        _consume_sorted_events(
            values,
            line_order=line_order,
            degree_bins=degree_bins,
            nonedge_positive=nonedge_positive,
            update_chunk_records=plan.update_chunk_records,
        )
        path.unlink()
        return
    if shift < 0:
        values = np.fromfile(path, dtype="<u8", count=min(count, 2))
        if not len(values) or (len(values) > 1 and values[0] != values[1]):
            raise ArithmeticError("radix exhaustion did not isolate one event key")
        common = count
        if common > 4:
            raise ArithmeticError("a disjoint edge pair received more than four cross edges")
        key = int(values[0])
        left = key // line_order
        right = key % line_order
        left_bin = int(degree_bins[left])
        right_bin = int(degree_bins[right])
        nonedge_positive[left_bin, right_bin, common] += 1
        nonedge_positive[right_bin, left_bin, common] += 1
        path.unlink()
        return

    children = _partition_digit(
        path,
        count,
        shift,
        directory,
        depth,
        bucket_id,
        radix_bits=limits.radix_bits,
        io_records=plan.update_chunk_records,
    )
    path.unlink()
    for _digit, child_id, child, child_count in children:
        _radix_consume_file(
            child,
            child_count,
            shift - limits.radix_bits,
            directory,
            depth + 1,
            child_id,
            plan=plan,
            limits=limits,
            line_order=line_order,
            degree_bins=degree_bins,
            nonedge_positive=nonedge_positive,
        )


def _external_histogram(
    root: IndexedGraph,
    root_degrees: np.ndarray,
    line_degrees: np.ndarray,
    degree_values: np.ndarray,
    degree_bins: np.ndarray,
    plan: LinePairRoundPreflight,
    limits: LinePairRoundLimits,
    offsets: np.ndarray,
    incidence: np.ndarray,
    work_directory: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    edge_codes = _edge_codes(root)
    diagonal, edge, nonedge = _wedge_tables(
        root,
        root_degrees,
        line_degrees,
        degree_values,
        degree_bins,
        edge_codes,
        offsets,
        incidence,
        plan.max_line_degree,
    )
    nonedge_positive = np.zeros_like(nonedge)

    temporary_parent = None if work_directory is None else str(work_directory)
    with tempfile.TemporaryDirectory(prefix="ilg-line-pair-", dir=temporary_parent) as name:
        directory = Path(name)
        raw_path = directory / "events.bin"
        cross_records = _write_cross_events(
            root,
            offsets,
            incidence,
            raw_path,
            buffer_records=limits.event_buffer_records,
            upper_bound=plan.cross_record_upper_bound,
        )
        if cross_records:
            highest_shift = ((64 - 1) // limits.radix_bits) * limits.radix_bits
            _radix_consume_file(
                raw_path,
                cross_records,
                highest_shift,
                directory,
                0,
                0,
                plan=plan,
                limits=limits,
                line_order=root.edge_count,
                degree_bins=degree_bins,
                nonedge_positive=nonedge_positive,
            )
        else:
            raw_path.unlink(missing_ok=True)

    moved = nonedge_positive[:, :, 1:].sum(axis=2, dtype=np.uint64)
    if np.any(moved > nonedge[:, :, 0]):
        raise ArithmeticError("positive-common nonedges exceed the nonedge baseline")
    nonedge[:, :, 0] -= moved
    nonedge[:, :, 1:] = nonedge_positive[:, :, 1:]
    return diagonal, edge, nonedge, cross_records


def line_pair_round_histogram(
    root: IndexedGraph,
    *,
    limits: LinePairRoundLimits | None = None,
    point_orbits: LinePointOrbits | None = None,
    work_directory: str | os.PathLike[str] | None = None,
) -> LinePairRoundHistogram:
    """Compute the exact first pair-refinement histogram of ``L(root)``.

    ``work_directory`` only selects the parent of a private temporary
    directory; this function never treats caller-owned files as scratch.
    """

    limits = limits or LinePairRoundLimits()
    plan = preflight_line_pair_round(root, limits=limits, point_orbits=point_orbits)
    parent = None if work_directory is None else Path(work_directory)
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    if plan.route == "external":
        disk_parent = parent if parent is not None else Path(tempfile.gettempdir())
        available_disk = shutil.disk_usage(disk_parent).free
        if plan.estimated_peak_disk_bytes > available_disk:
            raise LinePairRoundResourceError(
                "estimated peak temporary storage exceeds currently free disk space: "
                f"{plan.estimated_peak_disk_bytes:,} > {available_disk:,} bytes"
            )

    root_degrees, line_degrees = _root_and_line_degrees(root)
    degree_values, degree_bins = _degree_bins(line_degrees)
    offsets, incidence = _incidence_edge_ids(root, root_degrees)

    if point_orbits is not None:
        diagonal, edge, nonedge = _orbit_histogram(
            root,
            root_degrees,
            line_degrees,
            degree_values,
            degree_bins,
            point_orbits,
            plan,
            offsets,
            incidence,
        )
        cross_records = 0
    else:
        diagonal, edge, nonedge, cross_records = _external_histogram(
            root,
            root_degrees,
            line_degrees,
            degree_values,
            degree_bins,
            plan,
            limits,
            offsets,
            incidence,
            parent,
        )

    _validate_total(root.edge_count, diagonal, edge, nonedge)
    records = _histogram_records(degree_values, diagonal, edge, nonedge)
    return LinePairRoundHistogram(
        root_order=root.order,
        line_order=root.edge_count,
        route=plan.route,
        records=records,
        cross_records=cross_records,
        orbit_count=plan.orbit_count,
    )


def compare_line_pair_round_histograms(
    left: LinePairRoundHistogram,
    right: LinePairRoundHistogram,
) -> LinePairRoundComparison:
    """Compare two artifacts in their canonical joint signature namespace."""

    if left.line_order != right.line_order:
        return LinePairRoundComparison(
            distinguished=True,
            reason="different line-graph orders",
            left_digest=left.digest,
            right_digest=right.digest,
            first_difference=None,
        )
    if np.array_equal(left.records, right.records):
        return LinePairRoundComparison(
            distinguished=False,
            reason="equal exact first-round histograms",
            left_digest=left.digest,
            right_digest=right.digest,
            first_difference=None,
        )

    length = max(len(left.records), len(right.records))
    first_difference = None
    for index in range(length):
        left_row = (
            tuple(int(value) for value in left.records[index])
            if index < len(left.records)
            else None
        )
        right_row = (
            tuple(int(value) for value in right.records[index])
            if index < len(right.records)
            else None
        )
        if left_row != right_row:
            first_difference = (left_row, right_row)
            break
    return LinePairRoundComparison(
        distinguished=True,
        reason="different exact first-round histograms",
        left_digest=left.digest,
        right_digest=right.digest,
        first_difference=first_difference,
    )
