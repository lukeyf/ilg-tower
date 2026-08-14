"""Bounded-memory automorphism-orbital 2-FWL for BREC line towers.

This runner never materializes the usual ``ordered_pair_orbitals x carrier``
relation table.  Instead it stores canonical group transporters and the much
smaller point-stabilizer relation maps, then reconstructs relation rows in
batches.

Two refinement modes are available.

``exact``
    A first pass assigns every literal WL signature a deterministic modular
    fingerprint.  Fingerprint-singleton rows are already certified unique:
    equal literal signatures necessarily have equal fingerprints.  Every
    non-singleton fingerprint bucket is rebuilt and compared by its complete
    sorted ``(message_code, multiplicity)`` byte string.  Consequently hashes
    and modular collisions never decide equality.

``positive-scan``
    Modular fingerprint tuples themselves are used as colors.  This is a
    deterministic coarsening of exact 2-FWL.  A weighted color-histogram
    difference therefore certifies an exact 2-FWL difference.  Equality or
    stabilization is deliberately reported as inconclusive.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments._provenance import (
    atomic_write_json,
    content_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.audit_orbital_depth import (
    OrbitalPlan,
    _canonical_transporters,
    _edge_codes,
    _lookup_edges,
    _predecessor,
    _root_digest,
    preflight_orbital_model,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    category_for_index,
    load_brec_artifact,
    subcategory_for_index,
    to_indexed_graph,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-streamed-orbital-depth-v2"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_orbital_depth.py",
    "experiments/brec/audit_streamed_orbital_depth.py",
    "src/ilg_tower/graphs.py",
)

# These are fixed public arithmetic parameters, not random seeds.  For a
# current ordered color pair (a,b), prime p and base beta, the message value is
# x = (beta*a + b + 1) mod p.  We retain sums of x, x^2 and x^3 modulo p.
FINGERPRINT_PARAMETERS = (
    (1_000_000_007, 911_382_323),
    (1_000_000_009, 972_663_749),
)
FINGERPRINT_MOMENTS = (1, 2, 3)
FINGERPRINT_FIELDS = 2 + len(FINGERPRINT_PARAMETERS) * len(FINGERPRINT_MOMENTS)
DEFAULT_FINGERPRINT_KEY_WORDS = 2
DEFAULT_DENSE_EDGE_LOOKUP_CAP_BYTES = 64 * 1024 * 1024
DUAL_PRIME_ROUTING = "dual-prime-moments"
FAST_EXACT_ROUTING = "uint64-two-moment-routing"


class StreamResourceError(RuntimeError):
    """A streamed exact computation exceeds an explicit resource cap."""


@dataclass(slots=True)
class StreamModel:
    """The resident data needed to rebuild orbital relation rows."""

    plan: OrbitalPlan
    transporters: np.ndarray
    relation_by_source: np.ndarray
    edge_codes: np.ndarray
    dense_edge_lookup: np.ndarray | None
    point_sources: np.ndarray
    atomic_colors: np.ndarray
    build_seconds: float

    @property
    def orbital_count(self) -> int:
        return self.plan.orbital_count

    @property
    def carrier_order(self) -> int:
        return self.plan.carrier_order

    @property
    def resident_numpy_bytes(self) -> int:
        return int(
            self.transporters.nbytes
            + self.relation_by_source.nbytes
            + self.edge_codes.nbytes
            + (0 if self.dense_edge_lookup is None else self.dense_edge_lookup.nbytes)
            + self.point_sources.nbytes
            + self.atomic_colors.nbytes
        )

    def audit(self) -> dict[str, Any]:
        return {
            **self.plan.audit(),
            "stream_transporters_bytes": int(self.transporters.nbytes),
            "stream_relation_by_source_bytes": int(self.relation_by_source.nbytes),
            "stream_edge_codes_bytes": int(self.edge_codes.nbytes),
            "stream_dense_edge_lookup_bytes": (
                0 if self.dense_edge_lookup is None else int(self.dense_edge_lookup.nbytes)
            ),
            "stream_point_sources_bytes": int(self.point_sources.nbytes),
            "stream_atomic_colors_bytes": int(self.atomic_colors.nbytes),
            "stream_additional_resident_numpy_bytes": self.resident_numpy_bytes,
            "stream_build_seconds": self.build_seconds,
        }


def _offsets(plan: OrbitalPlan) -> np.ndarray:
    counts = np.fromiter(
        (len(sizes) for sizes in plan.stabilizer_sizes),
        dtype=np.uint64,
        count=len(plan.stabilizer_sizes),
    )
    offsets = np.empty(len(counts), dtype=np.uint64)
    if len(counts):
        offsets[0] = 0
        if len(counts) > 1:
            offsets[1:] = np.cumsum(counts[:-1], dtype=np.uint64)
    if len(counts) and int(offsets[-1] + counts[-1]) != plan.orbital_count:
        raise AssertionError("point-stabilizer offsets do not sum to q")
    return offsets


def _stream_relation_bytes(plan: OrbitalPlan) -> int:
    """Bytes for the dense point-orbit-by-target map, not the q-by-n map."""

    dtype = np.uint16 if plan.orbital_count <= np.iinfo(np.uint16).max else np.uint32
    return len(plan.edge_orbit_sizes) * plan.carrier_order * np.dtype(dtype).itemsize


def _transporter_bytes(plan: OrbitalPlan) -> int:
    dtype = np.uint16 if plan.predecessor.order < 65535 else np.uint32
    return plan.carrier_order * plan.predecessor.order * np.dtype(dtype).itemsize


def _dense_edge_lookup_bytes(
    plan: OrbitalPlan,
    cap_bytes: int = DEFAULT_DENSE_EDGE_LOOKUP_CAP_BYTES,
) -> int:
    required = plan.predecessor.order**2 * np.dtype(np.int32).itemsize
    return required if required <= cap_bytes else 0


def _stream_preflight(
    plans: tuple[OrbitalPlan, OrbitalPlan],
    *,
    batch_size: int,
    signature_cap_bytes: int,
    side_workers: int = 1,
    exact_batches_in_flight: int = 1,
    fingerprint_key_words: int = FINGERPRINT_FIELDS,
    routing_profile: str = DUAL_PRIME_ROUTING,
) -> dict[str, int | float]:
    if side_workers not in {1, 2}:
        raise ValueError("side workers must be one or two")
    if exact_batches_in_flight not in {1, 2}:
        raise ValueError("exact batches in flight must be one or two")
    if exact_batches_in_flight > 1 and side_workers != 2:
        raise ValueError("pipelined exact batches require two side workers")
    if fingerprint_key_words not in {DEFAULT_FINGERPRINT_KEY_WORDS, FINGERPRINT_FIELDS}:
        raise ValueError("fingerprint key words must be two or the full field count")
    if routing_profile not in {DUAL_PRIME_ROUTING, FAST_EXACT_ROUTING}:
        raise ValueError("unknown fingerprint routing profile")
    if routing_profile == FAST_EXACT_ROUTING and fingerprint_key_words != 2:
        raise ValueError("fast exact routing emits exactly two uint64 words")
    q_total = sum(plan.orbital_count for plan in plans)
    cells = sum(plan.orbital_count * plan.carrier_order for plan in plans)
    relation_bytes = sum(_stream_relation_bytes(plan) for plan in plans)
    transporter_bytes = sum(_transporter_bytes(plan) for plan in plans)
    dense_edge_lookup_bytes = sum(_dense_edge_lookup_bytes(plan) for plan in plans)
    metadata_bytes = sum(
        plan.orbital_sources.nbytes
        + plan.orbital_targets.nbytes
        + plan.orbital_weights.nbytes
        + 2 * plan.carrier_order * np.dtype(np.int64).itemsize
        for plan in plans
    )
    # Fingerprints, np.unique working copies/inverses, current/next colors and
    # row reconstruction temporaries.  The coefficient is intentionally
    # conservative for NumPy advanced-indexing copies.
    fingerprint_workspace_bytes = (
        4 * q_total * fingerprint_key_words * np.dtype(np.uint64).itemsize + 32 * q_total
    )
    largest_carrier = max(plan.carrier_order for plan in plans)
    batch_workspace_bytes = 128 * batch_size * largest_carrier
    concurrent_exact_batch_tasks = side_workers * exact_batches_in_flight
    parallel_batch_workspace_bytes = (concurrent_exact_batch_tasks - 1) * batch_workspace_bytes
    estimated_working_set_bytes = (
        relation_bytes
        + transporter_bytes
        + dense_edge_lookup_bytes
        + metadata_bytes
        + fingerprint_workspace_bytes
        + batch_workspace_bytes
        + parallel_batch_workspace_bytes
        + signature_cap_bytes
    )
    return {
        "joint_orbitals": q_total,
        "joint_replacement_cells_per_pass": cells,
        "stream_relation_bytes": relation_bytes,
        "transporter_bytes": transporter_bytes,
        "dense_edge_lookup_bytes": dense_edge_lookup_bytes,
        "orbital_metadata_bytes": metadata_bytes,
        "fingerprint_workspace_bytes": fingerprint_workspace_bytes,
        "fingerprint_key_words": fingerprint_key_words,
        "routing_profile": routing_profile,
        "batch_workspace_bytes": batch_workspace_bytes,
        "side_workers": side_workers,
        "exact_batches_in_flight": exact_batches_in_flight,
        "concurrent_exact_batch_tasks": concurrent_exact_batch_tasks,
        "parallel_batch_workspace_bytes": parallel_batch_workspace_bytes,
        "signature_cache_cap_bytes": signature_cap_bytes,
        # This is a conservative accounting estimate for retained and batched
        # NumPy payloads, not a rigorous process-RSS upper bound.  It excludes
        # interpreter/runtime baselines and transient pynauty allocations.
        "estimated_working_set_bytes": estimated_working_set_bytes,
    }


def build_stream_model(
    plan: OrbitalPlan,
    *,
    dense_edge_lookup_cap_bytes: int = DEFAULT_DENSE_EDGE_LOOKUP_CAP_BYTES,
) -> StreamModel:
    started = time.perf_counter()
    relation_dtype: Any = np.uint16 if plan.orbital_count <= np.iinfo(np.uint16).max else np.uint32
    offsets = _offsets(plan)
    relation_by_source = np.stack(
        [
            (offset + labels.astype(np.uint64)).astype(relation_dtype)
            for offset, labels in zip(offsets, plan.stabilizer_labels, strict=True)
        ],
        axis=0,
    )
    if relation_by_source.shape != (
        len(plan.edge_orbit_sizes),
        plan.carrier_order,
    ):
        raise AssertionError("stream relation map has the wrong shape")
    transporters = _canonical_transporters(plan)
    dense_edge_lookup = None
    if _dense_edge_lookup_bytes(plan, dense_edge_lookup_cap_bytes):
        dense_edge_lookup = np.full(
            (plan.predecessor.order, plan.predecessor.order), -1, dtype=np.int32
        )
        edge_indices = np.arange(plan.predecessor.edge_count, dtype=np.int32)
        left, right = plan.predecessor.endpoints.T
        dense_edge_lookup[left, right] = edge_indices
        dense_edge_lookup[right, left] = edge_indices

    sources = plan.orbital_sources.astype(np.int64, copy=False)
    targets = plan.orbital_targets.astype(np.int64, copy=False)
    bases = np.asarray(plan.edge_orbit_bases, dtype=np.int64)[sources]
    base_ends = plan.predecessor.endpoints[bases]
    target_ends = plan.predecessor.endpoints[targets]
    diagonal = bases == targets
    incident = (
        (base_ends[:, 0] == target_ends[:, 0])
        | (base_ends[:, 0] == target_ends[:, 1])
        | (base_ends[:, 1] == target_ends[:, 0])
        | (base_ends[:, 1] == target_ends[:, 1])
    )
    atomic = np.where(diagonal, 0, np.where(incident, 1, 2)).astype(np.uint32)
    represented = relation_by_source[sources, targets]
    if not np.array_equal(represented.astype(np.int64), np.arange(plan.orbital_count)):
        raise AssertionError("orbital enumeration and relation map disagree")
    return StreamModel(
        plan=plan,
        transporters=transporters,
        relation_by_source=relation_by_source,
        edge_codes=_edge_codes(plan.predecessor),
        dense_edge_lookup=dense_edge_lookup,
        point_sources=plan.edge_orbit_labels.astype(np.int64),
        atomic_colors=atomic,
        build_seconds=time.perf_counter() - started,
    )


def _relation_rows(
    model: StreamModel, orbital_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return relation(z,y) and relation(x,z) rows for representatives (x,y)."""

    plan = model.plan
    indices = np.asarray(orbital_indices, dtype=np.int64)
    sources = plan.orbital_sources[indices].astype(np.int64, copy=False)
    targets = plan.orbital_targets[indices].astype(np.int64, copy=False)
    endpoints = plan.predecessor.endpoints[targets]
    # Advanced indexing gives carrier x batch; transpose to batch x carrier.
    transformed_left = model.transporters[:, endpoints[:, 0]].T
    transformed_right = model.transporters[:, endpoints[:, 1]].T
    if model.dense_edge_lookup is None:
        mapped_targets = _lookup_edges(
            plan.predecessor,
            model.edge_codes,
            transformed_left,
            transformed_right,
        )
    else:
        mapped_targets = model.dense_edge_lookup[transformed_left, transformed_right]
        if np.any(mapped_targets < 0):
            raise AssertionError("an automorphism sent an edge to a nonedge")
    first = model.relation_by_source[model.point_sources[np.newaxis, :], mapped_targets]
    second = model.relation_by_source[sources]
    return first, second


def _iter_batches(indices: np.ndarray, batch_size: int) -> Iterable[np.ndarray]:
    for start in range(0, len(indices), batch_size):
        yield indices[start : start + batch_size]


def _fingerprints(
    model: StreamModel,
    colors: np.ndarray,
    *,
    batch_size: int,
    key_words: int = FINGERPRINT_FIELDS,
    routing_profile: str = DUAL_PRIME_ROUTING,
) -> np.ndarray:
    if routing_profile == FAST_EXACT_ROUTING:
        if key_words != DEFAULT_FINGERPRINT_KEY_WORDS:
            raise ValueError("fast exact routing emits exactly two uint64 words")
        return _fast_exact_routing_keys(model, colors, batch_size=batch_size)
    if routing_profile != DUAL_PRIME_ROUTING:
        raise ValueError("unknown fingerprint routing profile")
    if key_words not in {DEFAULT_FINGERPRINT_KEY_WORDS, FINGERPRINT_FIELDS}:
        raise ValueError("fingerprint key words must be two or the full field count")
    output = np.empty((model.orbital_count, key_words), dtype=np.uint64)
    all_indices = np.arange(model.orbital_count, dtype=np.int64)
    for indices in _iter_batches(all_indices, batch_size):
        first_relations, second_relations = _relation_rows(model, indices)
        first = colors[first_relations].astype(np.uint64, copy=False)
        second = colors[second_relations].astype(np.uint64, copy=False)
        # ``indices`` is an integer array, so ``output[indices]`` is a copy,
        # not a writable view.  Build the block locally and assign it back.
        block = np.empty((len(indices), FINGERPRINT_FIELDS), dtype=np.uint64)
        block[:, 0] = colors[indices]
        block[:, 1] = model.carrier_order
        field = 2
        for raw_prime, raw_base in FINGERPRINT_PARAMETERS:
            prime = np.uint64(raw_prime)
            base = np.uint64(raw_base)
            values = (first * base + second + np.uint64(1)) % prime
            power = values
            for moment in FINGERPRINT_MOMENTS:
                if moment > 1:
                    power = (power * values) % prime
                block[:, field] = np.sum(power, axis=1, dtype=np.uint64) % prime
                field += 1
        if field != FINGERPRINT_FIELDS:
            raise AssertionError("fingerprint field count mismatch")
        output[indices] = block if key_words == FINGERPRINT_FIELDS else _compress_keys(block)
    return output


def _splitmix64(values: np.ndarray) -> np.ndarray:
    """Fixed uint64 mixer used only to route rows to literal verification."""

    mixed = values + np.uint64(0x9E3779B97F4A7C15)
    mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return mixed ^ (mixed >> np.uint64(31))


def _compress_keys(fields: np.ndarray) -> np.ndarray:
    """Map full deterministic fields to two merge-only routing words."""

    values = np.asarray(fields, dtype=np.uint64)
    if values.ndim != 2 or values.shape[1] != FINGERPRINT_FIELDS:
        raise ValueError("full fingerprint fields have the wrong shape")
    return _compress_routing_fields(values)


def _compress_routing_fields(fields: np.ndarray) -> np.ndarray:
    """Compress any fixed-width deterministic routing tuple to two words."""

    values = np.asarray(fields, dtype=np.uint64)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("routing fields must be a nonempty matrix")
    first = np.full(len(values), np.uint64(0x243F6A8885A308D3), dtype=np.uint64)
    second = np.full(len(values), np.uint64(0x13198A2E03707344), dtype=np.uint64)
    for field in range(values.shape[1]):
        lane = values[:, field]
        first = _splitmix64(first ^ _splitmix64(lane + np.uint64(2 * field + 1)))
        second = _splitmix64(second ^ _splitmix64(lane + np.uint64(2 * field + 2)))
    return np.column_stack((first, second))


def _fast_exact_routing_keys(
    model: StreamModel,
    colors: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    """Compute a cheap merge-only router for collision-verified exact WL."""

    if len(colors) > np.iinfo(np.uint32).max:
        raise StreamResourceError("more than 2^32-1 current colors")
    output = np.empty((model.orbital_count, DEFAULT_FINGERPRINT_KEY_WORDS), dtype=np.uint64)
    all_indices = np.arange(model.orbital_count, dtype=np.int64)
    for indices in _iter_batches(all_indices, batch_size):
        first_relations, second_relations = _relation_rows(model, indices)
        first = colors[first_relations].astype(np.uint64, copy=False)
        second = colors[second_relations].astype(np.uint64, copy=False)
        # Color IDs are uint32, so concatenation is an injective, shared
        # ordered-pair encoding that needs no graph-local palette size.
        values = (first << np.uint64(32)) | second
        fields = np.empty((len(indices), 4), dtype=np.uint64)
        fields[:, 0] = colors[indices]
        fields[:, 1] = model.carrier_order
        fields[:, 2] = np.sum(values, axis=1, dtype=np.uint64)
        values *= values
        fields[:, 3] = np.sum(values, axis=1, dtype=np.uint64)
        output[indices] = _compress_routing_fields(fields)
    return output


def _literal_signature(
    old_color: int,
    first: np.ndarray,
    second: np.ndarray,
    color_count: int,
) -> bytes:
    if color_count > np.iinfo(np.uint32).max:
        raise StreamResourceError("more than 2^32-1 current colors")
    codes = first.astype(np.uint64) * np.uint64(color_count) + second.astype(np.uint64)
    # Equal codes are indistinguishable multiset elements, so sort stability
    # carries no semantic information.  Quicksort is materially faster for
    # these long uint64 replacement rows and yields the same canonical values.
    codes.sort(kind="quicksort")
    return _literal_signature_from_sorted(old_color, codes)


def _literal_signature_from_sorted(old_color: int, row: np.ndarray) -> bytes:
    """Encode an already-sorted exact replacement multiset."""

    if not len(row):
        return np.asarray([old_color, 0], dtype="<u8").tobytes()
    starts = np.empty(len(row), dtype=np.bool_)
    starts[0] = True
    np.not_equal(row[1:], row[:-1], out=starts[1:])
    positions = np.flatnonzero(starts)
    counts = np.diff(np.append(positions, len(row))).astype("<u8", copy=False)
    values = row[positions].astype("<u8", copy=False)
    header = np.asarray([old_color, len(values)], dtype="<u8")
    pairs = np.empty((len(values), 2), dtype="<u8")
    pairs[:, 0] = values
    pairs[:, 1] = counts
    return header.tobytes() + pairs.tobytes()


def _sorted_message_codes_for_indices(
    model: StreamModel,
    colors: np.ndarray,
    orbital_indices: np.ndarray,
    color_count: int,
) -> np.ndarray:
    """Return the complete canonical sorted message row for each orbital."""

    if color_count > np.iinfo(np.uint32).max:
        raise StreamResourceError("more than 2^32-1 current colors")
    indices = np.asarray(orbital_indices, dtype=np.int64)
    if not len(indices):
        return np.empty((0, model.carrier_order), dtype=np.uint64)
    first_relations, second_relations = _relation_rows(model, indices)
    try:
        first = colors[first_relations].astype(np.uint64, copy=False)
        second = colors[second_relations].astype(np.uint64, copy=False)
        codes = first * np.uint64(color_count) + second
        # Only the sorted numeric row is canonical; the relative order of
        # equal message codes is unobservable.
        codes.sort(axis=1, kind="quicksort")
        return codes
    finally:
        del first_relations, second_relations


def _literal_signatures_for_indices(
    model: StreamModel,
    colors: np.ndarray,
    orbital_indices: np.ndarray,
    color_count: int,
) -> list[bytes]:
    """Build canonical literal signatures with one compiled sort per batch.

    The byte representation is identical to :func:`_literal_signature`.
    Sorting a two-dimensional message-code array once avoids a separate
    ``np.unique`` call and replacement-row allocation for every orbital.
    """

    if color_count > np.iinfo(np.uint32).max:
        raise StreamResourceError("more than 2^32-1 current colors")
    indices = np.asarray(orbital_indices, dtype=np.int64)
    if not len(indices):
        return []
    codes = _sorted_message_codes_for_indices(model, colors, indices, color_count)
    return [
        _literal_signature_from_sorted(int(colors[orbital]), codes[row_index])
        for row_index, orbital in enumerate(indices)
    ]


def _joint_fingerprint_classes(
    fingerprints: tuple[np.ndarray, np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    joined = np.concatenate(fingerprints, axis=0)
    inverse, counts = _lexicographic_row_classes(joined)
    split = len(fingerprints[0])
    return (
        [inverse[:split].astype(np.uint32), inverse[split:].astype(np.uint32)],
        inverse,
        counts,
    )


def _lexicographic_row_classes(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intern fixed-width uint64 rows in exact lexicographic order.

    This is the ordering used by ``np.unique(rows, axis=0)`` but avoids its
    generic structured-row machinery.  Equality remains literal across every
    retained word; this function is only a faster canonical namespace builder.
    """

    values = np.asarray(rows, dtype=np.uint64)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("rows must be a nonempty-width uint64 matrix")
    if not len(values):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    keys = tuple(values[:, field] for field in range(values.shape[1] - 1, -1, -1))
    order = np.lexsort(keys)
    ordered = values[order]
    starts = np.empty(len(values), dtype=np.bool_)
    starts[0] = True
    starts[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    ordered_classes = np.cumsum(starts, dtype=np.int64) - 1
    inverse = np.empty(len(values), dtype=np.int64)
    inverse[order] = ordered_classes
    positions = np.flatnonzero(starts)
    counts = np.diff(np.append(positions, len(values))).astype(np.int64, copy=False)
    return inverse, counts


def _joint_fingerprints(
    models: tuple[StreamModel, StreamModel],
    colors: tuple[np.ndarray, np.ndarray] | list[np.ndarray],
    *,
    batch_size: int,
    side_workers: int,
    key_words: int = FINGERPRINT_FIELDS,
    routing_profile: str = DUAL_PRIME_ROUTING,
) -> tuple[np.ndarray, np.ndarray]:
    if side_workers == 1:
        return tuple(
            _fingerprints(
                model,
                model_colors,
                batch_size=batch_size,
                key_words=key_words,
                routing_profile=routing_profile,
            )
            for model, model_colors in zip(models, colors, strict=True)
        )
    if side_workers != 2:
        raise ValueError("side workers must be one or two")
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = tuple(
            executor.submit(
                _fingerprints,
                model,
                model_colors,
                batch_size=batch_size,
                key_words=key_words,
                routing_profile=routing_profile,
            )
            for model, model_colors in zip(models, colors, strict=True)
        )
        return tuple(future.result() for future in futures)


def _exact_classes_from_fingerprints(
    models: tuple[StreamModel, StreamModel],
    colors: tuple[np.ndarray, np.ndarray],
    fingerprints: tuple[np.ndarray, np.ndarray],
    *,
    color_count: int,
    batch_size: int,
    signature_cap_bytes: int,
    side_workers: int = 1,
    exact_batches_in_flight: int = 1,
) -> tuple[list[np.ndarray], int, dict[str, int]]:
    """Verify every non-singleton fingerprint bucket by literal equality.

    Fingerprint buckets of size two are common after joint refinement: one
    orbital from each graph.  Compare those pairs in bounded vectorized
    batches and discard their literal rows immediately.  Larger collision
    buckets are verified one at a time in a shared, collision-safe literal
    namespace and discarded before the next bucket.  Thus the signature cap
    bounds the peak retained bucket, rather than the sum over a whole round.
    """

    if side_workers not in {1, 2}:
        raise ValueError("side workers must be one or two")
    if exact_batches_in_flight not in {1, 2}:
        raise ValueError("exact batches in flight must be one or two")
    if exact_batches_in_flight > 1 and side_workers != 2:
        raise ValueError("pipelined exact batches require two side workers")

    _, joint_inverse, counts = _joint_fingerprint_classes(fingerprints)
    q_total = len(joint_inverse)
    split = models[0].orbital_count
    local_classes = np.zeros(q_total, dtype=np.uint32)
    exact_class_counts = np.ones(len(counts), dtype=np.uint32)
    peak_bucket_signature_bytes = 0
    sum_bucket_signature_bytes = 0

    class_offsets = np.empty(len(counts) + 1, dtype=np.int64)
    class_offsets[0] = 0
    np.cumsum(counts, dtype=np.int64, out=class_offsets[1:])
    positions_by_class = np.argsort(joint_inverse, kind="stable")

    executor = (
        ThreadPoolExecutor(max_workers=side_workers * exact_batches_in_flight)
        if side_workers == 2
        else None
    )
    pair_bucket_mismatches = 0

    def record_pair_comparisons(
        classes: np.ndarray,
        positions_a: np.ndarray,
        positions_b: np.ndarray,
        orbitals_a: np.ndarray,
        orbitals_b: np.ndarray,
        first_side: int,
        second_side: int,
        rows_a: np.ndarray,
        rows_b: np.ndarray,
    ) -> None:
        nonlocal pair_bucket_mismatches
        old_colors_equal = colors[first_side][orbitals_a] == colors[second_side][orbitals_b]
        equal = old_colors_equal & np.all(rows_a == rows_b, axis=1)
        for row in np.flatnonzero(~equal):
            fp_class = int(classes[row])
            position_a = int(positions_a[row])
            position_b = int(positions_b[row])
            orbital_a = int(orbitals_a[row])
            orbital_b = int(orbitals_b[row])
            signature_a = _literal_signature_from_sorted(
                int(colors[first_side][orbital_a]), rows_a[row]
            )
            signature_b = _literal_signature_from_sorted(
                int(colors[second_side][orbital_b]), rows_b[row]
            )
            if signature_a < signature_b:
                local_classes[position_b] = 1
            else:
                local_classes[position_a] = 1
            exact_class_counts[fp_class] = 2
            pair_bucket_mismatches += 1

    def compare_pair_group(
        fp_class_group: np.ndarray,
        first_positions: np.ndarray,
        second_positions: np.ndarray,
        first_side: int,
        second_side: int,
    ) -> None:
        window_size = batch_size * exact_batches_in_flight
        for window_start in range(0, len(fp_class_group), window_size):
            pending: list[tuple[Any, ...]] = []
            window_stop = min(window_start + window_size, len(fp_class_group))
            for starts in range(window_start, window_stop, batch_size):
                stop = min(starts + batch_size, window_stop)
                classes = fp_class_group[starts:stop]
                positions_a = first_positions[starts:stop]
                positions_b = second_positions[starts:stop]
                orbitals_a = positions_a - (split if first_side else 0)
                orbitals_b = positions_b - (split if second_side else 0)
                if executor is None:
                    rows_a = _sorted_message_codes_for_indices(
                        models[first_side], colors[first_side], orbitals_a, color_count
                    )
                    rows_b = _sorted_message_codes_for_indices(
                        models[second_side], colors[second_side], orbitals_b, color_count
                    )
                    record_pair_comparisons(
                        classes,
                        positions_a,
                        positions_b,
                        orbitals_a,
                        orbitals_b,
                        first_side,
                        second_side,
                        rows_a,
                        rows_b,
                    )
                    continue
                future_a = executor.submit(
                    _sorted_message_codes_for_indices,
                    models[first_side],
                    colors[first_side],
                    orbitals_a,
                    color_count,
                )
                future_b = executor.submit(
                    _sorted_message_codes_for_indices,
                    models[second_side],
                    colors[second_side],
                    orbitals_b,
                    color_count,
                )
                pending.append(
                    (
                        classes,
                        positions_a,
                        positions_b,
                        orbitals_a,
                        orbitals_b,
                        first_side,
                        second_side,
                        future_a,
                        future_b,
                    )
                )
            for (
                classes,
                positions_a,
                positions_b,
                orbitals_a,
                orbitals_b,
                pending_first_side,
                pending_second_side,
                future_a,
                future_b,
            ) in pending:
                record_pair_comparisons(
                    classes,
                    positions_a,
                    positions_b,
                    orbitals_a,
                    orbitals_b,
                    pending_first_side,
                    pending_second_side,
                    future_a.result(),
                    future_b.result(),
                )

    try:
        pair_classes = np.flatnonzero(counts == 2).astype(np.int64)
        starts = class_offsets[pair_classes]
        first_positions = positions_by_class[starts]
        second_positions = positions_by_class[starts + 1]
        pair_groups = (
            (second_positions < split, 0, 0),
            ((first_positions < split) & (second_positions >= split), 0, 1),
            (first_positions >= split, 1, 1),
        )
        for mask, first_side, second_side in pair_groups:
            compare_pair_group(
                pair_classes[mask],
                first_positions[mask],
                second_positions[mask],
                first_side,
                second_side,
            )
    finally:
        if executor is not None:
            executor.shutdown()

    # Buckets larger than two are uncommon but fully general.  Process one
    # joint bucket at a time, retaining one complete byte string per distinct
    # literal signature (never a digest).  Sorting those byte strings before
    # assigning local ranks makes the result independent of side, batch, and
    # encounter order.  Once ranks have been written to ``local_classes``, the
    # bucket and all of its bytes can be discarded.
    for fp_class_raw in np.flatnonzero(counts > 2):
        fp_class = int(fp_class_raw)
        start = int(class_offsets[fp_class])
        stop = int(class_offsets[fp_class + 1])
        bucket_positions = positions_by_class[start:stop]
        bucket: dict[bytes, int] = {}
        bucket_signature_bytes = 0

        for side, (model, model_colors) in enumerate(zip(models, colors, strict=True)):
            if side == 0:
                side_positions = bucket_positions[bucket_positions < split]
                orbitals = side_positions
            else:
                side_positions = bucket_positions[bucket_positions >= split]
                orbitals = side_positions - split
            for indices, positions in zip(
                _iter_batches(orbitals, batch_size),
                _iter_batches(side_positions, batch_size),
                strict=True,
            ):
                signatures = _literal_signatures_for_indices(
                    model, model_colors, indices, color_count
                )
                for position, signature in zip(positions, signatures, strict=True):
                    local = bucket.get(signature)
                    if local is None:
                        bucket_signature_bytes += len(signature) + 160
                        if bucket_signature_bytes > signature_cap_bytes:
                            raise StreamResourceError(
                                "bucket-local literal-signature cache exceeded cap for "
                                f"fingerprint class {fp_class}: "
                                f"{bucket_signature_bytes:,} > "
                                f"{signature_cap_bytes:,} bytes"
                            )
                        local = len(bucket)
                        bucket[signature] = local
                    local_classes[int(position)] = local

        ordered = sorted(bucket)
        insertion_to_rank = np.empty(len(ordered), dtype=np.uint32)
        for rank, signature in enumerate(ordered):
            insertion_to_rank[bucket[signature]] = rank
        local_classes[bucket_positions] = insertion_to_rank[local_classes[bucket_positions]]
        exact_class_counts[fp_class] = len(ordered)
        peak_bucket_signature_bytes = max(peak_bucket_signature_bytes, bucket_signature_bytes)
        sum_bucket_signature_bytes += bucket_signature_bytes
        # Loop variables otherwise keep the last batch/signature alive until
        # the next bucket, defeating the bucket-local lifetime guarantee.
        del bucket, ordered, insertion_to_rank, signatures, signature

    # Fingerprint classes are lexicographically sorted. Within larger classes,
    # ``local_classes`` now contains the lexicographic literal-signature rank.
    # This yields the same deterministic shared color namespace as a global
    # full-signature oracle without retaining every bucket at once.
    fp_offsets = np.empty(len(counts) + 1, dtype=np.uint64)
    fp_offsets[0] = 0
    for fp_class in range(len(counts)):
        class_count = int(exact_class_counts[fp_class])
        fp_offsets[fp_class + 1] = fp_offsets[fp_class] + class_count
    next_color_count = int(fp_offsets[-1])
    if next_color_count > np.iinfo(np.uint32).max:
        raise StreamResourceError("more than 2^32-1 refined colors")

    next_joint = np.empty(q_total, dtype=np.uint32)
    for position, fp_class_raw in enumerate(joint_inverse):
        fp_class = int(fp_class_raw)
        rank = int(local_classes[position])
        next_joint[position] = int(fp_offsets[fp_class]) + rank
    return (
        [next_joint[:split], next_joint[split:]],
        next_color_count,
        {
            "fingerprint_classes": int(len(counts)),
            "fingerprint_singletons": int(np.count_nonzero(counts == 1)),
            "streamed_pair_buckets": int(np.count_nonzero(counts == 2)),
            "streamed_pair_bucket_mismatches": pair_bucket_mismatches,
            "retained_large_buckets": int(np.count_nonzero(counts > 2)),
            "verified_non_singleton_rows": int(np.sum(counts[counts > 1])),
            # Retained bytes are bucket-local, so this backward-compatible
            # field now reports the peak amount resident at one time.
            "retained_literal_signature_bytes": peak_bucket_signature_bytes,
            "peak_bucket_literal_signature_bytes": peak_bucket_signature_bytes,
            "sum_bucket_literal_signature_bytes": sum_bucket_signature_bytes,
        },
    )


def _weighted_histogram(colors: np.ndarray, weights: np.ndarray, color_count: int) -> np.ndarray:
    histogram = np.zeros(color_count, dtype=np.int64)
    np.add.at(histogram, colors, weights)
    return histogram


def _histogram_record(histogram: np.ndarray) -> dict[str, Any]:
    from hashlib import sha256

    return {
        "nonzero_colors": int(np.count_nonzero(histogram)),
        "ordered_pairs": int(histogram.sum()),
        "sha256": sha256(np.ascontiguousarray(histogram).tobytes()).hexdigest(),
    }


def _separation_round_fields(mode: str, round_index: int | None) -> dict[str, int | None]:
    """Return mode-accurate round fields without overstating a coarsened trace."""

    if mode == "exact":
        return {"first_separating_round": round_index}
    if mode == "positive-scan":
        return {
            "first_coarsening_separating_round": round_index,
            "exact_separating_round_upper_bound": round_index,
        }
    raise ValueError("mode must be exact or positive-scan")


def _exactness_claim(mode: str) -> str:
    if mode == "exact":
        return "exact ordered-pair 2-FWL on L^depth(G)"
    if mode == "positive-scan":
        return (
            "deterministic one-sided exact-positive certificate for ordered-pair "
            "2-FWL on L^depth(G)"
        )
    raise ValueError("mode must be exact or positive-scan")


def streamed_joint_refinement(
    left: StreamModel,
    right: StreamModel,
    *,
    mode: str,
    batch_size: int,
    signature_cap_bytes: int,
    round_limit: int | None,
    side_workers: int = 1,
    exact_batches_in_flight: int = 1,
    fingerprint_key_words: int = FINGERPRINT_FIELDS,
    routing_profile: str = DUAL_PRIME_ROUTING,
) -> dict[str, Any]:
    """Run exact streamed refinement or a rigorous positive-only coarsening."""

    if mode not in {"exact", "positive-scan"}:
        raise ValueError("mode must be exact or positive-scan")
    models = (left, right)
    colors: list[np.ndarray] = [
        left.atomic_colors.copy(),
        right.atomic_colors.copy(),
    ]
    color_count = 3
    trace: list[dict[str, Any]] = []
    maximum_rounds = 10_000 if round_limit is None else round_limit
    started = time.perf_counter()
    for round_index in range(maximum_rounds + 1):
        histograms = [
            _weighted_histogram(model_colors, model.plan.orbital_weights, color_count)
            for model, model_colors in zip(models, colors, strict=True)
        ]
        distinguished = not np.array_equal(histograms[0], histograms[1])
        record: dict[str, Any] = {
            "round": round_index,
            "colors": color_count,
            "distinguished": distinguished,
            "left_histogram": _histogram_record(histograms[0]),
            "right_histogram": _histogram_record(histograms[1]),
        }
        if distinguished:
            differing = np.flatnonzero(histograms[0] != histograms[1])
            record["first_histogram_differences"] = [
                {
                    "color": int(color),
                    "left": int(histograms[0][color]),
                    "right": int(histograms[1][color]),
                }
                for color in differing[:8]
            ]
        trace.append(record)
        if distinguished:
            return {
                "distinguished": True,
                "exact_positive_certificate": True,
                "stable": False,
                **_separation_round_fields(mode, round_index),
                "stop_reason": "distinguished",
                "elapsed_seconds": time.perf_counter() - started,
                "trace": trace,
            }
        if round_limit is not None and round_index == round_limit:
            return {
                "distinguished": None,
                "exact_positive_certificate": False,
                "stable": False,
                **_separation_round_fields(mode, None),
                "stop_reason": "round_limit",
                "elapsed_seconds": time.perf_counter() - started,
                "trace": trace,
            }

        fingerprint_started = time.perf_counter()
        fingerprints = _joint_fingerprints(
            models,
            colors,
            batch_size=batch_size,
            side_workers=side_workers,
            key_words=fingerprint_key_words,
            routing_profile=routing_profile,
        )
        if mode == "positive-scan":
            next_colors, _, counts = _joint_fingerprint_classes(fingerprints)
            next_color_count = int(len(counts))
            verification = {
                "fingerprint_classes": next_color_count,
                "fingerprint_singletons": int(np.count_nonzero(counts == 1)),
                "verified_non_singleton_rows": 0,
                "retained_literal_signature_bytes": 0,
            }
        else:
            next_colors, next_color_count, verification = _exact_classes_from_fingerprints(
                models,
                (colors[0], colors[1]),
                fingerprints,
                color_count=color_count,
                batch_size=batch_size,
                signature_cap_bytes=signature_cap_bytes,
                side_workers=side_workers,
                exact_batches_in_flight=exact_batches_in_flight,
            )
        record["refinement"] = {
            **verification,
            "seconds": time.perf_counter() - fingerprint_started,
        }
        if next_color_count == color_count:
            if mode == "exact":
                return {
                    "distinguished": False,
                    "exact_positive_certificate": False,
                    "stable": True,
                    **_separation_round_fields(mode, None),
                    "stop_reason": "stable",
                    "elapsed_seconds": time.perf_counter() - started,
                    "trace": trace,
                }
            return {
                "distinguished": None,
                "exact_positive_certificate": False,
                "stable": False,
                "candidate_stable": True,
                **_separation_round_fields(mode, None),
                "stop_reason": "coarsening_stable_inconclusive",
                "elapsed_seconds": time.perf_counter() - started,
                "trace": trace,
            }
        colors = next_colors
        color_count = next_color_count
    raise AssertionError("unreachable")


def _evaluate(
    dataset: Any,
    index: int,
    *,
    depth: int,
    mode: str,
    batch_size: int,
    max_estimated_working_set_bytes: int,
    max_cells_per_pass: int,
    signature_cap_bytes: int,
    max_tower_edges: int,
    preflight_only: bool,
    round_limit: int | None,
    side_workers: int = 1,
    exact_batches_in_flight: int = 1,
    fingerprint_key_words: int = FINGERPRINT_FIELDS,
    routing_profile: str = DUAL_PRIME_ROUTING,
) -> dict[str, Any]:
    started = time.perf_counter()
    left_root = to_indexed_graph(dataset[index, 0])
    right_root = to_indexed_graph(dataset[index, 1])
    base = {
        "index": index,
        "category": category_for_index(index),
        "subcategory": subcategory_for_index(index),
        "depth": depth,
        "mode": mode,
        "left_root": _root_digest(left_root),
        "right_root": _root_digest(right_root),
    }
    try:
        left_predecessor = _predecessor(left_root, depth, max_tower_edges)
        right_predecessor = _predecessor(right_root, depth, max_tower_edges)
        left_plan = preflight_orbital_model("left", left_predecessor)
        right_plan = preflight_orbital_model("right", right_predecessor)
        plans = (left_plan, right_plan)
        preflight = _stream_preflight(
            plans,
            batch_size=batch_size,
            signature_cap_bytes=signature_cap_bytes if mode == "exact" else 0,
            side_workers=side_workers,
            exact_batches_in_flight=exact_batches_in_flight,
            fingerprint_key_words=fingerprint_key_words,
            routing_profile=routing_profile,
        )
        limits = {
            "max_estimated_working_set_bytes": max_estimated_working_set_bytes,
            "max_cells_per_pass": max_cells_per_pass,
            "max_tower_edges": max_tower_edges,
            "batch_size": batch_size,
            "side_workers": side_workers,
            "exact_batches_in_flight": exact_batches_in_flight,
            "fingerprint_key_words": fingerprint_key_words,
            "routing_profile": routing_profile,
            "signature_cap_bytes": signature_cap_bytes,
            "preflight": preflight,
        }
        plan_audits = {"left": left_plan.audit(), "right": right_plan.audit()}
        if preflight_only:
            return {
                **base,
                "status": "preflight",
                "distinguished": None,
                "plans": plan_audits,
                "limits": limits,
                "elapsed_seconds": time.perf_counter() - started,
                "runtime": runtime_metadata(),
            }
        if int(preflight["joint_replacement_cells_per_pass"]) > max_cells_per_pass:
            raise StreamResourceError(
                "one joint streamed pass needs "
                f"{int(preflight['joint_replacement_cells_per_pass']):,} cells, "
                f"above cap {max_cells_per_pass:,}"
            )
        if int(preflight["estimated_working_set_bytes"]) > max_estimated_working_set_bytes:
            raise StreamResourceError(
                "streamed working-set estimate needs "
                f"{int(preflight['estimated_working_set_bytes']):,} bytes, above cap "
                f"{max_estimated_working_set_bytes:,}"
            )
        left_model = build_stream_model(left_plan)
        right_model = build_stream_model(right_plan)
        comparison = streamed_joint_refinement(
            left_model,
            right_model,
            mode=mode,
            batch_size=batch_size,
            signature_cap_bytes=signature_cap_bytes,
            round_limit=round_limit,
            side_workers=side_workers,
            exact_batches_in_flight=exact_batches_in_flight,
            fingerprint_key_words=fingerprint_key_words,
            routing_profile=routing_profile,
        )
        return {
            **base,
            "status": ("ok" if comparison["distinguished"] is not None else "inconclusive"),
            "distinguished": comparison["distinguished"],
            "plans": plan_audits,
            "models": {"left": left_model.audit(), "right": right_model.audit()},
            "limits": limits,
            "comparison": comparison,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
        }
    except StreamResourceError as exc:
        return {
            **base,
            "status": "resource_limit",
            "distinguished": None,
            "error": str(exc),
            "plans": locals().get("plan_audits"),
            "limits": locals().get("limits"),
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
        }
    except Exception as exc:
        return {
            **base,
            "status": "error",
            "distinguished": None,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
        }


def _parse_indices(specification: str) -> tuple[int, ...]:
    indices: set[int] = set()
    for token in specification.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            raw_start, raw_end = token.split("-", 1)
            indices.update(range(int(raw_start), int(raw_end) + 1))
        else:
            indices.add(int(token))
    if not indices or min(indices) < 0 or max(indices) >= 400:
        raise ValueError("--indices must select BREC main-pair indices in [0, 400)")
    return tuple(sorted(indices))


def _result_path(output_dir: Path, mode: str, depth: int, index: int) -> Path:
    return output_dir / mode / f"r{depth}" / "pairs" / f"pair_{index:06d}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brec-path", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("results/brec_orbital_streamed"))
    parser.add_argument("--indices", default="348")
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--mode", choices=("exact", "positive-scan"), default="positive-scan")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--round-limit", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--side-workers",
        type=int,
        choices=(1, 2),
        default=2,
        help="run the independent left/right row kernels concurrently",
    )
    parser.add_argument(
        "--exact-batches-in-flight",
        type=int,
        choices=(1, 2),
        default=2,
        help=(
            "pipeline one or two bounded exact row batches; exact signatures and "
            "joint color ordering are unchanged"
        ),
    )
    parser.add_argument(
        "--fingerprint-key-words",
        type=int,
        choices=(DEFAULT_FINGERPRINT_KEY_WORDS, FINGERPRINT_FIELDS),
        default=DEFAULT_FINGERPRINT_KEY_WORDS,
        help=(
            "retain two merge-only routing words or all modular fields; exact mode "
            "always resolves collisions by literal equality"
        ),
    )
    parser.add_argument(
        "--routing-profile",
        choices=(FAST_EXACT_ROUTING, DUAL_PRIME_ROUTING),
        default=FAST_EXACT_ROUTING,
        help=(
            "choose the fast collision-verified uint64 router or the historical "
            "dual-prime moment router"
        ),
    )
    parser.add_argument(
        "--max-estimated-working-set-mb",
        "--max-estimated-peak-mb",
        dest="max_estimated_working_set_mb",
        type=int,
        default=768,
        help=(
            "cap the estimated NumPy working set; this is not a rigorous process-RSS upper bound"
        ),
    )
    parser.add_argument("--max-cells-per-pass", type=int, default=2_000_000_000)
    parser.add_argument("--signature-cache-mb", type=int, default=256)
    parser.add_argument("--max-tower-edges", type=int, default=2_000_000)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    if (
        args.depth < 1
        or args.batch_size < 1
        or args.max_estimated_working_set_mb < 1
        or args.max_cells_per_pass < 1
        or args.signature_cache_mb < 1
    ):
        parser.error("depth, batch size and resource caps must be positive")
    if args.round_limit is not None and args.round_limit < 0:
        parser.error("--round-limit must be nonnegative")
    if args.routing_profile == FAST_EXACT_ROUTING and args.fingerprint_key_words != 2:
        parser.error("the fast routing profile requires --fingerprint-key-words 2")
    if args.exact_batches_in_flight > 1 and args.side_workers != 2:
        parser.error("pipelined exact batches require --side-workers 2")

    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    settings = {
        "depth": args.depth,
        "mode": args.mode,
        "preflight_only": args.preflight_only,
        "round_limit": args.round_limit,
        "batch_size": args.batch_size,
        "side_workers": args.side_workers,
        "exact_batches_in_flight": args.exact_batches_in_flight,
        "fingerprint_key_words": args.fingerprint_key_words,
        "routing_profile": args.routing_profile,
        "max_estimated_working_set_bytes": (args.max_estimated_working_set_mb * 1024 * 1024),
        "max_cells_per_pass": args.max_cells_per_pass,
        "signature_cap_bytes": args.signature_cache_mb * 1024 * 1024,
        "max_tower_edges": args.max_tower_edges,
        "fingerprint_parameters": [
            {"prime": prime, "base": base, "moments": list(FINGERPRINT_MOMENTS)}
            for prime, base in FINGERPRINT_PARAMETERS
        ],
    }
    dataset = load_brec_artifact(args.brec_path)
    summaries: list[dict[str, Any]] = []
    for index in _parse_indices(args.indices):
        path = _result_path(args.output_dir, args.mode, args.depth, index)
        if path.is_file() and not args.rerun:
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if (
                    cached.get("schema") == SCHEMA
                    and cached.get("content_sha256") == content_sha256(cached)
                    and cached.get("dataset_sha256") == BREC_ARTIFACT_SHA256
                    and cached.get("source_sha256") == source["sha256"]
                    and cached.get("settings") == settings
                ):
                    summaries.append(cached["result"])
                    continue
            except (OSError, ValueError, KeyError):
                pass
        result = _evaluate(
            dataset,
            index,
            depth=args.depth,
            mode=args.mode,
            batch_size=args.batch_size,
            max_estimated_working_set_bytes=settings["max_estimated_working_set_bytes"],
            max_cells_per_pass=args.max_cells_per_pass,
            signature_cap_bytes=settings["signature_cap_bytes"],
            max_tower_edges=args.max_tower_edges,
            preflight_only=args.preflight_only,
            round_limit=args.round_limit,
            side_workers=args.side_workers,
            exact_batches_in_flight=args.exact_batches_in_flight,
            fingerprint_key_words=args.fingerprint_key_words,
            routing_profile=args.routing_profile,
        )
        payload = {
            "schema": SCHEMA,
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "source": source,
            "source_sha256": source["sha256"],
            "settings": settings,
            "result": result,
            "exactness": {
                "claim": _exactness_claim(args.mode),
                "quotient_domain": "full automorphism ordered-pair orbitals",
                "initial_colors": "ordinary diagonal/edge/nonedge only",
                "messages": "every replacement carrier vertex counted",
                "namespace": "one deterministic joint namespace across both graphs",
                "streaming": "relation rows rebuilt in bounded batches; q-by-n table absent",
                "parallelism": (
                    "left/right kernels may run concurrently; canonical rows and joint "
                    "color interning are unchanged"
                ),
                "exact_mode": (
                    "fingerprint singleton uniqueness plus complete literal-byte equality "
                    "inside every non-singleton bucket"
                ),
                "positive_scan": (
                    "deterministic coarsening of exact WL; histogram differences are "
                    "exact positive certificates and give an upper bound on the exact "
                    "first separating round; equality is inconclusive"
                ),
                "memory_accounting": (
                    "estimated NumPy working set only; not a rigorous process-RSS bound"
                ),
                "fingerprints": settings["fingerprint_parameters"],
                "routing_key": (
                    f"{settings['fingerprint_key_words']} deterministic uint64 words; "
                    "collisions merge routing buckets only"
                ),
                "routing_profile": settings["routing_profile"],
            },
        }
        atomic_write_json(path, payload)
        summaries.append(result)
        print(
            json.dumps(
                {
                    "index": index,
                    "depth": args.depth,
                    "mode": args.mode,
                    "status": result["status"],
                    "distinguished": result["distinguished"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "path": str(path),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    print(
        json.dumps(
            {
                "depth": args.depth,
                "mode": args.mode,
                "pairs": len(summaries),
                "status_counts": {
                    status: sum(result["status"] == status for result in summaries)
                    for status in sorted({result["status"] for result in summaries})
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
