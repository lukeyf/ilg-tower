"""Audit Boolean cycle-space compression for depth-three BREC CFI pairs.

The script builds the exact cycle-flip action on the pinned BREC CFI mates,
lifts its generators functorially through three line-graph vertex carriers,
and computes the orbit/stabilizer statistics needed by a Walsh--Hadamard
implementation of the deterministic coherent-count screen.  The default CLI
is a cheap preflight; ``--evaluate`` runs the source-bound, resumable positive
scan after strict memory/work gates.

For point orbits ``A/H_i`` of the elementary abelian cycle group ``A``, define
``I_chi = {i | chi vanishes on H_i}``.  The two central preflight quantities
are

``Q_A = sum_chi |I_chi|^2`` and ``P_A = sum_chi |I_chi|^3``.

``Q_A`` is the number of ordered-pair orbitals represented by the Fourier
blocks; ``P_A`` is the scalar block-multiplication work of one product.  Both
are computed from stabilizer bases without materializing an ordered-pair
table.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import shutil
import sys
import tempfile
import threading
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.audit_cfi_backbones import (
    CFI_BASE_GRAPH6,
    decode_graph6,
)
from experiments.brec.audit_cfi_backbones import (
    SCHEMA as BACKBONE_SCHEMA,
)
from experiments.brec.audit_streamed_orbital_depth import (
    FINGERPRINT_FIELDS,
    FINGERPRINT_MOMENTS,
    FINGERPRINT_PARAMETERS,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    load_brec_artifact,
)
from ilg_tower.graphs import IndexedGraph, LineGraphLimits, index_graph, line_graph_once

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = Path("results/brec_cfi_backbone_manifest.json")
SCHEMA = "ilg-tower-brec-cfi-cycle-wht-preflight-v1"
PAIR_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-pair-v1"
REPORT_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-report-v1"
SEQUENTIAL_PAIR_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-sequential-rebuild-pair-v1"
SEQUENTIAL_REPORT_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-sequential-rebuild-report-v1"
SPAWNED_PAIR_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-spawned-rebuild-pair-v1"
SPAWNED_REPORT_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-spawned-rebuild-report-v1"
SPAWNED_PRIME1_PAIR_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-spawned-prime1-pair-v1"
SPAWNED_PRIME1_REPORT_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-spawned-prime1-report-v1"
SPAWN_WORKER_REQUEST_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-side-worker-request-v1"
SPAWN_WORKER_RESULT_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-side-worker-result-v1"
SPAWN_COMPILED_SIDE_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-compiled-side-v2"
SPAWN_PRIME1_STAGE_SCHEMA = "ilg-tower-brec-cfi-cycle-wht-prime1-stage-v2"
DEFAULT_WORKING_SET_CAP = 768 * 1024 * 1024
DEFAULT_PRODUCT_TERM_CAP = 20_000_000_000
DEFAULT_IPC_DISK_CAP = 4 * 1024 * 1024 * 1024
IPC_DISK_HEADROOM_BYTES = 64 * 1024 * 1024
DEFAULT_OUTPUT_DIR = Path("results/brec_cfi_cycle_wht")
DEFAULT_REFERENCE_DIR = Path("results/streamed_orbital_prototype/positive-scan/r3/pairs")
UINT64_BLOCK_FIELDS = 8
GEMM_LIMB_BITS = 13
GEMM_LIMB_BASE = 1 << GEMM_LIMB_BITS
GEMM_ROW_TILE = 512
GEMM_SCRATCH_BYTES_PER_ENTRY = 64
FLOAT64_EXACT_INTEGER_LIMIT = 1 << 53
TRANSFORM_ROW_CHUNK = 1 << 14
TRANSFORM_ENTRY_CHUNK = 1 << 22
COMPRESSED_KEY_PARAMETERS = (
    (1_000_000_007, 911_382_323),
    (1_000_000_009, 972_663_749),
)
LEGACY_PEAK_BYTES_PER_ORBITAL = 704
COMPRESSED_PEAK_BYTES_PER_ORBITAL = 512
# Two clean pair343 sequential calibrations observed 551,157,760 and
# 664,207,360 peak bytes. Charging 800 bytes per active-side orbital (plus
# the separately retained/scratch terms below) models 678,504,960 bytes
# before launch headroom, exceeding both observations despite allocator/BLAS
# run-to-run variation.
SEQUENTIAL_ACTIVE_BYTES_PER_ORBITAL = 800
SEQUENTIAL_RETAINED_BYTES_PER_ORBITAL = 48
SPAWNED_CHILD_BYTES_PER_ORBITAL = 800
# Source-bound staged-prime-one controls measured the Q-dependent active-child
# slopes at 226.72 B/orbital (initialization) and 206.55 B/orbital (finish) on
# the original small controls, so 288 B/orbital remains the small-Q bound.
# Across the later 2.5M--71.5M-orbital controls, the original streamed stages,
# row-tiled GEMM, and fused inverse accumulation were bounded by 40 B/orbital
# + 512 MiB. Exact uint32 stage/Fourier/product storage, uint16 weights, and
# segment-start transform plans remove at least eight resident bytes per
# active orbital at the relevant finish high-water, yielding the conservative
# 32 B/orbital packed envelope below. Pair344 independently measured 877 MB
# versus its 1.19 GB modeled child phase. Product scratch, retained state,
# interning, the final 128 MiB launch margin, and the live child RSS watchdog
# remain separately charged.
SPAWNED_PRIME1_CHILD_BYTES_PER_ORBITAL = 288
SPAWNED_PRIME1_CANDIDATE_BYTES_PER_ORBITAL = 288
SPAWNED_PRIME1_AFFINE_BYTES_PER_ORBITAL = 32
SPAWNED_PRIME1_AFFINE_BASE_BYTES = 512 * 1024 * 1024
# Two concurrent initialization controls are bounded by the sum of their
# source-bound high-water marks: 40 B/Q plus a 2 GiB combined runtime/build
# intercept covers the 8.7M--60.9M-orbital controls, including independent
# model compilers.  Retained parent state and launch headroom remain separate.
SPAWNED_PARALLEL_INITIALIZE_BYTES_PER_ORBITAL = 40
SPAWNED_PARALLEL_INITIALIZE_BASE_BYTES = 2 * 1024**3
SPAWNED_RETAINED_BYTES_PER_ORBITAL = 5
# Pair333/pair343 interning measured a 58.44 B/joint-orbital slope; round up.
SPAWNED_PARENT_INTERN_BYTES_PER_ORBITAL = 64
# Prime-one canonicalization uses a fixed 1e9-bit presence table plus exact
# prefix ranks instead of sorting Q_left+Q_right keys. Pair341 measured
# 1,994,211,328 bytes over 143,033,084 keys; 12 B/key + 512 MiB exceeds that
# high-water while retaining a separate 128 MiB launch margin.
SPAWNED_PRIME1_INTERN_BYTES_PER_ORBITAL = 12
SPAWNED_PRIME1_INTERN_BASE_BYTES = 512 * 1024**2
SPAWNED_COMPILED_DISK_BYTES_PER_ORBITAL = 24
LAUNCH_MEMORY_HEADROOM_BYTES = 128 * 1024 * 1024
REFERENCE_SCHEMAS = {
    "ilg-tower-brec-streamed-orbital-depth-v1",
    "ilg-tower-brec-streamed-orbital-depth-v2",
}
SOURCE_PATHS = (
    "src/ilg_tower/graphs.py",
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_streamed_orbital_depth.py",
    "experiments/brec/audit_cfi_cycle_wht.py",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def gf2_row_basis(words: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Return a deterministic echelon basis for bit-vector rows."""

    pivots: dict[int, int] = {}
    for raw_word in words:
        word = int(raw_word)
        while word:
            pivot = word.bit_length() - 1
            previous = pivots.get(pivot)
            if previous is None:
                pivots[pivot] = word
                break
            word ^= previous
    return tuple(pivots[pivot] for pivot in sorted(pivots, reverse=True))


def gf2_rank(words: list[int] | tuple[int, ...]) -> int:
    """Return the binary rank of integer-encoded rows."""

    return len(gf2_row_basis(words))


def _tree_path_mask(tree_adjacency: list[list[tuple[int, int]]], start: int, target: int) -> int:
    """Return the edge mask of the unique path in a tree."""

    stack = [(start, -1, 0)]
    while stack:
        vertex, parent, mask = stack.pop()
        if vertex == target:
            return mask
        for neighbor, edge_index in tree_adjacency[vertex]:
            if neighbor != parent:
                stack.append((neighbor, vertex, mask ^ (1 << edge_index)))
    raise AssertionError("spanning-tree path is missing")


def cycle_basis_masks(
    vertex_count: int, base_edges: tuple[tuple[int, int], ...]
) -> tuple[int, ...]:
    """Build the lexicographic fundamental-cycle basis of a connected base."""

    parent = list(range(vertex_count))

    def find(vertex: int) -> int:
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    tree_indices: list[int] = []
    chord_indices: list[int] = []
    for edge_index, (left, right) in enumerate(base_edges):
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            chord_indices.append(edge_index)
        else:
            parent[right_root] = left_root
            tree_indices.append(edge_index)
    _require(
        len(tree_indices) == vertex_count - 1,
        "recovered CFI base must be connected",
    )
    tree_adjacency: list[list[tuple[int, int]]] = [[] for _ in range(vertex_count)]
    for edge_index in tree_indices:
        left, right = base_edges[edge_index]
        tree_adjacency[left].append((right, edge_index))
        tree_adjacency[right].append((left, edge_index))
    basis = tuple(
        (1 << chord) ^ _tree_path_mask(tree_adjacency, base_edges[chord][0], base_edges[chord][1])
        for chord in chord_indices
    )
    expected_dimension = len(base_edges) - vertex_count + 1
    _require(len(basis) == expected_dimension, "cycle-space dimension mismatch")
    _require(gf2_rank(basis) == expected_dimension, "cycle basis is dependent")
    for mask in basis:
        parity = [0] * vertex_count
        for edge_index, (left, right) in enumerate(base_edges):
            if (mask >> edge_index) & 1:
                parity[left] ^= 1
                parity[right] ^= 1
        _require(not any(parity), "cycle basis vector has odd incidence")
    return basis


def _coordinate_key(record: dict[str, Any]) -> tuple[Any, ...]:
    kind = record["kind"]
    if kind == "port":
        return (
            "port",
            int(record["base_vertex"]),
            int(record["base_edge_index"]),
            int(record["bit"]),
        )
    _require(kind == "middle", "unknown standard-CFI coordinate")
    return (
        "middle",
        int(record["base_vertex"]),
        tuple(int(edge) for edge in record["even_subset_edge_indices"]),
    )


def root_cycle_permutation(
    coordinate_records: list[dict[str, Any]],
    base_edges: tuple[tuple[int, int], ...],
    edge_mask: int,
) -> np.ndarray:
    """Return one cycle flip on generated standard-CFI coordinates."""

    keys = tuple(_coordinate_key(record) for record in coordinate_records)
    key_to_vertex = {key: vertex for vertex, key in enumerate(keys)}
    _require(len(key_to_vertex) == len(keys), "duplicate CFI coordinate")
    selected_at_vertex: list[set[int]] = [set() for _ in range(1 + max(max(e) for e in base_edges))]
    for edge_index, (left, right) in enumerate(base_edges):
        if (edge_mask >> edge_index) & 1:
            selected_at_vertex[left].add(edge_index)
            selected_at_vertex[right].add(edge_index)
    permutation = np.empty(len(keys), dtype=np.int64)
    for vertex, key in enumerate(keys):
        if key[0] == "port":
            _, base_vertex, edge_index, bit = key
            mapped = (
                "port",
                base_vertex,
                edge_index,
                bit ^ ((edge_mask >> edge_index) & 1),
            )
        else:
            _, base_vertex, subset = key
            mapped_subset = tuple(
                sorted(set(subset).symmetric_difference(selected_at_vertex[base_vertex]))
            )
            mapped = ("middle", base_vertex, mapped_subset)
        permutation[vertex] = key_to_vertex[mapped]
    _require(
        np.array_equal(np.sort(permutation), np.arange(len(permutation))),
        "root cycle action is not a permutation",
    )
    _require(
        np.array_equal(permutation[permutation], np.arange(len(permutation))),
        "root cycle generator is not an involution",
    )
    return permutation


def transport_root_permutation(
    generated_permutation: np.ndarray,
    mapping_record: dict[str, Any],
) -> np.ndarray:
    """Transport a generated-coordinate permutation to pinned dataset indices."""

    generated_to_dataset = np.asarray(mapping_record["generated_to_dataset"], dtype=np.int64)
    dataset_to_generated = np.asarray(mapping_record["dataset_to_generated"], dtype=np.int64)
    _require(bool(mapping_record["adjacency_verified"]), "coordinate map lacks adjacency audit")
    serialized_mapping = json.dumps(
        {
            "dataset_to_generated": mapping_record["dataset_to_generated"],
            "generated_to_dataset": mapping_record["generated_to_dataset"],
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    _require(
        sha256(serialized_mapping).hexdigest() == mapping_record["mapping_sha256"],
        "coordinate-map digest is invalid",
    )
    _require(
        len(generated_permutation) == len(generated_to_dataset) == len(dataset_to_generated),
        "coordinate-map order mismatch",
    )
    transported = generated_to_dataset[generated_permutation[dataset_to_generated]]
    _require(
        np.array_equal(np.sort(transported), np.arange(len(transported))),
        "transported root action is not a permutation",
    )
    return transported


def line_history_pairs(root: IndexedGraph, depth: int = 3) -> tuple[np.ndarray, ...]:
    """Return child-pair tables for line vertices through ``depth``."""

    _require(depth >= 1, "line-history depth must be positive")
    limits = LineGraphLimits(max_vertices=250_000, max_edges=8_000_000)
    current = root
    result: list[np.ndarray] = []
    for current_depth in range(1, depth + 1):
        result.append(current.endpoints)
        if current_depth < depth:
            current = line_graph_once(current, limits=limits)
    return tuple(result)


def lift_permutation(previous_permutation: np.ndarray, child_pairs: np.ndarray) -> np.ndarray:
    """Lift a permutation to the unordered-edge carrier encoded by child pairs."""

    previous_order = len(previous_permutation)
    codes = child_pairs[:, 0] * previous_order + child_pairs[:, 1]
    mapped = previous_permutation[child_pairs]
    mapped.sort(axis=1)
    mapped_codes = mapped[:, 0] * previous_order + mapped[:, 1]
    lifted = np.searchsorted(codes, mapped_codes)
    _require(
        np.all(lifted < len(codes)) and np.array_equal(codes[lifted], mapped_codes),
        "permutation does not preserve the line carrier",
    )
    _require(
        np.array_equal(np.sort(lifted), np.arange(len(lifted))),
        "lifted action is not a permutation",
    )
    return lifted.astype(np.int64, copy=False)


def lift_generators(
    root_generators: tuple[np.ndarray, ...],
    history_pairs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, ...]:
    """Lift every cycle generator through all supplied line-history levels."""

    lifted = list(root_generators)
    for pairs in history_pairs:
        lifted = [lift_permutation(permutation, pairs) for permutation in lifted]
    return tuple(lifted)


@dataclass(frozen=True, slots=True)
class OrbitData:
    representatives: tuple[int, ...]
    sizes: tuple[int, ...]
    stabilizers: tuple[tuple[int, ...], ...]
    point_orbit_labels: np.ndarray
    transporter_words: np.ndarray


def orbit_stabilizers(generators: tuple[np.ndarray, ...], order: int) -> OrbitData:
    """Enumerate point orbits and exact stabilizer subspaces by transporter BFS."""

    beta = len(generators)
    _require(beta > 0, "cycle action must have positive dimension")
    _require(beta <= 16, "uint16 transporter words overflow")
    _require(all(len(permutation) == order for permutation in generators), "action order mismatch")
    visited = np.zeros(order, dtype=np.bool_)
    transporter = np.zeros(order, dtype=np.uint16)
    point_orbit_labels = np.empty(order, dtype=np.uint32)
    representatives: list[int] = []
    sizes: list[int] = []
    stabilizers: list[tuple[int, ...]] = []
    group_order = 1 << beta
    for representative in range(order):
        if visited[representative]:
            continue
        orbit_index = len(representatives)
        representatives.append(representative)
        visited[representative] = True
        transporter[representative] = 0
        point_orbit_labels[representative] = orbit_index
        queue: deque[int] = deque([representative])
        members = 0
        discrepancies: list[int] = []
        while queue:
            vertex = queue.popleft()
            members += 1
            word = int(transporter[vertex])
            for generator_index, permutation in enumerate(generators):
                neighbor = int(permutation[vertex])
                neighbor_word = word ^ (1 << generator_index)
                if not visited[neighbor]:
                    visited[neighbor] = True
                    transporter[neighbor] = neighbor_word
                    point_orbit_labels[neighbor] = orbit_index
                    queue.append(neighbor)
                else:
                    discrepancy = neighbor_word ^ int(transporter[neighbor])
                    if discrepancy:
                        discrepancies.append(discrepancy)
        basis = gf2_row_basis(discrepancies)
        _require(
            members * (1 << len(basis)) == group_order,
            "orbit-stabilizer identity failed",
        )
        sizes.append(members)
        stabilizers.append(basis)
    _require(sum(sizes) == order, "point orbits do not cover the carrier")
    return OrbitData(
        tuple(representatives),
        tuple(sizes),
        tuple(stabilizers),
        point_orbit_labels,
        transporter,
    )


def gf2_coset_representative(word: int, subspace_basis: tuple[int, ...]) -> int:
    """Return the minimum integer in ``word + span(subspace_basis)``.

    ``gf2_row_basis`` supplies one row per pivot in descending pivot order.
    Clearing those pivots from most to least significant gives the unique
    quotient coordinate with every pivot bit zero, hence the minimum integer
    in the coset.  This convention is independent of the input basis order.
    """

    remainder = int(word)
    for row in gf2_row_basis(subspace_basis):
        if remainder & (1 << (row.bit_length() - 1)):
            remainder ^= row
    return remainder


def _word_image(generators: tuple[np.ndarray, ...], word: int, vertex: int) -> int:
    image = int(vertex)
    for generator_index, permutation in enumerate(generators):
        if (word >> generator_index) & 1:
            image = int(permutation[image])
    return image


_SPATIAL_WORD_IMAGE_MAX_BYTES = 64 * 2**20


@dataclass(frozen=True, slots=True)
class SpatialOrbitals:
    """Sparse orbitals of the diagonal cycle action on ordered pairs.

    For point orbits ``A/H_i`` and ``A/H_j``, diagonal ordered-pair orbits are
    indexed by canonical representatives of ``A/(H_i+H_j)``.  No carrier-
    squared relation table is retained.
    """

    beta: int
    point_orbits: OrbitData
    source_point_orbits: np.ndarray
    target_point_orbits: np.ndarray
    relative_cosets: np.ndarray
    representative_sources: np.ndarray
    representative_targets: np.ndarray
    weights: np.ndarray
    point_pair_offsets: np.ndarray
    key_to_index: dict[tuple[int, int, int], int] | None

    @property
    def orbital_count(self) -> int:
        return len(self.weights)


def compile_spatial_orbitals(
    generators: tuple[np.ndarray, ...],
    point_orbits: OrbitData,
    *,
    retain_key_index: bool = True,
) -> SpatialOrbitals:
    """Compile all ``A/(H_i+H_j)`` ordered-pair orbitals sparsely.

    Production evaluation sets ``retain_key_index=False`` and never constructs
    the large Python ``(i,j,coset)`` dictionary. Canonical quotient blocks are
    then addressed by the compact ``point_pair_offsets`` array. The dictionary
    path remains the default as an independent reference lookup for tests and
    diagnostics.
    """

    beta = len(generators)
    _require(beta > 0, "cycle action must have positive dimension")
    _require(beta <= 16, "uint16 cycle words overflow")
    group_order = 1 << beta
    key_to_index: dict[tuple[int, int, int], int] | None = {} if retain_key_index else None
    orbit_count = len(point_orbits.representatives)
    _require(orbit_count * orbit_count < (1 << 63), "point-pair offset order overflow")
    point_pair_offsets = np.empty(orbit_count * orbit_count + 1, dtype=np.uint64)
    quotient_cache: dict[tuple[int, ...], tuple[int, ...]] = {}

    @lru_cache(maxsize=65536)
    def sum_basis_for(source_stabilizer, target_stabilizer):
        # Preserve input order: the existing echelon basis need not be the
        # same tuple when two equivalent generating lists are reordered.
        return gf2_row_basis(source_stabilizer + target_stabilizer)

    # First pass computes exact compact sizes and offsets only. Quotient bases
    # repeat heavily, so their canonical representative tuples are cached.
    orbital_count = 0
    pair_slot = 0
    for source_stabilizer in point_orbits.stabilizers:
        for target_stabilizer in point_orbits.stabilizers:
            point_pair_offsets[pair_slot] = orbital_count
            pair_slot += 1
            sum_basis = sum_basis_for(source_stabilizer, target_stabilizer)
            quotient_representatives = quotient_cache.get(sum_basis)
            if quotient_representatives is None:
                _, _, quotient_representatives = _quotient_coordinates(beta, sum_basis)
                quotient_cache[sum_basis] = quotient_representatives
            expected_cosets = 1 << (beta - len(sum_basis))
            _require(
                len(quotient_representatives) == expected_cosets,
                "GF(2) quotient enumeration mismatch",
            )
            orbital_count += expected_cosets
    point_pair_offsets[pair_slot] = orbital_count
    _require(pair_slot == orbit_count * orbit_count, "point-pair offsets are incomplete")
    _require(orbital_count < (1 << 32), "uint32 orbital indices overflow")

    sources = np.empty(orbital_count, dtype=np.uint32)
    targets = np.empty(orbital_count, dtype=np.uint32)
    cosets = np.empty(orbital_count, dtype=np.uint16)
    representative_sources = np.empty(orbital_count, dtype=np.uint32)
    representative_targets = np.empty(orbital_count, dtype=np.uint32)
    weights = np.empty(orbital_count, dtype=np.uint32)

    # Repeated targets need the same word images in many point-pair blocks.
    # Doubling follows _word_image's ascending generator order exactly. The
    # optional table is <=64 MiB; its indexed int64 gather is <=8 MiB. Larger
    # actions retain the original bounded scalar path, and no table is saved.
    word_images = None
    if group_order * orbit_count * np.dtype(np.uint32).itemsize <= _SPATIAL_WORD_IMAGE_MAX_BYTES:
        word_images = np.empty((group_order, orbit_count), dtype=np.uint32)
        word_images[0] = point_orbits.representatives
        flat_images = word_images.reshape(-1)
        for generator_index, permutation in enumerate(generators):
            offset = (1 << generator_index) * orbit_count
            for start in range(0, offset, 1 << 20):
                stop = min(start + (1 << 20), offset)
                flat_images[offset + start : offset + stop] = permutation[flat_images[start:stop]]

    # Second pass fills each canonical point-pair block directly into compact
    # arrays. No O(Q_A) Python integer lists are retained.
    pair_slot = 0
    for source_orbit, (source, source_stabilizer) in enumerate(
        zip(point_orbits.representatives, point_orbits.stabilizers, strict=True)
    ):
        for target_orbit, (target, target_stabilizer) in enumerate(
            zip(point_orbits.representatives, point_orbits.stabilizers, strict=True)
        ):
            start = int(point_pair_offsets[pair_slot])
            stop = int(point_pair_offsets[pair_slot + 1])
            pair_slot += 1
            sum_basis = sum_basis_for(source_stabilizer, target_stabilizer)
            quotient_representatives = quotient_cache[sum_basis]
            _require(
                stop - start == len(quotient_representatives),
                "point-pair quotient offset mismatch",
            )
            intersection_rank = len(source_stabilizer) + len(target_stabilizer) - len(sum_basis)
            orbital_weight = group_order >> intersection_rank
            sources[start:stop] = source_orbit
            targets[start:stop] = target_orbit
            cosets[start:stop] = quotient_representatives
            representative_sources[start:stop] = source
            if word_images is None:
                representative_targets[start:stop] = np.fromiter(
                    (_word_image(generators, relative_coset, target)
                     for relative_coset in quotient_representatives),
                    dtype=np.uint32, count=stop - start,
                )
            else:
                representative_targets[start:stop] = word_images[quotient_representatives, target_orbit]
            weights[start:stop] = orbital_weight
            if key_to_index is not None:
                for local, relative_coset in enumerate(quotient_representatives):
                    orbital_index = start + local
                    key = (source_orbit, target_orbit, relative_coset)
                    _require(key not in key_to_index, "duplicate spatial orbital key")
                    key_to_index[key] = orbital_index
    _require(pair_slot == orbit_count * orbit_count, "point-pair offsets are incomplete")
    _require(
        int(weights.sum(dtype=np.uint64)) == len(point_orbits.point_orbit_labels) ** 2,
        "spatial orbital weights do not cover all ordered pairs",
    )
    return SpatialOrbitals(
        beta=beta,
        point_orbits=point_orbits,
        source_point_orbits=sources,
        target_point_orbits=targets,
        relative_cosets=cosets,
        representative_sources=representative_sources,
        representative_targets=representative_targets,
        weights=weights,
        point_pair_offsets=point_pair_offsets,
        key_to_index=key_to_index,
    )


def spatial_orbital_index(
    orbitals: SpatialOrbitals,
    source_point_orbit: int,
    target_point_orbit: int,
    relative_coset: int,
) -> int:
    """Resolve one canonical orbital key with or without the reference map."""

    key = (source_point_orbit, target_point_orbit, relative_coset)
    if orbitals.key_to_index is not None:
        return orbitals.key_to_index[key]
    orbit_count = len(orbitals.point_orbits.representatives)
    _require(
        0 <= source_point_orbit < orbit_count and 0 <= target_point_orbit < orbit_count,
        "point-orbit index is out of range",
    )
    pair_slot = source_point_orbit * orbit_count + target_point_orbit
    start = int(orbitals.point_pair_offsets[pair_slot])
    stop = int(orbitals.point_pair_offsets[pair_slot + 1])
    cosets = orbitals.relative_cosets[start:stop]
    position = int(np.searchsorted(cosets, relative_coset))
    if position >= len(cosets) or int(cosets[position]) != relative_coset:
        raise KeyError(key)
    return start + position


def spatial_orbital_indices(
    orbitals: SpatialOrbitals, rows: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    """Look up sparse orbital indices for equally shaped carrier arrays."""

    row_array = np.asarray(rows, dtype=np.int64)
    column_array = np.asarray(columns, dtype=np.int64)
    _require(row_array.shape == column_array.shape, "row/column lookup shape mismatch")
    point_orbits = orbitals.point_orbits
    row_labels = point_orbits.point_orbit_labels[row_array]
    column_labels = point_orbits.point_orbit_labels[column_array]
    relatives = np.bitwise_xor(
        point_orbits.transporter_words[row_array],
        point_orbits.transporter_words[column_array],
    )
    output = np.empty(row_array.size, dtype=np.uint32)
    for position, (source_orbit, target_orbit, relative) in enumerate(
        zip(row_labels.flat, column_labels.flat, relatives.flat, strict=True)
    ):
        sum_basis = gf2_row_basis(
            point_orbits.stabilizers[int(source_orbit)]
            + point_orbits.stabilizers[int(target_orbit)]
        )
        coset = gf2_coset_representative(int(relative), sum_basis)
        output[position] = spatial_orbital_index(
            orbitals, int(source_orbit), int(target_orbit), coset
        )
    return output.reshape(row_array.shape)


def atomic_orbital_colors(
    orbitals: SpatialOrbitals, predecessor_endpoints: np.ndarray
) -> np.ndarray:
    """Reconstruct ordinary diagonal/edge/nonedge colors on spatial orbitals."""

    sources = orbitals.representative_sources.astype(np.int64, copy=False)
    targets = orbitals.representative_targets.astype(np.int64, copy=False)
    source_ends = predecessor_endpoints[sources]
    target_ends = predecessor_endpoints[targets]
    diagonal = sources == targets
    incident = (
        (source_ends[:, 0] == target_ends[:, 0])
        | (source_ends[:, 0] == target_ends[:, 1])
        | (source_ends[:, 1] == target_ends[:, 0])
        | (source_ends[:, 1] == target_ends[:, 1])
    )
    return np.where(diagonal, 0, np.where(incident, 1, 2)).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class CharacterBlockLayout:
    """Packed dense blocks on ``I_chi x I_chi`` for every character."""

    beta: int
    supports: tuple[np.ndarray, ...]
    local_indices: tuple[np.ndarray, ...]
    offsets: np.ndarray

    @property
    def entry_count(self) -> int:
        return int(self.offsets[-1])

    @property
    def retained_numpy_bytes(self) -> int:
        return self.offsets.nbytes + sum(
            support.nbytes + local.nbytes
            for support, local in zip(self.supports, self.local_indices, strict=True)
        )


@dataclass(frozen=True, slots=True)
class CharacterTransformBucket:
    """Equal-order quotient transforms sharing one vectorized WHT shape."""

    quotient_order: int
    spatial_starts: np.ndarray
    packed_indices: np.ndarray

    @property
    def segment_count(self) -> int:
        return int(self.spatial_starts.shape[0])


@dataclass(frozen=True, slots=True)
class CharacterTransformPlan:
    """Compile-once bijections between spatial orbitals and Fourier entries.

    Each row of a bucket is one point-orbit pair ``(i,j)``. Its spatial row
    is ordered by canonical quotient coordinates, while its packed row is
    ordered by the corresponding quotient characters. The two concatenated
    index families are independently permutations of all ``Q_A`` entries.
    """

    layout: CharacterBlockLayout
    buckets: tuple[CharacterTransformBucket, ...]
    planned_entries: int

    @property
    def retained_numpy_bytes(self) -> int:
        return sum(
            bucket.spatial_starts.nbytes + bucket.packed_indices.nbytes for bucket in self.buckets
        )


@dataclass(frozen=True, slots=True)
class PackedCharacterBlocks:
    """One modular Fourier coefficient per packed character-block entry."""

    layout: CharacterBlockLayout
    prime: int
    values: np.ndarray

    def block(self, character: int) -> np.ndarray:
        support_size = len(self.layout.supports[character])
        start = int(self.layout.offsets[character])
        stop = int(self.layout.offsets[character + 1])
        return self.values[start:stop].reshape(support_size, support_size)


def compile_character_block_layout(orbitals: SpatialOrbitals) -> CharacterBlockLayout:
    """Build a contiguous layout for all nonzero per-character blocks."""

    point_orbits = orbitals.point_orbits
    orbit_count = len(point_orbits.representatives)
    supports: list[np.ndarray] = []
    local_indices: list[np.ndarray] = []
    offsets = np.zeros((1 << orbitals.beta) + 1, dtype=np.uint64)
    for character in range(1 << orbitals.beta):
        support = np.asarray(
            [
                orbit_index
                for orbit_index, stabilizer in enumerate(point_orbits.stabilizers)
                if all((character & row).bit_count() % 2 == 0 for row in stabilizer)
            ],
            dtype=np.uint32,
        )
        local = np.full(orbit_count, -1, dtype=np.int32)
        local[support] = np.arange(len(support), dtype=np.int32)
        supports.append(support)
        local_indices.append(local)
        offsets[character + 1] = offsets[character] + len(support) ** 2
    _require(
        int(offsets[-1]) == orbitals.orbital_count,
        "character-block layout and spatial orbital count disagree",
    )
    return CharacterBlockLayout(
        beta=orbitals.beta,
        supports=tuple(supports),
        local_indices=tuple(local_indices),
        offsets=offsets,
    )


def _walsh_hadamard_inplace(values: np.ndarray, prime: int) -> None:
    """Apply the unnormalized Walsh--Hadamard transform modulo ``prime``."""

    _require(type(prime) is int and 1 < prime < (1 << 31), "modulus must lie in (1, 2^31)")
    _require(prime % 2 == 1, "Walsh modulus must be odd")
    _require(values.ndim == 1, "Walsh--Hadamard input must be one-dimensional")
    _require(len(values) > 0 and len(values) & (len(values) - 1) == 0, "bad WHT order")
    _require(values.dtype == np.uint64, "Walsh--Hadamard input must use uint64")
    modulus = np.uint64(prime)
    width = 1
    while width < len(values):
        for start in range(0, len(values), 2 * width):
            left = values[start : start + width].copy()
            right = values[start + width : start + 2 * width].copy()
            values[start : start + width] = (left + right) % modulus
            values[start + width : start + 2 * width] = (left + modulus - right) % modulus
        width *= 2


def _quotient_coordinates(
    beta: int, subspace_basis: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return pivot bits, free bits, and canonical quotient representatives."""

    basis = gf2_row_basis(subspace_basis)
    pivot_bits = tuple(row.bit_length() - 1 for row in basis)
    free_bits = tuple(bit for bit in range(beta) if bit not in pivot_bits)
    representatives = tuple(
        sum(
            ((coordinate >> compact_bit) & 1) << ambient_bit
            for compact_bit, ambient_bit in enumerate(free_bits)
        )
        for coordinate in range(1 << len(free_bits))
    )
    _require(
        all(gf2_coset_representative(word, basis) == word for word in representatives),
        "quotient complement does not use canonical representatives",
    )
    return pivot_bits, free_bits, representatives


def _compact_bits(word: int, ambient_bits: tuple[int, ...]) -> int:
    return sum(
        ((word >> ambient_bit) & 1) << compact_bit
        for compact_bit, ambient_bit in enumerate(ambient_bits)
    )


def compile_character_transform_plan(
    orbitals: SpatialOrbitals,
    *,
    layout: CharacterBlockLayout | None = None,
) -> CharacterTransformPlan:
    """Compile all quotient-coordinate and packed-character lookups once.

    ``compile_spatial_orbitals`` emits one contiguous canonical quotient for
    every ordered point-orbit pair. We verify that invariant here and compile
    the corresponding character coordinate into a pair of uint32
    permutations. Runtime transforms therefore need no GF(2) elimination,
    representative enumeration, character scan, or Python dictionary lookup.
    """

    if layout is None:
        layout = compile_character_block_layout(orbitals)
    _require(layout.beta == orbitals.beta, "character layout dimension mismatch")
    _require(layout.entry_count == orbitals.orbital_count, "character layout size mismatch")
    _require(orbitals.orbital_count < (1 << 32), "uint32 transform indices overflow")
    point_orbits = orbitals.point_orbits
    orbit_count = len(point_orbits.stabilizers)
    group_order = 1 << orbitals.beta
    quotient_cache: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...], np.ndarray]] = {}

    # Point stabilizers repeat heavily on the CFI carriers.  Grouping equal
    # stabilizers changes only execution order: every ordered point-orbit pair
    # still receives the same canonical quotient and the same packed Fourier
    # indices.  The old per-pair/per-coordinate Python loop retained millions
    # of tiny NumPy arrays on the hard instances; this batched compiler emits
    # the identical bijection into preallocated arrays.
    grouped: dict[tuple[int, ...], list[int]] = {}
    for orbit_index, stabilizer in enumerate(point_orbits.stabilizers):
        grouped.setdefault(stabilizer, []).append(orbit_index)
    stabilizer_groups = tuple(
        (stabilizer, np.asarray(grouped[stabilizer], dtype=np.uint32))
        for stabilizer in sorted(grouped)
    )

    specifications: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]] = []
    segment_counts: Counter[int] = Counter()
    for source_stabilizer, source_indices in stabilizer_groups:
        for target_stabilizer, target_indices in stabilizer_groups:
            sum_basis = gf2_row_basis(source_stabilizer + target_stabilizer)
            cached = quotient_cache.get(sum_basis)
            if cached is None:
                _, free_bits, representatives = _quotient_coordinates(orbitals.beta, sum_basis)
                characters_by_coordinate = np.full(len(representatives), -1, dtype=np.int32)
                for character in range(group_order):
                    if all((character & row).bit_count() % 2 == 0 for row in sum_basis):
                        coordinate = _compact_bits(character, free_bits)
                        _require(
                            characters_by_coordinate[coordinate] < 0,
                            "duplicate quotient character coordinate",
                        )
                        characters_by_coordinate[coordinate] = character
                _require(
                    np.all(characters_by_coordinate >= 0),
                    "quotient/annihilator dimensions disagree",
                )
                cached = free_bits, representatives, characters_by_coordinate
                quotient_cache[sum_basis] = cached
            _, representatives, characters_by_coordinate = cached
            quotient_order = len(representatives)
            segment_counts[quotient_order] += len(source_indices) * len(target_indices)
            specifications.append(
                (source_indices, target_indices, characters_by_coordinate, representatives)
            )

    spatial_starts = {
        quotient_order: np.empty(segment_count, dtype=np.uint32)
        for quotient_order, segment_count in segment_counts.items()
    }
    packed_rows = {
        quotient_order: np.empty((segment_count, quotient_order), dtype=np.uint32)
        for quotient_order, segment_count in segment_counts.items()
    }
    row_cursors = {quotient_order: 0 for quotient_order in segment_counts}
    local_indices = np.stack(layout.local_indices)
    support_sizes = np.asarray([len(support) for support in layout.supports], dtype=np.uint64)
    layout_offsets = np.asarray(layout.offsets, dtype=np.uint64)
    pair_offsets = orbitals.point_pair_offsets
    _require(
        pair_offsets.shape == (orbit_count * orbit_count + 1,),
        "point-pair offset table is incomplete",
    )

    for source_indices, target_indices, characters_by_coordinate, representatives in specifications:
        quotient_order = len(representatives)
        characters = characters_by_coordinate.astype(np.int64, copy=False)
        character_offsets = layout_offsets[characters]
        character_sizes = support_sizes[characters]
        maximum_target_rows = max(1, TRANSFORM_ENTRY_CHUNK // quotient_order)
        for source_raw in source_indices:
            source_orbit = int(source_raw)
            source_local = local_indices[characters, source_orbit].astype(np.int64, copy=False)
            _require(
                np.all(source_local >= 0),
                "annihilator character misses a source point orbit",
            )
            for target_start in range(0, len(target_indices), maximum_target_rows):
                target_stop = min(target_start + maximum_target_rows, len(target_indices))
                target_chunk = target_indices[target_start:target_stop]
                target_local = local_indices[
                    characters[:, np.newaxis], target_chunk[np.newaxis, :]
                ].astype(np.int64, copy=False)
                _require(
                    np.all(target_local >= 0),
                    "annihilator character misses a target point orbit",
                )
                packed = (
                    character_offsets[:, np.newaxis]
                    + source_local[:, np.newaxis].astype(np.uint64, copy=False)
                    * character_sizes[:, np.newaxis]
                    + target_local.astype(np.uint64, copy=False)
                ).T
                _require(
                    int(packed.max(initial=0)) < orbitals.orbital_count,
                    "packed transform index overflow",
                )
                pair_slots = source_orbit * orbit_count + target_chunk.astype(np.uint64, copy=False)
                starts = pair_offsets[pair_slots]
                stops = pair_offsets[pair_slots + 1]
                _require(
                    np.all(stops - starts == quotient_order)
                    and int(starts.max(initial=0)) < (1 << 32),
                    "point-pair quotient offsets disagree with the transform plan",
                )
                row_start = row_cursors[quotient_order]
                row_stop = row_start + len(target_chunk)
                spatial_starts[quotient_order][row_start:row_stop] = starts.astype(
                    np.uint32, copy=False
                )
                packed_rows[quotient_order][row_start:row_stop] = packed.astype(
                    np.uint32, copy=False
                )
                row_cursors[quotient_order] = row_stop

    _require(
        all(row_cursors[order] == count for order, count in segment_counts.items()),
        "transform bucket rows are incomplete",
    )
    del local_indices, specifications

    # A one-bit exact audit proves that the packed indices are a permutation.
    # This is 8x smaller than the old boolean vector and is outside the
    # retained production plan.
    packed_seen = np.zeros((orbitals.orbital_count + 63) // 64, dtype=np.uint64)
    for quotient_order in sorted(packed_rows):
        flat = packed_rows[quotient_order].ravel()
        for start in range(0, len(flat), TRANSFORM_ENTRY_CHUNK):
            stop = min(start + TRANSFORM_ENTRY_CHUNK, len(flat))
            raw = np.asarray(flat[start:stop], dtype=np.uint64)
            slots = np.right_shift(raw, np.uint64(6))
            masks = np.left_shift(np.uint64(1), np.bitwise_and(raw, np.uint64(63)))
            np.bitwise_or.at(packed_seen, slots, masks)
    _require(
        int(np.bitwise_count(packed_seen).sum(dtype=np.uint64)) == orbitals.orbital_count,
        "packed transform plan is not a permutation",
    )
    del packed_seen

    buckets = tuple(
        CharacterTransformBucket(
            quotient_order=quotient_order,
            spatial_starts=spatial_starts[quotient_order],
            packed_indices=packed_rows[quotient_order],
        )
        for quotient_order in sorted(spatial_starts)
    )
    planned_entries = sum(bucket.segment_count * bucket.quotient_order for bucket in buckets)
    _require(planned_entries == orbitals.orbital_count, "transform bucket size mismatch")
    return CharacterTransformPlan(
        layout=layout,
        buckets=buckets,
        planned_entries=planned_entries,
    )


def _walsh_hadamard_rows_inplace(values: np.ndarray, prime: int) -> None:
    """Apply independent WHTs to equally sized rows without Python segments."""

    _require(values.ndim == 2, "batched Walsh--Hadamard input must be two-dimensional")
    _require(values.dtype == np.uint64, "Walsh--Hadamard input must use uint64")
    quotient_order = values.shape[1]
    _require(
        quotient_order > 0 and quotient_order & (quotient_order - 1) == 0,
        "bad batched WHT order",
    )
    modulus = np.uint64(prime)
    width = 1
    while width < quotient_order:
        butterflies = values.reshape(values.shape[0], -1, 2, width)
        left = butterflies[:, :, 0, :].copy()
        right = butterflies[:, :, 1, :].copy()
        butterflies[:, :, 0, :] = (left + right) % modulus
        butterflies[:, :, 1, :] = (left + modulus - right) % modulus
        width *= 2


def _transform_bucket_row_chunk(bucket: CharacterTransformBucket) -> int:
    """Bound both the number of rows and total entries in a WHT chunk."""

    return min(
        TRANSFORM_ROW_CHUNK,
        max(1, TRANSFORM_ENTRY_CHUNK // bucket.quotient_order),
    )


def _bucket_spatial_indices(
    bucket: CharacterTransformBucket,
    start: int,
    stop: int,
) -> np.ndarray:
    """Expand only one bounded chunk of canonical contiguous quotient rows."""

    _require(0 <= start < stop <= bucket.segment_count, "bad transform bucket slice")
    offsets = np.arange(bucket.quotient_order, dtype=np.uint32)
    return bucket.spatial_starts[start:stop, np.newaxis] + offsets[np.newaxis, :]


def forward_character_blocks(
    orbitals: SpatialOrbitals,
    orbital_values: np.ndarray,
    *,
    prime: int,
    layout: CharacterBlockLayout | None = None,
    plan: CharacterTransformPlan | None = None,
) -> PackedCharacterBlocks:
    """Fourier-transform sparse spatial orbitals into packed character blocks.

    For ``K = H_i + H_j``, the spatial values live on ``A/K``.  The quotient
    WHT is multiplied by ``|K|`` so the stored coefficient is the unnormalized
    WHT of the corresponding ``K``-constant function lifted to all of ``A``.
    """

    _require(
        type(prime) is int and 1 < prime < (1 << 31) and prime % 2 == 1,
        "transform modulus must be an odd integer in (1, 2^31)",
    )
    _require(
        math.gcd(prime, 1 << orbitals.beta) == 1,
        "modulus must be coprime to the group order",
    )
    values = np.asarray(orbital_values)
    _require(values.shape == (orbitals.orbital_count,), "orbital value shape mismatch")
    if plan is not None and layout is None:
        layout = plan.layout
    if layout is None:
        layout = compile_character_block_layout(orbitals)
    if plan is None:
        plan = compile_character_transform_plan(orbitals, layout=layout)
    _require(layout.beta == orbitals.beta, "character layout dimension mismatch")
    _require(layout.entry_count == orbitals.orbital_count, "character layout size mismatch")
    _require(plan.layout is layout, "transform plan and character layout must be shared")
    _require(plan.planned_entries == orbitals.orbital_count, "transform plan size mismatch")
    # Production moduli are below 2^31, so uint32 stores every exact residue.
    # WHT arithmetic remains uint64 inside each bounded transform chunk.
    packed = np.empty(layout.entry_count, dtype=np.uint32)
    group_order = 1 << orbitals.beta
    modulus = np.uint64(prime)
    for bucket in plan.buckets:
        subgroup_order = np.uint64(group_order // bucket.quotient_order)
        row_chunk = _transform_bucket_row_chunk(bucket)
        for start in range(0, bucket.segment_count, row_chunk):
            stop = min(start + row_chunk, bucket.segment_count)
            spatial = _bucket_spatial_indices(bucket, start, stop)
            packed_indices = bucket.packed_indices[start:stop]
            quotient_values = np.asarray(values[spatial], dtype=np.uint64) % modulus
            _walsh_hadamard_rows_inplace(quotient_values, prime)
            np.multiply(quotient_values, subgroup_order, out=quotient_values)
            np.remainder(quotient_values, modulus, out=quotient_values)
            packed[packed_indices] = quotient_values
    return PackedCharacterBlocks(layout=layout, prime=prime, values=packed)


def inverse_character_blocks(
    orbitals: SpatialOrbitals,
    blocks: PackedCharacterBlocks,
    *,
    plan: CharacterTransformPlan | None = None,
) -> np.ndarray:
    """Invert packed character blocks back to spatial orbital values.

    Applying the quotient WHT to coefficients already scaled by ``|K|`` and
    then multiplying by ``|A|^-1`` simultaneously supplies the inverse-
    quotient and inverse-stabilizer normalization.
    """

    layout = blocks.layout
    prime = blocks.prime
    _require(
        type(prime) is int and 1 < prime < (1 << 31) and prime % 2 == 1,
        "transform modulus must be an odd integer in (1, 2^31)",
    )
    _require(layout.beta == orbitals.beta, "character layout dimension mismatch")
    _require(blocks.values.shape == (layout.entry_count,), "packed block shape mismatch")
    if plan is None:
        plan = compile_character_transform_plan(orbitals, layout=layout)
    _require(plan.layout is layout, "transform plan and character layout must be shared")
    _require(plan.planned_entries == orbitals.orbital_count, "transform plan size mismatch")
    group_order = 1 << orbitals.beta
    inverse_group_order = pow(group_order, -1, prime)
    restored = np.empty(orbitals.orbital_count, dtype=np.uint64)
    modulus = np.uint64(prime)
    inverse_scale = np.uint64(inverse_group_order)
    for bucket in plan.buckets:
        row_chunk = _transform_bucket_row_chunk(bucket)
        for start in range(0, bucket.segment_count, row_chunk):
            stop = min(start + row_chunk, bucket.segment_count)
            packed_indices = bucket.packed_indices[start:stop]
            spatial = _bucket_spatial_indices(bucket, start, stop)
            coefficients = np.asarray(blocks.values[packed_indices], dtype=np.uint64)
            _walsh_hadamard_rows_inplace(coefficients, prime)
            np.multiply(coefficients, inverse_scale, out=coefficients)
            np.remainder(coefficients, modulus, out=coefficients)
            restored[spatial] = coefficients
    return restored


def inverse_character_blocks_accumulate(
    orbitals: SpatialOrbitals,
    blocks: PackedCharacterBlocks,
    accumulator: np.ndarray,
    *,
    coefficient: int,
    plan: CharacterTransformPlan | None = None,
) -> None:
    """Inverse-transform blocks and add them without a full restored vector.

    Every spatial index occurs exactly once in the compiled transform plan.
    Accumulating each inverse-WHT row directly into its final spatial slots is
    therefore identical to materializing ``inverse_character_blocks`` and
    adding it afterward, while saving one uint64 array of size ``Q_A``.
    """

    layout = blocks.layout
    prime = blocks.prime
    _require(
        accumulator.dtype == np.dtype(np.uint64) and accumulator.shape == (orbitals.orbital_count,),
        "inverse accumulator shape or dtype mismatch",
    )
    _require(not np.any(accumulator >= prime), "inverse accumulator is not reduced")
    if plan is None:
        plan = compile_character_transform_plan(orbitals, layout=layout)
    _require(plan.layout is layout, "transform plan and character layout must be shared")
    _require(plan.planned_entries == orbitals.orbital_count, "transform plan size mismatch")
    group_order = 1 << orbitals.beta
    inverse_scale = np.uint64(pow(group_order, -1, prime))
    modulus = np.uint64(prime)
    factor = np.uint64(coefficient % prime)
    for bucket in plan.buckets:
        row_chunk = _transform_bucket_row_chunk(bucket)
        for start in range(0, bucket.segment_count, row_chunk):
            stop = min(start + row_chunk, bucket.segment_count)
            packed_indices = bucket.packed_indices[start:stop]
            spatial = _bucket_spatial_indices(bucket, start, stop)
            values = np.asarray(blocks.values[packed_indices], dtype=np.uint64)
            _walsh_hadamard_rows_inplace(values, prime)
            np.multiply(values, inverse_scale, out=values)
            np.remainder(values, modulus, out=values)
            np.multiply(values, factor, out=values)
            np.remainder(values, modulus, out=values)
            target = accumulator[spatial]
            np.add(target, values, out=target)
            np.remainder(target, modulus, out=target)
            accumulator[spatial] = target


def exact_character_block_product(
    orbitals: SpatialOrbitals,
    left: PackedCharacterBlocks,
    right: PackedCharacterBlocks,
) -> PackedCharacterBlocks:
    """Multiply invariant matrices exactly in the character-block basis.

    Our forward coefficients are unnormalized transforms over the whole group
    ``A``.  A point-orbit representative ``j`` occurs with multiplicity
    ``|A:H_j|`` in the literal carrier.  Fourier orthogonality contributes
    ``|A|^-1``; together these give exactly ``|H_j|^-1`` between the two
    blocks.  This reference implementation uses scalar Python modular loops;
    it is an arithmetic oracle, not the later fast GEMM path.
    """

    _require(left.prime == right.prime, "character-block primes disagree")
    _require(left.layout is right.layout, "character-block layouts must be shared")
    layout = left.layout
    prime = left.prime
    _require(layout.beta == orbitals.beta, "character layout dimension mismatch")
    output = np.zeros(layout.entry_count, dtype=np.uint64)
    stabilizer_orders = tuple(
        1 << len(stabilizer) for stabilizer in orbitals.point_orbits.stabilizers
    )
    for character, support in enumerate(layout.supports):
        left_block = left.block(character)
        right_block = right.block(character)
        start = int(layout.offsets[character])
        stop = int(layout.offsets[character + 1])
        output_block = output[start:stop].reshape(len(support), len(support))
        inverse_orders = [pow(stabilizer_orders[int(index)], -1, prime) for index in support]
        for row in range(len(support)):
            for column in range(len(support)):
                total = 0
                for middle, inverse_order in enumerate(inverse_orders):
                    total += (
                        int(left_block[row, middle])
                        * inverse_order
                        * int(right_block[middle, column])
                    ) % prime
                output_block[row, column] = total % prime
    return PackedCharacterBlocks(layout=layout, prime=prime, values=output)


class ModularGEMMSafetyError(RuntimeError):
    """A floating modular product lacks a complete exactness proof."""


def _exact_modular_matmul(left: np.ndarray, right: np.ndarray, prime: int) -> np.ndarray:
    """Bounded-memory scalar reference/fallback modular matrix product."""

    rows, inner = left.shape
    columns = right.shape[1]
    output = np.empty((rows, columns), dtype=np.uint64)
    for row in range(rows):
        for column in range(columns):
            total = 0
            for middle in range(inner):
                total = (total + int(left[row, middle]) * int(right[middle, column])) % prime
            output[row, column] = total
    return output


def modular_matmul_two_limb(
    left: np.ndarray,
    right: np.ndarray,
    *,
    prime: int,
    unsafe: str = "fallback",
    row_tile: int = GEMM_ROW_TILE,
) -> np.ndarray:
    """Compute ``left @ right mod prime`` by row-tiled exact float64 products.

    Residues are split as ``x = x0 + 2^13*x1``.  The low limb satisfies
    ``x0 <= 8191``; the high quotient can be larger, so all four conservative
    per-dot bounds are checked independently.  A float64 product is used only
    when its nonnegative integer dot sum is strictly below ``2^53``.  Modular
    reconstruction is also restricted to production-sized moduli so uint64
    intermediates cannot wrap.  Only one full right-hand limb and a bounded
    row tile are materialized at once; this leaves the result bit-for-bit
    identical while avoiding four full limb matrices per concurrent worker.
    Unsafe cases use the scalar exact fallback or raise
    ``ModularGEMMSafetyError`` according to ``unsafe``.
    """

    if unsafe not in {"fallback", "refuse"}:
        raise ValueError("unsafe must be fallback or refuse")
    _require(type(row_tile) is int and row_tile >= 1, "row tile must be positive")
    _require(
        type(prime) is int and 2 < prime < (1 << 31) and prime % 2 == 1,
        "prime must be an odd integer below 2^31",
    )
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    _require(left_array.ndim == right_array.ndim == 2, "modular GEMM inputs must be matrices")
    _require(left_array.shape[1] == right_array.shape[0], "modular GEMM inner dimensions differ")
    _require(
        np.issubdtype(left_array.dtype, np.integer)
        and np.issubdtype(right_array.dtype, np.integer),
        "modular GEMM inputs must be integer arrays",
    )
    if np.issubdtype(left_array.dtype, np.signedinteger):
        _require(not np.any(left_array < 0), "left modular GEMM input is negative")
    if np.issubdtype(right_array.dtype, np.signedinteger):
        _require(not np.any(right_array < 0), "right modular GEMM input is negative")
    left_residues = left_array.astype(np.uint64, copy=False)
    right_residues = right_array.astype(np.uint64, copy=False)
    _require(not np.any(left_residues >= prime), "left modular GEMM input is not reduced")
    _require(not np.any(right_residues >= prime), "right modular GEMM input is not reduced")
    rows, inner = left_residues.shape
    columns = right_residues.shape[1]
    if inner == 0:
        return np.zeros((rows, columns), dtype=np.uint64)

    base = GEMM_LIMB_BASE
    high_bound = (prime - 1) // base
    # These public bounds avoid allocating any limb matrix before the safety
    # decision.  They are at least as conservative as scanning actual maxima.
    digit_bound = inner * (base - 1) ** 2
    bounds = (
        digit_bound,
        inner * (base - 1) * high_bound,
        inner * high_bound * (base - 1),
        inner * high_bound * high_bound,
    )
    reconstruction_bound = (prime - 1) * (1 + 2 * base + base * base)
    safe = (
        digit_bound < FLOAT64_EXACT_INTEGER_LIMIT
        and all(bound < FLOAT64_EXACT_INTEGER_LIMIT for bound in bounds)
        and reconstruction_bound < (1 << 64)
    )
    if not safe:
        if unsafe == "refuse":
            raise ModularGEMMSafetyError(
                "two-limb float64 exactness bound failed: "
                f"inner={inner}, digit_bound={digit_bound}, bounds={bounds}, "
                f"reconstruction_bound={reconstruction_bound}"
            )
        return _exact_modular_matmul(left_residues, right_residues, prime)

    modulus = np.uint64(prime)
    output = np.zeros((rows, columns), dtype=np.uint64)
    # Group by the right limb so it is converted only twice, not once for
    # every product.  The left limb is bounded by row_tile and the product is
    # accumulated directly into its final output slice.
    for right_high, right_coefficient in ((False, 1), (True, base)):
        if right_high:
            right_part = np.floor_divide(right_residues, np.uint64(base))
        else:
            right_part = np.remainder(right_residues, np.uint64(base))
        right_float = right_part.astype(np.float64)
        del right_part
        for left_high, left_coefficient in ((False, 1), (True, base)):
            coefficient = np.uint64(right_coefficient * left_coefficient)
            for start in range(0, rows, row_tile):
                stop = min(start + row_tile, rows)
                left_slice = left_residues[start:stop]
                if left_high:
                    left_part = np.floor_divide(left_slice, np.uint64(base))
                else:
                    left_part = np.remainder(left_slice, np.uint64(base))
                product = left_part.astype(np.float64) @ right_float
                del left_part
                _require(np.all(np.isfinite(product)), "non-finite exact GEMM result")
                _require(
                    np.array_equal(product, np.floor(product)),
                    "GEMM lost integer exactness",
                )
                product_residues = product.astype(np.uint64)
                del product
                np.remainder(product_residues, modulus, out=product_residues)
                np.multiply(product_residues, coefficient, out=product_residues)
                np.remainder(product_residues, modulus, out=product_residues)
                output_slice = output[start:stop]
                np.add(output_slice, product_residues, out=output_slice)
                np.remainder(output_slice, modulus, out=output_slice)
        del right_float
    return output


def fast_character_block_product(
    orbitals: SpatialOrbitals,
    left: PackedCharacterBlocks,
    right: PackedCharacterBlocks,
    *,
    unsafe: str = "fallback",
    workers: int = 1,
) -> PackedCharacterBlocks:
    """Multiply independent character blocks with bounded modular GEMM.

    ``workers`` uses shared-memory threads and writes only disjoint packed
    slices. It is intentionally explicit because a multithreaded BLAS may
    already parallelize each individual product.
    """

    _require(type(workers) is int and workers >= 1, "product workers must be positive")
    _require(left.prime == right.prime, "character-block primes disagree")
    _require(left.layout is right.layout, "character-block layouts must be shared")
    layout = left.layout
    prime = left.prime
    _require(layout.beta == orbitals.beta, "character layout dimension mismatch")
    # Each product is reduced before assignment, so uint32 is exact for the
    # production primes and halves the retained Fourier product payload.
    output = np.zeros(layout.entry_count, dtype=np.uint32)
    stabilizer_orders = tuple(
        1 << len(stabilizer) for stabilizer in orbitals.point_orbits.stabilizers
    )
    modulus = np.uint64(prime)

    def compute_character(character: int) -> None:
        support = layout.supports[character]
        if len(support) == 0:
            return
        inverse_orders = np.asarray(
            [pow(stabilizer_orders[int(index)], -1, prime) for index in support],
            dtype=np.uint64,
        )
        right_block = right.block(character)
        # Both factors are residues below 2^31, so the uint64 multiplication
        # is exact before reduction.
        scaled_right = (right_block * inverse_orders[:, np.newaxis]) % modulus
        start = int(layout.offsets[character])
        stop = int(layout.offsets[character + 1])
        output[start:stop] = modular_matmul_two_limb(
            left.block(character),
            scaled_right,
            prime=prime,
            unsafe=unsafe,
        ).ravel()

    characters = tuple(
        character for character, support in enumerate(layout.supports) if len(support)
    )
    if workers == 1 or len(characters) <= 1:
        for character in characters:
            compute_character(character)
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(characters))) as executor:
            tuple(executor.map(compute_character, characters))
    return PackedCharacterBlocks(layout=layout, prime=prime, values=output)


class CycleRefinementResourceError(RuntimeError):
    """A cycle-Fourier refinement exceeds an explicit resource bound."""


def spatial_marginals(
    orbitals: SpatialOrbitals,
    orbital_values: np.ndarray,
    *,
    prime: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return row and column sums on point-orbit representatives modulo p."""

    values = np.asarray(orbital_values, dtype=np.uint64)
    _require(values.shape == (orbitals.orbital_count,), "orbital value shape mismatch")
    _require(not np.any(values >= prime), "spatial marginal values are not reduced")
    point_sizes = np.asarray(orbitals.point_orbits.sizes, dtype=np.uint64)
    source_orbits = orbitals.source_point_orbits
    target_orbits = orbitals.target_point_orbits
    weights = orbitals.weights
    source_sizes = point_sizes[source_orbits]
    target_sizes = point_sizes[target_orbits]
    _require(
        np.all(weights % source_sizes == 0),
        "row orbital multiplicity is fractional",
    )
    _require(
        np.all(weights % target_sizes == 0),
        "column orbital multiplicity is fractional",
    )
    carrier_order = int(point_sizes.sum(dtype=np.uint64))
    _require(
        (prime - 1) * carrier_order < (1 << 64),
        "uint64 spatial marginal accumulation is unsafe",
    )
    row_multiplicities = weights // source_sizes
    column_multiplicities = weights // target_sizes
    row_sums = np.zeros(len(point_sizes), dtype=np.uint64)
    column_sums = np.zeros(len(point_sizes), dtype=np.uint64)
    np.add.at(row_sums, source_orbits, values * row_multiplicities)
    np.add.at(column_sums, target_orbits, values * column_multiplicities)
    modulus = np.uint64(prime)
    row_sums %= modulus
    column_sums %= modulus
    return row_sums, column_sums


def _pointwise_power(values: np.ndarray, exponent: int, prime: int) -> np.ndarray:
    residues = np.asarray(values, dtype=np.uint64)
    _require(not np.any(residues >= prime), "pointwise-power input is not reduced")
    modulus = np.uint64(prime)
    if exponent == 0:
        return np.ones_like(residues)
    if exponent == 1:
        return residues.copy()
    square = (residues * residues) % modulus
    if exponent == 2:
        return square
    if exponent == 3:
        return (square * residues) % modulus
    return np.fromiter(
        (pow(int(value), exponent, prime) for value in residues),
        dtype=np.uint64,
        count=len(residues),
    )


def _modular_linear_combination(
    length: int,
    prime: int,
    *,
    constant: int,
    terms: tuple[tuple[int, np.ndarray], ...],
) -> np.ndarray:
    """Evaluate a small vector linear combination without uint64 overflow."""

    modulus = np.uint64(prime)
    result = np.full(length, constant % prime, dtype=np.uint64)
    for coefficient, values in terms:
        reduced_coefficient = np.uint64(coefficient % prime)
        _require(values.shape == (length,), "linear-combination term shape mismatch")
        # Both factors are below a production prime <2^31, so their product
        # plus the current residue is below 2^62+2^31 and cannot wrap uint64.
        result = (result + values * reduced_coefficient) % modulus
    return result


def _iter_cycle_fingerprint_fields(
    orbitals: SpatialOrbitals,
    colors: np.ndarray,
    *,
    carrier_order: int,
    layout: CharacterBlockLayout | None = None,
    plan: CharacterTransformPlan | None = None,
    product_workers: int = 1,
    fingerprint_parameters: tuple[tuple[int, int], ...] = FINGERPRINT_PARAMETERS,
) -> Iterator[np.ndarray | int]:
    """Yield the eight legacy fields without retaining their full table.

    This intentionally preserves the source-bound streamed runner's legacy
    orientation: ``x = beta*H(z,y) + H(x,z) + 1``.  Swapping the two message
    coordinates remains a valid deterministic WL coarsening, but would change
    all existing certificate hashes.
    """

    color_values = np.asarray(colors, dtype=np.uint64)
    _require(color_values.shape == (orbitals.orbital_count,), "cycle color shape mismatch")
    _require(carrier_order == sum(orbitals.point_orbits.sizes), "carrier order mismatch")
    if plan is not None and layout is None:
        layout = plan.layout
    if layout is None:
        layout = compile_character_block_layout(orbitals)
    if plan is None:
        plan = compile_character_transform_plan(orbitals, layout=layout)
    yield color_values
    yield carrier_order
    source_orbits = orbitals.source_point_orbits
    target_orbits = orbitals.target_point_orbits
    _require(fingerprint_parameters, "fingerprint parameter set must not be empty")
    for prime, base in fingerprint_parameters:
        _require(not np.any(color_values >= prime), "current color ID exceeds fingerprint prime")
        first_power = color_values
        second_power = _pointwise_power(color_values, 2, prime)
        third_power = _pointwise_power(color_values, 3, prime)
        first_rows, first_columns = spatial_marginals(orbitals, first_power, prime=prime)
        second_rows, second_columns = spatial_marginals(orbitals, second_power, prime=prime)
        third_rows, third_columns = spatial_marginals(orbitals, third_power, prime=prime)
        first_blocks = forward_character_blocks(
            orbitals, first_power, prime=prime, layout=layout, plan=plan
        )
        second_blocks = forward_character_blocks(
            orbitals, second_power, prime=prime, layout=layout, plan=plan
        )
        first_first = inverse_character_blocks(
            orbitals,
            fast_character_block_product(
                orbitals,
                first_blocks,
                first_blocks,
                unsafe="refuse",
                workers=product_workers,
            ),
            plan=plan,
        )
        second_first = inverse_character_blocks(
            orbitals,
            fast_character_block_product(
                orbitals,
                second_blocks,
                first_blocks,
                unsafe="refuse",
                workers=product_workers,
            ),
            plan=plan,
        )
        first_second = inverse_character_blocks(
            orbitals,
            fast_character_block_product(
                orbitals,
                first_blocks,
                second_blocks,
                unsafe="refuse",
                workers=product_workers,
            ),
            plan=plan,
        )
        base_squared = pow(base, 2, prime)
        base_cubed = pow(base, 3, prime)
        yield _modular_linear_combination(
            orbitals.orbital_count,
            prime,
            constant=carrier_order,
            terms=(
                (1, first_rows[source_orbits]),
                (base, first_columns[target_orbits]),
            ),
        )
        yield _modular_linear_combination(
            orbitals.orbital_count,
            prime,
            constant=carrier_order,
            terms=(
                (1, second_rows[source_orbits]),
                (base_squared, second_columns[target_orbits]),
                (2, first_rows[source_orbits]),
                (2 * base, first_columns[target_orbits]),
                (2 * base, first_first),
            ),
        )
        yield _modular_linear_combination(
            orbitals.orbital_count,
            prime,
            constant=carrier_order,
            terms=(
                (1, third_rows[source_orbits]),
                (base_cubed, third_columns[target_orbits]),
                (3 * base, second_first),
                (3 * base_squared, first_second),
                (3, second_rows[source_orbits]),
                (3 * base_squared, second_columns[target_orbits]),
                (3, first_rows[source_orbits]),
                (3 * base, first_columns[target_orbits]),
                (6 * base, first_first),
            ),
        )


def cycle_fingerprint_fields(
    orbitals: SpatialOrbitals,
    colors: np.ndarray,
    *,
    carrier_order: int,
    layout: CharacterBlockLayout | None = None,
    plan: CharacterTransformPlan | None = None,
    product_workers: int = 1,
) -> np.ndarray:
    """Materialize the source-bound legacy eight-field fingerprint."""

    fields = np.empty((orbitals.orbital_count, FINGERPRINT_FIELDS), dtype=np.uint64)
    field = 0
    for values in _iter_cycle_fingerprint_fields(
        orbitals,
        colors,
        carrier_order=carrier_order,
        layout=layout,
        plan=plan,
        product_workers=product_workers,
    ):
        fields[:, field] = values
        field += 1
    _require(field == FINGERPRINT_FIELDS, "fingerprint field count mismatch")
    return fields


def _update_compressed_fingerprint_keys(
    keys: np.ndarray, values: np.ndarray | int, field: int
) -> None:
    """Fold one ordered field into two fixed deterministic modular hashes."""

    _require(keys.ndim == 2 and keys.shape[1] == 2, "compressed key shape mismatch")
    raw_values = np.asarray(values, dtype=np.uint64)
    _require(raw_values.ndim == 0 or raw_values.shape == (len(keys),), "bad key field shape")
    for channel, (prime, base) in enumerate(COMPRESSED_KEY_PARAMETERS):
        modulus = np.uint64(prime)
        # All factors are below 2^31; adding a reduced field and its position
        # stays below 2^63. Thus uint64 Horner arithmetic is exact before mod.
        keys[:, channel] = (
            keys[:, channel] * np.uint64(base) + raw_values % modulus + np.uint64(field + 1)
        ) % modulus


def compress_fingerprint_fields(fields: np.ndarray) -> np.ndarray:
    """Reference compression of an already materialized legacy field table."""

    values = np.asarray(fields, dtype=np.uint64)
    _require(
        values.ndim == 2 and values.shape[1] == FINGERPRINT_FIELDS,
        "legacy fingerprint shape mismatch",
    )
    keys = np.zeros((len(values), len(COMPRESSED_KEY_PARAMETERS)), dtype=np.uint64)
    for field in range(FINGERPRINT_FIELDS):
        _update_compressed_fingerprint_keys(keys, values[:, field], field)
    return keys


def cycle_fingerprint_compressed_keys(
    orbitals: SpatialOrbitals,
    colors: np.ndarray,
    *,
    carrier_order: int,
    layout: CharacterBlockLayout | None = None,
    plan: CharacterTransformPlan | None = None,
    product_workers: int = 1,
) -> np.ndarray:
    """Incrementally hash the legacy fields into a sound positive-only key.

    Equality of a full legacy fingerprint always implies equality of this
    deterministic key. Hash collisions can only merge legacy colors, so a
    weighted-histogram difference remains a rigorous exact-WL separation
    certificate; equality is deliberately inconclusive.
    """

    keys = np.zeros((orbitals.orbital_count, len(COMPRESSED_KEY_PARAMETERS)), dtype=np.uint64)
    field = 0
    for values in _iter_cycle_fingerprint_fields(
        orbitals,
        colors,
        carrier_order=carrier_order,
        layout=layout,
        plan=plan,
        product_workers=product_workers,
    ):
        _update_compressed_fingerprint_keys(keys, values, field)
        field += 1
    _require(field == FINGERPRINT_FIELDS, "fingerprint field count mismatch")
    return keys


def cycle_fingerprint_compressed_words(
    orbitals: SpatialOrbitals,
    colors: np.ndarray,
    *,
    carrier_order: int,
    layout: CharacterBlockLayout | None = None,
    plan: CharacterTransformPlan | None = None,
    product_workers: int = 1,
) -> np.ndarray:
    """Return an exact uint64 packing of the two compressed residues.

    If the residues are ``(a,b)`` with ``b < p_2``, then ``a*p_2+b`` is an
    injective, lexicographic-order-preserving packing below 2^64. Joint 1-D
    interning therefore gives exactly the same color IDs as two-column
    lexicographic interning while using substantially less sort scratch.
    """

    channels = [
        np.zeros(orbitals.orbital_count, dtype=np.uint64) for _ in COMPRESSED_KEY_PARAMETERS
    ]
    field = 0
    for values in _iter_cycle_fingerprint_fields(
        orbitals,
        colors,
        carrier_order=carrier_order,
        layout=layout,
        plan=plan,
        product_workers=product_workers,
    ):
        raw_values = np.asarray(values, dtype=np.uint64)
        _require(
            raw_values.ndim == 0 or raw_values.shape == (orbitals.orbital_count,),
            "bad packed-key field shape",
        )
        for channel, (prime, base) in enumerate(COMPRESSED_KEY_PARAMETERS):
            modulus = np.uint64(prime)
            channels[channel] = (
                channels[channel] * np.uint64(base) + raw_values % modulus + np.uint64(field + 1)
            ) % modulus
        field += 1
    _require(field == FINGERPRINT_FIELDS, "fingerprint field count mismatch")
    packing_radix = COMPRESSED_KEY_PARAMETERS[1][0]
    _require(
        (COMPRESSED_KEY_PARAMETERS[0][0] - 1) * packing_radix + COMPRESSED_KEY_PARAMETERS[1][0] - 1
        < (1 << 64),
        "compressed-key packing overflows uint64",
    )
    channels[0] *= np.uint64(packing_radix)
    channels[0] += channels[1]
    return channels[0]


def cycle_fingerprint_prime1_word(
    orbitals: SpatialOrbitals,
    colors: np.ndarray,
    *,
    carrier_order: int,
    layout: CharacterBlockLayout | None = None,
    plan: CharacterTransformPlan | None = None,
    product_workers: int = 1,
) -> np.ndarray:
    """Fold old color, order, and prime-one moments into one modular word.

    At every round this is a deterministic function of the exact 2-FWL
    replacement multiset: map exact child colors through the prior coarse
    partition, retain the first modular moment triple, then hash. Inductively,
    collisions only merge exact WL classes. Therefore a weighted-histogram
    split remains an exact positive certificate; equality is inconclusive.
    Its iterated partition need not be nested inside the separate two-prime
    run, so parity with that run is an empirical control rather than a claim.
    """

    prime, base = COMPRESSED_KEY_PARAMETERS[0]
    modulus = np.uint64(prime)
    words = np.zeros(orbitals.orbital_count, dtype=np.uint64)
    field = 0
    for values in _iter_cycle_fingerprint_fields(
        orbitals,
        colors,
        carrier_order=carrier_order,
        layout=layout,
        plan=plan,
        product_workers=product_workers,
        fingerprint_parameters=FINGERPRINT_PARAMETERS[:1],
    ):
        raw_values = np.asarray(values, dtype=np.uint64)
        _require(
            raw_values.ndim == 0 or raw_values.shape == (orbitals.orbital_count,),
            "bad prime-one key field shape",
        )
        words = (words * np.uint64(base) + raw_values % modulus + np.uint64(field + 1)) % modulus
        field += 1
    _require(
        field == 2 + len(FINGERPRINT_MOMENTS),
        "prime-one fingerprint field count mismatch",
    )
    return words


@dataclass(frozen=True, slots=True)
class Prime1PreparedFields:
    """Prime-one state crossing the fresh prepare/finish process boundary."""

    words: np.ndarray
    first_blocks: np.ndarray
    second_blocks: np.ndarray
    second_moment_base: np.ndarray
    third_moment_base: np.ndarray


def _prime1_hash_update_inplace(
    words: np.ndarray,
    values: np.ndarray | int,
    *,
    field: int,
    prime: int,
    base: int,
    chunk_size: int = 1 << 18,
) -> None:
    """Apply one Horner field without allocating another full Q-vector."""

    _require(words.dtype == np.uint64 and words.ndim == 1, "bad prime-one word array")
    raw = np.asarray(values)
    _require(raw.ndim == 0 or raw.shape == words.shape, "bad prime-one hash field")
    modulus = np.uint64(prime)
    multiplier = np.uint64(base)
    position = np.uint64(field + 1)
    if raw.ndim == 0:
        scalar = int(raw)
        _require(0 <= scalar < prime, "prime-one scalar field is not reduced")
        np.multiply(words, multiplier, out=words)
        np.add(words, np.uint64(scalar) + position, out=words)
        np.remainder(words, modulus, out=words)
        return
    _require(
        np.issubdtype(raw.dtype, np.integer) and not np.any(raw < 0),
        "prime-one vector field must be nonnegative integers",
    )
    _require(not np.any(raw >= prime), "prime-one vector field is not reduced")
    for start in range(0, len(words), chunk_size):
        stop = min(start + chunk_size, len(words))
        target = words[start:stop]
        np.multiply(target, multiplier, out=target)
        np.add(target, raw[start:stop], out=target, casting="unsafe")
        np.add(target, position, out=target)
        np.remainder(target, modulus, out=target)


def _spatial_marginals_power_chunked(
    orbitals: SpatialOrbitals,
    orbital_values: np.ndarray,
    *,
    exponent: int,
    prime: int,
    chunk_size: int = 1 << 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute power marginals with only a bounded conversion scratch."""

    values = np.asarray(orbital_values)
    _require(values.shape == (orbitals.orbital_count,), "orbital value shape mismatch")
    _require(exponent in {1, 2, 3}, "prime-one marginal exponent is unsupported")
    _require(
        np.issubdtype(values.dtype, np.integer) and not np.any(values < 0),
        "prime-one marginal values must be nonnegative integers",
    )
    _require(not np.any(values >= prime), "prime-one marginal values are not reduced")
    point_sizes = np.asarray(orbitals.point_orbits.sizes, dtype=np.uint64)
    source_orbits = orbitals.source_point_orbits
    target_orbits = orbitals.target_point_orbits
    weights = orbitals.weights
    carrier_order = int(point_sizes.sum(dtype=np.uint64))
    _require((prime - 1) * carrier_order < (1 << 64), "marginal accumulation is unsafe")
    rows = np.zeros(len(point_sizes), dtype=np.uint64)
    columns = np.zeros(len(point_sizes), dtype=np.uint64)
    modulus = np.uint64(prime)
    for start in range(0, len(values), chunk_size):
        stop = min(start + chunk_size, len(values))
        source = source_orbits[start:stop]
        target = target_orbits[start:stop]
        chunk = np.asarray(values[start:stop], dtype=np.uint64).copy()
        if exponent >= 2:
            np.multiply(chunk, chunk, out=chunk)
            np.remainder(chunk, modulus, out=chunk)
        if exponent == 3:
            np.multiply(chunk, np.asarray(values[start:stop], dtype=np.uint64), out=chunk)
            np.remainder(chunk, modulus, out=chunk)
        chunk_weights = weights[start:stop]
        source_sizes = point_sizes[source]
        target_sizes = point_sizes[target]
        _require(
            np.all(chunk_weights % source_sizes == 0) and np.all(chunk_weights % target_sizes == 0),
            "marginal orbital multiplicity is fractional",
        )
        np.add.at(rows, source, chunk * (chunk_weights // source_sizes))
        np.add.at(columns, target, chunk * (chunk_weights // target_sizes))
    rows %= modulus
    columns %= modulus
    return rows, columns


def _prime1_accumulate_inplace(
    accumulator: np.ndarray,
    values: np.ndarray,
    *,
    coefficient: int,
    prime: int,
    indices: np.ndarray | None = None,
    chunk_size: int = 1 << 18,
) -> None:
    """Add one dense or point-indexed modular term using bounded scratch."""

    _require(accumulator.dtype == np.uint64 and accumulator.ndim == 1, "bad accumulator")
    source = np.asarray(values)
    if indices is None:
        _require(source.shape == accumulator.shape, "dense accumulator term shape mismatch")
    else:
        _require(indices.shape == accumulator.shape, "indexed accumulator term shape mismatch")
        _require(source.ndim == 1, "indexed accumulator source must be one-dimensional")
    modulus = np.uint64(prime)
    factor = np.uint64(coefficient % prime)
    for start in range(0, len(accumulator), chunk_size):
        stop = min(start + chunk_size, len(accumulator))
        raw = source[start:stop] if indices is None else source[indices[start:stop]]
        term = np.asarray(raw, dtype=np.uint64) * factor
        np.remainder(term, modulus, out=term)
        target = accumulator[start:stop]
        np.add(target, term, out=target)
        np.remainder(target, modulus, out=target)


def _iter_cycle_fingerprint_prime1_fields(
    orbitals: SpatialOrbitals,
    colors: np.ndarray,
    *,
    carrier_order: int,
    layout: CharacterBlockLayout,
    plan: CharacterTransformPlan,
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield prime-one stage arrays in dependency order using bounded memory.

    A fresh-process caller can publish and release each yielded array before
    requesting the next.  The public in-memory helper below consumes the same
    generator, so the streaming and reference paths cannot diverge
    mathematically.
    """

    prime, base = COMPRESSED_KEY_PARAMETERS[0]
    color_values = np.asarray(colors)
    _require(color_values.shape == (orbitals.orbital_count,), "cycle color shape mismatch")
    _require(carrier_order == sum(orbitals.point_orbits.sizes), "carrier order mismatch")
    _require(not np.any(color_values >= prime), "current color ID exceeds fingerprint prime")
    source_orbits = orbitals.source_point_orbits
    target_orbits = orbitals.target_point_orbits

    words = np.zeros(orbitals.orbital_count, dtype=np.uint64)
    _prime1_hash_update_inplace(words, color_values, field=0, prime=prime, base=base)
    _prime1_hash_update_inplace(words, carrier_order, field=1, prime=prime, base=base)

    first_rows, first_columns = _spatial_marginals_power_chunked(
        orbitals, color_values, exponent=1, prime=prime
    )
    second_rows, second_columns = _spatial_marginals_power_chunked(
        orbitals, color_values, exponent=2, prime=prime
    )
    third_rows, third_columns = _spatial_marginals_power_chunked(
        orbitals, color_values, exponent=3, prime=prime
    )
    first_moment = np.full(orbitals.orbital_count, carrier_order % prime, dtype=np.uint64)
    _prime1_accumulate_inplace(
        first_moment, first_rows, coefficient=1, prime=prime, indices=source_orbits
    )
    _prime1_accumulate_inplace(
        first_moment, first_columns, coefficient=base, prime=prime, indices=target_orbits
    )
    _prime1_hash_update_inplace(words, first_moment, field=2, prime=prime, base=base)
    del first_moment
    yield "words", words
    del words

    first_blocks = forward_character_blocks(
        orbitals, color_values, prime=prime, layout=layout, plan=plan
    ).values
    yield "first_blocks", first_blocks
    del first_blocks
    second_power = np.asarray(color_values, dtype=np.uint64).copy()
    np.multiply(second_power, second_power, out=second_power)
    np.remainder(second_power, np.uint64(prime), out=second_power)
    second_blocks = forward_character_blocks(
        orbitals, second_power, prime=prime, layout=layout, plan=plan
    ).values
    del second_power
    yield "second_blocks", second_blocks
    del second_blocks

    base_squared = pow(base, 2, prime)
    base_cubed = pow(base, 3, prime)
    second_moment = np.full(orbitals.orbital_count, carrier_order % prime, dtype=np.uint64)
    for coefficient, values, indices in (
        (1, second_rows, source_orbits),
        (base_squared, second_columns, target_orbits),
        (2, first_rows, source_orbits),
        (2 * base, first_columns, target_orbits),
    ):
        _prime1_accumulate_inplace(
            second_moment, values, coefficient=coefficient, prime=prime, indices=indices
        )
    yield "second_moment_base", second_moment
    del second_moment
    third_moment = np.full(orbitals.orbital_count, carrier_order % prime, dtype=np.uint64)
    for coefficient, values, indices in (
        (1, third_rows, source_orbits),
        (base_cubed, third_columns, target_orbits),
        (3, second_rows, source_orbits),
        (3 * base_squared, second_columns, target_orbits),
        (3, first_rows, source_orbits),
        (3 * base, first_columns, target_orbits),
    ):
        _prime1_accumulate_inplace(
            third_moment, values, coefficient=coefficient, prime=prime, indices=indices
        )
    yield "third_moment_base", third_moment


def prepare_cycle_fingerprint_prime1(
    orbitals: SpatialOrbitals,
    colors: np.ndarray,
    *,
    carrier_order: int,
    layout: CharacterBlockLayout,
    plan: CharacterTransformPlan,
) -> Prime1PreparedFields:
    """Prepare the complete source-bound prime-one stage in memory."""

    fields = dict(
        _iter_cycle_fingerprint_prime1_fields(
            orbitals,
            colors,
            carrier_order=carrier_order,
            layout=layout,
            plan=plan,
        )
    )
    return Prime1PreparedFields(
        words=fields["words"],
        first_blocks=fields["first_blocks"],
        second_blocks=fields["second_blocks"],
        second_moment_base=fields["second_moment_base"],
        third_moment_base=fields["third_moment_base"],
    )


def finish_cycle_fingerprint_prime1(
    orbitals: SpatialOrbitals,
    prepared: Prime1PreparedFields,
    *,
    layout: CharacterBlockLayout,
    plan: CharacterTransformPlan,
    product_workers: int = 1,
) -> np.ndarray:
    """Finish prime-one GEMMs serially and fold directly into one word."""

    prime, base = COMPRESSED_KEY_PARAMETERS[0]
    q = orbitals.orbital_count
    words_source = prepared.words
    first_block_values = prepared.first_blocks
    second_block_values = prepared.second_blocks
    second_moment_source = prepared.second_moment_base
    third_moment_source = prepared.third_moment_base
    del prepared
    for values in (
        words_source,
        first_block_values,
        second_block_values,
        second_moment_source,
        third_moment_source,
    ):
        _require(values.shape == (q,), "prime-one prepared field shape mismatch")
    # Validate and release large mmap inputs at their first semantic use.  A
    # single eager scan of all five arrays needlessly made every stage page
    # resident at once on large cases.
    words = np.asarray(words_source, dtype=np.uint64).copy()
    _require(not np.any(words >= prime), "prime-one word field is not reduced")
    del words_source
    gc.collect()
    first_blocks = PackedCharacterBlocks(layout, prime, first_block_values)
    second_blocks = PackedCharacterBlocks(layout, prime, second_block_values)

    first_first = fast_character_block_product(
        orbitals, first_blocks, first_blocks, unsafe="refuse", workers=product_workers
    )
    second_moment = np.asarray(second_moment_source, dtype=np.uint64).copy()
    _require(not np.any(second_moment >= prime), "prime-one second moment is not reduced")
    del second_moment_source
    gc.collect()
    inverse_character_blocks_accumulate(
        orbitals,
        first_first,
        second_moment,
        coefficient=2 * base,
        plan=plan,
    )
    _prime1_hash_update_inplace(words, second_moment, field=3, prime=prime, base=base)
    del second_moment

    third_moment = np.asarray(third_moment_source, dtype=np.uint64).copy()
    _require(not np.any(third_moment >= prime), "prime-one third moment is not reduced")
    del third_moment_source
    gc.collect()
    inverse_character_blocks_accumulate(
        orbitals,
        first_first,
        third_moment,
        coefficient=6 * base,
        plan=plan,
    )
    del first_first
    second_first = fast_character_block_product(
        orbitals, second_blocks, first_blocks, unsafe="refuse", workers=product_workers
    )
    inverse_character_blocks_accumulate(
        orbitals,
        second_first,
        third_moment,
        coefficient=3 * base,
        plan=plan,
    )
    del second_first
    first_second = fast_character_block_product(
        orbitals, first_blocks, second_blocks, unsafe="refuse", workers=product_workers
    )
    inverse_character_blocks_accumulate(
        orbitals,
        first_second,
        third_moment,
        coefficient=3 * pow(base, 2, prime),
        plan=plan,
    )
    del first_second
    _prime1_hash_update_inplace(words, third_moment, field=4, prime=prime, base=base)
    del first_blocks, second_blocks, first_block_values, second_block_values
    return words


def joint_cycle_fingerprint_round(
    orbitals: tuple[SpatialOrbitals, SpatialOrbitals],
    colors: tuple[np.ndarray, np.ndarray],
    *,
    carrier_orders: tuple[int, int],
    layouts: tuple[CharacterBlockLayout, CharacterBlockLayout] | None = None,
    plans: tuple[CharacterTransformPlan, CharacterTransformPlan] | None = None,
    product_workers: int = 1,
    key_mode: str = "legacy",
) -> tuple[list[np.ndarray], int, tuple[np.ndarray, np.ndarray]]:
    """Run one fingerprint round and jointly canonicalize both mates."""

    _require(key_mode in {"legacy", "compressed"}, "unknown fingerprint key mode")
    if layouts is None:
        layouts = tuple(compile_character_block_layout(item) for item in orbitals)  # type: ignore[assignment]
    if plans is None:
        plans = tuple(
            compile_character_transform_plan(item, layout=layout)
            for item, layout in zip(orbitals, layouts, strict=True)
        )  # type: ignore[assignment]
    key_function = (
        cycle_fingerprint_fields if key_mode == "legacy" else cycle_fingerprint_compressed_words
    )
    fingerprints = tuple(
        key_function(
            item,
            color,
            carrier_order=order,
            layout=layout,
            plan=plan,
            product_workers=product_workers,
        )
        for item, color, order, layout, plan in zip(
            orbitals, colors, carrier_orders, layouts, plans, strict=True
        )
    )
    joined = np.concatenate(fingerprints, axis=0)
    _, inverse = np.unique(joined, axis=0, return_inverse=True)
    split = orbitals[0].orbital_count
    next_colors = [
        inverse[:split].astype(np.uint32),
        inverse[split:].astype(np.uint32),
    ]
    return next_colors, int(inverse.max(initial=-1)) + 1, fingerprints


def cycle_refinement_preflight(
    orbitals: tuple[SpatialOrbitals, SpatialOrbitals],
    *,
    round_limit: int,
    working_set_cap_bytes: int,
    product_term_cap: int = DEFAULT_PRODUCT_TERM_CAP,
    key_mode: str = "legacy",
    product_workers: int = 1,
) -> dict[str, int | bool | str]:
    """Conservatively gate retained arrays, GEMM scratch, and total work."""

    _require(round_limit >= 0, "round limit must be nonnegative")
    _require(type(product_workers) is int and product_workers >= 1, "bad product workers")
    _require(key_mode in {"legacy", "compressed"}, "unknown fingerprint key mode")
    q_total = sum(item.orbital_count for item in orbitals)
    layouts = tuple(compile_character_block_layout(item) for item in orbitals)
    largest_support = max(len(support) for layout in layouts for support in layout.supports)
    p_total = sum(
        int(fourier_work(item.beta, item.point_orbits.stabilizers)["P_A"]) for item in orbitals
    )
    product_terms = round_limit * len(FINGERPRINT_PARAMETERS) * 3 * p_total
    transform_plan_bytes = 2 * np.dtype(np.uint32).itemsize * q_total
    bytes_per_orbital = (
        LEGACY_PEAK_BYTES_PER_ORBITAL if key_mode == "legacy" else COMPRESSED_PEAK_BYTES_PER_ORBITAL
    )
    # Calibrated against the pair343 process high-water mark. The legacy
    # coefficient covers both eight-field mate tables plus concatenate/unique
    # copies; compressed mode incrementally maintains two residues and interns
    # their injective uint64 packing. Both include packed arrays, transform
    # permutations, and process overhead. The explicit character scratch term
    # covers four-limb GEMM.
    product_scratch_bytes = (
        GEMM_SCRATCH_BYTES_PER_ENTRY * largest_support * largest_support * product_workers
    )
    estimated_peak_bytes = bytes_per_orbital * q_total + product_scratch_bytes
    estimated_launch_requirement_bytes = estimated_peak_bytes + LAUNCH_MEMORY_HEADROOM_BYTES
    within_cap = (
        estimated_launch_requirement_bytes <= working_set_cap_bytes
        and product_terms <= product_term_cap
    )
    return {
        "joint_spatial_orbitals": q_total,
        "largest_character_support": largest_support,
        "transform_plan_bytes": transform_plan_bytes,
        "fingerprint_key_mode": key_mode,
        "estimated_bytes_per_orbital": bytes_per_orbital,
        "product_workers": product_workers,
        "product_scratch_bytes": product_scratch_bytes,
        "estimated_peak_bytes": estimated_peak_bytes,
        "launch_memory_headroom_bytes": LAUNCH_MEMORY_HEADROOM_BYTES,
        "estimated_launch_requirement_bytes": estimated_launch_requirement_bytes,
        "working_set_cap_bytes": working_set_cap_bytes,
        "product_terms": product_terms,
        "product_term_cap": product_term_cap,
        "within_cap": within_cap,
    }


def _weighted_cycle_histogram(
    colors: np.ndarray, weights: np.ndarray, color_count: int
) -> np.ndarray:
    histogram = np.zeros(color_count, dtype=np.int64)
    np.add.at(histogram, colors, weights.astype(np.int64, copy=False))
    return histogram


def cycle_joint_refinement(
    orbitals: tuple[SpatialOrbitals, SpatialOrbitals],
    atomic_colors: tuple[np.ndarray, np.ndarray],
    *,
    carrier_orders: tuple[int, int],
    round_limit: int,
    working_set_cap_bytes: int = DEFAULT_WORKING_SET_CAP,
    product_term_cap: int = DEFAULT_PRODUCT_TERM_CAP,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    product_workers: int = 1,
    release_spatial_index: bool = False,
    key_mode: str = "legacy",
    layouts: tuple[CharacterBlockLayout, CharacterBlockLayout] | None = None,
    plans: tuple[CharacterTransformPlan, CharacterTransformPlan] | None = None,
) -> dict[str, Any]:
    """Run the deterministic exact-positive coarsening for bounded rounds."""

    preflight = cycle_refinement_preflight(
        orbitals,
        round_limit=round_limit,
        working_set_cap_bytes=working_set_cap_bytes,
        product_term_cap=product_term_cap,
        key_mode=key_mode,
        product_workers=product_workers,
    )
    if not preflight["within_cap"]:
        raise CycleRefinementResourceError(f"cycle refinement preflight failed: {preflight}")
    if layouts is None:
        layouts = tuple(compile_character_block_layout(item) for item in orbitals)  # type: ignore[assignment]
    if plans is None:
        plans = tuple(
            compile_character_transform_plan(item, layout=layout)
            for item, layout in zip(orbitals, layouts, strict=True)
        )  # type: ignore[assignment]
    if release_spatial_index:
        for item in orbitals:
            if item.key_to_index is not None:
                item.key_to_index.clear()
                object.__setattr__(item, "key_to_index", None)
    colors = [np.asarray(item, dtype=np.uint32).copy() for item in atomic_colors]
    color_count = 3
    trace: list[dict[str, Any]] = []
    started = perf_counter()
    round_started = started
    for round_index in range(round_limit + 1):
        arrived = perf_counter()
        histograms = tuple(
            _weighted_cycle_histogram(color, item.weights, color_count)
            for item, color in zip(orbitals, colors, strict=True)
        )
        distinguished = not np.array_equal(histograms[0], histograms[1])
        record = {
            "round": round_index,
            "colors": color_count,
            "distinguished": distinguished,
            "left_nonzero_colors": int(np.count_nonzero(histograms[0])),
            "right_nonzero_colors": int(np.count_nonzero(histograms[1])),
            "left_histogram_sha256": sha256(
                np.ascontiguousarray(histograms[0]).tobytes()
            ).hexdigest(),
            "right_histogram_sha256": sha256(
                np.ascontiguousarray(histograms[1]).tobytes()
            ).hexdigest(),
            "preceding_refinement_seconds": 0.0 if round_index == 0 else arrived - round_started,
            "elapsed_seconds": arrived - started,
        }
        trace.append(record)
        if progress_callback is not None:
            progress_callback(dict(record))
        if distinguished:
            return {
                "distinguished": True,
                "exact_positive_certificate": True,
                "first_coarsening_separating_round": round_index,
                "exact_separating_round_upper_bound": round_index,
                "trace": trace,
                "preflight": preflight,
                "elapsed_seconds": perf_counter() - started,
            }
        if round_index == round_limit:
            break
        round_started = perf_counter()
        colors, color_count, _ = joint_cycle_fingerprint_round(
            orbitals,
            (colors[0], colors[1]),
            carrier_orders=carrier_orders,
            layouts=layouts,
            plans=plans,
            product_workers=product_workers,
            key_mode=key_mode,
        )
    return {
        "distinguished": None,
        "exact_positive_certificate": False,
        "first_coarsening_separating_round": None,
        "exact_separating_round_upper_bound": None,
        "trace": trace,
        "preflight": preflight,
        "elapsed_seconds": perf_counter() - started,
    }


def transpose_spatial_values(orbitals: SpatialOrbitals, orbital_values: np.ndarray) -> np.ndarray:
    """Transpose an invariant spatial matrix without expanding it."""

    values = np.asarray(orbital_values)
    _require(values.shape == (orbitals.orbital_count,), "orbital value shape mismatch")
    transposed = np.empty_like(values)
    point_orbits = orbitals.point_orbits
    for orbital_index, (source, target, relative) in enumerate(
        zip(
            orbitals.source_point_orbits,
            orbitals.target_point_orbits,
            orbitals.relative_cosets,
            strict=True,
        )
    ):
        sum_basis = gf2_row_basis(
            point_orbits.stabilizers[int(source)] + point_orbits.stabilizers[int(target)]
        )
        reversed_relative = gf2_coset_representative(int(relative), sum_basis)
        transposed[spatial_orbital_index(orbitals, int(target), int(source), reversed_relative)] = (
            values[orbital_index]
        )
    return transposed


def fourier_work(beta: int, stabilizers: tuple[tuple[int, ...], ...]) -> dict[str, Any]:
    """Compute ``Q_A`` and ``P_A`` from character support counts."""

    support_counts: list[int] = []
    for character in range(1 << beta):
        support_counts.append(
            sum(
                all((character & row).bit_count() % 2 == 0 for row in basis)
                for basis in stabilizers
            )
        )
    q_value = sum(count * count for count in support_counts)
    p_value = sum(count * count * count for count in support_counts)
    distribution = Counter(support_counts)
    return {
        "Q_A": q_value,
        "P_A": p_value,
        "character_support_min": min(support_counts),
        "character_support_max": max(support_counts),
        "character_support_distribution": {
            str(count): multiplicity for count, multiplicity in sorted(distribution.items())
        },
    }


def _indexed_dataset_graph(graph: Any) -> IndexedGraph:
    nodes = tuple(sorted(graph.nodes()))
    _require(nodes == tuple(range(len(nodes))), "BREC CFI nodes must be consecutive integers")
    return index_graph(graph.edges(), nodes=nodes)


def _entry_by_index(manifest: dict[str, Any]) -> dict[int, dict[str, Any]]:
    _require(
        manifest.get("content_sha256") == content_sha256(manifest),
        "backbone manifest content digest is invalid",
    )
    _require(
        manifest.get("dataset_sha256") == BREC_ARTIFACT_SHA256,
        "backbone manifest dataset digest mismatch",
    )
    _require(manifest.get("schema") == BACKBONE_SCHEMA, "backbone manifest schema mismatch")
    _require(
        manifest["result"].get("dataset_sha256") == BREC_ARTIFACT_SHA256,
        "nested backbone dataset digest mismatch",
    )
    _require(
        manifest.get("source_sha256") == manifest.get("source", {}).get("sha256"),
        "backbone source manifest digest mismatch",
    )
    entries = manifest["result"]["entries"]
    return {int(entry["index"]): entry for entry in entries}


def preflight_side(
    graph: Any,
    entry: dict[str, Any],
    *,
    side: str,
    basis_masks: tuple[int, ...],
    base_edges: tuple[tuple[int, int], ...],
    working_set_cap: int,
) -> dict[str, Any]:
    """Compute one mate's exact cycle-action Fourier preflight."""

    started = perf_counter()
    coordinates = entry["coordinate_system"]["generated_vertex_coordinates"]
    map_name = "generated_even_to_brec_left" if side == "left" else "generated_odd_to_brec_right"
    mapping = entry["coordinate_bijections"][map_name]
    generated_generators = tuple(
        root_cycle_permutation(coordinates, base_edges, edge_mask) for edge_mask in basis_masks
    )
    root_generators = tuple(
        transport_root_permutation(permutation, mapping) for permutation in generated_generators
    )
    root = _indexed_dataset_graph(graph)
    history = line_history_pairs(root, depth=3)
    generators = lift_generators(root_generators, history)
    carrier_order = len(history[-1])
    orbits = orbit_stabilizers(generators, carrier_order)
    work = fourier_work(len(basis_masks), orbits.stabilizers)
    history_bytes = sum(pairs.nbytes for pairs in history)
    generator_bytes = sum(permutation.nbytes for permutation in generators)
    block_bytes = int(work["Q_A"]) * UINT64_BLOCK_FIELDS * np.dtype(np.uint64).itemsize
    estimated_packed_payload = history_bytes + generator_bytes + block_bytes
    return {
        "side": side,
        "root_order": root.order,
        "line_carrier_orders": [len(pairs) for pairs in history],
        "depth_three_carrier_order": carrier_order,
        "point_orbits": len(orbits.sizes),
        "point_orbit_size_min": min(orbits.sizes),
        "point_orbit_size_max": max(orbits.sizes),
        "point_orbit_size_sum": sum(orbits.sizes),
        # JSON object keys are strings.  Canonicalize them before computing a
        # worker self-digest so ranks >=10 cannot reorder after serialization.
        "stabilizer_rank_distribution": {
            str(rank): multiplicity
            for rank, multiplicity in sorted(
                Counter(len(basis) for basis in orbits.stabilizers).items()
            )
        },
        **work,
        "history_bytes": history_bytes,
        "lifted_generator_bytes": generator_bytes,
        "eight_uint64_fourier_block_bytes": block_bytes,
        "estimated_packed_payload_bytes": estimated_packed_payload,
        "packed_payload_within_cap": estimated_packed_payload <= working_set_cap,
        "elapsed_seconds": perf_counter() - started,
    }


def preflight_pair(
    dataset: Any,
    entry: dict[str, Any],
    *,
    working_set_cap: int = DEFAULT_WORKING_SET_CAP,
) -> dict[str, Any]:
    """Compute both mates' exact depth-three Fourier preflight."""

    index = int(entry["index"])
    base_edges = tuple(
        tuple(int(vertex) for vertex in edge)
        for edge in entry["coordinate_system"]["base_edges_by_index"]
    )
    base = decode_graph6(CFI_BASE_GRAPH6[index])
    _require(base.number_of_nodes() == int(entry["base_vertices"]), "base order mismatch")
    normalized_base_edges = tuple(sorted(tuple(sorted(edge)) for edge in base.edges()))
    _require(normalized_base_edges == base_edges, "base-edge indexing mismatch")
    basis_masks = cycle_basis_masks(base.number_of_nodes(), base_edges)
    started = perf_counter()
    left = preflight_side(
        dataset[index, 0],
        entry,
        side="left",
        basis_masks=basis_masks,
        base_edges=base_edges,
        working_set_cap=working_set_cap,
    )
    right = preflight_side(
        dataset[index, 1],
        entry,
        side="right",
        basis_masks=basis_masks,
        base_edges=base_edges,
        working_set_cap=working_set_cap,
    )
    joint_estimated_packed_payload = int(left["estimated_packed_payload_bytes"]) + int(
        right["estimated_packed_payload_bytes"]
    )
    return {
        "index": index,
        "base_graph6": CFI_BASE_GRAPH6[index],
        "base_vertices": base.number_of_nodes(),
        "base_edges": base.number_of_edges(),
        "cycle_dimension": len(basis_masks),
        "cycle_basis_edge_masks": list(basis_masks),
        "left": left,
        "right": right,
        "joint_estimated_packed_payload_bytes": joint_estimated_packed_payload,
        "joint_packed_payload_within_cap": joint_estimated_packed_payload <= working_set_cap,
        "elapsed_seconds": perf_counter() - started,
    }


def refinement_gate_from_preflight(
    pair_preflight: dict[str, Any],
    *,
    round_limit: int,
    working_set_cap_bytes: int,
    product_term_cap: int = DEFAULT_PRODUCT_TERM_CAP,
    key_mode: str = "legacy",
    product_workers: int = 1,
) -> dict[str, int | bool | str]:
    """Apply the production gate before sparse orbital dictionaries exist."""

    _require(round_limit >= 0, "round limit must be nonnegative")
    _require(type(product_workers) is int and product_workers >= 1, "bad product workers")
    _require(key_mode in {"legacy", "compressed"}, "unknown fingerprint key mode")
    q_total = int(pair_preflight["left"]["Q_A"]) + int(pair_preflight["right"]["Q_A"])
    largest_support = max(
        int(pair_preflight["left"]["character_support_max"]),
        int(pair_preflight["right"]["character_support_max"]),
    )
    p_total = int(pair_preflight["left"]["P_A"]) + int(pair_preflight["right"]["P_A"])
    product_terms = round_limit * len(FINGERPRINT_PARAMETERS) * 3 * p_total
    transform_plan_bytes = 2 * np.dtype(np.uint32).itemsize * q_total
    bytes_per_orbital = (
        LEGACY_PEAK_BYTES_PER_ORBITAL if key_mode == "legacy" else COMPRESSED_PEAK_BYTES_PER_ORBITAL
    )
    product_scratch_bytes = (
        GEMM_SCRATCH_BYTES_PER_ENTRY * largest_support * largest_support * product_workers
    )
    estimated_peak_bytes = bytes_per_orbital * q_total + product_scratch_bytes
    estimated_launch_requirement_bytes = estimated_peak_bytes + LAUNCH_MEMORY_HEADROOM_BYTES
    within_cap = (
        estimated_launch_requirement_bytes <= working_set_cap_bytes
        and product_terms <= product_term_cap
    )
    return {
        "joint_spatial_orbitals": q_total,
        "largest_character_support": largest_support,
        "transform_plan_bytes": transform_plan_bytes,
        "fingerprint_key_mode": key_mode,
        "estimated_bytes_per_orbital": bytes_per_orbital,
        "product_workers": product_workers,
        "product_scratch_bytes": product_scratch_bytes,
        "estimated_peak_bytes": estimated_peak_bytes,
        "launch_memory_headroom_bytes": LAUNCH_MEMORY_HEADROOM_BYTES,
        "estimated_launch_requirement_bytes": estimated_launch_requirement_bytes,
        "working_set_cap_bytes": working_set_cap_bytes,
        "product_terms": product_terms,
        "product_term_cap": product_term_cap,
        "within_cap": within_cap,
    }


def sequential_refinement_gate_from_preflight(
    pair_preflight: dict[str, Any],
    *,
    round_limit: int,
    working_set_cap_bytes: int,
    product_term_cap: int = DEFAULT_PRODUCT_TERM_CAP,
    product_workers: int = 1,
) -> dict[str, int | bool | str]:
    """Gate compressed rebuild mode while retaining at most one side model.

    The active-side coefficient covers its orbitals, character layout,
    transform plan, modular fields, and packed products. The retained
    coefficient covers both sides' colors/weights, compressed words, joint
    interning arrays, and Python/allocator slack. Pair343 is the calibration
    control; the same explicit 128 MiB launch headroom remains mandatory.
    """

    _require(round_limit >= 0, "round limit must be nonnegative")
    _require(type(product_workers) is int and product_workers >= 1, "bad product workers")
    q_left = int(pair_preflight["left"]["Q_A"])
    q_right = int(pair_preflight["right"]["Q_A"])
    q_total = q_left + q_right
    q_active = max(q_left, q_right)
    largest_support = max(
        int(pair_preflight["left"]["character_support_max"]),
        int(pair_preflight["right"]["character_support_max"]),
    )
    p_total = int(pair_preflight["left"]["P_A"]) + int(pair_preflight["right"]["P_A"])
    product_terms = round_limit * len(FINGERPRINT_PARAMETERS) * 3 * p_total
    active_side_bytes = SEQUENTIAL_ACTIVE_BYTES_PER_ORBITAL * q_active
    retained_cross_side_bytes = SEQUENTIAL_RETAINED_BYTES_PER_ORBITAL * q_total
    product_scratch_bytes = (
        GEMM_SCRATCH_BYTES_PER_ENTRY * largest_support * largest_support * product_workers
    )
    estimated_peak_bytes = active_side_bytes + retained_cross_side_bytes + product_scratch_bytes
    estimated_launch_requirement_bytes = estimated_peak_bytes + LAUNCH_MEMORY_HEADROOM_BYTES
    within_cap = (
        estimated_launch_requirement_bytes <= working_set_cap_bytes
        and product_terms <= product_term_cap
    )
    return {
        "execution_mode": "sequential-rebuild",
        "fingerprint_key_mode": "compressed",
        "left_spatial_orbitals": q_left,
        "right_spatial_orbitals": q_right,
        "joint_spatial_orbitals": q_total,
        "active_side_spatial_orbitals": q_active,
        "largest_character_support": largest_support,
        "active_bytes_per_orbital": SEQUENTIAL_ACTIVE_BYTES_PER_ORBITAL,
        "retained_bytes_per_joint_orbital": SEQUENTIAL_RETAINED_BYTES_PER_ORBITAL,
        "estimated_active_side_bytes": active_side_bytes,
        "estimated_retained_cross_side_bytes": retained_cross_side_bytes,
        "product_workers": product_workers,
        "product_scratch_bytes": product_scratch_bytes,
        "estimated_peak_bytes": estimated_peak_bytes,
        "launch_memory_headroom_bytes": LAUNCH_MEMORY_HEADROOM_BYTES,
        "estimated_launch_requirement_bytes": estimated_launch_requirement_bytes,
        "working_set_cap_bytes": working_set_cap_bytes,
        "product_terms": product_terms,
        "product_term_cap": product_term_cap,
        "within_cap": within_cap,
    }


def spawned_refinement_gate_from_preflight(
    pair_preflight: dict[str, Any],
    *,
    round_limit: int,
    working_set_cap_bytes: int,
    product_term_cap: int = DEFAULT_PRODUCT_TERM_CAP,
    product_workers: int = 1,
    ipc_disk_cap_bytes: int = DEFAULT_IPC_DISK_CAP,
    fingerprint_profile: str = "two-prime",
    initialize_workers: int = 1,
) -> dict[str, int | bool | str]:
    """Gate fresh-interpreter side evaluation and packed parent state.

    A side child and parent interning never overlap. During a child phase the
    parent retains only uint32 colors and uint8 log2 orbital weights. During
    joint interning the child has exited, so the larger parent sort estimate
    is gated separately. The launch requirement uses their maximum plus the
    same explicit process/runtime headroom as other production modes.
    """

    _require(round_limit >= 0, "round limit must be nonnegative")
    _require(type(product_workers) is int and product_workers >= 1, "bad product workers")
    _require(initialize_workers in {1, 2}, "initialize workers must be one or two")
    _require(
        fingerprint_profile in {"two-prime", "prime1-one-word"},
        "unknown spawned fingerprint profile",
    )
    q_left = int(pair_preflight["left"]["Q_A"])
    q_right = int(pair_preflight["right"]["Q_A"])
    q_total = q_left + q_right
    q_active = max(q_left, q_right)
    largest_support = max(
        int(pair_preflight["left"]["character_support_max"]),
        int(pair_preflight["right"]["character_support_max"]),
    )
    p_total = int(pair_preflight["left"]["P_A"]) + int(pair_preflight["right"]["P_A"])
    active_prime_count = 2 if fingerprint_profile == "two-prime" else 1
    product_terms = round_limit * active_prime_count * 3 * p_total
    child_coefficient = (
        SPAWNED_CHILD_BYTES_PER_ORBITAL
        if fingerprint_profile == "two-prime"
        else SPAWNED_PRIME1_CHILD_BYTES_PER_ORBITAL
    )
    linear_child_active_bytes = child_coefficient * q_active
    affine_child_active_bytes = (
        SPAWNED_PRIME1_AFFINE_BYTES_PER_ORBITAL * q_active + SPAWNED_PRIME1_AFFINE_BASE_BYTES
    )
    child_active_bytes = (
        linear_child_active_bytes
        if fingerprint_profile == "two-prime"
        else min(linear_child_active_bytes, affine_child_active_bytes)
    )
    retained_parent_bytes = SPAWNED_RETAINED_BYTES_PER_ORBITAL * q_total
    product_scratch_bytes = (
        GEMM_SCRATCH_BYTES_PER_ENTRY * largest_support * largest_support * product_workers
    )
    estimated_child_phase_bytes = child_active_bytes + retained_parent_bytes + product_scratch_bytes
    estimated_intern_worker_bytes = (
        SPAWNED_PRIME1_INTERN_BYTES_PER_ORBITAL * q_total + SPAWNED_PRIME1_INTERN_BASE_BYTES
        if fingerprint_profile == "prime1-one-word"
        else SPAWNED_PARENT_INTERN_BYTES_PER_ORBITAL * q_total
    )
    concurrent_initialize_bytes = (
        0
        if initialize_workers == 1
        else (
            SPAWNED_PARALLEL_INITIALIZE_BYTES_PER_ORBITAL * q_active
            + SPAWNED_PARALLEL_INITIALIZE_BASE_BYTES
            + retained_parent_bytes
        )
    )
    candidate_linear_child_active_bytes = SPAWNED_PRIME1_CANDIDATE_BYTES_PER_ORBITAL * q_active
    candidate_child_active_bytes = min(
        candidate_linear_child_active_bytes,
        affine_child_active_bytes,
    )
    candidate_child_phase_bytes = (
        candidate_child_active_bytes + retained_parent_bytes + product_scratch_bytes
    )
    candidate_estimated_peak_bytes = max(
        candidate_child_phase_bytes,
        estimated_intern_worker_bytes,
        concurrent_initialize_bytes,
    )
    candidate_launch_requirement_bytes = (
        candidate_estimated_peak_bytes + LAUNCH_MEMORY_HEADROOM_BYTES
    )
    # Compile-once arrays cost at most 24qT on disk. Persistent colors and
    # weight exponents add 5qT. Two-prime interning then reaches 49qT. The
    # two-phase prime-one path temporarily retains five exact uint32 stage
    # arrays plus its final uint32 word. While finishing the right side it also
    # retains the completed left word. All stage arrays are deleted after the
    # corresponding finish result is atomically validated.
    compiled_and_state_bytes = (
        SPAWNED_COMPILED_DISK_BYTES_PER_ORBITAL + SPAWNED_RETAINED_BYTES_PER_ORBITAL
    ) * q_total
    intern_disk_bytes = 49 * q_total
    if fingerprint_profile == "prime1-one-word":
        finish_left_bytes = compiled_and_state_bytes + 24 * q_left
        finish_right_bytes = compiled_and_state_bytes + 4 * q_left + 24 * q_right
        estimated_ipc_disk_peak_bytes = max(
            intern_disk_bytes, finish_left_bytes, finish_right_bytes
        )
    else:
        estimated_ipc_disk_peak_bytes = intern_disk_bytes
    estimated_ipc_disk_requirement_bytes = estimated_ipc_disk_peak_bytes + IPC_DISK_HEADROOM_BYTES
    estimated_peak_bytes = max(
        estimated_child_phase_bytes,
        estimated_intern_worker_bytes,
        concurrent_initialize_bytes,
    )
    estimated_launch_requirement_bytes = estimated_peak_bytes + LAUNCH_MEMORY_HEADROOM_BYTES
    within_cap = (
        estimated_launch_requirement_bytes <= working_set_cap_bytes
        and product_terms <= product_term_cap
        and estimated_ipc_disk_requirement_bytes <= ipc_disk_cap_bytes
    )
    return {
        "execution_mode": "spawned-rebuild",
        "fingerprint_key_mode": "compressed",
        "fingerprint_profile": fingerprint_profile,
        "left_spatial_orbitals": q_left,
        "right_spatial_orbitals": q_right,
        "joint_spatial_orbitals": q_total,
        "active_side_spatial_orbitals": q_active,
        "largest_character_support": largest_support,
        "active_fingerprint_primes": active_prime_count,
        "initialize_workers": initialize_workers,
        "parallel_initialize_bytes_per_orbital": (SPAWNED_PARALLEL_INITIALIZE_BYTES_PER_ORBITAL),
        "parallel_initialize_base_bytes": SPAWNED_PARALLEL_INITIALIZE_BASE_BYTES,
        "estimated_concurrent_initialize_bytes": concurrent_initialize_bytes,
        "child_bytes_per_orbital": child_coefficient,
        "memory_coefficient_calibration": (
            "pair343 two-prime fresh-process calibration"
            if fingerprint_profile == "two-prime"
            else (
                "source-bound staged-prime-one controls: min(288 B/Q, "
                "32 B/Q + 512 MiB), plus retained state, row-tiled product scratch, "
                "and 128 MiB launch headroom"
            )
        ),
        "candidate_prime1_bytes_per_orbital": SPAWNED_PRIME1_CANDIDATE_BYTES_PER_ORBITAL,
        "prime1_affine_bytes_per_orbital": SPAWNED_PRIME1_AFFINE_BYTES_PER_ORBITAL,
        "prime1_affine_base_bytes": SPAWNED_PRIME1_AFFINE_BASE_BYTES,
        "linear_estimated_child_active_bytes": linear_child_active_bytes,
        "affine_estimated_child_active_bytes": affine_child_active_bytes,
        "candidate_prime1_is_admission_bound": fingerprint_profile == "prime1-one-word",
        "candidate_linear_child_active_bytes": candidate_linear_child_active_bytes,
        "candidate_estimated_child_active_bytes": candidate_child_active_bytes,
        "candidate_estimated_child_phase_bytes": candidate_child_phase_bytes,
        "candidate_estimated_peak_bytes": candidate_estimated_peak_bytes,
        "candidate_estimated_launch_requirement_bytes": candidate_launch_requirement_bytes,
        "candidate_within_memory_cap": candidate_launch_requirement_bytes <= working_set_cap_bytes,
        "retained_parent_bytes_per_joint_orbital": SPAWNED_RETAINED_BYTES_PER_ORBITAL,
        "intern_worker_bytes_per_joint_orbital": SPAWNED_PARENT_INTERN_BYTES_PER_ORBITAL,
        "prime1_intern_worker_bytes_per_joint_orbital": (SPAWNED_PRIME1_INTERN_BYTES_PER_ORBITAL),
        "prime1_intern_worker_base_bytes": SPAWNED_PRIME1_INTERN_BASE_BYTES,
        "compiled_disk_bytes_per_joint_orbital": SPAWNED_COMPILED_DISK_BYTES_PER_ORBITAL,
        "estimated_child_active_bytes": child_active_bytes,
        "estimated_retained_parent_bytes": retained_parent_bytes,
        "product_workers": product_workers,
        "product_scratch_bytes": product_scratch_bytes,
        "estimated_child_phase_bytes": estimated_child_phase_bytes,
        "estimated_intern_worker_bytes": estimated_intern_worker_bytes,
        "estimated_ipc_disk_peak_bytes": estimated_ipc_disk_peak_bytes,
        "ipc_disk_headroom_bytes": IPC_DISK_HEADROOM_BYTES,
        "estimated_ipc_disk_requirement_bytes": estimated_ipc_disk_requirement_bytes,
        "ipc_disk_cap_bytes": ipc_disk_cap_bytes,
        "estimated_peak_bytes": estimated_peak_bytes,
        "launch_memory_headroom_bytes": LAUNCH_MEMORY_HEADROOM_BYTES,
        "estimated_launch_requirement_bytes": estimated_launch_requirement_bytes,
        "working_set_cap_bytes": working_set_cap_bytes,
        "product_terms": product_terms,
        "product_term_cap": product_term_cap,
        "within_cap": within_cap,
    }


@dataclass(frozen=True, slots=True)
class CycleSideModel:
    side: str
    carrier_order: int
    orbitals: SpatialOrbitals
    atomic_colors: np.ndarray
    character_layout: CharacterBlockLayout
    transform_plan: CharacterTransformPlan
    history_bytes: int
    lifted_generator_bytes: int
    build_seconds: float

    def audit(self) -> dict[str, Any]:
        point_orbits = self.orbitals.point_orbits
        retained_numpy_bytes = sum(
            array.nbytes
            for array in (
                point_orbits.point_orbit_labels,
                point_orbits.transporter_words,
                self.orbitals.source_point_orbits,
                self.orbitals.target_point_orbits,
                self.orbitals.relative_cosets,
                self.orbitals.representative_sources,
                self.orbitals.representative_targets,
                self.orbitals.weights,
                self.orbitals.point_pair_offsets,
                self.atomic_colors,
            )
        )
        return {
            "side": self.side,
            "carrier_order": self.carrier_order,
            "point_orbits": len(point_orbits.sizes),
            "spatial_orbitals": self.orbitals.orbital_count,
            "character_layout_bytes": self.character_layout.retained_numpy_bytes,
            "transform_plan_bytes": self.transform_plan.retained_numpy_bytes,
            "spatial_index_retained": self.orbitals.key_to_index is not None,
            "history_bytes_during_build": self.history_bytes,
            "lifted_generator_bytes_during_build": self.lifted_generator_bytes,
            "retained_numpy_bytes_excluding_python_orbital_map": retained_numpy_bytes,
            "total_retained_numpy_bytes": (
                retained_numpy_bytes
                + self.character_layout.retained_numpy_bytes
                + self.transform_plan.retained_numpy_bytes
            ),
            "build_seconds": self.build_seconds,
        }


def build_cycle_side_model(
    graph: Any,
    entry: dict[str, Any],
    *,
    side: str,
    basis_masks: tuple[int, ...],
    base_edges: tuple[tuple[int, int], ...],
) -> CycleSideModel:
    """Build one sparse cycle-action model after the cheap production gate."""

    started = perf_counter()
    coordinates = entry["coordinate_system"]["generated_vertex_coordinates"]
    map_name = "generated_even_to_brec_left" if side == "left" else "generated_odd_to_brec_right"
    mapping = entry["coordinate_bijections"][map_name]
    generated_generators = tuple(
        root_cycle_permutation(coordinates, base_edges, edge_mask) for edge_mask in basis_masks
    )
    root_generators = tuple(
        transport_root_permutation(permutation, mapping) for permutation in generated_generators
    )
    history = line_history_pairs(_indexed_dataset_graph(graph), depth=3)
    generators = lift_generators(root_generators, history)
    carrier_order = len(history[-1])
    point_orbits = orbit_stabilizers(generators, carrier_order)
    orbitals = compile_spatial_orbitals(generators, point_orbits, retain_key_index=False)
    atomic_colors = atomic_orbital_colors(orbitals, history[-1])
    character_layout = compile_character_block_layout(orbitals)
    transform_plan = compile_character_transform_plan(orbitals, layout=character_layout)
    # Production never constructs the Python tuple-key dictionary; all
    # evaluator transforms use the two audited uint32 permutations.
    return CycleSideModel(
        side=side,
        carrier_order=carrier_order,
        orbitals=orbitals,
        atomic_colors=atomic_colors,
        character_layout=character_layout,
        transform_plan=transform_plan,
        history_bytes=sum(pairs.nbytes for pairs in history),
        lifted_generator_bytes=sum(permutation.nbytes for permutation in generators),
        build_seconds=perf_counter() - started,
    )


def build_cycle_pair_models(
    dataset: Any, entry: dict[str, Any]
) -> tuple[CycleSideModel, CycleSideModel]:
    index = int(entry["index"])
    base_edges = tuple(
        tuple(int(vertex) for vertex in edge)
        for edge in entry["coordinate_system"]["base_edges_by_index"]
    )
    base = decode_graph6(CFI_BASE_GRAPH6[index])
    basis_masks = cycle_basis_masks(base.number_of_nodes(), base_edges)
    return (
        build_cycle_side_model(
            dataset[index, 0],
            entry,
            side="left",
            basis_masks=basis_masks,
            base_edges=base_edges,
        ),
        build_cycle_side_model(
            dataset[index, 1],
            entry,
            side="right",
            basis_masks=basis_masks,
            base_edges=base_edges,
        ),
    )


def _cycle_side_coordinate_sha256(model: CycleSideModel) -> str:
    """Bind reusable color arrays to one exact canonical orbital ordering."""

    digest = sha256()
    digest.update(model.side.encode("ascii"))
    digest.update(model.carrier_order.to_bytes(8, "little"))
    digest.update(model.orbitals.beta.to_bytes(2, "little"))
    point_orbits = model.orbitals.point_orbits
    for size, stabilizer in zip(point_orbits.sizes, point_orbits.stabilizers, strict=True):
        digest.update(int(size).to_bytes(8, "little"))
        digest.update(len(stabilizer).to_bytes(2, "little"))
        for row in stabilizer:
            digest.update(int(row).to_bytes(2, "little"))
    for array in (
        model.orbitals.source_point_orbits,
        model.orbitals.target_point_orbits,
        model.orbitals.relative_cosets,
        model.orbitals.representative_sources,
        model.orbitals.representative_targets,
        model.orbitals.weights,
        model.orbitals.point_pair_offsets,
        model.atomic_colors,
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(len(contiguous).to_bytes(8, "little"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


@dataclass(slots=True)
class RebuildSideState:
    """Minimal state retained while the large side model is discarded."""

    side: str
    carrier_order: int
    coordinate_sha256: str
    colors: np.ndarray
    weights: np.ndarray


def _packed_weight_exponents(
    weights: np.ndarray,
    *,
    beta: int | None = None,
    carrier_order: int | None = None,
) -> np.ndarray:
    """Losslessly encode power-of-two cycle-orbit weights as uint8 exponents."""

    values = np.asarray(weights, dtype=np.uint64)
    _require(values.ndim == 1 and np.all(values > 0), "invalid orbital weights")
    _require(
        np.all((values & (values - np.uint64(1))) == 0),
        "cycle orbital weights must be powers of two",
    )
    exponents = np.zeros(len(values), dtype=np.uint8)
    unmatched = np.ones(len(values), dtype=bool)
    for exponent in range(64):
        mask = values == np.uint64(1 << exponent)
        exponents[mask] = np.uint8(exponent)
        unmatched[mask] = False
    _require(not np.any(unmatched), "orbital weight exponent overflow")
    if beta is not None:
        _require(type(beta) is int and 0 <= beta <= 63, "bad weight cycle dimension")
        _require(int(exponents.max(initial=0)) <= beta, "orbital weight exceeds cycle group")
    if carrier_order is not None:
        _require(carrier_order >= 0, "bad weight carrier order")
        _require(
            sum(1 << int(exponent) for exponent in exponents) == carrier_order * carrier_order,
            "packed orbital weights do not cover all ordered pairs",
        )
    return exponents


def _weighted_cycle_histogram_exponents(
    colors: np.ndarray,
    weight_exponents: np.ndarray,
    color_count: int,
) -> np.ndarray:
    """Accumulate an exact histogram without retaining uint32 weights."""

    color_values = np.asarray(colors, dtype=np.uint32)
    exponents = np.asarray(weight_exponents, dtype=np.uint8)
    _require(color_values.shape == exponents.shape, "packed histogram shape mismatch")
    _require(int(exponents.max(initial=0)) < 63, "packed histogram weight is too large")
    histogram = np.zeros(color_count, dtype=np.int64)
    chunk_size = 1 << 20
    for start in range(0, len(color_values), chunk_size):
        stop = min(start + chunk_size, len(color_values))
        weights = np.left_shift(
            np.uint64(1), exponents[start:stop].astype(np.uint64, copy=False)
        ).astype(np.int64, copy=False)
        np.add.at(histogram, color_values[start:stop], weights)
    return histogram


def _resolve_ipc_path(ipc_root: Path, relative: str) -> Path:
    root = ipc_root.resolve()
    raw = Path(relative)
    _require(not raw.is_absolute() and ".." not in raw.parts, "invalid relative IPC path")
    unresolved = root / raw
    _require(not unresolved.is_symlink(), "IPC path must not be a symlink")
    candidate = unresolved.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise AssertionError("IPC path escapes its job root") from exc
    return candidate


def _finalize_content_addressed_npy(
    temporary: Path,
    *,
    ipc_root: Path,
    prefix: str,
    dtype: np.dtype[Any],
    shape: tuple[int, ...],
) -> dict[str, Any]:
    digest = file_sha256(temporary)
    destination = ipc_root / "arrays" / f"{digest}.npy"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        _require(not destination.is_symlink(), "content-addressed IPC path is a symlink")
        _require(file_sha256(destination) == digest, "content-addressed IPC collision")
        temporary.unlink()
    else:
        temporary.replace(destination)
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    return {
        "path": str(destination.relative_to(ipc_root)),
        "file_sha256": digest,
        "dtype": np.dtype(dtype).str,
        "shape": list(shape),
        "array_nbytes": int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize,
        "npy_bytes": destination.stat().st_size,
    }


def _write_content_addressed_array(
    ipc_root: Path,
    prefix: str,
    values: np.ndarray,
) -> dict[str, Any]:
    """Atomically publish one mmap-compatible, content-addressed NPY array."""

    array = np.ascontiguousarray(values)
    arrays = ipc_root / "arrays"
    arrays.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb", dir=arrays, prefix=f".{prefix}.", suffix=".tmp", delete=False
    ) as handle:
        np.save(handle, array, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    return _finalize_content_addressed_npy(
        temporary,
        ipc_root=ipc_root,
        prefix=prefix,
        dtype=array.dtype,
        shape=array.shape,
    )


def _write_content_addressed_array_cast(
    ipc_root: Path,
    prefix: str,
    values: np.ndarray,
    *,
    dtype: np.dtype[Any],
    chunk_size: int = 1 << 20,
) -> dict[str, Any]:
    """Publish an exact narrowing cast with bounded conversion memory.

    The target is written as a canonical little-endian NPY stream.  Only one
    chunk is converted at a time, so narrowing a multi-gigabyte mmap never
    creates a second full resident array.  Every value is range-checked before
    publication; this is representation compression, not modular truncation.
    """

    source = np.asarray(values)
    target_dtype = np.dtype(dtype)
    _require(
        source.ndim == 1
        and np.issubdtype(source.dtype, np.integer)
        and np.issubdtype(target_dtype, np.unsignedinteger)
        and target_dtype.byteorder in {"<", "=", "|"}
        and chunk_size > 0,
        "bad bounded array cast",
    )
    target_dtype = target_dtype.newbyteorder("<")
    limit = np.iinfo(target_dtype).max
    arrays = ipc_root / "arrays"
    arrays.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb", dir=arrays, prefix=f".{prefix}.", suffix=".tmp", delete=False
    ) as handle:
        np.lib.format.write_array_header_2_0(
            handle,
            {
                "descr": np.lib.format.dtype_to_descr(target_dtype),
                "fortran_order": False,
                "shape": source.shape,
            },
        )
        for start in range(0, len(source), chunk_size):
            stop = min(start + chunk_size, len(source))
            chunk = source[start:stop]
            if np.issubdtype(chunk.dtype, np.signedinteger):
                _require(not np.any(chunk < 0), "bounded array cast input is negative")
            _require(int(chunk.max(initial=0)) <= limit, "bounded array cast would truncate")
            converted = np.asarray(chunk, dtype=target_dtype)
            handle.write(memoryview(converted).cast("B"))
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    return _finalize_content_addressed_npy(
        temporary,
        ipc_root=ipc_root,
        prefix=prefix,
        dtype=target_dtype,
        shape=source.shape,
    )


def _write_content_addressed_array_parts(
    ipc_root: Path,
    prefix: str,
    parts: tuple[np.ndarray, ...],
    *,
    dtype: np.dtype[Any],
) -> dict[str, Any]:
    """Publish a concatenation without materializing it in parent memory."""

    arrays = ipc_root / "arrays"
    arrays.mkdir(parents=True, exist_ok=True)
    descriptor, raw_name = tempfile.mkstemp(dir=arrays, prefix=f".{prefix}.", suffix=".tmp")
    os.close(descriptor)
    temporary = Path(raw_name)
    total = sum(len(part) for part in parts)
    mapped = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=(total,))
    offset = 0
    for part in parts:
        stop = offset + len(part)
        mapped[offset:stop] = np.asarray(part, dtype=dtype)
        offset = stop
    mapped.flush()
    del mapped
    descriptor = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return _finalize_content_addressed_npy(
        temporary,
        ipc_root=ipc_root,
        prefix=prefix,
        dtype=np.dtype(dtype),
        shape=(total,),
    )


def _write_searchsorted_colors(
    ipc_root: Path,
    prefix: str,
    words: np.ndarray,
    unique_words: np.ndarray,
    *,
    start: int,
    stop: int,
    chunk_size: int = 1 << 20,
) -> tuple[dict[str, Any], int, int]:
    """Map keys to canonical ascending IDs without a full int64 inverse."""

    _require(
        words.dtype == unique_words.dtype == np.dtype(np.uint64)
        and words.ndim == unique_words.ndim == 1
        and 0 <= start < stop <= len(words)
        and chunk_size > 0,
        "bad chunked interning inputs",
    )
    _require(len(unique_words) < (1 << 32), "joint color namespace exceeds uint32")
    arrays = ipc_root / "arrays"
    arrays.mkdir(parents=True, exist_ok=True)
    descriptor, raw_name = tempfile.mkstemp(dir=arrays, prefix=f".{prefix}.", suffix=".tmp")
    os.close(descriptor)
    temporary = Path(raw_name)
    length = stop - start
    mapped = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.dtype(np.uint32),
        shape=(length,),
    )
    minimum = len(unique_words)
    maximum = -1
    for offset in range(start, stop, chunk_size):
        chunk_stop = min(offset + chunk_size, stop)
        raw = np.asarray(words[offset:chunk_stop], dtype=np.uint64)
        inverse = np.searchsorted(unique_words, raw)
        _require(
            np.all(inverse < len(unique_words)) and np.array_equal(unique_words[inverse], raw),
            "joint key is absent from canonical namespace",
        )
        minimum = min(minimum, int(inverse.min(initial=len(unique_words))))
        maximum = max(maximum, int(inverse.max(initial=-1)))
        mapped[offset - start : chunk_stop - start] = inverse
        del raw, inverse
    mapped.flush()
    del mapped
    descriptor = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return (
        _finalize_content_addressed_npy(
            temporary,
            ipc_root=ipc_root,
            prefix=prefix,
            dtype=np.dtype(np.uint32),
            shape=(length,),
        ),
        minimum,
        maximum,
    )


def _prime1_bitset_rank_index(
    word_arrays: tuple[np.ndarray, ...],
    *,
    modulus: int,
    chunk_size: int = 1 << 20,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compile an exact ascending-key rank index in bounded memory.

    Prime-one fingerprint words are public residues below ``modulus``. A
    dense bit per possible residue is therefore much smaller than sorting and
    retaining every joint orbital key on the hard BREC cases. The prefix
    popcount assigns precisely the same canonical ID as ``np.unique``:
    ``rank(key) = |{present value < key}|``.
    """

    _require(
        type(modulus) is int and 1 < modulus < (1 << 32) and chunk_size > 0,
        "bad prime-one bitset rank parameters",
    )
    _require(word_arrays, "prime-one bitset rank needs at least one key array")
    bitset = np.zeros((modulus + 63) // 64, dtype=np.uint64)
    for words in word_arrays:
        _require(
            words.dtype in {np.dtype(np.uint32), np.dtype(np.uint64)} and words.ndim == 1,
            "bad key array",
        )
        for start in range(0, len(words), chunk_size):
            stop = min(start + chunk_size, len(words))
            raw = np.asarray(words[start:stop], dtype=np.uint64)
            _require(not np.any(raw >= modulus), "prime-one key is outside its modulus")
            slots = np.right_shift(raw, np.uint64(6))
            offsets = np.bitwise_and(raw, np.uint64(63))
            masks = np.left_shift(np.uint64(1), offsets)
            np.bitwise_or.at(bitset, slots, masks)
    counts = np.bitwise_count(bitset)
    prefix = np.empty(len(bitset) + 1, dtype=np.uint32)
    prefix[0] = 0
    np.cumsum(counts, dtype=np.uint32, out=prefix[1:])
    del counts
    color_count = int(prefix[-1])
    _require(1 <= color_count < (1 << 32), "joint color namespace exceeds uint32")
    return bitset, prefix, color_count


def _write_bitset_rank_colors(
    ipc_root: Path,
    prefix_name: str,
    words: np.ndarray,
    bitset: np.ndarray,
    rank_prefix: np.ndarray,
    *,
    chunk_size: int = 1 << 20,
) -> tuple[dict[str, Any], int, int]:
    """Map residues to exact ascending IDs using a bitset rank index."""

    _require(
        words.dtype in {np.dtype(np.uint32), np.dtype(np.uint64)}
        and bitset.dtype == np.dtype(np.uint64)
        and words.ndim == bitset.ndim == 1
        and rank_prefix.dtype == np.dtype(np.uint32)
        and rank_prefix.shape == (len(bitset) + 1,)
        and chunk_size > 0,
        "bad bitset-rank interning inputs",
    )
    color_count = int(rank_prefix[-1])
    arrays = ipc_root / "arrays"
    arrays.mkdir(parents=True, exist_ok=True)
    descriptor, raw_name = tempfile.mkstemp(dir=arrays, prefix=f".{prefix_name}.", suffix=".tmp")
    os.close(descriptor)
    temporary = Path(raw_name)
    mapped = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.dtype(np.uint32),
        shape=words.shape,
    )
    minimum = color_count
    maximum = -1
    for start in range(0, len(words), chunk_size):
        stop = min(start + chunk_size, len(words))
        raw = np.asarray(words[start:stop], dtype=np.uint64)
        slots = np.right_shift(raw, np.uint64(6))
        offsets = np.bitwise_and(raw, np.uint64(63))
        key_masks = np.left_shift(np.uint64(1), offsets)
        selected = bitset[slots]
        _require(np.all(np.bitwise_and(selected, key_masks) != 0), "rank index misses a key")
        lower_masks = key_masks - np.uint64(1)
        colors = rank_prefix[slots] + np.bitwise_count(np.bitwise_and(selected, lower_masks))
        _require(not np.any(colors >= color_count), "ranked color exceeds its namespace")
        mapped[start:stop] = colors.astype(np.uint32, copy=False)
        minimum = min(minimum, int(colors.min(initial=color_count)))
        maximum = max(maximum, int(colors.max()))
    mapped.flush()
    del mapped
    descriptor = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    record = _finalize_content_addressed_npy(
        temporary,
        ipc_root=ipc_root,
        prefix=prefix_name,
        dtype=np.dtype(np.uint32),
        shape=words.shape,
    )
    return record, minimum, maximum


def _write_compiled_side_record(
    ipc_root: Path,
    model: CycleSideModel,
    *,
    source_sha256: str,
    config_sha256: str,
    coordinate_sha256: str,
) -> dict[str, Any]:
    """Publish the minimal read-only runtime needed after graph compilation."""

    layout = model.character_layout
    plan = model.transform_plan
    support_offsets = np.zeros(len(layout.supports) + 1, dtype=np.uint64)
    for index, support in enumerate(layout.supports):
        support_offsets[index + 1] = support_offsets[index] + len(support)
    bucket_metadata = [
        {
            "quotient_order": bucket.quotient_order,
            "segment_count": bucket.segment_count,
        }
        for bucket in plan.buckets
    ]
    weight_dtype = (
        np.dtype("<u2")
        if int(model.orbitals.weights.max(initial=0)) <= np.iinfo(np.uint16).max
        else np.dtype("<u4")
    )
    arrays = {
        "source_point_orbits": _write_content_addressed_array(
            ipc_root, f"{model.side}-compiled-sources", model.orbitals.source_point_orbits
        ),
        "target_point_orbits": _write_content_addressed_array(
            ipc_root, f"{model.side}-compiled-targets", model.orbitals.target_point_orbits
        ),
        "weights": _write_content_addressed_array_cast(
            ipc_root,
            f"{model.side}-compiled-weights",
            model.orbitals.weights,
            dtype=weight_dtype,
        ),
        "layout_offsets": _write_content_addressed_array(
            ipc_root, f"{model.side}-compiled-layout-offsets", layout.offsets
        ),
        "support_offsets": _write_content_addressed_array(
            ipc_root, f"{model.side}-compiled-support-offsets", support_offsets
        ),
        "supports": _write_content_addressed_array_parts(
            ipc_root,
            f"{model.side}-compiled-supports",
            tuple(layout.supports),
            dtype=np.dtype(np.uint32),
        ),
        "spatial_starts": _write_content_addressed_array_parts(
            ipc_root,
            f"{model.side}-compiled-spatial-starts",
            tuple(bucket.spatial_starts for bucket in plan.buckets),
            dtype=np.dtype(np.uint32),
        ),
        "packed_indices": _write_content_addressed_array_parts(
            ipc_root,
            f"{model.side}-compiled-packed-indices",
            tuple(bucket.packed_indices.ravel() for bucket in plan.buckets),
            dtype=np.dtype(np.uint32),
        ),
    }
    record = {
        "schema": SPAWN_COMPILED_SIDE_SCHEMA,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "side": model.side,
        "coordinate_sha256": coordinate_sha256,
        "carrier_order": model.carrier_order,
        "beta": model.orbitals.beta,
        "spatial_orbitals": model.orbitals.orbital_count,
        "point_sizes": list(model.orbitals.point_orbits.sizes),
        "stabilizers": [list(rows) for rows in model.orbitals.point_orbits.stabilizers],
        "bucket_metadata": bucket_metadata,
        "arrays": arrays,
    }
    return {**record, "content_sha256": content_sha256(record)}


def _validate_compiled_side_record(
    record: dict[str, Any],
    *,
    source_sha256: str,
    config_sha256: str,
    side: str,
    coordinate_sha256: str,
    carrier_order: int,
    beta: int,
    spatial_orbitals: int,
) -> None:
    """Validate every namespace and array-shape binding of a compiled side."""

    _require(
        record.get("content_sha256") == content_sha256(record),
        "compiled-side content digest mismatch",
    )
    _require(
        record.get("schema") == SPAWN_COMPILED_SIDE_SCHEMA
        and record.get("source_sha256") == source_sha256
        and record.get("config_sha256") == config_sha256
        and record.get("side") == side
        and record.get("coordinate_sha256") == coordinate_sha256
        and record.get("carrier_order") == carrier_order
        and record.get("beta") == beta
        and record.get("spatial_orbitals") == spatial_orbitals,
        "compiled-side identity mismatch",
    )
    point_sizes = record.get("point_sizes")
    stabilizers = record.get("stabilizers")
    _require(
        isinstance(point_sizes, list)
        and point_sizes
        and all(type(value) is int and value > 0 for value in point_sizes)
        and sum(point_sizes) == carrier_order,
        "compiled-side point sizes are invalid",
    )
    _require(
        isinstance(stabilizers, list)
        and len(stabilizers) == len(point_sizes)
        and all(
            isinstance(rows, list)
            and all(type(row) is int and 0 < row < (1 << beta) for row in rows)
            for rows in stabilizers
        ),
        "compiled-side stabilizers are invalid",
    )
    metadata = record.get("bucket_metadata")
    _require(
        isinstance(metadata, list)
        and metadata
        and all(
            isinstance(item, dict)
            and type(item.get("quotient_order")) is int
            and item["quotient_order"] > 0
            and item["quotient_order"] & (item["quotient_order"] - 1) == 0
            and type(item.get("segment_count")) is int
            and item["segment_count"] > 0
            for item in metadata
        )
        and sum(item["quotient_order"] * item["segment_count"] for item in metadata)
        == spatial_orbitals,
        "compiled-side bucket metadata is invalid",
    )
    arrays = record.get("arrays")
    _require(
        isinstance(arrays, dict)
        and set(arrays)
        == {
            "source_point_orbits",
            "target_point_orbits",
            "weights",
            "layout_offsets",
            "support_offsets",
            "supports",
            "spatial_starts",
            "packed_indices",
        },
        "compiled-side array roles are invalid",
    )
    expected = {
        "source_point_orbits": ("<u4", [spatial_orbitals]),
        "target_point_orbits": ("<u4", [spatial_orbitals]),
        "layout_offsets": ("<u8", [(1 << beta) + 1]),
        "support_offsets": ("<u8", [(1 << beta) + 1]),
        "packed_indices": ("<u4", [spatial_orbitals]),
    }
    for role, (dtype, shape) in expected.items():
        _require(
            arrays[role].get("dtype") == dtype and arrays[role].get("shape") == shape,
            f"compiled-side {role} metadata mismatch",
        )
    _require(
        arrays["weights"].get("dtype") in {"<u2", "<u4"}
        and arrays["weights"].get("shape") == [spatial_orbitals],
        "compiled-side weight metadata mismatch",
    )
    _require(
        arrays["supports"].get("dtype") == "<u4"
        and isinstance(arrays["supports"].get("shape"), list)
        and len(arrays["supports"]["shape"]) == 1,
        "compiled-side supports metadata mismatch",
    )
    segment_count = sum(int(item["segment_count"]) for item in metadata)
    _require(
        arrays["spatial_starts"].get("dtype") == "<u4"
        and arrays["spatial_starts"].get("shape") == [segment_count],
        "compiled-side spatial-start metadata mismatch",
    )


def _load_compiled_side_runtime(
    ipc_root: Path,
    record: dict[str, Any],
    *,
    source_sha256: str,
    config_sha256: str,
    side: str,
    coordinate_sha256: str,
    carrier_order: int,
    beta: int,
    spatial_orbitals: int,
) -> tuple[SpatialOrbitals, CharacterBlockLayout, CharacterTransformPlan]:
    """Load a compiled side entirely as immutable memory-mapped arrays."""

    _validate_compiled_side_record(
        record,
        source_sha256=source_sha256,
        config_sha256=config_sha256,
        side=side,
        coordinate_sha256=coordinate_sha256,
        carrier_order=carrier_order,
        beta=beta,
        spatial_orbitals=spatial_orbitals,
    )
    arrays = record["arrays"]
    loaded = {
        role: _load_content_addressed_array(ipc_root, value) for role, value in arrays.items()
    }
    orbit_count = len(record["point_sizes"])
    sources = loaded["source_point_orbits"]
    targets = loaded["target_point_orbits"]
    weights = loaded["weights"]
    _require(
        int(sources.max(initial=0)) < orbit_count and int(targets.max(initial=0)) < orbit_count,
        "compiled-side point-orbit labels overflow",
    )
    _require(
        int(weights.sum(dtype=np.uint64)) == carrier_order * carrier_order,
        "compiled-side weights do not cover the carrier square",
    )
    point_orbits = OrbitData(
        representatives=tuple(range(orbit_count)),
        sizes=tuple(int(value) for value in record["point_sizes"]),
        stabilizers=tuple(tuple(int(row) for row in rows) for rows in record["stabilizers"]),
        point_orbit_labels=np.empty(0, dtype=np.uint32),
        transporter_words=np.empty(0, dtype=np.uint16),
    )
    orbitals = SpatialOrbitals(
        beta=beta,
        point_orbits=point_orbits,
        source_point_orbits=sources,
        target_point_orbits=targets,
        relative_cosets=np.empty(0, dtype=np.uint16),
        representative_sources=np.empty(0, dtype=np.uint32),
        representative_targets=np.empty(0, dtype=np.uint32),
        weights=weights,
        point_pair_offsets=np.empty(0, dtype=np.uint64),
        key_to_index=None,
    )
    layout_offsets = loaded["layout_offsets"]
    support_offsets = loaded["support_offsets"]
    supports_flat = loaded["supports"]
    _require(
        int(layout_offsets[0]) == 0
        and int(layout_offsets[-1]) == spatial_orbitals
        and np.all(layout_offsets[:-1] <= layout_offsets[1:]),
        "compiled-side layout offsets are invalid",
    )
    _require(
        int(support_offsets[0]) == 0
        and int(support_offsets[-1]) == len(supports_flat)
        and np.all(support_offsets[:-1] <= support_offsets[1:]),
        "compiled-side support offsets are invalid",
    )
    supports = tuple(
        supports_flat[int(support_offsets[index]) : int(support_offsets[index + 1])]
        for index in range(1 << beta)
    )
    _require(
        all(
            len(support) ** 2 == int(layout_offsets[index + 1] - layout_offsets[index])
            for index, support in enumerate(supports)
        ),
        "compiled-side supports and block offsets disagree",
    )
    layout = CharacterBlockLayout(
        beta=beta,
        supports=supports,
        local_indices=(),
        offsets=layout_offsets,
    )
    spatial_flat = loaded["spatial_starts"]
    packed_flat = loaded["packed_indices"]
    buckets: list[CharacterTransformBucket] = []
    spatial_cursor = 0
    packed_cursor = 0
    for item in record["bucket_metadata"]:
        quotient_order = int(item["quotient_order"])
        segment_count = int(item["segment_count"])
        spatial_stop = spatial_cursor + segment_count
        packed_stop = packed_cursor + quotient_order * segment_count
        starts = spatial_flat[spatial_cursor:spatial_stop]
        _require(
            len(starts) == segment_count
            and np.all(starts.astype(np.uint64) + quotient_order <= spatial_orbitals),
            "compiled-side spatial starts overflow",
        )
        buckets.append(
            CharacterTransformBucket(
                quotient_order=quotient_order,
                spatial_starts=starts,
                packed_indices=packed_flat[packed_cursor:packed_stop].reshape(
                    segment_count, quotient_order
                ),
            )
        )
        spatial_cursor = spatial_stop
        packed_cursor = packed_stop
    _require(
        spatial_cursor == len(spatial_flat) and packed_cursor == spatial_orbitals,
        "compiled-side transform plan is incomplete",
    )
    plan = CharacterTransformPlan(
        layout=layout,
        buckets=tuple(buckets),
        planned_entries=spatial_orbitals,
    )
    return orbitals, layout, plan


def _write_prime1_stage_record(
    ipc_root: Path,
    prepared: Prime1PreparedFields,
    *,
    index: int,
    side: str,
    round_index: int,
    source_sha256: str,
    config_sha256: str,
    coordinate_sha256: str,
    compiled_side_sha256: str,
) -> dict[str, Any]:
    arrays = {
        "words": _write_content_addressed_array_cast(
            ipc_root,
            f"{side}-r{round_index}-prime1-words-base",
            prepared.words,
            dtype=np.dtype("<u4"),
        ),
        "first_blocks": _write_content_addressed_array_cast(
            ipc_root,
            f"{side}-r{round_index}-prime1-first-blocks",
            prepared.first_blocks,
            dtype=np.dtype("<u4"),
        ),
        "second_blocks": _write_content_addressed_array_cast(
            ipc_root,
            f"{side}-r{round_index}-prime1-second-blocks",
            prepared.second_blocks,
            dtype=np.dtype("<u4"),
        ),
        "second_moment_base": _write_content_addressed_array_cast(
            ipc_root,
            f"{side}-r{round_index}-prime1-second-base",
            prepared.second_moment_base,
            dtype=np.dtype("<u4"),
        ),
        "third_moment_base": _write_content_addressed_array_cast(
            ipc_root,
            f"{side}-r{round_index}-prime1-third-base",
            prepared.third_moment_base,
            dtype=np.dtype("<u4"),
        ),
    }
    record = {
        "schema": SPAWN_PRIME1_STAGE_SCHEMA,
        "index": index,
        "side": side,
        "round": round_index,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "coordinate_sha256": coordinate_sha256,
        "compiled_side_sha256": compiled_side_sha256,
        "arrays": arrays,
    }
    return {**record, "content_sha256": content_sha256(record)}


def _write_prime1_stage_streaming(
    ipc_root: Path,
    orbitals: SpatialOrbitals,
    colors: np.ndarray,
    *,
    carrier_order: int,
    layout: CharacterBlockLayout,
    plan: CharacterTransformPlan,
    index: int,
    side: str,
    round_index: int,
    source_sha256: str,
    config_sha256: str,
    coordinate_sha256: str,
    compiled_side_sha256: str,
) -> dict[str, Any]:
    """Publish each exact prime-one stage field before computing the next."""

    arrays: dict[str, dict[str, Any]] = {}
    for role, values in _iter_cycle_fingerprint_prime1_fields(
        orbitals,
        colors,
        carrier_order=carrier_order,
        layout=layout,
        plan=plan,
    ):
        arrays[role] = _write_content_addressed_array_cast(
            ipc_root,
            f"{side}-r{round_index}-prime1-{role}",
            values,
            dtype=np.dtype("<u4"),
        )
        del values
        gc.collect()
    _require(
        set(arrays)
        == {
            "words",
            "first_blocks",
            "second_blocks",
            "second_moment_base",
            "third_moment_base",
        },
        "streamed prime-one stage is incomplete",
    )
    record = {
        "schema": SPAWN_PRIME1_STAGE_SCHEMA,
        "index": index,
        "side": side,
        "round": round_index,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "coordinate_sha256": coordinate_sha256,
        "compiled_side_sha256": compiled_side_sha256,
        "arrays": arrays,
    }
    return {**record, "content_sha256": content_sha256(record)}


def _load_prime1_stage(
    ipc_root: Path,
    record: dict[str, Any],
    *,
    request: dict[str, Any],
    spatial_orbitals: int,
) -> Prime1PreparedFields:
    _require(
        record.get("content_sha256") == content_sha256(record),
        "prime-one stage content digest mismatch",
    )
    _require(
        record.get("schema") == SPAWN_PRIME1_STAGE_SCHEMA
        and record.get("index") == int(request["index"])
        and record.get("side") == request["side"]
        and record.get("round") == int(request["round"])
        and record.get("source_sha256") == request["source_sha256"]
        and record.get("config_sha256") == request["config_sha256"]
        and record.get("coordinate_sha256") == request["coordinate_sha256"]
        and record.get("compiled_side_sha256") == request["compiled_side"]["content_sha256"],
        "prime-one stage identity mismatch",
    )
    arrays = record.get("arrays")
    roles = {
        "words",
        "first_blocks",
        "second_blocks",
        "second_moment_base",
        "third_moment_base",
    }
    _require(isinstance(arrays, dict) and set(arrays) == roles, "bad prime-one stage roles")
    loaded: dict[str, np.ndarray] = {}
    for role in roles:
        values = _load_content_addressed_array(ipc_root, arrays[role])
        _require(
            values.dtype in {np.dtype(np.uint32), np.dtype(np.uint64)}
            and values.shape == (spatial_orbitals,),
            f"prime-one stage {role} mismatch",
        )
        loaded[role] = values
    return Prime1PreparedFields(
        words=loaded["words"],
        first_blocks=loaded["first_blocks"],
        second_blocks=loaded["second_blocks"],
        second_moment_base=loaded["second_moment_base"],
        third_moment_base=loaded["third_moment_base"],
    )


def _load_content_addressed_array(
    ipc_root: Path,
    record: dict[str, Any],
    *,
    mmap_mode: str = "r",
) -> np.ndarray:
    path = _resolve_ipc_path(ipc_root, str(record["path"]))
    _require(path.is_file(), "IPC array is missing")
    _require(file_sha256(path) == record.get("file_sha256"), "IPC array digest mismatch")
    array = np.load(path, allow_pickle=False, mmap_mode=mmap_mode)
    _require(array.ndim == 1 and array.flags.c_contiguous, "IPC array must be contiguous 1-D")
    _require(
        array.dtype.str in {"<u2", "<u4", "<u8", "|u1"},
        "IPC array has a noncanonical dtype or byte order",
    )
    _require(array.dtype.str == record.get("dtype"), "IPC array dtype mismatch")
    _require(list(array.shape) == record.get("shape"), "IPC array shape mismatch")
    _require(array.nbytes == record.get("array_nbytes"), "IPC array byte-size mismatch")
    return array


def _ipc_array_store_bytes(ipc_root: Path) -> int:
    return sum(path.stat().st_size for path in (ipc_root / "arrays").glob("*.npy"))


def _unlink_ipc_array_records(
    ipc_root: Path,
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    protected: tuple[dict[str, Any], ...] = (),
) -> None:
    protected_paths = {str(record["path"]) for record in protected}
    for relative in {str(record["path"]) for record in records} - protected_paths:
        path = _resolve_ipc_path(ipc_root, relative)
        if path.exists():
            path.unlink()


def _ephemeral_array_audit(record: dict[str, Any]) -> dict[str, Any]:
    """Retain content/dtype evidence without claiming temporary paths persist."""

    return {key: value for key, value in record.items() if key != "path"} | {
        "ephemeral_ipc_not_persisted_in_final_artifact": True
    }


def _ephemeral_arrays_audit(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {role: _ephemeral_array_audit(record) for role, record in records.items()}


def _ephemeral_bound_record_audit(record: dict[str, Any]) -> dict[str, Any]:
    """Remove temporary paths while preserving a compiled/stage content proof."""

    audit = {
        key: (_ephemeral_arrays_audit(value) if key == "arrays" else value)
        for key, value in record.items()
    }
    audit["audit_sha256"] = canonical_sha256(audit)
    return audit


def _spawned_joint_state_audit(
    *,
    index: int,
    round_index: int,
    color_count: int,
    source_sha256: str,
    config_sha256: str,
    states: list[SpawnedSideState],
) -> dict[str, Any]:
    """Retain a path-free semantic digest of the live spawned joint state."""

    audit = {
        "schema": "ilg-tower-brec-cfi-cycle-wht-joint-state-audit-v1",
        "index": index,
        "round": round_index,
        "color_count": color_count,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "namespace": "left then right, joint ascending unsigned-integer interning",
        "sides": {
            state.side: {
                "carrier_order": state.carrier_order,
                "beta": state.beta,
                "coordinate_sha256": state.coordinate_sha256,
                "colors": _ephemeral_array_audit(state.colors),
                "weight_exponents": _ephemeral_array_audit(state.weight_exponents),
                "compiled_side_content_sha256": state.compiled_side["content_sha256"],
            }
            for state in states
        },
    }
    return {**audit, "audit_sha256": canonical_sha256(audit)}


class _WorkerRSSWatchdog:
    """Fail a side worker closed when its own RSS exceeds the parent allowance."""

    def __init__(self, cap_bytes: int) -> None:
        self.cap_bytes = cap_bytes
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._monitor, daemon=True)

    def _monitor(self) -> None:
        while not self.stop.wait(0.05):
            if _peak_rss_bytes() > self.cap_bytes:
                os._exit(97)

    def __enter__(self) -> _WorkerRSSWatchdog:
        _require(self.cap_bytes > 0, "worker RSS allowance is empty")
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()


@dataclass(slots=True)
class SpawnedSideState:
    side: str
    carrier_order: int
    beta: int
    coordinate_sha256: str
    colors: dict[str, Any]
    weight_exponents: dict[str, Any]
    compiled_side: dict[str, Any]


def _validate_worker_request(request_path: Path) -> tuple[dict[str, Any], Path]:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    _require(
        request.get("content_sha256") == content_sha256(request),
        "side-worker request content digest mismatch",
    )
    _require(request.get("schema") == SPAWN_WORKER_REQUEST_SCHEMA, "bad worker request schema")
    ipc_root = Path(request["ipc_root"]).resolve()
    _require(ipc_root.is_dir(), "side-worker IPC root is missing")
    _require(
        request_path.resolve().is_relative_to(ipc_root),
        "side-worker request must live under its IPC root",
    )
    return request, ipc_root


def _validate_spawned_joint_state(
    state: dict[str, Any],
    request: dict[str, Any],
) -> None:
    _require(
        state.get("content_sha256") == content_sha256(state)
        and state.get("content_sha256") == request.get("joint_state_sha256"),
        "worker joint-state digest mismatch",
    )
    _require(
        state.get("schema") == "ilg-tower-brec-cfi-cycle-wht-joint-state-v1"
        and state.get("namespace") == "left then right, joint ascending unsigned-integer interning"
        and state.get("index") == int(request["index"])
        and state.get("round") == int(request["round"]) - 1
        and state.get("source_sha256") == request["source_sha256"]
        and state.get("config_sha256") == request["config_sha256"],
        "worker joint-state binding mismatch",
    )
    _require(
        type(state.get("color_count")) is int and 1 <= state["color_count"] < (1 << 32),
        "worker joint-state color count is invalid",
    )
    sides = state.get("sides")
    _require(isinstance(sides, dict) and set(sides) == {"left", "right"}, "bad state sides")
    for side in ("left", "right"):
        side_state = sides[side]
        _require(
            isinstance(side_state, dict)
            and type(side_state.get("carrier_order")) is int
            and type(side_state.get("beta")) is int
            and isinstance(side_state.get("coordinate_sha256"), str)
            and len(side_state["coordinate_sha256"]) == 64
            and isinstance(side_state.get("colors"), dict)
            and isinstance(side_state.get("weight_exponents"), dict)
            and isinstance(side_state.get("compiled_side"), dict),
            f"bad {side} joint-state record",
        )


def _run_spawned_side_worker(request_path: Path) -> None:
    """Hidden fresh-interpreter entry point for one side and one phase."""

    request, ipc_root = _validate_worker_request(request_path)
    config = request.get("config")
    _require(isinstance(config, dict), "side-worker evaluation config is missing")
    _require(
        canonical_sha256(config) == request.get("config_sha256"),
        "side-worker evaluation config digest mismatch",
    )
    _require(
        config.get("dataset_sha256") == BREC_ARTIFACT_SHA256
        and config.get("source_sha256") == request.get("source_sha256")
        and config.get("backbone_manifest_content_sha256") == request.get("manifest_content_sha256")
        and config.get("fingerprint_key_mode") == "compressed"
        and config.get("execution_mode") == "spawned-rebuild",
        "side-worker evaluation config binding mismatch",
    )
    fingerprint_profile = str(config.get("spawned_fingerprint_profile"))
    _require(
        fingerprint_profile in {"two-prime", "prime1-one-word"},
        "bad side-worker fingerprint profile",
    )
    watchdog = _WorkerRSSWatchdog(int(request["child_rss_cap_bytes"]))
    watchdog.__enter__()
    expected_source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(
        expected_source["sha256"] == request.get("source_sha256"),
        "side-worker source digest differs from parent",
    )
    manifest_path = Path(request["manifest_path"]).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = _entry_by_index(manifest)
    _require(
        manifest["content_sha256"] == request.get("manifest_content_sha256"),
        "side-worker manifest differs from parent",
    )
    index = int(request["index"])
    operation = str(request["operation"])
    _require(
        operation
        in {"preflight", "initialize", "refine", "prime1-prepare", "prime1-finish", "intern"},
        "bad worker operation",
    )
    side = str(request["side"])
    _require(
        side == "joint" if operation == "intern" else side in {"left", "right"},
        "bad side-worker side",
    )
    entry = entries[index]
    started = perf_counter()
    result: dict[str, Any] = {
        "schema": SPAWN_WORKER_RESULT_SCHEMA,
        "request_content_sha256": request["content_sha256"],
        "source_sha256": expected_source["sha256"],
        "config_sha256": request["config_sha256"],
        "manifest_content_sha256": manifest["content_sha256"],
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "index": index,
        "side": side,
        "operation": operation,
        "round": int(request["round"]),
        "joint_state_sha256": request.get("joint_state_sha256"),
        "fingerprint_profile": fingerprint_profile,
    }
    if operation == "intern":
        state_path = _resolve_ipc_path(ipc_root, str(request["joint_state_path"]))
        state = json.loads(state_path.read_text(encoding="utf-8"))
        _validate_spawned_joint_state(state, request)
        left_q = int(request["left_spatial_orbitals"])
        right_q = int(request["right_spatial_orbitals"])
        left_words = _load_content_addressed_array(ipc_root, request["left_words"])
        right_words = _load_content_addressed_array(ipc_root, request["right_words"])
        expected_word_dtypes = (
            {np.dtype(np.uint32), np.dtype(np.uint64)}
            if fingerprint_profile == "prime1-one-word"
            else {np.dtype(np.uint64)}
        )
        _require(
            left_words.dtype in expected_word_dtypes and left_words.shape == (left_q,),
            "intern worker left-key mismatch",
        )
        _require(
            right_words.dtype in expected_word_dtypes and right_words.shape == (right_q,),
            "intern worker right-key mismatch",
        )
        if fingerprint_profile == "prime1-one-word":
            prime = COMPRESSED_KEY_PARAMETERS[0][0]
            bitset, rank_prefix, color_count = _prime1_bitset_rank_index(
                (left_words, right_words), modulus=prime
            )
            left_record, left_minimum, left_maximum = _write_bitset_rank_colors(
                ipc_root,
                f"left-r{int(request['round'])}-colors",
                left_words,
                bitset,
                rank_prefix,
            )
            right_record, right_minimum, right_maximum = _write_bitset_rank_colors(
                ipc_root,
                f"right-r{int(request['round'])}-colors",
                right_words,
                bitset,
                rank_prefix,
            )
            result["arrays"] = {
                "left_colors": left_record,
                "right_colors": right_record,
            }
            result["intern_backend"] = "prime1-bitset-rank"
            del bitset, rank_prefix
        else:
            joined_record = _write_content_addressed_array_parts(
                ipc_root,
                f"joint-r{int(request['round'])}-words",
                (left_words, right_words),
                dtype=np.dtype(np.uint64),
            )
            joined = _load_content_addressed_array(ipc_root, joined_record)
            unique = np.unique(joined)
            _require(len(unique) < (1 << 32), "joint color namespace exceeds uint32")
            color_count = len(unique)
            left_record, left_minimum, left_maximum = _write_searchsorted_colors(
                ipc_root,
                f"left-r{int(request['round'])}-colors",
                joined,
                unique,
                start=0,
                stop=left_q,
            )
            right_record, right_minimum, right_maximum = _write_searchsorted_colors(
                ipc_root,
                f"right-r{int(request['round'])}-colors",
                joined,
                unique,
                start=left_q,
                stop=left_q + right_q,
            )
            result["arrays"] = {
                "left_colors": left_record,
                "right_colors": right_record,
                "joined_words": joined_record,
            }
            result["intern_backend"] = "sort-searchsorted"
            del joined, unique
        del left_words, right_words
        result["color_count"] = color_count
        result["color_audit"] = {
            "minimum": min(left_minimum, right_minimum),
            "maximum": max(left_maximum, right_maximum),
            "unique_count": color_count,
            "left_minimum": left_minimum,
            "left_maximum": left_maximum,
            "right_minimum": right_minimum,
            "right_maximum": right_maximum,
        }
        result["input_words"] = {
            "left": _ephemeral_array_audit(request["left_words"]),
            "right": _ephemeral_array_audit(request["right_words"]),
        }
    elif operation in {"preflight", "initialize"}:
        base_edges = tuple(
            tuple(int(vertex) for vertex in edge)
            for edge in entry["coordinate_system"]["base_edges_by_index"]
        )
        base = decode_graph6(CFI_BASE_GRAPH6[index])
        basis_masks = cycle_basis_masks(base.number_of_nodes(), base_edges)
        dataset = load_brec_artifact(Path(request["brec_path"]))
        column = 0 if side == "left" else 1
        if operation == "preflight":
            result["preflight"] = preflight_side(
                dataset[index, column],
                entry,
                side=side,
                basis_masks=basis_masks,
                base_edges=base_edges,
                working_set_cap=int(request["working_set_cap_bytes"]),
            )
        else:
            model = build_cycle_side_model(
                dataset[index, column],
                entry,
                side=side,
                basis_masks=basis_masks,
                base_edges=base_edges,
            )
            coordinate_sha256 = _cycle_side_coordinate_sha256(model)
            expected_q = int(request["expected_spatial_orbitals"])
            _require(
                model.orbitals.orbital_count == expected_q,
                "side-worker orbital count mismatch",
            )
            atomic_colors = model.atomic_colors.astype(np.uint32, copy=False)
            weight_exponents = _packed_weight_exponents(
                model.orbitals.weights,
                beta=model.orbitals.beta,
                carrier_order=model.carrier_order,
            )
            result["arrays"] = {
                "colors": _write_content_addressed_array(
                    ipc_root,
                    f"{side}-r0-colors",
                    atomic_colors,
                ),
                "weight_exponents": _write_content_addressed_array(
                    ipc_root,
                    f"{side}-weights",
                    weight_exponents,
                ),
            }
            result["color_audit"] = {
                "minimum": int(atomic_colors.min()),
                "maximum": int(atomic_colors.max()),
                "unique_count": int(len(np.unique(atomic_colors))),
            }
            result["weight_audit"] = {
                "minimum_exponent": int(weight_exponents.min()),
                "maximum_exponent": int(weight_exponents.max()),
                "decoded_weight_sum": int(
                    np.left_shift(np.uint64(1), weight_exponents.astype(np.uint64)).sum(
                        dtype=np.uint64
                    )
                ),
            }
            result["compiled_side"] = _write_compiled_side_record(
                ipc_root,
                model,
                source_sha256=request["source_sha256"],
                config_sha256=request["config_sha256"],
                coordinate_sha256=coordinate_sha256,
            )
            result.update(
                {
                    "carrier_order": model.carrier_order,
                    "beta": model.orbitals.beta,
                    "coordinate_sha256": coordinate_sha256,
                    "model": model.audit(),
                }
            )
    elif operation in {"refine", "prime1-prepare", "prime1-finish"}:
        expected_q = int(request["expected_spatial_orbitals"])
        carrier_order = int(request["expected_carrier_order"])
        beta = int(request["expected_beta"])
        coordinate_sha256 = str(request["coordinate_sha256"])
        state_path = _resolve_ipc_path(ipc_root, str(request["joint_state_path"]))
        state = json.loads(state_path.read_text(encoding="utf-8"))
        _validate_spawned_joint_state(state, request)
        side_state = state.get("sides", {}).get(side, {})
        compiled_side = request.get("compiled_side")
        _require(
            side_state.get("coordinate_sha256") == coordinate_sha256
            and side_state.get("colors") == request.get("colors")
            and side_state.get("compiled_side") == compiled_side,
            "side-worker side state mismatch",
        )
        _require(isinstance(compiled_side, dict), "side-worker compiled side is missing")
        orbitals, layout, plan = _load_compiled_side_runtime(
            ipc_root,
            compiled_side,
            source_sha256=request["source_sha256"],
            config_sha256=request["config_sha256"],
            side=side,
            coordinate_sha256=coordinate_sha256,
            carrier_order=carrier_order,
            beta=beta,
            spatial_orbitals=expected_q,
        )
        if operation in {"refine", "prime1-prepare"}:
            colors = _load_content_addressed_array(ipc_root, request["colors"])
            _require(
                colors.dtype == np.dtype(np.uint32) and colors.shape == (expected_q,),
                "side-worker color state mismatch",
            )
        if operation == "refine":
            _require(fingerprint_profile == "two-prime", "generic refine is two-prime only")
            words = cycle_fingerprint_compressed_words(
                orbitals,
                colors,
                carrier_order=carrier_order,
                layout=layout,
                plan=plan,
                product_workers=int(request["product_workers"]),
            )
            result["arrays"] = {
                "words": _write_content_addressed_array(
                    ipc_root, f"{side}-r{int(request['round'])}-words", words
                )
            }
        elif operation == "prime1-prepare":
            _require(
                fingerprint_profile == "prime1-one-word",
                "prime-one prepare needs the prime-one profile",
            )
            result["prime1_stage"] = _write_prime1_stage_streaming(
                ipc_root,
                orbitals,
                colors,
                carrier_order=carrier_order,
                layout=layout,
                plan=plan,
                index=index,
                side=side,
                round_index=int(request["round"]),
                source_sha256=request["source_sha256"],
                config_sha256=request["config_sha256"],
                coordinate_sha256=coordinate_sha256,
                compiled_side_sha256=compiled_side["content_sha256"],
            )
        else:
            _require(
                fingerprint_profile == "prime1-one-word",
                "prime-one finish needs the prime-one profile",
            )
            prepared = _load_prime1_stage(
                ipc_root,
                request["prime1_stage"],
                request=request,
                spatial_orbitals=expected_q,
            )
            words = finish_cycle_fingerprint_prime1(
                orbitals,
                prepared,
                layout=layout,
                plan=plan,
                product_workers=int(request["product_workers"]),
            )
            result["arrays"] = {
                "words": _write_content_addressed_array_cast(
                    ipc_root,
                    f"{side}-r{int(request['round'])}-words",
                    words,
                    dtype=np.dtype("<u4"),
                )
            }
        result.update(
            {
                "carrier_order": carrier_order,
                "beta": beta,
                "coordinate_sha256": coordinate_sha256,
                "model": {
                    "compiled_runtime": True,
                    "compiled_side_sha256": compiled_side["content_sha256"],
                },
            }
        )
    result["resources"] = {
        "pid": os.getpid(),
        "elapsed_seconds": perf_counter() - started,
        "peak_rss_bytes": _peak_rss_bytes(),
        "rss_cap_bytes": int(request["child_rss_cap_bytes"]),
        "ipc_npy_bytes_after": _ipc_array_store_bytes(ipc_root),
    }
    _require(
        result["resources"]["peak_rss_bytes"] <= int(request["child_rss_cap_bytes"]),
        "side-worker recorded peak RSS exceeded its hard allowance",
    )
    _require(
        result["resources"]["ipc_npy_bytes_after"] <= int(config["ipc_disk_cap_bytes"]),
        "side-worker IPC disk cap exceeded",
    )
    result_path = _resolve_ipc_path(ipc_root, str(request["result_path"]))
    atomic_write_json(result_path, result)
    watchdog.__exit__()


def _invoke_spawned_side_worker(
    *,
    ipc_root: Path,
    call_name: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Exec a fresh Python interpreter and validate its content-addressed result."""

    call_dir = ipc_root / "calls" / call_name
    call_dir.mkdir(parents=True, exist_ok=False)
    request_path = call_dir / "request.json"
    result_path = call_dir / "result.json"
    document = {
        "schema": SPAWN_WORKER_REQUEST_SCHEMA,
        **request,
        "ipc_root": str(ipc_root.resolve()),
        "result_path": str(result_path.relative_to(ipc_root)),
    }
    atomic_write_json(request_path, document)
    written_request = json.loads(request_path.read_text(encoding="utf-8"))
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join((str(REPO_ROOT / "src"), str(REPO_ROOT)))
    environment.update(
        {
            "PYTHONNOUSERSITE": "1",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    stdout_path = call_dir / "worker.stdout"
    stderr_path = call_dir / "worker.stderr"
    argv = [
        sys.executable,
        "-P",
        "-m",
        "experiments.brec.audit_cfi_cycle_wht",
        "--spawn-side-worker",
        str(request_path),
    ]
    _require(hasattr(os, "posix_spawn"), "fresh side workers require os.posix_spawn")
    file_actions = [
        (os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0o600),
        (
            os.POSIX_SPAWN_OPEN,
            1,
            str(stdout_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        ),
        (
            os.POSIX_SPAWN_OPEN,
            2,
            str(stderr_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        ),
    ]
    pid = os.posix_spawn(sys.executable, argv, environment, file_actions=file_actions)
    _, status = os.waitpid(pid, 0)
    returncode = os.waitstatus_to_exitcode(status)
    if returncode != 0:
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"fresh side worker failed (exit {returncode}): {stderr[-4000:]}")
    _require(result_path.is_file(), "fresh side worker produced no result")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    _require(
        result.get("content_sha256") == content_sha256(result),
        "fresh side-worker result content digest mismatch",
    )
    _require(result.get("schema") == SPAWN_WORKER_RESULT_SCHEMA, "bad side-worker result schema")
    _require(
        result.get("request_content_sha256") == written_request["content_sha256"],
        "side-worker result is bound to another request",
    )
    for field in (
        "source_sha256",
        "config_sha256",
        "manifest_content_sha256",
        "index",
        "side",
        "operation",
        "round",
        "joint_state_sha256",
        "fingerprint_profile",
    ):
        _require(result.get(field) == written_request.get(field), f"worker result {field} mismatch")
    for array in result.get("arrays", {}).values():
        loaded = _load_content_addressed_array(ipc_root, array)
        del loaded
    operation = str(written_request["operation"])
    fingerprint_profile = str(written_request["fingerprint_profile"])
    if operation in {"initialize", "refine", "prime1-prepare", "prime1-finish"}:
        expected_q = int(written_request["expected_spatial_orbitals"])
        _require(
            result.get("carrier_order") == written_request.get("expected_carrier_order")
            and result.get("beta") == written_request.get("expected_beta")
            and isinstance(result.get("coordinate_sha256"), str)
            and len(result["coordinate_sha256"]) == 64,
            "side-worker model identity mismatch",
        )
        if operation == "initialize":
            colors = _load_content_addressed_array(ipc_root, result["arrays"]["colors"])
            exponents = _load_content_addressed_array(
                ipc_root, result["arrays"]["weight_exponents"]
            )
            _require(
                colors.dtype == np.dtype(np.uint32)
                and exponents.dtype == np.dtype(np.uint8)
                and colors.shape == exponents.shape == (expected_q,),
                "initialize worker array shape or dtype mismatch",
            )
            _require(
                not np.any(colors >= 3) and int(exponents.max(initial=0)) <= int(result["beta"]),
                "initialize worker array range mismatch",
            )
            counts = np.bincount(
                exponents.astype(np.int64, copy=False),
                minlength=int(result["beta"]) + 1,
            )
            _require(
                sum(int(count) * (1 << exponent) for exponent, count in enumerate(counts))
                == int(result["carrier_order"]) ** 2,
                "initialize worker weights do not cover the carrier square",
            )
            compiled_side = result.get("compiled_side")
            _require(isinstance(compiled_side, dict), "initialize worker has no compiled side")
            _validate_compiled_side_record(
                compiled_side,
                source_sha256=written_request["source_sha256"],
                config_sha256=written_request["config_sha256"],
                side=written_request["side"],
                coordinate_sha256=result["coordinate_sha256"],
                carrier_order=int(result["carrier_order"]),
                beta=int(result["beta"]),
                spatial_orbitals=expected_q,
            )
            for array in compiled_side["arrays"].values():
                loaded = _load_content_addressed_array(ipc_root, array)
                del loaded
            del colors, exponents
        elif operation in {"refine", "prime1-finish"}:
            _require(
                result.get("carrier_order") == written_request.get("carrier_order")
                and result.get("coordinate_sha256") == written_request.get("coordinate_sha256"),
                "refine worker coordinate mismatch",
            )
            words = _load_content_addressed_array(ipc_root, result["arrays"]["words"])
            expected_word_dtypes = (
                {np.dtype(np.uint32), np.dtype(np.uint64)}
                if fingerprint_profile == "prime1-one-word"
                else {np.dtype(np.uint64)}
            )
            _require(
                words.dtype in expected_word_dtypes and words.shape == (expected_q,),
                "refine worker key array mismatch",
            )
            del words
        else:
            _require(
                result.get("carrier_order") == written_request.get("carrier_order")
                and result.get("coordinate_sha256") == written_request.get("coordinate_sha256"),
                "prime-one prepare worker coordinate mismatch",
            )
            prepared = _load_prime1_stage(
                ipc_root,
                result["prime1_stage"],
                request=written_request,
                spatial_orbitals=expected_q,
            )
            del prepared
    elif operation == "intern":
        left_q = int(written_request["left_spatial_orbitals"])
        right_q = int(written_request["right_spatial_orbitals"])
        expected_backend = (
            "prime1-bitset-rank"
            if fingerprint_profile == "prime1-one-word"
            else "sort-searchsorted"
        )
        _require(
            type(result.get("color_count")) is int and 1 <= result["color_count"] < (1 << 32),
            "intern worker color count mismatch",
        )
        _require(result.get("intern_backend") == expected_backend, "intern backend mismatch")
        expected_arrays = {"left_colors", "right_colors"}
        if expected_backend == "sort-searchsorted":
            expected_arrays.add("joined_words")
        _require(set(result.get("arrays", {})) == expected_arrays, "intern array roles mismatch")
        for role, expected_q in (("left_colors", left_q), ("right_colors", right_q)):
            colors = _load_content_addressed_array(ipc_root, result["arrays"][role])
            _require(
                colors.dtype == np.dtype(np.uint32)
                and colors.shape == (expected_q,)
                and not np.any(colors >= result["color_count"]),
                f"intern worker {role} mismatch",
            )
            del colors
        if expected_backend == "sort-searchsorted":
            joined = _load_content_addressed_array(ipc_root, result["arrays"]["joined_words"])
            _require(
                joined.dtype == np.dtype(np.uint64) and joined.shape == (left_q + right_q,),
                "intern worker joined key array mismatch",
            )
            del joined
    return result


def _spawn_worker_request_base(
    *,
    brec_path: Path,
    manifest_path: Path,
    manifest_content_sha256: str,
    source_sha256: str,
    config: dict[str, Any],
    config_sha256: str,
    child_rss_cap_bytes: int,
    index: int,
    side: str,
    operation: str,
    round_index: int,
) -> dict[str, Any]:
    return {
        "brec_path": str(brec_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_content_sha256": manifest_content_sha256,
        "source_sha256": source_sha256,
        "config": config,
        "config_sha256": config_sha256,
        "fingerprint_profile": config["spawned_fingerprint_profile"],
        "child_rss_cap_bytes": child_rss_cap_bytes,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "index": index,
        "side": side,
        "operation": operation,
        "round": round_index,
    }


def preflight_pair_spawned(
    *,
    brec_path: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    entry: dict[str, Any],
    source_sha256: str,
    config: dict[str, Any],
    config_sha256: str,
    working_set_cap: int = DEFAULT_WORKING_SET_CAP,
) -> dict[str, Any]:
    """Compute each preflight in a fresh interpreter; parent loads no BREC array."""

    index = int(entry["index"])
    base_edges = tuple(
        tuple(int(vertex) for vertex in edge)
        for edge in entry["coordinate_system"]["base_edges_by_index"]
    )
    base = decode_graph6(CFI_BASE_GRAPH6[index])
    _require(base.number_of_nodes() == int(entry["base_vertices"]), "base order mismatch")
    normalized_base_edges = tuple(sorted(tuple(sorted(edge)) for edge in base.edges()))
    _require(normalized_base_edges == base_edges, "base-edge indexing mismatch")
    basis_masks = cycle_basis_masks(base.number_of_nodes(), base_edges)
    started = perf_counter()
    child_rss_cap_bytes = working_set_cap - _peak_rss_bytes()
    _require(child_rss_cap_bytes > 0, "parent RSS leaves no preflight worker allowance")
    with tempfile.TemporaryDirectory(prefix=f"ilg-wht-preflight-{index:06d}-") as raw_root:
        ipc_root = Path(raw_root)
        ipc_root.chmod(0o700)
        results = {}
        for side in ("left", "right"):
            results[side] = _invoke_spawned_side_worker(
                ipc_root=ipc_root,
                call_name=f"{side}-preflight",
                request={
                    **_spawn_worker_request_base(
                        brec_path=brec_path,
                        manifest_path=manifest_path,
                        manifest_content_sha256=manifest["content_sha256"],
                        source_sha256=source_sha256,
                        config=config,
                        config_sha256=config_sha256,
                        child_rss_cap_bytes=child_rss_cap_bytes,
                        index=index,
                        side=side,
                        operation="preflight",
                        round_index=0,
                    ),
                    "working_set_cap_bytes": working_set_cap,
                },
            )
        left = results["left"]["preflight"]
        right = results["right"]["preflight"]
        joint_estimated_packed_payload = int(left["estimated_packed_payload_bytes"]) + int(
            right["estimated_packed_payload_bytes"]
        )
        worker_resources = {side: results[side]["resources"] for side in ("left", "right")}
    return {
        "index": index,
        "base_graph6": CFI_BASE_GRAPH6[index],
        "base_vertices": base.number_of_nodes(),
        "base_edges": base.number_of_edges(),
        "cycle_dimension": len(basis_masks),
        "cycle_basis_edge_masks": list(basis_masks),
        "left": left,
        "right": right,
        "joint_estimated_packed_payload_bytes": joint_estimated_packed_payload,
        "joint_packed_payload_within_cap": joint_estimated_packed_payload <= working_set_cap,
        "execution_mode": "spawned-preflight",
        "worker_resources": worker_resources,
        "elapsed_seconds": perf_counter() - started,
    }


def _commit_spawned_joint_state(
    ipc_root: Path,
    *,
    index: int,
    round_index: int,
    color_count: int,
    source_sha256: str,
    config_sha256: str,
    states: list[SpawnedSideState],
) -> tuple[str, dict[str, Any]]:
    path = ipc_root / "states" / f"round_{round_index:04d}.json"
    atomic_write_json(
        path,
        {
            "schema": "ilg-tower-brec-cfi-cycle-wht-joint-state-v1",
            "index": index,
            "round": round_index,
            "color_count": color_count,
            "source_sha256": source_sha256,
            "config_sha256": config_sha256,
            "namespace": "left then right, joint ascending unsigned-integer interning",
            "sides": {
                state.side: {
                    "carrier_order": state.carrier_order,
                    "beta": state.beta,
                    "coordinate_sha256": state.coordinate_sha256,
                    "colors": state.colors,
                    "weight_exponents": state.weight_exponents,
                    "compiled_side": state.compiled_side,
                }
                for state in states
            },
        },
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    _require(payload["content_sha256"] == content_sha256(payload), "bad joint-state digest")
    return str(path.relative_to(ipc_root)), payload


def cycle_joint_refinement_spawned(
    *,
    brec_path: Path,
    manifest_path: Path,
    manifest_content_sha256: str,
    source_sha256: str,
    config: dict[str, Any],
    config_sha256: str,
    entry: dict[str, Any],
    round_limit: int,
    pair_preflight: dict[str, Any],
    working_set_cap_bytes: int = DEFAULT_WORKING_SET_CAP,
    product_term_cap: int = DEFAULT_PRODUCT_TERM_CAP,
    product_workers: int = 1,
    ipc_disk_cap_bytes: int = DEFAULT_IPC_DISK_CAP,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
    launch_gate: dict[str, int | bool | str] | None = None,
) -> dict[str, Any]:
    """Run current compressed semantics in isolated fresh side interpreters."""

    gate = spawned_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=round_limit,
        working_set_cap_bytes=working_set_cap_bytes,
        product_term_cap=product_term_cap,
        product_workers=product_workers,
        ipc_disk_cap_bytes=ipc_disk_cap_bytes,
        fingerprint_profile=str(config["spawned_fingerprint_profile"]),
        initialize_workers=int(config["spawned_initialize_workers"]),
    )
    if launch_gate is not None:
        _require(gate == launch_gate, "spawned pre/post-build gate mismatch")
    if not gate["within_cap"]:
        raise CycleRefinementResourceError(f"spawned refinement preflight failed: {gate}")
    disk_free_bytes = shutil.disk_usage(tempfile.gettempdir()).free
    _require(
        disk_free_bytes >= int(gate["estimated_ipc_disk_requirement_bytes"]),
        "insufficient free disk for spawned IPC plus safety headroom",
    )
    index = int(entry["index"])

    def emit(event: dict[str, Any]) -> None:
        if event_callback is not None:
            event_callback(dict(event))

    started = perf_counter()
    child_audit: list[dict[str, Any]] = []
    child_peak_rss = 0
    child_seconds = 0.0
    with tempfile.TemporaryDirectory(prefix=f"ilg-wht-spawned-{index:06d}-") as raw_root:
        ipc_root = Path(raw_root)
        ipc_root.chmod(0o700)
        states: list[SpawnedSideState] = []
        sides = ("left", "right")
        initialize_workers = int(config["spawned_initialize_workers"])
        initialize_child_cap = max(
            1,
            (working_set_cap_bytes - _peak_rss_bytes()) // initialize_workers,
        )

        def initialize_side(side: str) -> dict[str, Any]:
            return _invoke_spawned_side_worker(
                ipc_root=ipc_root,
                call_name=f"{side}-initialize",
                request={
                    **_spawn_worker_request_base(
                        brec_path=brec_path,
                        manifest_path=manifest_path,
                        manifest_content_sha256=manifest_content_sha256,
                        source_sha256=source_sha256,
                        config=config,
                        config_sha256=config_sha256,
                        child_rss_cap_bytes=initialize_child_cap,
                        index=index,
                        side=side,
                        operation="initialize",
                        round_index=0,
                    ),
                    "expected_spatial_orbitals": int(pair_preflight[side]["Q_A"]),
                    "expected_carrier_order": int(
                        pair_preflight[side]["depth_three_carrier_order"]
                    ),
                    "expected_beta": int(pair_preflight["cycle_dimension"]),
                },
            )

        if initialize_workers == 1:
            sequential_results: list[dict[str, Any]] = []
            for side in sides:
                emit(
                    {
                        "event": "side_worker_started",
                        "side": side,
                        "phase": "initialize",
                        "round": 0,
                    }
                )
                sequential_results.append(initialize_side(side))
            initialize_results = tuple(sequential_results)
        else:
            for side in sides:
                emit(
                    {
                        "event": "side_worker_started",
                        "side": side,
                        "phase": "initialize",
                        "round": 0,
                    }
                )
            with ThreadPoolExecutor(max_workers=2) as executor:
                initialize_results = tuple(executor.map(initialize_side, sides))

        for side, result in zip(sides, initialize_results, strict=True):
            resources = result["resources"]
            child_peak_rss = max(child_peak_rss, int(resources["peak_rss_bytes"]))
            child_seconds += float(resources["elapsed_seconds"])
            child_audit.append(
                {
                    "content_sha256": result["content_sha256"],
                    "request_content_sha256": result["request_content_sha256"],
                    "side": side,
                    "operation": "initialize",
                    "round": 0,
                    "fingerprint_profile": config["spawned_fingerprint_profile"],
                    "coordinate_sha256": result["coordinate_sha256"],
                    "resources": resources,
                    "arrays": _ephemeral_arrays_audit(result["arrays"]),
                    "color_audit": result["color_audit"],
                    "weight_audit": result["weight_audit"],
                    "compiled_side": _ephemeral_bound_record_audit(result["compiled_side"]),
                }
            )
            emit(
                {
                    "event": "side_worker_completed",
                    "side": side,
                    "phase": "initialize",
                    "round": 0,
                    "spatial_orbitals": int(pair_preflight[side]["Q_A"]),
                    "elapsed_seconds": resources["elapsed_seconds"],
                    "child_peak_rss_bytes": resources["peak_rss_bytes"],
                }
            )
            states.append(
                SpawnedSideState(
                    side=side,
                    carrier_order=int(result["carrier_order"]),
                    beta=int(result["beta"]),
                    coordinate_sha256=str(result["coordinate_sha256"]),
                    colors=result["arrays"]["colors"],
                    weight_exponents=result["arrays"]["weight_exponents"],
                    compiled_side=result["compiled_side"],
                )
            )

        color_count = 3
        joint_state_path, joint_state = _commit_spawned_joint_state(
            ipc_root,
            index=index,
            round_index=0,
            color_count=color_count,
            source_sha256=source_sha256,
            config_sha256=config_sha256,
            states=states,
        )
        initial_joint_state_sha256 = str(joint_state["content_sha256"])
        joint_state_audit = _spawned_joint_state_audit(
            index=index,
            round_index=0,
            color_count=color_count,
            source_sha256=source_sha256,
            config_sha256=config_sha256,
            states=states,
        )
        initial_joint_state_audit = joint_state_audit
        trace: list[dict[str, Any]] = []
        round_started = perf_counter()
        max_ipc_bytes = _ipc_array_store_bytes(ipc_root)
        for round_index in range(round_limit + 1):
            arrived = perf_counter()
            histograms: list[np.ndarray] = []
            for state in states:
                colors = _load_content_addressed_array(ipc_root, state.colors)
                exponents = _load_content_addressed_array(ipc_root, state.weight_exponents)
                expected_q = int(pair_preflight[state.side]["Q_A"])
                _require(
                    colors.dtype == np.dtype(np.uint32)
                    and exponents.dtype == np.dtype(np.uint8)
                    and colors.shape == exponents.shape == (expected_q,)
                    and not np.any(colors >= color_count)
                    and int(exponents.max(initial=0)) <= state.beta,
                    "packed joint state is invalid before histogram readout",
                )
                histograms.append(
                    _weighted_cycle_histogram_exponents(colors, exponents, color_count)
                )
                del colors, exponents
            distinguished = not np.array_equal(histograms[0], histograms[1])
            record = {
                "round": round_index,
                "colors": color_count,
                "distinguished": distinguished,
                "left_nonzero_colors": int(np.count_nonzero(histograms[0])),
                "right_nonzero_colors": int(np.count_nonzero(histograms[1])),
                "left_histogram_sha256": sha256(
                    np.ascontiguousarray(histograms[0]).tobytes()
                ).hexdigest(),
                "right_histogram_sha256": sha256(
                    np.ascontiguousarray(histograms[1]).tobytes()
                ).hexdigest(),
                "preceding_refinement_seconds": (
                    0.0 if round_index == 0 else arrived - round_started
                ),
                "elapsed_seconds": arrived - started,
            }
            trace.append(record)
            if progress_callback is not None:
                progress_callback(dict(record))
            if distinguished or round_index == round_limit:
                break

            round_started = perf_counter()
            word_records: list[dict[str, Any]] = []
            for state in states:
                transition = round_index + 1
                expected_q = int(pair_preflight[state.side]["Q_A"])
                common_request = {
                    "expected_spatial_orbitals": expected_q,
                    "expected_carrier_order": state.carrier_order,
                    "expected_beta": state.beta,
                    "carrier_order": state.carrier_order,
                    "coordinate_sha256": state.coordinate_sha256,
                    "compiled_side": state.compiled_side,
                    "colors": state.colors,
                    "joint_state_path": joint_state_path,
                    "joint_state_sha256": joint_state["content_sha256"],
                    "product_workers": product_workers,
                }
                emit(
                    {
                        "event": "side_worker_started",
                        "side": state.side,
                        "phase": (
                            "prime1-prepare"
                            if config["spawned_fingerprint_profile"] == "prime1-one-word"
                            else "refinement"
                        ),
                        "round": transition,
                    }
                )
                operation = (
                    "prime1-prepare"
                    if config["spawned_fingerprint_profile"] == "prime1-one-word"
                    else "refine"
                )
                result = _invoke_spawned_side_worker(
                    ipc_root=ipc_root,
                    call_name=f"{state.side}-{operation}-r{transition}",
                    request={
                        **_spawn_worker_request_base(
                            brec_path=brec_path,
                            manifest_path=manifest_path,
                            manifest_content_sha256=manifest_content_sha256,
                            source_sha256=source_sha256,
                            config=config,
                            config_sha256=config_sha256,
                            child_rss_cap_bytes=max(1, working_set_cap_bytes - _peak_rss_bytes()),
                            index=index,
                            side=state.side,
                            operation=operation,
                            round_index=transition,
                        ),
                        **common_request,
                    },
                )
                resources = result["resources"]
                child_peak_rss = max(child_peak_rss, int(resources["peak_rss_bytes"]))
                child_seconds += float(resources["elapsed_seconds"])
                child_audit.append(
                    {
                        "content_sha256": result["content_sha256"],
                        "request_content_sha256": result["request_content_sha256"],
                        "side": state.side,
                        "operation": operation,
                        "round": transition,
                        "fingerprint_profile": config["spawned_fingerprint_profile"],
                        "coordinate_sha256": state.coordinate_sha256,
                        "compiled_side_content_sha256": state.compiled_side["content_sha256"],
                        "input_colors": _ephemeral_array_audit(state.colors),
                        "input_joint_state_audit_sha256": joint_state_audit["audit_sha256"],
                        "resources": resources,
                        **(
                            {"prime1_stage": _ephemeral_bound_record_audit(result["prime1_stage"])}
                            if operation == "prime1-prepare"
                            else {"arrays": _ephemeral_arrays_audit(result["arrays"])}
                        ),
                    }
                )
                emit(
                    {
                        "event": "side_worker_completed",
                        "side": state.side,
                        "phase": operation,
                        "round": transition,
                        "spatial_orbitals": expected_q,
                        "elapsed_seconds": resources["elapsed_seconds"],
                        "child_peak_rss_bytes": resources["peak_rss_bytes"],
                    }
                )
                if operation == "prime1-prepare":
                    stage = result["prime1_stage"]
                    max_ipc_bytes = max(max_ipc_bytes, _ipc_array_store_bytes(ipc_root))
                    emit(
                        {
                            "event": "side_worker_started",
                            "side": state.side,
                            "phase": "prime1-finish",
                            "round": transition,
                        }
                    )
                    result = _invoke_spawned_side_worker(
                        ipc_root=ipc_root,
                        call_name=f"{state.side}-prime1-finish-r{transition}",
                        request={
                            **_spawn_worker_request_base(
                                brec_path=brec_path,
                                manifest_path=manifest_path,
                                manifest_content_sha256=manifest_content_sha256,
                                source_sha256=source_sha256,
                                config=config,
                                config_sha256=config_sha256,
                                child_rss_cap_bytes=max(
                                    1, working_set_cap_bytes - _peak_rss_bytes()
                                ),
                                index=index,
                                side=state.side,
                                operation="prime1-finish",
                                round_index=transition,
                            ),
                            **common_request,
                            "prime1_stage": stage,
                        },
                    )
                    resources = result["resources"]
                    child_peak_rss = max(child_peak_rss, int(resources["peak_rss_bytes"]))
                    child_seconds += float(resources["elapsed_seconds"])
                    child_audit.append(
                        {
                            "content_sha256": result["content_sha256"],
                            "request_content_sha256": result["request_content_sha256"],
                            "side": state.side,
                            "operation": "prime1-finish",
                            "round": transition,
                            "fingerprint_profile": config["spawned_fingerprint_profile"],
                            "coordinate_sha256": state.coordinate_sha256,
                            "compiled_side_content_sha256": state.compiled_side["content_sha256"],
                            "prime1_stage_content_sha256": stage["content_sha256"],
                            "input_colors": _ephemeral_array_audit(state.colors),
                            "input_joint_state_audit_sha256": joint_state_audit["audit_sha256"],
                            "resources": resources,
                            "arrays": _ephemeral_arrays_audit(result["arrays"]),
                        }
                    )
                    emit(
                        {
                            "event": "side_worker_completed",
                            "side": state.side,
                            "phase": "prime1-finish",
                            "round": transition,
                            "spatial_orbitals": expected_q,
                            "elapsed_seconds": resources["elapsed_seconds"],
                            "child_peak_rss_bytes": resources["peak_rss_bytes"],
                        }
                    )
                    max_ipc_bytes = max(max_ipc_bytes, _ipc_array_store_bytes(ipc_root))
                    _unlink_ipc_array_records(
                        ipc_root,
                        list(stage["arrays"].values()),
                        protected=tuple(
                            [
                                result["arrays"]["words"],
                                *state.compiled_side["arrays"].values(),
                            ]
                        ),
                    )
                word_records.append(result["arrays"]["words"])
            max_ipc_bytes = max(max_ipc_bytes, _ipc_array_store_bytes(ipc_root))
            previous_colors = tuple(state.colors for state in states)
            emit(
                {
                    "event": "side_worker_started",
                    "side": "joint",
                    "phase": "intern",
                    "round": round_index + 1,
                }
            )
            intern_result = _invoke_spawned_side_worker(
                ipc_root=ipc_root,
                call_name=f"joint-intern-r{round_index + 1}",
                request={
                    **_spawn_worker_request_base(
                        brec_path=brec_path,
                        manifest_path=manifest_path,
                        manifest_content_sha256=manifest_content_sha256,
                        source_sha256=source_sha256,
                        config=config,
                        config_sha256=config_sha256,
                        child_rss_cap_bytes=max(1, working_set_cap_bytes - _peak_rss_bytes()),
                        index=index,
                        side="joint",
                        operation="intern",
                        round_index=round_index + 1,
                    ),
                    "joint_state_path": joint_state_path,
                    "joint_state_sha256": joint_state["content_sha256"],
                    "input_joint_state_audit": joint_state_audit,
                    "left_spatial_orbitals": int(pair_preflight["left"]["Q_A"]),
                    "right_spatial_orbitals": int(pair_preflight["right"]["Q_A"]),
                    "left_words": word_records[0],
                    "right_words": word_records[1],
                },
            )
            resources = intern_result["resources"]
            child_peak_rss = max(child_peak_rss, int(resources["peak_rss_bytes"]))
            child_seconds += float(resources["elapsed_seconds"])
            child_audit.append(
                {
                    "content_sha256": intern_result["content_sha256"],
                    "request_content_sha256": intern_result["request_content_sha256"],
                    "side": "joint",
                    "operation": "intern",
                    "round": round_index + 1,
                    "fingerprint_profile": config["spawned_fingerprint_profile"],
                    "intern_backend": intern_result["intern_backend"],
                    "joint_state_sha256": joint_state["content_sha256"],
                    "input_joint_state_audit": joint_state_audit,
                    "color_count": int(intern_result["color_count"]),
                    "color_audit": intern_result["color_audit"],
                    "input_words": intern_result["input_words"],
                    "resources": resources,
                    "arrays": _ephemeral_arrays_audit(intern_result["arrays"]),
                }
            )
            emit(
                {
                    "event": "side_worker_completed",
                    "side": "joint",
                    "phase": "intern",
                    "round": round_index + 1,
                    "elapsed_seconds": resources["elapsed_seconds"],
                    "child_peak_rss_bytes": resources["peak_rss_bytes"],
                }
            )
            states[0].colors = intern_result["arrays"]["left_colors"]
            states[1].colors = intern_result["arrays"]["right_colors"]
            color_count = int(intern_result["color_count"])
            joint_state_path, joint_state = _commit_spawned_joint_state(
                ipc_root,
                index=index,
                round_index=round_index + 1,
                color_count=color_count,
                source_sha256=source_sha256,
                config_sha256=config_sha256,
                states=states,
            )
            child_audit[-1]["output_joint_state_sha256"] = joint_state["content_sha256"]
            joint_state_audit = _spawned_joint_state_audit(
                index=index,
                round_index=round_index + 1,
                color_count=color_count,
                source_sha256=source_sha256,
                config_sha256=config_sha256,
                states=states,
            )
            child_audit[-1]["output_joint_state_audit"] = joint_state_audit
            max_ipc_bytes = max(max_ipc_bytes, _ipc_array_store_bytes(ipc_root))
            _unlink_ipc_array_records(
                ipc_root,
                [
                    *word_records,
                    *(
                        [intern_result["arrays"]["joined_words"]]
                        if "joined_words" in intern_result["arrays"]
                        else []
                    ),
                    *previous_colors,
                ],
                protected=tuple(
                    [
                        *(state.colors for state in states),
                        *(state.weight_exponents for state in states),
                        *(
                            array
                            for state in states
                            for array in state.compiled_side["arrays"].values()
                        ),
                    ]
                ),
            )
            gc.collect()

        final_state_audit = {
            state.side: {
                "carrier_order": state.carrier_order,
                "beta": state.beta,
                "coordinate_sha256": state.coordinate_sha256,
                "colors": _ephemeral_array_audit(state.colors),
                "weight_exponents": _ephemeral_array_audit(state.weight_exponents),
                "compiled_side": _ephemeral_bound_record_audit(state.compiled_side),
            }
            for state in states
        }
    worker_audit_sha256 = canonical_sha256(child_audit)
    packed_state_sha256 = canonical_sha256(final_state_audit)
    worker_elapsed_lower_bound = _spawned_worker_elapsed_lower_bound(
        child_audit,
        initialize_workers=int(config["spawned_initialize_workers"]),
    )
    return {
        "distinguished": True if trace[-1]["distinguished"] else None,
        "exact_positive_certificate": bool(trace[-1]["distinguished"]),
        "first_coarsening_separating_round": (
            trace[-1]["round"] if trace[-1]["distinguished"] else None
        ),
        "exact_separating_round_upper_bound": (
            trace[-1]["round"] if trace[-1]["distinguished"] else None
        ),
        "trace": trace,
        "preflight": gate,
        "mode": (f"compressed-spawned-rebuild-{str(config['spawned_fingerprint_profile'])}"),
        "coordinate_sha256": {
            side: audit["coordinate_sha256"] for side, audit in final_state_audit.items()
        },
        "packed_state": final_state_audit,
        "packed_state_sha256": packed_state_sha256,
        "initial_joint_state_sha256": initial_joint_state_sha256,
        "final_joint_state_sha256": joint_state["content_sha256"],
        "initial_joint_state_audit": initial_joint_state_audit,
        "final_joint_state_audit": joint_state_audit,
        "worker_audit": child_audit,
        "worker_audit_sha256": worker_audit_sha256,
        "worker_invocations": len(child_audit),
        "worker_elapsed_seconds_sum": child_seconds,
        "worker_elapsed_lower_bound_seconds": worker_elapsed_lower_bound,
        "max_child_peak_rss_bytes": child_peak_rss,
        "max_ipc_npy_bytes": max_ipc_bytes,
        "parent_peak_rss_bytes": _peak_rss_bytes(),
        "elapsed_seconds": perf_counter() - started,
    }


def cycle_joint_refinement_rebuilding(
    dataset: Any,
    entry: dict[str, Any],
    *,
    round_limit: int,
    working_set_cap_bytes: int = DEFAULT_WORKING_SET_CAP,
    product_term_cap: int = DEFAULT_PRODUCT_TERM_CAP,
    product_workers: int = 1,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
    pair_preflight: dict[str, Any] | None = None,
    launch_gate: dict[str, int | bool | str] | None = None,
) -> dict[str, Any]:
    """Run compressed refinement while retaining at most one side model.

    Models are reconstructed in the same deterministic canonical orbital
    order for every side and round. A source-bound coordinate digest is
    checked before old color arrays are reused. Between side evaluations only
    uint32 colors/weights and one uint64 compressed word per orbital remain.

    Its gate is calibrated independently from simultaneous evaluation and
    records active-model, retained-cross-side, product-scratch, and launch-
    headroom terms separately.
    """

    _require(round_limit >= 0, "round limit must be nonnegative")
    if pair_preflight is None:
        pair_preflight = preflight_pair(dataset, entry, working_set_cap=working_set_cap_bytes)
    gate = sequential_refinement_gate_from_preflight(
        pair_preflight,
        round_limit=round_limit,
        working_set_cap_bytes=working_set_cap_bytes,
        product_term_cap=product_term_cap,
        product_workers=product_workers,
    )
    if launch_gate is not None:
        _require(gate == launch_gate, "sequential pre/post-build gate mismatch")
    if not gate["within_cap"]:
        raise CycleRefinementResourceError(
            f"sequential rebuild refinement preflight failed: {gate}"
        )
    index = int(entry["index"])
    base_edges = tuple(
        tuple(int(vertex) for vertex in edge)
        for edge in entry["coordinate_system"]["base_edges_by_index"]
    )
    base = decode_graph6(CFI_BASE_GRAPH6[index])
    basis_masks = cycle_basis_masks(base.number_of_nodes(), base_edges)

    def build(side: str) -> CycleSideModel:
        column = 0 if side == "left" else 1
        return build_cycle_side_model(
            dataset[index, column],
            entry,
            side=side,
            basis_masks=basis_masks,
            base_edges=base_edges,
        )

    def emit(event: dict[str, Any]) -> None:
        if event_callback is not None:
            event_callback(dict(event))

    started = perf_counter()
    states: list[RebuildSideState] = []
    build_seconds = 0.0
    model_build_count = 0
    for side in ("left", "right"):
        emit(
            {
                "event": "side_build_started",
                "side": side,
                "phase": "initialize",
                "round": 0,
            }
        )
        build_started = perf_counter()
        model = build(side)
        model_build_count += 1
        build_elapsed = perf_counter() - build_started
        build_seconds += build_elapsed
        expected_q = int(pair_preflight[side]["Q_A"])
        _require(
            model.orbitals.orbital_count == expected_q,
            "initial sequential side size differs from preflight",
        )
        emit(
            {
                "event": "side_build_completed",
                "side": side,
                "phase": "initialize",
                "round": 0,
                "spatial_orbitals": model.orbitals.orbital_count,
                "elapsed_seconds": build_elapsed,
            }
        )
        states.append(
            RebuildSideState(
                side=side,
                carrier_order=model.carrier_order,
                coordinate_sha256=_cycle_side_coordinate_sha256(model),
                colors=model.atomic_colors.astype(np.uint32, copy=True),
                weights=model.orbitals.weights.copy(),
            )
        )
        del model
        gc.collect()

    color_count = 3
    trace: list[dict[str, Any]] = []
    round_started = perf_counter()
    for round_index in range(round_limit + 1):
        arrived = perf_counter()
        histograms = tuple(
            _weighted_cycle_histogram(state.colors, state.weights, color_count) for state in states
        )
        distinguished = not np.array_equal(histograms[0], histograms[1])
        record = {
            "round": round_index,
            "colors": color_count,
            "distinguished": distinguished,
            "left_nonzero_colors": int(np.count_nonzero(histograms[0])),
            "right_nonzero_colors": int(np.count_nonzero(histograms[1])),
            "left_histogram_sha256": sha256(
                np.ascontiguousarray(histograms[0]).tobytes()
            ).hexdigest(),
            "right_histogram_sha256": sha256(
                np.ascontiguousarray(histograms[1]).tobytes()
            ).hexdigest(),
            "preceding_refinement_seconds": (0.0 if round_index == 0 else arrived - round_started),
            "elapsed_seconds": arrived - started,
        }
        trace.append(record)
        if progress_callback is not None:
            progress_callback(dict(record))
        if distinguished or round_index == round_limit:
            break

        round_started = perf_counter()
        words: list[np.ndarray] = []
        for state in states:
            emit(
                {
                    "event": "side_build_started",
                    "side": state.side,
                    "phase": "refinement",
                    "round": round_index + 1,
                }
            )
            build_started = perf_counter()
            model = build(state.side)
            model_build_count += 1
            build_elapsed = perf_counter() - build_started
            build_seconds += build_elapsed
            _require(
                model.carrier_order == state.carrier_order
                and model.orbitals.orbital_count == len(state.colors),
                "rebuilt side dimensions changed",
            )
            _require(
                _cycle_side_coordinate_sha256(model) == state.coordinate_sha256,
                "rebuilt canonical orbital order changed",
            )
            emit(
                {
                    "event": "side_build_completed",
                    "side": state.side,
                    "phase": "refinement",
                    "round": round_index + 1,
                    "spatial_orbitals": model.orbitals.orbital_count,
                    "elapsed_seconds": build_elapsed,
                }
            )
            words.append(
                cycle_fingerprint_compressed_words(
                    model.orbitals,
                    state.colors,
                    carrier_order=state.carrier_order,
                    layout=model.character_layout,
                    plan=model.transform_plan,
                    product_workers=product_workers,
                )
            )
            del model
            gc.collect()
        joined = np.concatenate(words)
        _, inverse = np.unique(joined, return_inverse=True)
        split = len(words[0])
        states[0].colors = inverse[:split].astype(np.uint32)
        states[1].colors = inverse[split:].astype(np.uint32)
        color_count = int(inverse.max(initial=-1)) + 1
        del joined, inverse, words

    return {
        "distinguished": True if trace[-1]["distinguished"] else None,
        "exact_positive_certificate": bool(trace[-1]["distinguished"]),
        "first_coarsening_separating_round": (
            trace[-1]["round"] if trace[-1]["distinguished"] else None
        ),
        "exact_separating_round_upper_bound": (
            trace[-1]["round"] if trace[-1]["distinguished"] else None
        ),
        "trace": trace,
        "preflight": gate,
        "mode": "compressed-sequential-rebuild",
        "coordinate_sha256": {state.side: state.coordinate_sha256 for state in states},
        "model_build_seconds": build_seconds,
        "model_build_count": model_build_count,
        "elapsed_seconds": perf_counter() - started,
    }


def _peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


def _trace_projection(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "round": int(record["round"]),
            "colors": int(record["colors"]),
            "left_histogram_sha256": record.get(
                "left_histogram_sha256", record.get("left_histogram", {}).get("sha256")
            ),
            "right_histogram_sha256": record.get(
                "right_histogram_sha256", record.get("right_histogram", {}).get("sha256")
            ),
        }
        for record in trace
    ]


def reference_trace_parity(
    index: int,
    trace: list[dict[str, Any]],
    *,
    reference_dir: Path,
) -> dict[str, Any]:
    """Bind a new trace to an existing source-bound streamed certificate."""

    path = reference_dir / f"pair_{index:06d}.json"
    if not path.is_file():
        return {"available": False, "identical": None, "path": str(path)}
    reference = json.loads(path.read_text(encoding="utf-8"))
    _require(
        reference.get("content_sha256") == content_sha256(reference),
        f"reference result has an invalid content digest: {path}",
    )
    _require(
        reference.get("schema") in REFERENCE_SCHEMAS,
        f"reference result has an unsupported schema: {path}",
    )
    _require(
        reference.get("dataset_sha256") == BREC_ARTIFACT_SHA256,
        f"reference result dataset digest mismatch: {path}",
    )
    _require(
        reference.get("source_sha256") == reference.get("source", {}).get("sha256"),
        f"reference result source manifest digest mismatch: {path}",
    )
    _require(
        reference.get("source", {}).get("sha256")
        == canonical_sha256(reference.get("source", {}).get("files", {})),
        f"reference result source file digest mismatch: {path}",
    )
    settings = reference.get("settings", {})
    expected_parameters = [
        {"prime": prime, "base": base, "moments": list(FINGERPRINT_MOMENTS)}
        for prime, base in FINGERPRINT_PARAMETERS
    ]
    _require(
        settings.get("depth") == 3
        and settings.get("mode") == "positive-scan"
        and settings.get("fingerprint_parameters") == expected_parameters,
        f"reference result fingerprint settings mismatch: {path}",
    )
    exactness = reference.get("exactness", {})
    _require(
        exactness.get("initial_colors") == "ordinary diagonal/edge/nonedge only"
        and "joint" in str(exactness.get("namespace", "")).lower(),
        f"reference result exactness settings mismatch: {path}",
    )
    _require(
        reference.get("result", {}).get("index") == index,
        f"reference result pair index mismatch: {path}",
    )
    reference_trace = reference.get("result", {}).get("comparison", {}).get("trace")
    if reference_trace is None:
        reference_trace = reference.get("result", {}).get("trace")
    _require(isinstance(reference_trace, list), f"reference result has no trace: {path}")
    observed_projection = _trace_projection(trace)
    reference_projection = _trace_projection(reference_trace)
    return {
        "available": True,
        "identical": observed_projection == reference_projection,
        "path": str(path),
        "reference_content_sha256": reference["content_sha256"],
        "observed_trace_sha256": canonical_sha256(observed_projection),
        "reference_trace_sha256": canonical_sha256(reference_projection),
    }


def _validated_simultaneous_control(
    index: int,
    *,
    control_dir: Path,
    expected_config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load and fully validate a simultaneous compressed control artifact."""

    path = control_dir / "pairs" / f"pair_{index:06d}.json"
    if not path.is_file():
        return None
    control = json.loads(path.read_text(encoding="utf-8"))
    _require(
        control.get("content_sha256") == content_sha256(control),
        f"simultaneous control has an invalid content digest: {path}",
    )
    _require(control.get("schema") == PAIR_SCHEMA, "bad simultaneous control schema")
    _require(control.get("status") == "completed", "simultaneous control is incomplete")
    _require(control.get("index") == index, "simultaneous control index mismatch")
    _require(
        control.get("dataset_sha256") == BREC_ARTIFACT_SHA256,
        "simultaneous control dataset mismatch",
    )
    source = control.get("source", {})
    _require(
        control.get("source_sha256") == source.get("sha256")
        and source.get("sha256") == canonical_sha256(source.get("files", {})),
        "simultaneous control source manifest mismatch",
    )
    config = control.get("config", {})
    _require(
        control.get("config_sha256") == canonical_sha256(config),
        "simultaneous control config digest mismatch",
    )
    _require(
        config.get("fingerprint_key_mode") == "compressed"
        and config.get("execution_mode", "simultaneous") == "simultaneous",
        "control is not a simultaneous compressed evaluation",
    )
    _require(
        config.get("dataset_sha256") == BREC_ARTIFACT_SHA256
        and config.get("source_sha256") == control.get("source_sha256")
        and config.get("depth") == 3
        and config.get("fingerprint_parameters")
        == [
            {"prime": prime, "base": base, "moments": list(FINGERPRINT_MOMENTS)}
            for prime, base in FINGERPRINT_PARAMETERS
        ]
        and config.get("compressed_key_parameters")
        == [{"prime": prime, "base": base} for prime, base in COMPRESSED_KEY_PARAMETERS]
        and config.get("fingerprint_orientation")
        == "beta*color(z,y)+color(x,z)+1 (legacy streamed)",
        "simultaneous control algorithm binding mismatch",
    )
    if expected_config is not None:
        for field in (
            "dataset_sha256",
            "backbone_manifest_content_sha256",
            "source_sha256",
            "depth",
            "round_limit",
            "fingerprint_parameters",
            "compressed_key_parameters",
            "compressed_key_packing",
            "fingerprint_orientation",
            "gemm_limb_bits",
            "gemm_unsafe_policy",
        ):
            _require(
                config.get(field) == expected_config.get(field),
                f"simultaneous control differs on config field {field}",
            )
    control_trace = control.get("comparison", {}).get("trace")
    _require(isinstance(control_trace, list), "simultaneous control has no trace")
    return control


def simultaneous_control_trace_parity(
    index: int,
    trace: list[dict[str, Any]],
    *,
    control_dir: Path,
    expected_config: dict[str, Any] | None = None,
    validated_control: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare sequential compressed colors to a validated simultaneous run."""

    path = control_dir / "pairs" / f"pair_{index:06d}.json"
    control = validated_control
    if control is None:
        control = _validated_simultaneous_control(
            index,
            control_dir=control_dir,
            expected_config=expected_config,
        )
    if control is None:
        return {"available": False, "identical": None, "path": str(path)}
    control_trace = control["comparison"]["trace"]
    observed_projection = _trace_projection(trace)
    control_projection = _trace_projection(control_trace)
    return {
        "available": True,
        "identical": observed_projection == control_projection,
        "path": str(path.resolve()),
        "control_content_sha256": control["content_sha256"],
        "observed_trace_sha256": canonical_sha256(observed_projection),
        "control_trace_sha256": canonical_sha256(control_projection),
    }


def evaluation_config(
    *,
    manifest: dict[str, Any],
    source: dict[str, Any],
    round_limit: int,
    working_set_cap_bytes: int,
    product_term_cap: int,
    ipc_disk_cap_bytes: int = DEFAULT_IPC_DISK_CAP,
    fingerprint_key_mode: str = "legacy",
    execution_mode: str = "simultaneous",
    spawned_fingerprint_profile: str = "two-prime",
    spawned_initialize_workers: int = 1,
    product_workers: int = 1,
    reference_dir: Path = DEFAULT_REFERENCE_DIR,
    require_reference_parity: bool = True,
    simultaneous_control_dir: Path | None = None,
    require_simultaneous_control_parity: bool = False,
) -> dict[str, Any]:
    _require(
        fingerprint_key_mode in {"legacy", "compressed"},
        "unknown fingerprint key mode",
    )
    _require(
        execution_mode in {"simultaneous", "sequential-rebuild", "spawned-rebuild"},
        "unknown execution mode",
    )
    if execution_mode in {"sequential-rebuild", "spawned-rebuild"}:
        _require(
            fingerprint_key_mode == "compressed",
            "sequential rebuild requires compressed keys",
        )
    _require(
        spawned_fingerprint_profile in {"two-prime", "prime1-one-word"},
        "unknown spawned fingerprint profile",
    )
    _require(
        spawned_initialize_workers in {1, 2},
        "spawned initialize workers must be one or two",
    )
    _require(product_workers in {1, 2, 4}, "product workers must be one, two, or four")
    if execution_mode != "spawned-rebuild":
        _require(
            spawned_fingerprint_profile == "two-prime",
            "prime-one profile is available only in spawned mode",
        )
        _require(
            spawned_initialize_workers == 1,
            "parallel initialization is available only in spawned mode",
        )
    if require_simultaneous_control_parity:
        _require(
            execution_mode in {"sequential-rebuild", "spawned-rebuild"}
            and simultaneous_control_dir is not None,
            "required simultaneous control needs a rebuild mode and a control directory",
        )
    return {
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "backbone_manifest_content_sha256": manifest["content_sha256"],
        "source_sha256": source["sha256"],
        "depth": 3,
        "round_limit": round_limit,
        "working_set_cap_bytes": working_set_cap_bytes,
        "product_term_cap": product_term_cap,
        "ipc_disk_cap_bytes": ipc_disk_cap_bytes,
        "fingerprint_key_mode": fingerprint_key_mode,
        "execution_mode": execution_mode,
        "spawned_fingerprint_profile": spawned_fingerprint_profile,
        "spawned_initialize_workers": spawned_initialize_workers,
        "product_workers": product_workers,
        "reference_dir": str(reference_dir.resolve()),
        "require_reference_parity": require_reference_parity,
        "simultaneous_control_dir": (
            None if simultaneous_control_dir is None else str(simultaneous_control_dir.resolve())
        ),
        "require_simultaneous_control_parity": require_simultaneous_control_parity,
        "fingerprint_parameters": [
            {"prime": prime, "base": base, "moments": list(FINGERPRINT_MOMENTS)}
            for prime, base in FINGERPRINT_PARAMETERS
        ],
        "compressed_key_parameters": [
            {"prime": prime, "base": base} for prime, base in COMPRESSED_KEY_PARAMETERS
        ],
        "compressed_key_packing": ("a*p2+b (injective and lexicographic for 0<=a<p1, 0<=b<p2)"),
        "fingerprint_orientation": "beta*color(z,y)+color(x,z)+1 (legacy streamed)",
        "gemm_limb_bits": GEMM_LIMB_BITS,
        "gemm_unsafe_policy": "refuse",
    }


def _spawned_certificate_evidence_sha256(payload: dict[str, Any]) -> str:
    """Bind every field needed to trust or report a spawned certificate."""

    keys = (
        "schema",
        "status",
        "index",
        "dataset_sha256",
        "backbone_manifest_content_sha256",
        "source",
        "source_sha256",
        "config",
        "config_sha256",
        "preflight",
        "launch_gate",
        "postbuild_gate",
        "comparison",
        "resources",
        "exactness",
        "simultaneous_control_trace_parity",
        "reference_trace_parity",
    )
    _require(all(key in payload for key in keys), "spawned certificate evidence is incomplete")
    return canonical_sha256({key: payload[key] for key in keys})


def _is_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str) and len(value) == 64 and set(value) <= frozenset("0123456789abcdef")
    )


def _has_audit_sha256(record: Any) -> bool:
    if not isinstance(record, dict) or not _is_sha256(record.get("audit_sha256")):
        return False
    body = {key: value for key, value in record.items() if key != "audit_sha256"}
    try:
        return record["audit_sha256"] == canonical_sha256(body)
    except (TypeError, ValueError):
        return False


def _valid_ephemeral_array_audit(
    record: Any,
    *,
    dtype: str,
    length: int | None = None,
) -> bool:
    if not isinstance(record, dict):
        return False
    shape = record.get("shape")
    if not (
        record.get("ephemeral_ipc_not_persisted_in_final_artifact") is True
        and "path" not in record
        and _is_sha256(record.get("file_sha256"))
        and record.get("dtype") == dtype
        and isinstance(shape, list)
        and len(shape) == 1
        and type(shape[0]) is int
        and shape[0] >= 0
        and (length is None or shape[0] == length)
        and type(record.get("array_nbytes")) is int
        and type(record.get("npy_bytes")) is int
    ):
        return False
    itemsize = {"|u1": 1, "<u2": 2, "<u4": 4, "<u8": 8}.get(dtype)
    return bool(
        itemsize is not None
        and record["array_nbytes"] == shape[0] * itemsize
        and record["npy_bytes"] >= record["array_nbytes"] + 128
    )


def _audited_unique_npy_bytes(record: Any) -> int | None:
    """Sum unique content-addressed arrays, refusing inconsistent duplicates."""

    arrays: dict[str, int] = {}

    def visit(value: Any) -> bool:
        if isinstance(value, dict):
            if {
                "file_sha256",
                "dtype",
                "shape",
                "array_nbytes",
                "npy_bytes",
            } <= set(value):
                digest = value.get("file_sha256")
                npy_bytes = value.get("npy_bytes")
                if not _is_sha256(digest) or type(npy_bytes) is not int:
                    return False
                previous = arrays.setdefault(digest, npy_bytes)
                return previous == npy_bytes
            return all(visit(child) for child in value.values())
        if isinstance(value, list):
            return all(visit(child) for child in value)
        return True

    return sum(arrays.values()) if visit(record) else None


def _valid_compiled_side_audit(
    record: Any,
    *,
    source_sha256: str,
    config_sha256: str,
    side: str,
    coordinate_sha256: str,
    carrier_order: int,
    beta: int,
    spatial_orbitals: int,
) -> bool:
    if not _has_audit_sha256(record):
        return False
    assert isinstance(record, dict)
    if not (
        record.get("schema") == SPAWN_COMPILED_SIDE_SCHEMA
        and _is_sha256(record.get("content_sha256"))
        and record.get("source_sha256") == source_sha256
        and record.get("config_sha256") == config_sha256
        and record.get("side") == side
        and record.get("coordinate_sha256") == coordinate_sha256
        and record.get("carrier_order") == carrier_order
        and record.get("beta") == beta
        and record.get("spatial_orbitals") == spatial_orbitals
        and 0 < beta <= 16
    ):
        return False
    point_sizes = record.get("point_sizes")
    stabilizers = record.get("stabilizers")
    if not (
        isinstance(point_sizes, list)
        and point_sizes
        and all(type(value) is int and value > 0 for value in point_sizes)
        and sum(point_sizes) == carrier_order
        and isinstance(stabilizers, list)
        and len(stabilizers) == len(point_sizes)
        and all(
            isinstance(rows, list)
            and all(type(row) is int and 0 < row < (1 << beta) for row in rows)
            for rows in stabilizers
        )
    ):
        return False
    metadata = record.get("bucket_metadata")
    if not (
        isinstance(metadata, list)
        and metadata
        and all(
            isinstance(item, dict)
            and type(item.get("quotient_order")) is int
            and item["quotient_order"] > 0
            and item["quotient_order"] & (item["quotient_order"] - 1) == 0
            and type(item.get("segment_count")) is int
            and item["segment_count"] > 0
            for item in metadata
        )
        and sum(item["quotient_order"] * item["segment_count"] for item in metadata)
        == spatial_orbitals
    ):
        return False
    arrays = record.get("arrays")
    if not isinstance(arrays, dict) or set(arrays) != {
        "source_point_orbits",
        "target_point_orbits",
        "weights",
        "layout_offsets",
        "support_offsets",
        "supports",
        "spatial_starts",
        "packed_indices",
    }:
        return False
    return bool(
        _valid_ephemeral_array_audit(
            arrays["source_point_orbits"], dtype="<u4", length=spatial_orbitals
        )
        and _valid_ephemeral_array_audit(
            arrays["target_point_orbits"], dtype="<u4", length=spatial_orbitals
        )
        and any(
            _valid_ephemeral_array_audit(arrays["weights"], dtype=dtype, length=spatial_orbitals)
            for dtype in ("<u2", "<u4")
        )
        and _valid_ephemeral_array_audit(
            arrays["layout_offsets"], dtype="<u8", length=(1 << beta) + 1
        )
        and _valid_ephemeral_array_audit(
            arrays["support_offsets"], dtype="<u8", length=(1 << beta) + 1
        )
        and _valid_ephemeral_array_audit(arrays["supports"], dtype="<u4", length=carrier_order)
        and _valid_ephemeral_array_audit(
            arrays["spatial_starts"],
            dtype="<u4",
            length=sum(int(item["segment_count"]) for item in metadata),
        )
        and _valid_ephemeral_array_audit(
            arrays["packed_indices"], dtype="<u4", length=spatial_orbitals
        )
    )


def _valid_prime1_stage_audit(
    record: Any,
    *,
    index: int,
    side: str,
    round_index: int,
    source_sha256: str,
    config_sha256: str,
    coordinate_sha256: str,
    compiled_side_sha256: str,
    spatial_orbitals: int,
) -> bool:
    if not _has_audit_sha256(record):
        return False
    assert isinstance(record, dict)
    if not (
        record.get("schema") == SPAWN_PRIME1_STAGE_SCHEMA
        and _is_sha256(record.get("content_sha256"))
        and record.get("index") == index
        and record.get("side") == side
        and record.get("round") == round_index
        and record.get("source_sha256") == source_sha256
        and record.get("config_sha256") == config_sha256
        and record.get("coordinate_sha256") == coordinate_sha256
        and record.get("compiled_side_sha256") == compiled_side_sha256
    ):
        return False
    arrays = record.get("arrays")
    roles = {
        "words",
        "first_blocks",
        "second_blocks",
        "second_moment_base",
        "third_moment_base",
    }
    return bool(
        isinstance(arrays, dict)
        and set(arrays) == roles
        and all(
            any(
                _valid_ephemeral_array_audit(arrays[role], dtype=dtype, length=spatial_orbitals)
                for dtype in ("<u4", "<u8")
            )
            for role in roles
        )
    )


def _valid_spawned_joint_state_audit(
    record: Any,
    *,
    index: int,
    round_index: int,
    color_count: int,
    source_sha256: str,
    config_sha256: str,
    coordinates: dict[str, str],
    carrier: dict[str, int],
    beta: int,
    spatial_orbitals: dict[str, int],
    compiled_sha256: dict[str, str],
) -> bool:
    if not _has_audit_sha256(record):
        return False
    assert isinstance(record, dict)
    sides = ("left", "right")
    if not (
        record.get("schema") == "ilg-tower-brec-cfi-cycle-wht-joint-state-audit-v1"
        and record.get("index") == index
        and record.get("round") == round_index
        and record.get("color_count") == color_count
        and record.get("source_sha256") == source_sha256
        and record.get("config_sha256") == config_sha256
        and record.get("namespace") == "left then right, joint ascending unsigned-integer interning"
        and isinstance(record.get("sides"), dict)
        and set(record["sides"]) == set(sides)
    ):
        return False
    return all(
        isinstance(record["sides"][side], dict)
        and record["sides"][side].get("carrier_order") == carrier[side]
        and record["sides"][side].get("beta") == beta
        and record["sides"][side].get("coordinate_sha256") == coordinates[side]
        and record["sides"][side].get("compiled_side_content_sha256") == compiled_sha256[side]
        and _valid_ephemeral_array_audit(
            record["sides"][side].get("colors"),
            dtype="<u4",
            length=spatial_orbitals[side],
        )
        and _valid_ephemeral_array_audit(
            record["sides"][side].get("weight_exponents"),
            dtype="|u1",
            length=spatial_orbitals[side],
        )
        for side in sides
    )


def _valid_spawned_parity_evidence(payload: dict[str, Any], config: dict[str, Any]) -> bool:
    reference = payload.get("reference_trace_parity")
    control = payload.get("simultaneous_control_trace_parity")
    if not (
        isinstance(reference, dict)
        and reference.get("available") is False
        and reference.get("identical") is None
        and isinstance(reference.get("reason"), str)
        and reference["reason"]
        and isinstance(control, dict)
        and type(control.get("available")) is bool
        and (type(control.get("identical")) is bool or control.get("identical") is None)
    ):
        return False
    if control["available"]:
        if not (
            type(control["identical"]) is bool
            and config.get("simultaneous_control_dir") is not None
            and isinstance(control.get("path"), str)
            and Path(control["path"]).resolve().parent.parent
            == Path(config["simultaneous_control_dir"]).resolve()
            and Path(control["path"]).name == f"pair_{int(payload['index']):06d}.json"
            and _is_sha256(control.get("control_content_sha256"))
            and _is_sha256(control.get("observed_trace_sha256"))
            and _is_sha256(control.get("control_trace_sha256"))
            and control["identical"]
            is (control["observed_trace_sha256"] == control["control_trace_sha256"])
        ):
            return False
    else:
        control_dir = config.get("simultaneous_control_dir")
        if not (
            control["identical"] is None
            and (
                (
                    control_dir is None
                    and set(control) == {"available", "identical", "reason"}
                    and isinstance(control.get("reason"), str)
                    and control["reason"]
                )
                or (
                    control_dir is not None
                    and set(control) == {"available", "identical", "path"}
                    and Path(control["path"]).resolve().parent.parent == Path(control_dir).resolve()
                    and Path(control["path"]).name == f"pair_{int(payload['index']):06d}.json"
                )
            )
        ):
            return False
    return bool(
        not config.get("require_simultaneous_control_parity")
        or (control["available"] and control["identical"])
    )


def _spawned_worker_elapsed_lower_bound(
    worker_audit: list[dict[str, Any]], *, initialize_workers: int
) -> float:
    """Return worker time that cannot overlap under the configured schedule."""

    _require(initialize_workers in {1, 2}, "bad initialize worker count")
    elapsed = [float(row["resources"]["elapsed_seconds"]) for row in worker_audit]
    total = math.fsum(elapsed)
    if initialize_workers == 1:
        return total
    initialize_elapsed = [
        float(row["resources"]["elapsed_seconds"])
        for row in worker_audit
        if row.get("operation") == "initialize"
    ]
    _require(len(initialize_elapsed) == 2, "parallel initialization audit is incomplete")
    # At most the shorter initialization can overlap.  Subtracting it gives
    # a conservative lower bound on pair wall time without assuming perfect
    # scheduling or trusting timestamps from separate processes.
    return total - min(initialize_elapsed)


def _spawned_recorded_worker_elapsed_lower_bound(
    comparison: dict[str, Any], config: dict[str, Any]
) -> float | None:
    """Read the bound, accepting source-bound artifacts predating the field."""

    worker_audit = comparison.get("worker_audit")
    if not isinstance(worker_audit, list):
        return None
    try:
        expected = _spawned_worker_elapsed_lower_bound(
            worker_audit,
            initialize_workers=int(config.get("spawned_initialize_workers", 1)),
        )
    except (KeyError, TypeError, ValueError, AssertionError):
        return None
    recorded = comparison.get("worker_elapsed_lower_bound_seconds")
    if recorded is None:
        return expected
    if not (
        isinstance(recorded, (int, float))
        and math.isfinite(recorded)
        and math.isclose(float(recorded), expected, rel_tol=1e-12, abs_tol=1e-9)
    ):
        return None
    return expected


def _valid_spawned_completed_evidence(
    payload: dict[str, Any],
    *,
    config: dict[str, Any],
    comparison: dict[str, Any],
    trace: list[dict[str, Any]],
    profile: str,
) -> bool:
    try:
        if payload.get("certificate_evidence_sha256") != _spawned_certificate_evidence_sha256(
            payload
        ):
            return False
        preflight = payload.get("preflight")
        launch_gate = payload.get("launch_gate")
        postbuild_gate = payload.get("postbuild_gate")
        if not (
            isinstance(preflight, dict)
            and isinstance(launch_gate, dict)
            and isinstance(postbuild_gate, dict)
            and preflight.get("execution_mode") == "spawned-preflight"
            and preflight.get("index") == payload["index"]
            and launch_gate.get("within_cap") is True
        ):
            return False
        expected_gate = spawned_refinement_gate_from_preflight(
            preflight,
            round_limit=config["round_limit"],
            working_set_cap_bytes=config["working_set_cap_bytes"],
            product_term_cap=config["product_term_cap"],
            ipc_disk_cap_bytes=config["ipc_disk_cap_bytes"],
            fingerprint_profile=profile,
            initialize_workers=config["spawned_initialize_workers"],
            product_workers=int(config.get("product_workers", 1)),
        )
        if not (
            launch_gate == expected_gate
            and postbuild_gate == expected_gate
            and comparison.get("preflight") == expected_gate
        ):
            return False
        sides = ("left", "right")
        q = {side: int(preflight[side]["Q_A"]) for side in sides}
        carrier = {side: int(preflight[side]["depth_three_carrier_order"]) for side in sides}
        beta = int(preflight["cycle_dimension"])
        if not (all(q[side] > 0 and carrier[side] > 0 for side in sides) and 0 < beta <= 16):
            return False
        elapsed_trace = -1.0
        for round_index, record in enumerate(trace):
            if not (
                (round_index != 0 or record.get("colors") == 3)
                and record["colors"] <= q["left"] + q["right"]
                and type(record.get("left_nonzero_colors")) is int
                and 0 <= record["left_nonzero_colors"] <= record["colors"]
                and type(record.get("right_nonzero_colors")) is int
                and 0 <= record["right_nonzero_colors"] <= record["colors"]
                and isinstance(record.get("preceding_refinement_seconds"), (int, float))
                and math.isfinite(record["preceding_refinement_seconds"])
                and record["preceding_refinement_seconds"] >= 0
                and (round_index != 0 or record["preceding_refinement_seconds"] == 0)
                and isinstance(record.get("elapsed_seconds"), (int, float))
                and math.isfinite(record["elapsed_seconds"])
                and record["elapsed_seconds"] >= 0
                and record["elapsed_seconds"] >= elapsed_trace
            ):
                return False
            elapsed_trace = float(record["elapsed_seconds"])
        packed_state = comparison.get("packed_state")
        coordinates = comparison.get("coordinate_sha256")
        if not (
            isinstance(packed_state, dict)
            and set(packed_state) == set(sides)
            and comparison.get("packed_state_sha256") == canonical_sha256(packed_state)
            and isinstance(coordinates, dict)
            and set(coordinates) == set(sides)
        ):
            return False
        compiled_sha: dict[str, str] = {}
        init_colors: dict[str, dict[str, Any]] = {}
        init_weights: dict[str, dict[str, Any]] = {}
        for side in sides:
            state = packed_state[side]
            if not (
                isinstance(state, dict)
                and state.get("carrier_order") == carrier[side]
                and state.get("beta") == beta
                and state.get("coordinate_sha256") == coordinates[side]
                and _is_sha256(coordinates[side])
                and _valid_ephemeral_array_audit(state.get("colors"), dtype="<u4", length=q[side])
                and _valid_ephemeral_array_audit(
                    state.get("weight_exponents"), dtype="|u1", length=q[side]
                )
                and _valid_compiled_side_audit(
                    state.get("compiled_side"),
                    source_sha256=payload["source_sha256"],
                    config_sha256=payload["config_sha256"],
                    side=side,
                    coordinate_sha256=coordinates[side],
                    carrier_order=carrier[side],
                    beta=beta,
                    spatial_orbitals=q[side],
                )
            ):
                return False
            compiled_sha[side] = state["compiled_side"]["content_sha256"]
        current_state_audit = comparison.get("initial_joint_state_audit")
        if not _valid_spawned_joint_state_audit(
            current_state_audit,
            index=payload["index"],
            round_index=0,
            color_count=3,
            source_sha256=payload["source_sha256"],
            config_sha256=payload["config_sha256"],
            coordinates=coordinates,
            carrier=carrier,
            beta=beta,
            spatial_orbitals=q,
            compiled_sha256=compiled_sha,
        ):
            return False
        worker_audit = comparison.get("worker_audit")
        transitions = len(trace) - 1
        schedule: list[tuple[str, str, int]] = [
            ("left", "initialize", 0),
            ("right", "initialize", 0),
        ]
        for round_index in range(1, transitions + 1):
            for side in sides:
                if profile == "prime1-one-word":
                    schedule.extend(
                        (
                            (side, "prime1-prepare", round_index),
                            (side, "prime1-finish", round_index),
                        )
                    )
                else:
                    schedule.append((side, "refine", round_index))
            schedule.append(("joint", "intern", round_index))
        if not (
            isinstance(worker_audit, list)
            and len(worker_audit) == len(schedule)
            and comparison.get("worker_invocations") == len(worker_audit)
            and comparison.get("worker_audit_sha256") == canonical_sha256(worker_audit)
        ):
            return False
        elapsed_sum = 0.0
        peak = 0
        ipc_peak = 0
        pids: set[int] = set()
        prepare_stage_sha: dict[tuple[str, int], str] = {}
        transition_words: dict[tuple[str, int], dict[str, Any]] = {}
        final_colors: dict[str, dict[str, Any]] = {}
        prior_joint_state_sha256 = comparison.get("initial_joint_state_sha256")
        if not _is_sha256(prior_joint_state_sha256):
            return False
        for row, (side, operation, round_index) in zip(worker_audit, schedule, strict=True):
            if not (
                isinstance(row, dict)
                and row.get("side") == side
                and row.get("operation") == operation
                and row.get("round") == round_index
                and row.get("fingerprint_profile") == profile
                and _is_sha256(row.get("content_sha256"))
                and _is_sha256(row.get("request_content_sha256"))
            ):
                return False
            resources = row.get("resources")
            if not (
                isinstance(resources, dict)
                and type(resources.get("pid")) is int
                and resources["pid"] > 0
                and isinstance(resources.get("elapsed_seconds"), (int, float))
                and math.isfinite(resources["elapsed_seconds"])
                and resources["elapsed_seconds"] >= 0
                and type(resources.get("peak_rss_bytes")) is int
                and resources["peak_rss_bytes"] > 0
                and type(resources.get("rss_cap_bytes")) is int
                and resources["peak_rss_bytes"] <= resources["rss_cap_bytes"]
                and resources["rss_cap_bytes"] <= config["working_set_cap_bytes"]
                and type(resources.get("ipc_npy_bytes_after")) is int
                and 0 <= resources["ipc_npy_bytes_after"] <= config["ipc_disk_cap_bytes"]
            ):
                return False
            pids.add(resources["pid"])
            elapsed_sum += float(resources["elapsed_seconds"])
            peak = max(peak, resources["peak_rss_bytes"])
            ipc_peak = max(ipc_peak, resources["ipc_npy_bytes_after"])
            if operation == "initialize":
                arrays = row.get("arrays")
                if not (
                    row.get("coordinate_sha256") == coordinates[side]
                    and isinstance(arrays, dict)
                    and set(arrays) == {"colors", "weight_exponents"}
                    and _valid_ephemeral_array_audit(arrays["colors"], dtype="<u4", length=q[side])
                    and _valid_ephemeral_array_audit(
                        arrays["weight_exponents"], dtype="|u1", length=q[side]
                    )
                    and _valid_compiled_side_audit(
                        row.get("compiled_side"),
                        source_sha256=payload["source_sha256"],
                        config_sha256=payload["config_sha256"],
                        side=side,
                        coordinate_sha256=coordinates[side],
                        carrier_order=carrier[side],
                        beta=beta,
                        spatial_orbitals=q[side],
                    )
                    and row["compiled_side"]["content_sha256"] == compiled_sha[side]
                    and row.get("color_audit") == {"minimum": 0, "maximum": 2, "unique_count": 3}
                    and row.get("weight_audit", {}).get("minimum_exponent") >= 0
                    and row.get("weight_audit", {}).get("maximum_exponent") <= beta
                    and row.get("weight_audit", {}).get("decoded_weight_sum")
                    == carrier[side] * carrier[side]
                    and current_state_audit["sides"][side]["colors"] == arrays["colors"]
                    and current_state_audit["sides"][side]["weight_exponents"]
                    == arrays["weight_exponents"]
                ):
                    return False
                init_colors[side] = arrays["colors"]
                init_weights[side] = arrays["weight_exponents"]
            elif operation == "prime1-prepare":
                if not (
                    row.get("coordinate_sha256") == coordinates[side]
                    and row.get("compiled_side_content_sha256") == compiled_sha[side]
                    and row.get("input_colors") == current_state_audit["sides"][side]["colors"]
                    and row.get("input_joint_state_audit_sha256")
                    == current_state_audit["audit_sha256"]
                    and _valid_prime1_stage_audit(
                        row.get("prime1_stage"),
                        index=payload["index"],
                        side=side,
                        round_index=round_index,
                        source_sha256=payload["source_sha256"],
                        config_sha256=payload["config_sha256"],
                        coordinate_sha256=coordinates[side],
                        compiled_side_sha256=compiled_sha[side],
                        spatial_orbitals=q[side],
                    )
                ):
                    return False
                prepare_stage_sha[(side, round_index)] = row["prime1_stage"]["content_sha256"]
            elif operation in {"prime1-finish", "refine"}:
                arrays = row.get("arrays")
                if not (
                    row.get("coordinate_sha256") == coordinates[side]
                    and row.get("compiled_side_content_sha256") == compiled_sha[side]
                    and row.get("input_colors") == current_state_audit["sides"][side]["colors"]
                    and row.get("input_joint_state_audit_sha256")
                    == current_state_audit["audit_sha256"]
                    and isinstance(arrays, dict)
                    and set(arrays) == {"words"}
                    and any(
                        _valid_ephemeral_array_audit(arrays["words"], dtype=dtype, length=q[side])
                        for dtype in (("<u4", "<u8") if profile == "prime1-one-word" else ("<u8",))
                    )
                    and (
                        operation != "prime1-finish"
                        or row.get("prime1_stage_content_sha256")
                        == prepare_stage_sha.get((side, round_index))
                    )
                ):
                    return False
                transition_words[(side, round_index)] = arrays["words"]
            else:
                arrays = row.get("arrays")
                color_count = row.get("color_count")
                color_audit = row.get("color_audit")
                input_words = row.get("input_words")
                intern_backend = row.get("intern_backend")
                if intern_backend is None:
                    expected_array_roles = {
                        "left_colors",
                        "right_colors",
                        "joined_words",
                    }
                elif intern_backend == "prime1-bitset-rank" and profile == "prime1-one-word":
                    expected_array_roles = {"left_colors", "right_colors"}
                elif intern_backend == "sort-searchsorted":
                    expected_array_roles = {
                        "left_colors",
                        "right_colors",
                        "joined_words",
                    }
                else:
                    return False
                if not (
                    _is_sha256(row.get("joint_state_sha256"))
                    and row["joint_state_sha256"] == prior_joint_state_sha256
                    and _is_sha256(row.get("output_joint_state_sha256"))
                    and row.get("input_joint_state_audit") == current_state_audit
                    and type(color_count) is int
                    and color_count == trace[round_index]["colors"]
                    and 1 <= color_count <= q["left"] + q["right"]
                    and color_audit
                    == {
                        "minimum": 0,
                        "maximum": color_count - 1,
                        "unique_count": color_count,
                        "left_minimum": color_audit.get("left_minimum"),
                        "left_maximum": color_audit.get("left_maximum"),
                        "right_minimum": color_audit.get("right_minimum"),
                        "right_maximum": color_audit.get("right_maximum"),
                    }
                    and all(
                        type(color_audit.get(key)) is int and 0 <= color_audit[key] < color_count
                        for key in (
                            "left_minimum",
                            "left_maximum",
                            "right_minimum",
                            "right_maximum",
                        )
                    )
                    and color_audit["left_minimum"] <= color_audit["left_maximum"]
                    and color_audit["right_minimum"] <= color_audit["right_maximum"]
                    and isinstance(input_words, dict)
                    and set(input_words) == set(sides)
                    and all(
                        input_words[word_side] == transition_words[(word_side, round_index)]
                        for word_side in sides
                    )
                    and isinstance(arrays, dict)
                    and set(arrays) == expected_array_roles
                    and _valid_ephemeral_array_audit(
                        arrays["left_colors"], dtype="<u4", length=q["left"]
                    )
                    and _valid_ephemeral_array_audit(
                        arrays["right_colors"], dtype="<u4", length=q["right"]
                    )
                    and (
                        "joined_words" not in expected_array_roles
                        or _valid_ephemeral_array_audit(
                            arrays["joined_words"],
                            dtype="<u8",
                            length=q["left"] + q["right"],
                        )
                    )
                ):
                    return False
                final_colors = {
                    "left": arrays["left_colors"],
                    "right": arrays["right_colors"],
                }
                prior_joint_state_sha256 = row["output_joint_state_sha256"]
                next_state_audit = row.get("output_joint_state_audit")
                if not (
                    _valid_spawned_joint_state_audit(
                        next_state_audit,
                        index=payload["index"],
                        round_index=round_index,
                        color_count=color_count,
                        source_sha256=payload["source_sha256"],
                        config_sha256=payload["config_sha256"],
                        coordinates=coordinates,
                        carrier=carrier,
                        beta=beta,
                        spatial_orbitals=q,
                        compiled_sha256=compiled_sha,
                    )
                    and all(
                        next_state_audit["sides"][next_side]["colors"] == final_colors[next_side]
                        and next_state_audit["sides"][next_side]["weight_exponents"]
                        == init_weights[next_side]
                        for next_side in sides
                    )
                ):
                    return False
                current_state_audit = next_state_audit
            row_npy_bytes = _audited_unique_npy_bytes(row)
            if not (
                row_npy_bytes is not None
                and row_npy_bytes <= resources["ipc_npy_bytes_after"]
                and row_npy_bytes <= config["ipc_disk_cap_bytes"]
            ):
                return False
        if len(pids) != len(worker_audit):
            return False
        worker_elapsed_lower_bound = _spawned_recorded_worker_elapsed_lower_bound(
            comparison, config
        )
        if worker_elapsed_lower_bound is None:
            return False
        expected_final_colors = final_colors or init_colors
        if not all(
            packed_state[side]["colors"] == expected_final_colors[side]
            and packed_state[side]["weight_exponents"] == init_weights[side]
            for side in sides
        ):
            return False
        if comparison.get("final_joint_state_sha256") != prior_joint_state_sha256:
            return False
        if comparison.get("final_joint_state_audit") != current_state_audit:
            return False
        packed_npy_bytes = _audited_unique_npy_bytes(packed_state)
        if not (
            packed_npy_bytes is not None
            and packed_npy_bytes <= comparison.get("max_ipc_npy_bytes", -1)
            and packed_npy_bytes <= config["ipc_disk_cap_bytes"]
        ):
            return False
        observed_trace_sha256 = canonical_sha256(_trace_projection(trace))
        control = payload["simultaneous_control_trace_parity"]
        if (
            control.get("available")
            and control.get("observed_trace_sha256") != observed_trace_sha256
        ):
            return False
        if not (
            comparison.get("max_child_peak_rss_bytes") == peak
            and comparison.get("max_ipc_npy_bytes") == ipc_peak
            and comparison["max_ipc_npy_bytes"] <= config["ipc_disk_cap_bytes"]
            and isinstance(comparison.get("worker_elapsed_seconds_sum"), (int, float))
            and math.isclose(
                comparison["worker_elapsed_seconds_sum"],
                elapsed_sum,
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
            and type(comparison.get("parent_peak_rss_bytes")) is int
            and comparison["parent_peak_rss_bytes"] > 0
            and comparison["parent_peak_rss_bytes"] <= config["working_set_cap_bytes"]
            and isinstance(comparison.get("elapsed_seconds"), (int, float))
            and comparison["elapsed_seconds"] >= worker_elapsed_lower_bound
            and comparison["elapsed_seconds"] >= elapsed_trace
        ):
            return False
        resources = payload.get("resources")
        if not (
            isinstance(resources, dict)
            and resources.get("estimated_peak_bytes") == launch_gate["estimated_peak_bytes"]
            and resources.get("estimated_launch_requirement_bytes")
            == launch_gate["estimated_launch_requirement_bytes"]
            and resources.get("max_fresh_child_peak_rss_bytes") == peak
            and resources.get("max_ipc_npy_bytes") == comparison["max_ipc_npy_bytes"]
            and type(resources.get("persistent_parent_peak_rss_bytes_before_pair")) is int
            and resources["persistent_parent_peak_rss_bytes_before_pair"] > 0
            and type(resources.get("persistent_parent_peak_rss_bytes_after_pair")) is int
            and resources["persistent_parent_peak_rss_bytes_after_pair"] > 0
            and resources["persistent_parent_peak_rss_bytes_before_pair"]
            <= resources["persistent_parent_peak_rss_bytes_after_pair"]
            and comparison["parent_peak_rss_bytes"]
            <= resources["persistent_parent_peak_rss_bytes_after_pair"]
            and resources["persistent_parent_peak_rss_bytes_after_pair"]
            <= config["working_set_cap_bytes"]
            and isinstance(resources.get("pair_wall_seconds"), (int, float))
            and resources["pair_wall_seconds"] >= comparison["elapsed_seconds"]
        ):
            return False
        exactness = payload.get("exactness")
        if not (
            isinstance(exactness, dict)
            and exactness.get("claim")
            == (
                "deterministic one-sided exact-positive certificate for ordered-pair "
                "2-FWL on L^3(G)"
            )
            and exactness.get("execution_mode") == "spawned-rebuild"
            and exactness.get("initial_colors") == "ordinary diagonal/edge/nonedge only"
            and exactness.get("namespace")
            == "joint ascending uint64 namespace, left then right every round"
            and exactness.get("fingerprint_key_mode") == "compressed"
            and exactness.get("spawned_fingerprint_profile") == profile
            and exactness.get("compressed_key_implication")
            == "equal full fingerprints imply equal compressed keys; collisions only merge"
            and exactness.get("fresh_process_isolation")
            == "os.posix_spawn worker per side/phase; parent retains mmap state only"
            and exactness.get("packed_weights")
            == "lossless uint8 log2 encoding of power-of-two orbital weights"
            and exactness.get("ipc_binding")
            == ("content-addressed NPY arrays plus request/result/joint-state SHA-256 manifests")
            and exactness.get("worker_receipts")
            == (
                "worker/request content SHA-256 values are opaque receipts; retained semantic "
                "array, state, stage, schedule, and resource evidence is independently bound"
            )
            and _valid_spawned_parity_evidence(payload, config)
        ):
            return False
    except (KeyError, TypeError, ValueError, AssertionError, OverflowError):
        return False
    return True


def _resumable_pair_result(
    path: Path,
    *,
    index: int,
    config_sha256: str,
    expected_schema: str = PAIR_SCHEMA,
) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    config = payload.get("config")
    source = payload.get("source")
    if not isinstance(config, dict) or not isinstance(source, dict):
        return False
    source_files = source.get("files")
    if not isinstance(source_files, dict) or not all(
        isinstance(name, str) and isinstance(digest, str) and len(digest) == 64
        for name, digest in source_files.items()
    ):
        return False
    source_sha256 = canonical_sha256(source_files)
    schema_modes = {
        PAIR_SCHEMA: ("simultaneous", "two-prime"),
        SEQUENTIAL_PAIR_SCHEMA: ("sequential-rebuild", "two-prime"),
        SPAWNED_PAIR_SCHEMA: ("spawned-rebuild", "two-prime"),
        SPAWNED_PRIME1_PAIR_SCHEMA: ("spawned-rebuild", "prime1-one-word"),
    }
    expected_mode = schema_modes.get(expected_schema)
    if expected_mode is None:
        return False
    status = payload.get("status")
    valid = bool(
        payload.get("content_sha256") == content_sha256(payload)
        and payload.get("schema") == expected_schema
        and status in {"completed", "resource_limit"}
        and payload.get("index") == index
        and payload.get("dataset_sha256") == BREC_ARTIFACT_SHA256
        and payload.get("config_sha256") == config_sha256
        and payload.get("config_sha256") == canonical_sha256(config)
        and payload.get("source_sha256") == source_sha256
        and source.get("sha256") == source_sha256
        and config.get("source_sha256") == source_sha256
        and config.get("dataset_sha256") == BREC_ARTIFACT_SHA256
        and config.get("depth") == 3
        and config.get("execution_mode") == expected_mode[0]
        and config.get("spawned_fingerprint_profile", "two-prime") == expected_mode[1]
        and config.get("fingerprint_key_mode") in {"legacy", "compressed"}
        and (
            expected_mode[0] == "simultaneous" or config.get("fingerprint_key_mode") == "compressed"
        )
        and payload.get("backbone_manifest_content_sha256")
        == config.get("backbone_manifest_content_sha256")
        and isinstance(config.get("backbone_manifest_content_sha256"), str)
        and len(config["backbone_manifest_content_sha256"]) == 64
        and config.get("fingerprint_parameters")
        == [
            {"prime": prime, "base": base, "moments": list(FINGERPRINT_MOMENTS)}
            for prime, base in FINGERPRINT_PARAMETERS
        ]
        and config.get("compressed_key_parameters")
        == [{"prime": prime, "base": base} for prime, base in COMPRESSED_KEY_PARAMETERS]
        and config.get("fingerprint_orientation")
        == "beta*color(z,y)+color(x,z)+1 (legacy streamed)"
    )
    if not valid:
        return False
    if status == "resource_limit":
        launch_gate = payload.get("launch_gate")
        return isinstance(launch_gate, dict) and launch_gate.get("within_cap") is False
    comparison = payload.get("comparison")
    if not isinstance(comparison, dict):
        return False
    expected_comparison_mode = {
        SEQUENTIAL_PAIR_SCHEMA: "compressed-sequential-rebuild",
        SPAWNED_PAIR_SCHEMA: "compressed-spawned-rebuild-two-prime",
        SPAWNED_PRIME1_PAIR_SCHEMA: "compressed-spawned-rebuild-prime1-one-word",
    }.get(expected_schema)
    if expected_comparison_mode is not None and comparison.get("mode") != expected_comparison_mode:
        return False
    trace = comparison.get("trace")
    if not isinstance(trace, list) or not trace:
        return False
    round_limit = config.get("round_limit")
    if type(round_limit) is not int or round_limit < 0 or len(trace) > round_limit + 1:
        return False
    hexadecimal = frozenset("0123456789abcdef")
    for expected_round, record in enumerate(trace):
        if not (
            isinstance(record, dict)
            and type(record.get("round")) is int
            and record["round"] == expected_round
            and type(record.get("colors")) is int
            and record["colors"] >= 1
            and isinstance(record.get("left_histogram_sha256"), str)
            and len(record["left_histogram_sha256"]) == 64
            and set(record["left_histogram_sha256"]) <= hexadecimal
            and isinstance(record.get("right_histogram_sha256"), str)
            and len(record["right_histogram_sha256"]) == 64
            and set(record["right_histogram_sha256"]) <= hexadecimal
            and type(record.get("distinguished")) is bool
            and record["distinguished"]
            is (record["left_histogram_sha256"] != record["right_histogram_sha256"])
        ):
            return False
        if expected_round + 1 < len(trace) and record["distinguished"]:
            return False
    final = trace[-1]
    terminal = bool(final["distinguished"]) or len(trace) == round_limit + 1
    if not terminal:
        return False
    distinguished = bool(final["distinguished"])
    expected_round = int(final["round"]) if distinguished else None
    claims_are_trace_derived = bool(
        comparison.get("distinguished") is (True if distinguished else None)
        and comparison.get("exact_positive_certificate") is distinguished
        and comparison.get("first_coarsening_separating_round") == expected_round
        and comparison.get("exact_separating_round_upper_bound") == expected_round
    )
    if not claims_are_trace_derived:
        return False
    if expected_schema in {SPAWNED_PAIR_SCHEMA, SPAWNED_PRIME1_PAIR_SCHEMA}:
        return _valid_spawned_completed_evidence(
            payload,
            config=config,
            comparison=comparison,
            trace=trace,
            profile=expected_mode[1],
        )
    return True


def _revalidate_resumed_reference(
    path: Path,
    *,
    index: int,
    fingerprint_key_mode: str,
    reference_dir: Path,
    require_reference_parity: bool,
) -> dict[str, Any] | None:
    """Recheck mutable external reference evidence before trusting resume."""

    if fingerprint_key_mode != "legacy":
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "completed":
        return None
    comparison = payload.get("comparison")
    _require(isinstance(comparison, dict), "resumed result has no comparison")
    trace = comparison.get("trace")
    _require(isinstance(trace, list), "resumed result has no trace")
    parity = reference_trace_parity(index, trace, reference_dir=reference_dir)
    if require_reference_parity and parity["available"]:
        _require(bool(parity["identical"]), "resumed cycle-WHT trace differs from reference")
    return parity


def _revalidate_resumed_control(
    path: Path,
    *,
    index: int,
    execution_mode: str,
    control_dir: Path | None,
    require_control_parity: bool,
) -> dict[str, Any] | None:
    """Recheck mutable simultaneous control evidence before sequential resume."""

    if execution_mode not in {"sequential-rebuild", "spawned-rebuild"}:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "completed":
        return None
    trace = payload.get("comparison", {}).get("trace")
    _require(isinstance(trace, list), "resumed sequential result has no trace")
    if control_dir is None:
        _require(not require_control_parity, "required simultaneous control is missing")
        return None
    parity = simultaneous_control_trace_parity(
        index,
        trace,
        control_dir=control_dir,
        expected_config=payload.get("config"),
    )
    stored_parity = payload.get("simultaneous_control_trace_parity")
    _require(
        isinstance(stored_parity, dict) and parity == stored_parity,
        "resumed simultaneous control evidence is stale",
    )
    if require_control_parity:
        _require(parity["available"], "required simultaneous control is unavailable")
        _require(bool(parity["identical"]), "resumed sequential trace differs from control")
    return parity


def _emit_progress(event: dict[str, Any]) -> None:
    print(json.dumps(event, sort_keys=True), flush=True)


def evaluate_cycle_pair(
    dataset: Any,
    entry: dict[str, Any],
    *,
    pair_preflight: dict[str, Any],
    launch_gate: dict[str, int | bool | str],
    source: dict[str, Any],
    config: dict[str, Any],
    config_sha256: str,
    reference_dir: Path,
    require_reference_parity: bool,
) -> dict[str, Any]:
    """Build and evaluate one pair already admitted by the cheap hard gate."""

    index = int(entry["index"])
    _require(bool(launch_gate["within_cap"]), "resource-limited pair cannot be launched")
    pair_started = perf_counter()
    peak_before = _peak_rss_bytes()
    _emit_progress({"event": "build_started", "index": index})
    left, right = build_cycle_pair_models(dataset, entry)
    _emit_progress(
        {
            "event": "build_completed",
            "index": index,
            "left": left.audit(),
            "right": right.audit(),
            "elapsed_seconds": perf_counter() - pair_started,
        }
    )
    postbuild_gate = cycle_refinement_preflight(
        (left.orbitals, right.orbitals),
        round_limit=int(config["round_limit"]),
        working_set_cap_bytes=int(config["working_set_cap_bytes"]),
        product_term_cap=int(config["product_term_cap"]),
        key_mode=str(config["fingerprint_key_mode"]),
        product_workers=int(config.get("product_workers", 1)),
    )
    for key in (
        "joint_spatial_orbitals",
        "largest_character_support",
        "transform_plan_bytes",
        "fingerprint_key_mode",
        "estimated_bytes_per_orbital",
        "product_workers",
        "product_scratch_bytes",
        "estimated_peak_bytes",
        "launch_memory_headroom_bytes",
        "estimated_launch_requirement_bytes",
        "product_terms",
        "within_cap",
    ):
        _require(postbuild_gate[key] == launch_gate[key], f"pre/post-build gate mismatch: {key}")

    def on_round(record: dict[str, Any]) -> None:
        _emit_progress({"event": "round_completed", "index": index, **record})

    comparison = cycle_joint_refinement(
        (left.orbitals, right.orbitals),
        (left.atomic_colors, right.atomic_colors),
        carrier_orders=(left.carrier_order, right.carrier_order),
        round_limit=int(config["round_limit"]),
        working_set_cap_bytes=int(config["working_set_cap_bytes"]),
        product_term_cap=int(config["product_term_cap"]),
        progress_callback=on_round,
        release_spatial_index=False,
        key_mode=str(config["fingerprint_key_mode"]),
        layouts=(left.character_layout, right.character_layout),
        plans=(left.transform_plan, right.transform_plan),
        product_workers=int(config.get("product_workers", 1)),
    )
    if config["fingerprint_key_mode"] == "legacy":
        parity = reference_trace_parity(
            index,
            comparison["trace"],
            reference_dir=reference_dir,
        )
    else:
        parity = {
            "available": False,
            "identical": None,
            "reason": "compressed positive-only colors intentionally use a different namespace",
        }
    if require_reference_parity and parity["available"]:
        _require(bool(parity["identical"]), "cycle-WHT trace differs from reference certificate")
    peak_after = _peak_rss_bytes()
    result = {
        "schema": PAIR_SCHEMA,
        "status": "completed",
        "index": index,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "backbone_manifest_content_sha256": config["backbone_manifest_content_sha256"],
        "source": source,
        "source_sha256": source["sha256"],
        "config": config,
        "config_sha256": config_sha256,
        "preflight": pair_preflight,
        "launch_gate": launch_gate,
        "postbuild_gate": postbuild_gate,
        "models": {"left": left.audit(), "right": right.audit()},
        "comparison": comparison,
        "reference_trace_parity": parity,
        "resources": {
            "estimated_peak_bytes": int(launch_gate["estimated_peak_bytes"]),
            "process_peak_rss_bytes_before_pair": peak_before,
            "process_peak_rss_bytes_after_pair": peak_after,
            "process_peak_rss_growth_bytes": max(0, peak_after - peak_before),
            "peak_rss_scope": (
                "cumulative process high-water mark; growth is not an isolated per-pair peak"
            ),
            "pair_wall_seconds": perf_counter() - pair_started,
        },
        "exactness": {
            "claim": (
                "deterministic one-sided exact-positive certificate for ordered-pair "
                "2-FWL on L^3(G)"
            ),
            "initial_colors": "ordinary diagonal/edge/nonedge only",
            "namespace": "joint lexicographic namespace across both mates every round",
            "fingerprint_orientation": config["fingerprint_orientation"],
            "fingerprint_key_mode": config["fingerprint_key_mode"],
            "compressed_key_implication": (
                "equal full fingerprints imply equal compressed keys; collisions only merge"
                if config["fingerprint_key_mode"] == "compressed"
                else None
            ),
            "fourier_product_normalization": "Fhat @ diag(|H_j|^-1 mod p) @ Ghat",
            "arithmetic": (
                "base-2^13 four-product float64 GEMM only after strict per-dot <2^53 "
                "proof; unsafe products refuse"
            ),
        },
        "runtime": runtime_metadata(),
    }
    _emit_progress(
        {
            "event": "pair_completed",
            "index": index,
            "distinguished": comparison["distinguished"],
            "first_coarsening_separating_round": comparison["first_coarsening_separating_round"],
            "reference_trace_identical": parity["identical"],
            "elapsed_seconds": result["resources"]["pair_wall_seconds"],
        }
    )
    return result


def evaluate_cycle_pair_rebuilding(
    dataset: Any,
    entry: dict[str, Any],
    *,
    pair_preflight: dict[str, Any],
    launch_gate: dict[str, int | bool | str],
    source: dict[str, Any],
    config: dict[str, Any],
    config_sha256: str,
    simultaneous_control_dir: Path | None,
    require_simultaneous_control_parity: bool,
) -> dict[str, Any]:
    """Evaluate compressed colors with one rebuilt side model at a time."""

    index = int(entry["index"])
    _require(bool(launch_gate["within_cap"]), "resource-limited pair cannot be launched")
    _require(config["execution_mode"] == "sequential-rebuild", "wrong execution mode")
    _require(config["fingerprint_key_mode"] == "compressed", "rebuild mode needs compression")
    validated_control = None
    if simultaneous_control_dir is not None:
        validated_control = _validated_simultaneous_control(
            index,
            control_dir=simultaneous_control_dir,
            expected_config=config,
        )
    if require_simultaneous_control_parity:
        _require(validated_control is not None, "required simultaneous control is unavailable")
    pair_started = perf_counter()
    peak_before = _peak_rss_bytes()

    def on_round(record: dict[str, Any]) -> None:
        _emit_progress({"event": "round_completed", "index": index, **record})

    def on_event(record: dict[str, Any]) -> None:
        _emit_progress({"index": index, **record})

    comparison = cycle_joint_refinement_rebuilding(
        dataset,
        entry,
        round_limit=int(config["round_limit"]),
        working_set_cap_bytes=int(config["working_set_cap_bytes"]),
        product_term_cap=int(config["product_term_cap"]),
        product_workers=int(config.get("product_workers", 1)),
        progress_callback=on_round,
        event_callback=on_event,
        pair_preflight=pair_preflight,
        launch_gate=launch_gate,
    )
    if simultaneous_control_dir is None:
        control_parity = {
            "available": False,
            "identical": None,
            "reason": "no simultaneous compressed control directory configured",
        }
    else:
        control_parity = simultaneous_control_trace_parity(
            index,
            comparison["trace"],
            control_dir=simultaneous_control_dir,
            expected_config=config,
            validated_control=validated_control,
        )
    if require_simultaneous_control_parity:
        _require(control_parity["available"], "required simultaneous control is unavailable")
        _require(bool(control_parity["identical"]), "sequential trace differs from control")
    peak_after = _peak_rss_bytes()
    result = {
        "schema": SEQUENTIAL_PAIR_SCHEMA,
        "status": "completed",
        "index": index,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "backbone_manifest_content_sha256": config["backbone_manifest_content_sha256"],
        "source": source,
        "source_sha256": source["sha256"],
        "config": config,
        "config_sha256": config_sha256,
        "preflight": pair_preflight,
        "launch_gate": launch_gate,
        "postbuild_gate": comparison["preflight"],
        "comparison": comparison,
        "simultaneous_control_trace_parity": control_parity,
        "reference_trace_parity": {
            "available": False,
            "identical": None,
            "reason": "compressed colors intentionally use a different legacy namespace",
        },
        "resources": {
            "estimated_peak_bytes": int(launch_gate["estimated_peak_bytes"]),
            "estimated_launch_requirement_bytes": int(
                launch_gate["estimated_launch_requirement_bytes"]
            ),
            "process_peak_rss_bytes_before_pair": peak_before,
            "process_peak_rss_bytes_after_pair": peak_after,
            "process_peak_rss_growth_bytes": max(0, peak_after - peak_before),
            "peak_rss_scope": (
                "cumulative process high-water mark; growth is not an isolated per-pair peak"
            ),
            "pair_wall_seconds": perf_counter() - pair_started,
        },
        "exactness": {
            "claim": (
                "deterministic one-sided exact-positive certificate for ordered-pair "
                "2-FWL on L^3(G)"
            ),
            "execution_mode": "sequential-rebuild",
            "initial_colors": "ordinary diagonal/edge/nonedge only",
            "namespace": "joint lexicographic namespace across both mates every round",
            "fingerprint_orientation": config["fingerprint_orientation"],
            "fingerprint_key_mode": "compressed",
            "compressed_key_implication": (
                "equal full fingerprints imply equal compressed keys; collisions only merge"
            ),
            "rebuild_binding": (
                "source-bound canonical orbital digest checked before every color reuse"
            ),
            "fourier_product_normalization": "Fhat @ diag(|H_j|^-1 mod p) @ Ghat",
            "arithmetic": (
                "base-2^13 four-product float64 GEMM only after strict per-dot <2^53 "
                "proof; unsafe products refuse"
            ),
        },
        "runtime": runtime_metadata(),
    }
    _emit_progress(
        {
            "event": "pair_completed",
            "index": index,
            "execution_mode": "sequential-rebuild",
            "distinguished": comparison["distinguished"],
            "first_coarsening_separating_round": comparison["first_coarsening_separating_round"],
            "simultaneous_control_trace_identical": control_parity["identical"],
            "elapsed_seconds": result["resources"]["pair_wall_seconds"],
        }
    )
    return result


def evaluate_cycle_pair_spawned(
    entry: dict[str, Any],
    *,
    brec_path: Path,
    manifest_path: Path,
    pair_preflight: dict[str, Any],
    launch_gate: dict[str, int | bool | str],
    source: dict[str, Any],
    config: dict[str, Any],
    config_sha256: str,
    simultaneous_control_dir: Path | None,
    require_simultaneous_control_parity: bool,
) -> dict[str, Any]:
    """Evaluate one pair with no BREC/model allocation in the persistent parent."""

    index = int(entry["index"])
    _require(bool(launch_gate["within_cap"]), "resource-limited pair cannot be launched")
    _require(config["execution_mode"] == "spawned-rebuild", "wrong spawned mode")
    _require(config["fingerprint_key_mode"] == "compressed", "spawned mode needs compression")
    validated_control = None
    if simultaneous_control_dir is not None:
        validated_control = _validated_simultaneous_control(
            index,
            control_dir=simultaneous_control_dir,
            expected_config=config,
        )
    if require_simultaneous_control_parity:
        _require(validated_control is not None, "required simultaneous control is unavailable")
    pair_started = perf_counter()
    peak_before = _peak_rss_bytes()

    def on_round(record: dict[str, Any]) -> None:
        _emit_progress({"event": "round_completed", "index": index, **record})

    def on_event(record: dict[str, Any]) -> None:
        _emit_progress({"index": index, **record})

    comparison = cycle_joint_refinement_spawned(
        brec_path=brec_path,
        manifest_path=manifest_path,
        manifest_content_sha256=config["backbone_manifest_content_sha256"],
        source_sha256=source["sha256"],
        config=config,
        config_sha256=config_sha256,
        entry=entry,
        round_limit=int(config["round_limit"]),
        pair_preflight=pair_preflight,
        working_set_cap_bytes=int(config["working_set_cap_bytes"]),
        product_term_cap=int(config["product_term_cap"]),
        product_workers=int(config.get("product_workers", 1)),
        ipc_disk_cap_bytes=int(config["ipc_disk_cap_bytes"]),
        progress_callback=on_round,
        event_callback=on_event,
        launch_gate=launch_gate,
    )
    _require(
        source_manifest(SOURCE_PATHS, root=REPO_ROOT)["sha256"] == source["sha256"],
        "source changed while spawned workers were active",
    )
    if simultaneous_control_dir is None:
        control_parity = {
            "available": False,
            "identical": None,
            "reason": "no simultaneous compressed control directory configured",
        }
    else:
        control_parity = simultaneous_control_trace_parity(
            index,
            comparison["trace"],
            control_dir=simultaneous_control_dir,
            expected_config=config,
            validated_control=validated_control,
        )
    if require_simultaneous_control_parity:
        _require(control_parity["available"], "required simultaneous control is unavailable")
        _require(bool(control_parity["identical"]), "spawned trace differs from control")
    peak_after = _peak_rss_bytes()
    result = {
        "schema": (
            SPAWNED_PAIR_SCHEMA
            if config["spawned_fingerprint_profile"] == "two-prime"
            else SPAWNED_PRIME1_PAIR_SCHEMA
        ),
        "status": "completed",
        "index": index,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "backbone_manifest_content_sha256": config["backbone_manifest_content_sha256"],
        "source": source,
        "source_sha256": source["sha256"],
        "config": config,
        "config_sha256": config_sha256,
        "preflight": pair_preflight,
        "launch_gate": launch_gate,
        "postbuild_gate": comparison["preflight"],
        "comparison": comparison,
        "simultaneous_control_trace_parity": control_parity,
        "reference_trace_parity": {
            "available": False,
            "identical": None,
            "reason": "compressed colors intentionally use a different legacy namespace",
        },
        "resources": {
            "estimated_peak_bytes": int(launch_gate["estimated_peak_bytes"]),
            "estimated_launch_requirement_bytes": int(
                launch_gate["estimated_launch_requirement_bytes"]
            ),
            "persistent_parent_peak_rss_bytes_before_pair": peak_before,
            "persistent_parent_peak_rss_bytes_after_pair": peak_after,
            "max_fresh_child_peak_rss_bytes": comparison["max_child_peak_rss_bytes"],
            "max_ipc_npy_bytes": comparison["max_ipc_npy_bytes"],
            "pair_wall_seconds": perf_counter() - pair_started,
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
            "spawned_fingerprint_profile": config["spawned_fingerprint_profile"],
            "compressed_key_implication": (
                "equal full fingerprints imply equal compressed keys; collisions only merge"
            ),
            "fresh_process_isolation": (
                "os.posix_spawn worker per side/phase; parent retains mmap state only"
            ),
            "packed_weights": "lossless uint8 log2 encoding of power-of-two orbital weights",
            "ipc_binding": (
                "content-addressed NPY arrays plus request/result/joint-state SHA-256 manifests"
            ),
            "worker_receipts": (
                "worker/request content SHA-256 values are opaque receipts; retained semantic "
                "array, state, stage, schedule, and resource evidence is independently bound"
            ),
        },
        "runtime": runtime_metadata(),
    }
    result["certificate_evidence_sha256"] = _spawned_certificate_evidence_sha256(result)
    _emit_progress(
        {
            "event": "pair_completed",
            "index": index,
            "execution_mode": "spawned-rebuild",
            "distinguished": comparison["distinguished"],
            "first_coarsening_separating_round": comparison["first_coarsening_separating_round"],
            "simultaneous_control_trace_identical": control_parity["identical"],
            "elapsed_seconds": result["resources"]["pair_wall_seconds"],
        }
    )
    return result


def _resource_limit_record(
    *,
    index: int,
    pair_preflight: dict[str, Any],
    launch_gate: dict[str, int | bool | str],
    source: dict[str, Any],
    config: dict[str, Any],
    config_sha256: str,
    schema: str = PAIR_SCHEMA,
) -> dict[str, Any]:
    return {
        "schema": schema,
        "status": "resource_limit",
        "index": index,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "backbone_manifest_content_sha256": config["backbone_manifest_content_sha256"],
        "source": source,
        "source_sha256": source["sha256"],
        "config": config,
        "config_sha256": config_sha256,
        "preflight": pair_preflight,
        "launch_gate": launch_gate,
        "reason": "hard memory or product-work preflight rejected evaluation before model build",
        "runtime": runtime_metadata(),
    }


def _write_evaluation_report(
    output_dir: Path,
    *,
    indices: tuple[int, ...],
    source: dict[str, Any],
    config: dict[str, Any],
    config_sha256: str,
    pair_schema: str = PAIR_SCHEMA,
    report_schema: str = REPORT_SCHEMA,
) -> None:
    records: list[dict[str, Any]] = []
    for index in indices:
        path = output_dir / "pairs" / f"pair_{index:06d}.json"
        if not _resumable_pair_result(
            path,
            index=index,
            config_sha256=config_sha256,
            expected_schema=pair_schema,
        ):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        comparison = payload.get("comparison", {})
        records.append(
            {
                "index": index,
                "status": payload["status"],
                "content_sha256": payload["content_sha256"],
                "distinguished": comparison.get("distinguished"),
                "first_coarsening_separating_round": comparison.get(
                    "first_coarsening_separating_round"
                ),
                "reference_trace_identical": payload.get("reference_trace_parity", {}).get(
                    "identical"
                ),
                "simultaneous_control_trace_identical": payload.get(
                    "simultaneous_control_trace_parity", {}
                ).get("identical"),
            }
        )
    payload = {
        "schema": report_schema,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "source": source,
        "source_sha256": source["sha256"],
        "config": config,
        "config_sha256": config_sha256,
        "requested_indices": list(indices),
        "records": records,
        "summary": {
            "requested_pairs": len(indices),
            "recorded_pairs": len(records),
            "completed_pairs": sum(record["status"] == "completed" for record in records),
            "resource_limited_pairs": sum(
                record["status"] == "resource_limit" for record in records
            ),
            "distinguished_pairs": sum(record["distinguished"] is True for record in records),
            "reference_trace_identical_pairs": sum(
                record["reference_trace_identical"] is True for record in records
            ),
            "simultaneous_control_trace_identical_pairs": sum(
                record["simultaneous_control_trace_identical"] is True for record in records
            ),
        },
        "runtime": runtime_metadata(),
    }
    atomic_write_json(output_dir / "report.json", payload)


def _parse_indices(raw: str) -> tuple[int, ...]:
    indices: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            first, last = token.split("-", 1)
            indices.update(range(int(first), int(last) + 1))
        else:
            indices.add(int(token))
    if not indices or min(indices) < 320 or max(indices) >= 360:
        raise ValueError("indices must select BREC CFI pairs in [320, 360)")
    return tuple(sorted(indices))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spawn-side-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--brec-path", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--indices", default="333")
    parser.add_argument("--preflight-all", action="store_true")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="run the gated round-bounded positive scan instead of cheap preflight only",
    )
    parser.add_argument("--round-limit", type=int, default=4)
    parser.add_argument("--max-product-terms", type=int, default=DEFAULT_PRODUCT_TERM_CAP)
    parser.add_argument("--max-ipc-disk-mb", type=int, default=DEFAULT_IPC_DISK_CAP // (1024**2))
    parser.add_argument(
        "--fingerprint-key-mode",
        choices=("legacy", "compressed"),
        default="legacy",
        help=(
            "legacy preserves source-bound traces; compressed incrementally hashes to "
            "a lower-memory deterministic positive-only coarsening"
        ),
    )
    parser.add_argument(
        "--execution-mode",
        choices=("simultaneous", "sequential-rebuild", "spawned-rebuild"),
        default="simultaneous",
        help="retain both side models or deterministically rebuild one side at a time",
    )
    parser.add_argument(
        "--spawned-fingerprint-profile",
        choices=("two-prime", "prime1-one-word"),
        default="two-prime",
        help="use the source-bound two-prime screen or a coarser prime-one screen",
    )
    parser.add_argument(
        "--spawned-initialize-workers",
        type=int,
        choices=(1, 2),
        default=1,
        help=(
            "compile the two independent graph sides sequentially or concurrently; "
            "refinement and joint interning remain deterministic"
        ),
    )
    parser.add_argument(
        "--product-workers",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help=(
            "run independent exact character-block products with bounded threads; "
            "every worker's modular-GEMM scratch is charged by the launch gate"
        ),
    )
    parser.add_argument(
        "--max-working-set-mb",
        "--max-packed-payload-mb",
        "--max-estimated-working-set-mb",
        dest="max_packed_payload_mb",
        type=int,
        default=768,
        help="hard evaluator estimate cap; preflight output remains packed-payload sizing",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument(
        "--simultaneous-control-dir",
        type=Path,
        help="production output directory containing compressed simultaneous controls",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse only content-valid pair artifacts with identical dataset/source/config hashes",
    )
    parser.add_argument(
        "--require-reference-parity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fail if an available streamed reference trace is not identical",
    )
    parser.add_argument(
        "--require-simultaneous-control-parity",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="require sequential compressed colors/histograms to match a control artifact",
    )
    args = parser.parse_args()
    if args.spawn_side_worker is not None:
        _run_spawned_side_worker(args.spawn_side_worker.resolve())
        return
    if (
        args.max_packed_payload_mb < 1
        or args.max_ipc_disk_mb < 1
        or args.round_limit < 0
        or args.max_product_terms < 1
    ):
        parser.error("memory/work caps must be positive and round-limit nonnegative")
    if args.evaluate and args.preflight_all:
        parser.error("--evaluate requires explicit --indices; --preflight-all is sizing-only")
    if args.execution_mode == "spawned-rebuild" and not args.evaluate:
        parser.error("spawned-rebuild is an evaluation-only execution mode")
    if args.evaluate and args.output is not None:
        parser.error("--output is preflight-only; evaluator writes atomically under --output-dir")
    if (
        args.execution_mode in {"sequential-rebuild", "spawned-rebuild"}
        and args.fingerprint_key_mode != "compressed"
    ):
        parser.error("rebuild execution modes require --fingerprint-key-mode compressed")
    if args.execution_mode != "spawned-rebuild" and args.spawned_fingerprint_profile != "two-prime":
        parser.error("prime1-one-word is available only with spawned-rebuild")
    if args.execution_mode != "spawned-rebuild" and args.spawned_initialize_workers != 1:
        parser.error("parallel initialization is available only with spawned-rebuild")
    if args.require_simultaneous_control_parity and (
        args.execution_mode not in {"sequential-rebuild", "spawned-rebuild"}
        or args.simultaneous_control_dir is None
    ):
        parser.error(
            "required simultaneous-control parity needs sequential-rebuild mode and a control dir"
        )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = _entry_by_index(manifest)
    indices = tuple(range(320, 360)) if args.preflight_all else _parse_indices(args.indices)
    if args.evaluate and args.simultaneous_control_dir is not None:
        for index in indices:
            output_pair = (args.output_dir / "pairs" / f"pair_{index:06d}.json").resolve()
            control_pair = (
                args.simultaneous_control_dir / "pairs" / f"pair_{index:06d}.json"
            ).resolve()
            if output_pair == control_pair:
                parser.error(
                    "--simultaneous-control-dir and --output-dir resolve to the same pair path"
                )
    spawned = args.execution_mode == "spawned-rebuild"
    dataset = None if spawned else load_brec_artifact(args.brec_path)
    cap = args.max_packed_payload_mb * 1024 * 1024
    ipc_disk_cap = args.max_ipc_disk_mb * 1024 * 1024
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)

    if args.evaluate:
        sequential = args.execution_mode == "sequential-rebuild"
        pair_schema = (
            (
                SPAWNED_PAIR_SCHEMA
                if args.spawned_fingerprint_profile == "two-prime"
                else SPAWNED_PRIME1_PAIR_SCHEMA
            )
            if spawned
            else SEQUENTIAL_PAIR_SCHEMA
            if sequential
            else PAIR_SCHEMA
        )
        report_schema = (
            (
                SPAWNED_REPORT_SCHEMA
                if args.spawned_fingerprint_profile == "two-prime"
                else SPAWNED_PRIME1_REPORT_SCHEMA
            )
            if spawned
            else SEQUENTIAL_REPORT_SCHEMA
            if sequential
            else REPORT_SCHEMA
        )
        config = evaluation_config(
            manifest=manifest,
            source=source,
            round_limit=args.round_limit,
            working_set_cap_bytes=cap,
            product_term_cap=args.max_product_terms,
            ipc_disk_cap_bytes=ipc_disk_cap,
            fingerprint_key_mode=args.fingerprint_key_mode,
            execution_mode=args.execution_mode,
            spawned_fingerprint_profile=args.spawned_fingerprint_profile,
            spawned_initialize_workers=args.spawned_initialize_workers,
            product_workers=args.product_workers,
            reference_dir=args.reference_dir,
            require_reference_parity=args.require_reference_parity,
            simultaneous_control_dir=args.simultaneous_control_dir,
            require_simultaneous_control_parity=args.require_simultaneous_control_parity,
        )
        config_sha256 = canonical_sha256(config)
        for index in indices:
            pair_path = args.output_dir / "pairs" / f"pair_{index:06d}.json"
            if args.resume and _resumable_pair_result(
                pair_path,
                index=index,
                config_sha256=config_sha256,
                expected_schema=pair_schema,
            ):
                resumed_parity = _revalidate_resumed_reference(
                    pair_path,
                    index=index,
                    fingerprint_key_mode=args.fingerprint_key_mode,
                    reference_dir=args.reference_dir,
                    require_reference_parity=args.require_reference_parity,
                )
                resumed_control = _revalidate_resumed_control(
                    pair_path,
                    index=index,
                    execution_mode=args.execution_mode,
                    control_dir=args.simultaneous_control_dir,
                    require_control_parity=args.require_simultaneous_control_parity,
                )
                _emit_progress(
                    {
                        "event": "pair_resumed",
                        "index": index,
                        "path": str(pair_path),
                        "config_sha256": config_sha256,
                        "reference_trace_identical": (
                            None if resumed_parity is None else resumed_parity["identical"]
                        ),
                        "simultaneous_control_trace_identical": (
                            None if resumed_control is None else resumed_control["identical"]
                        ),
                    }
                )
                _write_evaluation_report(
                    args.output_dir,
                    indices=indices,
                    source=source,
                    config=config,
                    config_sha256=config_sha256,
                    pair_schema=pair_schema,
                    report_schema=report_schema,
                )
                continue
            _emit_progress({"event": "preflight_started", "index": index})
            if spawned:
                pair_preflight = preflight_pair_spawned(
                    brec_path=args.brec_path,
                    manifest_path=args.manifest,
                    manifest=manifest,
                    entry=entries[index],
                    source_sha256=source["sha256"],
                    config=config,
                    config_sha256=config_sha256,
                    working_set_cap=cap,
                )
            else:
                _require(dataset is not None, "in-process dataset is unavailable")
                pair_preflight = preflight_pair(dataset, entries[index], working_set_cap=cap)
            if spawned:
                launch_gate = spawned_refinement_gate_from_preflight(
                    pair_preflight,
                    round_limit=args.round_limit,
                    working_set_cap_bytes=cap,
                    product_term_cap=args.max_product_terms,
                    ipc_disk_cap_bytes=ipc_disk_cap,
                    fingerprint_profile=args.spawned_fingerprint_profile,
                    initialize_workers=args.spawned_initialize_workers,
                    product_workers=args.product_workers,
                )
            elif sequential:
                launch_gate = sequential_refinement_gate_from_preflight(
                    pair_preflight,
                    round_limit=args.round_limit,
                    working_set_cap_bytes=cap,
                    product_term_cap=args.max_product_terms,
                    product_workers=args.product_workers,
                )
            else:
                launch_gate = refinement_gate_from_preflight(
                    pair_preflight,
                    round_limit=args.round_limit,
                    working_set_cap_bytes=cap,
                    product_term_cap=args.max_product_terms,
                    key_mode=args.fingerprint_key_mode,
                    product_workers=args.product_workers,
                )
            _emit_progress(
                {
                    "event": "preflight_completed",
                    "index": index,
                    "launch_gate": launch_gate,
                    "elapsed_seconds": pair_preflight["elapsed_seconds"],
                }
            )
            if not launch_gate["within_cap"]:
                record = _resource_limit_record(
                    index=index,
                    pair_preflight=pair_preflight,
                    launch_gate=launch_gate,
                    source=source,
                    config=config,
                    config_sha256=config_sha256,
                    schema=pair_schema,
                )
                atomic_write_json(pair_path, record)
                _emit_progress(
                    {
                        "event": "pair_resource_limited",
                        "index": index,
                        "path": str(pair_path),
                        "launch_gate": launch_gate,
                    }
                )
            else:
                if spawned:
                    record = evaluate_cycle_pair_spawned(
                        entries[index],
                        brec_path=args.brec_path,
                        manifest_path=args.manifest,
                        pair_preflight=pair_preflight,
                        launch_gate=launch_gate,
                        source=source,
                        config=config,
                        config_sha256=config_sha256,
                        simultaneous_control_dir=args.simultaneous_control_dir,
                        require_simultaneous_control_parity=(
                            args.require_simultaneous_control_parity
                        ),
                    )
                elif sequential:
                    _require(dataset is not None, "in-process dataset is unavailable")
                    record = evaluate_cycle_pair_rebuilding(
                        dataset,
                        entries[index],
                        pair_preflight=pair_preflight,
                        launch_gate=launch_gate,
                        source=source,
                        config=config,
                        config_sha256=config_sha256,
                        simultaneous_control_dir=args.simultaneous_control_dir,
                        require_simultaneous_control_parity=(
                            args.require_simultaneous_control_parity
                        ),
                    )
                else:
                    _require(dataset is not None, "in-process dataset is unavailable")
                    record = evaluate_cycle_pair(
                        dataset,
                        entries[index],
                        pair_preflight=pair_preflight,
                        launch_gate=launch_gate,
                        source=source,
                        config=config,
                        config_sha256=config_sha256,
                        reference_dir=args.reference_dir,
                        require_reference_parity=args.require_reference_parity,
                    )
                atomic_write_json(pair_path, record)
                _emit_progress(
                    {
                        "event": "pair_artifact_written",
                        "index": index,
                        "path": str(pair_path),
                    }
                )
            _write_evaluation_report(
                args.output_dir,
                indices=indices,
                source=source,
                config=config,
                config_sha256=config_sha256,
                pair_schema=pair_schema,
                report_schema=report_schema,
            )
        report = json.loads((args.output_dir / "report.json").read_text(encoding="utf-8"))
        print(json.dumps(report["summary"], sort_keys=True))
        return

    started = perf_counter()
    results = []
    _require(dataset is not None, "spawned mode is available only with --evaluate")
    for index in indices:
        result = preflight_pair(dataset, entries[index], working_set_cap=cap)
        results.append(result)
        print(
            json.dumps(
                {
                    "index": index,
                    "cycle_dimension": result["cycle_dimension"],
                    "carrier_order": result["left"]["depth_three_carrier_order"],
                    "left_Q_A": result["left"]["Q_A"],
                    "left_P_A": result["left"]["P_A"],
                    "right_Q_A": result["right"]["Q_A"],
                    "right_P_A": result["right"]["P_A"],
                    "packed_payload_within_cap": result["joint_packed_payload_within_cap"],
                    "elapsed_seconds": result["elapsed_seconds"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    payload = {
        "schema": SCHEMA,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "backbone_manifest_content_sha256": manifest["content_sha256"],
        "source": source,
        "source_sha256": source["sha256"],
        "settings": {
            "indices": list(indices),
            "depth": 3,
            "packed_payload_cap_bytes": cap,
            "uint64_fourier_block_fields": UINT64_BLOCK_FIELDS,
        },
        "results": results,
        "summary": {
            "pairs": len(results),
            "packed_payload_within_cap": sum(
                result["joint_packed_payload_within_cap"] for result in results
            ),
            "elapsed_seconds": perf_counter() - started,
        },
        "runtime": runtime_metadata(),
        "scope": (
            "Exact cycle action/orbit/stabilizer and Fourier work preflight only; "
            "no WL refinement and no Fourier block allocation. Packed payload estimates "
            "exclude array metadata, transform/product scratch, and process overhead and "
            "therefore are not peak-RSS bounds or evaluator launch authorization."
        ),
    }
    if args.output is not None:
        atomic_write_json(args.output, payload)
    else:
        print(json.dumps(payload["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
