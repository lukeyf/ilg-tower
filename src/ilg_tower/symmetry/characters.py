"""Exact spatial orbitals and real character-block plans for commuting involutions."""

from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from typing import Any

import numpy as np

TRANSFORM_ENTRY_CHUNK = 1 << 22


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
                    (
                        _word_image(generators, relative_coset, target)
                        for relative_coset in quotient_representatives
                    ),
                    dtype=np.uint32,
                    count=stop - start,
                )
            else:
                representative_targets[start:stop] = word_images[
                    quotient_representatives, target_orbit
                ]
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
