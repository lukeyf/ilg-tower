"""Permutation orbits and streamed orbital preparation for finite simple graphs."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pynauty

from ilg_tower.graphs import IndexedGraph


class OrbitalResourceError(RuntimeError):
    """An exact orbital computation exceeds an explicit preflight cap."""


@dataclass(slots=True)
class OrbitalPlan:
    name: str
    predecessor: IndexedGraph
    adjacency: tuple[tuple[int, ...], ...]
    group_order: int
    generators: tuple[np.ndarray, ...]
    edge_generators: tuple[np.ndarray, ...]
    edge_orbit_labels: np.ndarray
    edge_orbit_sizes: tuple[int, ...]
    edge_orbit_bases: tuple[int, ...]
    stabilizer_labels: tuple[np.ndarray, ...]
    stabilizer_sizes: tuple[tuple[int, ...], ...]
    stabilizer_orders: tuple[int, ...]
    orbital_sources: np.ndarray
    orbital_targets: np.ndarray
    orbital_weights: np.ndarray
    elapsed_seconds: float

    @property
    def carrier_order(self) -> int:
        return self.predecessor.edge_count

    @property
    def orbital_count(self) -> int:
        return int(self.orbital_weights.size)

    @property
    def relation_dtype(self) -> np.dtype[Any]:
        if self.orbital_count <= np.iinfo(np.uint16).max:
            return np.dtype(np.uint16)
        if self.orbital_count <= np.iinfo(np.uint32).max:
            return np.dtype(np.uint32)
        raise OrbitalResourceError("more than 2^32-1 ordered-pair orbitals")

    @property
    def relation_entries(self) -> int:
        return self.orbital_count * self.carrier_order

    @property
    def relation_bytes(self) -> int:
        return self.relation_entries * self.relation_dtype.itemsize

    def audit(self) -> dict[str, Any]:
        return {
            "predecessor_vertices": self.predecessor.order,
            "carrier_vertices": self.carrier_order,
            "automorphism_group_order": self.group_order,
            "automorphism_generators": len(self.generators),
            "carrier_vertex_orbits": len(self.edge_orbit_sizes),
            "carrier_vertex_orbit_sizes": list(self.edge_orbit_sizes),
            "point_stabilizer_orders": list(self.stabilizer_orders),
            "point_stabilizer_target_orbit_counts": [len(sizes) for sizes in self.stabilizer_sizes],
            "ordered_pair_orbitals": self.orbital_count,
            "ordered_pair_weight_sum": int(self.orbital_weights.sum()),
            "relation_entries": self.relation_entries,
            "relation_dtype": self.relation_dtype.name,
            "relation_bytes": self.relation_bytes,
            "preflight_seconds": self.elapsed_seconds,
        }


def _adjacency(graph: IndexedGraph) -> tuple[tuple[int, ...], ...]:
    rows: list[list[int]] = [[] for _ in range(graph.order)]
    for raw_left, raw_right in graph.endpoints:
        left, right = int(raw_left), int(raw_right)
        rows[left].append(right)
        rows[right].append(left)
    return tuple(tuple(sorted(row)) for row in rows)


def _nauty_generators(
    adjacency: tuple[tuple[int, ...], ...],
    *,
    vertex_coloring: list[set[int]] | None = None,
) -> tuple[tuple[np.ndarray, ...], int]:
    result = pynauty.autgrp(
        pynauty.Graph(
            len(adjacency),
            adjacency_dict={index: list(row) for index, row in enumerate(adjacency)},
            vertex_coloring=vertex_coloring,
        )
    )
    raw_generators, size_base, size_exponent, _, _ = result
    order = int(round(size_base)) * 10 ** int(size_exponent)
    return (
        tuple(np.asarray(generator, dtype=np.int32) for generator in raw_generators),
        order,
    )


def _permutation_orbits(
    generators: tuple[np.ndarray, ...],
    degree: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    parent = np.arange(degree, dtype=np.int64)

    def find(item: int) -> int:
        while int(parent[item]) != item:
            parent[item] = parent[int(parent[item])]
            item = int(parent[item])
        return item

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for generator in generators:
        for point, image in enumerate(generator):
            union(point, int(image))
    roots = np.fromiter((find(point) for point in range(degree)), dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    sizes = tuple(map(int, np.bincount(labels).tolist()))
    return labels.astype(np.int32), sizes


def _edge_codes(graph: IndexedGraph) -> np.ndarray:
    return graph.endpoints[:, 0].astype(np.int64) * np.int64(graph.order) + graph.endpoints[
        :, 1
    ].astype(np.int64)


def _lookup_edges(
    graph: IndexedGraph,
    codes: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    smaller = np.minimum(left, right).astype(np.int64, copy=False)
    larger = np.maximum(left, right).astype(np.int64, copy=False)
    wanted = smaller * np.int64(graph.order) + larger
    positions = np.searchsorted(codes, wanted)
    valid = positions < len(codes)
    if not np.all(valid) or not np.array_equal(codes[positions], wanted):
        raise AssertionError("an automorphism sent an edge to a nonedge")
    return positions.astype(np.int32)


def _lift_generators_to_edges(
    graph: IndexedGraph,
    generators: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, ...]:
    codes = _edge_codes(graph)
    lifted: list[np.ndarray] = []
    left, right = graph.endpoints[:, 0], graph.endpoints[:, 1]
    for generator in generators:
        images = _lookup_edges(graph, codes, generator[left], generator[right])
        if len(np.unique(images)) != graph.edge_count:
            raise AssertionError("lifted edge action is not a permutation")
        lifted.append(images)
    return tuple(lifted)


def _inverse(permutation: np.ndarray) -> np.ndarray:
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(len(permutation), dtype=permutation.dtype)
    return inverse


def _canonical_transporters(plan: OrbitalPlan) -> np.ndarray:
    """Root permutations taking every carrier vertex to its orbit base."""

    predecessor = plan.predecessor
    permutation_dtype = np.uint16 if predecessor.order < 65535 else np.uint32
    sentinel = np.iinfo(permutation_dtype).max
    transporters = np.full(
        (plan.carrier_order, predecessor.order), sentinel, dtype=permutation_dtype
    )
    visited = np.zeros(plan.carrier_order, dtype=bool)
    actions: list[tuple[np.ndarray, np.ndarray]] = []
    for root_action, edge_action in zip(plan.generators, plan.edge_generators, strict=True):
        actions.append((edge_action, _inverse(root_action)))
        actions.append((_inverse(edge_action), root_action))
    identity = np.arange(predecessor.order, dtype=permutation_dtype)
    for orbit, base in enumerate(plan.edge_orbit_bases):
        transporters[base] = identity
        visited[base] = True
        queue: deque[int] = deque([base])
        reached = 0
        while queue:
            current = queue.popleft()
            reached += 1
            current_transporter = transporters[current]
            for edge_action, inverse_root_action in actions:
                image = int(edge_action[current])
                if not visited[image]:
                    transporters[image] = current_transporter[inverse_root_action]
                    visited[image] = True
                    queue.append(image)
        if reached != plan.edge_orbit_sizes[orbit]:
            raise AssertionError("transporter traversal missed an orbit point")
    if not np.all(visited):
        raise AssertionError("some carrier vertices lack transporters")
    codes = _edge_codes(predecessor)
    transformed = _lookup_edges(
        predecessor,
        codes,
        transporters[np.arange(plan.carrier_order), predecessor.endpoints[:, 0]],
        transporters[np.arange(plan.carrier_order), predecessor.endpoints[:, 1]],
    )
    expected = np.asarray(
        [plan.edge_orbit_bases[int(label)] for label in plan.edge_orbit_labels],
        dtype=np.int32,
    )
    if not np.array_equal(transformed, expected):
        raise AssertionError("a canonical transporter has the wrong image")
    return transporters


DEFAULT_DENSE_EDGE_LOOKUP_CAP_BYTES = 64 * 1024 * 1024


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


def _dense_edge_lookup_bytes(
    plan: OrbitalPlan,
    cap_bytes: int = DEFAULT_DENSE_EDGE_LOOKUP_CAP_BYTES,
) -> int:
    required = plan.predecessor.order**2 * np.dtype(np.int32).itemsize
    return required if required <= cap_bytes else 0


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
