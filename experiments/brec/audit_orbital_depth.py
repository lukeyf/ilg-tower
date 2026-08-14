"""Exact automorphism-orbital 2-FWL audits for one BREC line depth.

The quotient is computational only: orbital identifiers are never used as
initial colors.  Every represented ordered pair starts with the ordinary
diagonal/edge/nonedge color, and every replacement vertex is counted with its
exact multiplicity.  Signatures from both members of a BREC pair share one
namespace.

The expensive ``orbitals x carrier vertices`` relation tables are allocated
only after both sides have been preflighted and their combined byte count has
passed an explicit cap.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pynauty

from experiments._provenance import (
    atomic_write_json,
    content_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    category_for_index,
    load_brec_artifact,
    subcategory_for_index,
    to_indexed_graph,
)
from ilg_tower.graphs import IndexedGraph, LineGraphLimits, iterated_line_graph

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-orbital-depth-v1"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_orbital_depth.py",
    "src/ilg_tower/graphs.py",
)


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


@dataclass(slots=True)
class OrbitalModel:
    plan: OrbitalPlan
    orbital_sources: np.ndarray
    orbital_weights: np.ndarray
    atomic_colors: np.ndarray
    first_relations: np.ndarray
    second_relations_by_source: tuple[np.ndarray, ...]
    build_seconds: float

    @property
    def orbital_count(self) -> int:
        return self.plan.orbital_count

    def audit(self) -> dict[str, Any]:
        return {
            **self.plan.audit(),
            "build_seconds": self.build_seconds,
            "relation_table_sha256": sha256(
                np.ascontiguousarray(self.first_relations).tobytes()
            ).hexdigest(),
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


def preflight_orbital_model(name: str, predecessor: IndexedGraph) -> OrbitalPlan:
    """Compute the orbital layout without allocating its q-by-n table."""

    started = time.perf_counter()
    adjacency = _adjacency(predecessor)
    generators, group_order = _nauty_generators(adjacency)
    edge_generators = _lift_generators_to_edges(predecessor, generators)
    edge_labels, edge_sizes = _permutation_orbits(edge_generators, predecessor.edge_count)
    bases = tuple(int(np.flatnonzero(edge_labels == orbit)[0]) for orbit in range(len(edge_sizes)))

    all_vertices = set(range(predecessor.order))
    stabilizer_labels: list[np.ndarray] = []
    stabilizer_sizes: list[tuple[int, ...]] = []
    stabilizer_orders: list[int] = []
    orbital_sources: list[int] = []
    orbital_targets: list[int] = []
    orbital_weights: list[int] = []
    for source_orbit, base in enumerate(bases):
        endpoints = set(map(int, predecessor.endpoints[base]))
        stabilizer_generators, stabilizer_order = _nauty_generators(
            adjacency,
            vertex_coloring=[endpoints, all_vertices - endpoints],
        )
        if stabilizer_order * edge_sizes[source_orbit] != group_order:
            raise AssertionError("orbit-stabilizer identity failed")
        lifted_stabilizer = _lift_generators_to_edges(predecessor, stabilizer_generators)
        labels, sizes = _permutation_orbits(lifted_stabilizer, predecessor.edge_count)
        stabilizer_labels.append(labels)
        stabilizer_sizes.append(sizes)
        stabilizer_orders.append(stabilizer_order)
        for target_orbit, target_size in enumerate(sizes):
            orbital_sources.append(source_orbit)
            orbital_targets.append(int(np.flatnonzero(labels == target_orbit)[0]))
            orbital_weights.append(edge_sizes[source_orbit] * target_size)

    weights = np.asarray(orbital_weights, dtype=np.int64)
    if int(weights.sum()) != predecessor.edge_count**2:
        raise AssertionError("orbital weights do not cover all ordered pairs")
    return OrbitalPlan(
        name=name,
        predecessor=predecessor,
        adjacency=adjacency,
        group_order=group_order,
        generators=generators,
        edge_generators=edge_generators,
        edge_orbit_labels=edge_labels,
        edge_orbit_sizes=edge_sizes,
        edge_orbit_bases=bases,
        stabilizer_labels=tuple(stabilizer_labels),
        stabilizer_sizes=tuple(stabilizer_sizes),
        stabilizer_orders=tuple(stabilizer_orders),
        orbital_sources=np.asarray(orbital_sources, dtype=np.int32),
        orbital_targets=np.asarray(orbital_targets, dtype=np.int32),
        orbital_weights=weights,
        elapsed_seconds=time.perf_counter() - started,
    )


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


def build_orbital_model(plan: OrbitalPlan) -> OrbitalModel:
    """Materialize exact replacement-relation rows after external preflight."""

    started = time.perf_counter()
    dtype = plan.relation_dtype
    offsets: list[int] = []
    second_relations: list[np.ndarray] = []
    offset = 0
    for labels, sizes in zip(plan.stabilizer_labels, plan.stabilizer_sizes, strict=True):
        offsets.append(offset)
        second_relations.append((offset + labels).astype(dtype))
        offset += len(sizes)
    if offset != plan.orbital_count:
        raise AssertionError("orbital offset mismatch")

    transporters = _canonical_transporters(plan)
    first_relations = np.empty((plan.orbital_count, plan.carrier_order), dtype=dtype)
    atomic_colors = np.empty(plan.orbital_count, dtype=np.uint32)
    source_masks = tuple(
        plan.edge_orbit_labels == source for source in range(len(plan.edge_orbit_sizes))
    )
    codes = _edge_codes(plan.predecessor)
    for orbital, (source, target) in enumerate(
        zip(plan.orbital_sources, plan.orbital_targets, strict=True)
    ):
        target_left, target_right = map(int, plan.predecessor.endpoints[target])
        transformed_targets = _lookup_edges(
            plan.predecessor,
            codes,
            transporters[:, target_left],
            transporters[:, target_right],
        )
        row = first_relations[orbital]
        for transformed_source, mask in enumerate(source_masks):
            row[mask] = second_relations[transformed_source][transformed_targets[mask]]

        base = plan.edge_orbit_bases[int(source)]
        base_endpoints = set(map(int, plan.predecessor.endpoints[base]))
        target_endpoints = set(map(int, plan.predecessor.endpoints[target]))
        atomic_colors[orbital] = (
            0 if base == target else 1 if base_endpoints & target_endpoints else 2
        )
        if int(second_relations[int(source)][target]) != orbital:
            raise AssertionError("orbital enumeration mismatch")

    for row in first_relations:
        if np.any(plan.orbital_sources[row] != plan.edge_orbit_labels):
            raise AssertionError("relation row has an invalid source orbit")
    return OrbitalModel(
        plan=plan,
        orbital_sources=plan.orbital_sources,
        orbital_weights=plan.orbital_weights,
        atomic_colors=atomic_colors,
        first_relations=first_relations,
        second_relations_by_source=tuple(second_relations),
        build_seconds=time.perf_counter() - started,
    )


def _weighted_histogram(colors: np.ndarray, weights: np.ndarray, color_count: int) -> np.ndarray:
    histogram = np.zeros(color_count, dtype=np.int64)
    np.add.at(histogram, colors, weights)
    return histogram


def _histogram_record(histogram: np.ndarray) -> dict[str, Any]:
    return {
        "nonzero_colors": int(np.count_nonzero(histogram)),
        "ordered_pairs": int(histogram.sum()),
        "sha256": sha256(np.ascontiguousarray(histogram).tobytes()).hexdigest(),
    }


def exact_joint_refinement(
    left: OrbitalModel,
    right: OrbitalModel,
    *,
    round_limit: int | None = None,
) -> dict[str, Any]:
    """Run exact 2-FWL in one joint color namespace on orbital representatives."""

    models = (left, right)
    colors = [left.atomic_colors.copy(), right.atomic_colors.copy()]
    color_count = 3
    trace: list[dict[str, Any]] = []
    started = time.perf_counter()
    maximum_rounds = 10_000 if round_limit is None else round_limit
    for round_index in range(maximum_rounds + 1):
        histograms = [
            _weighted_histogram(model_colors, model.orbital_weights, color_count)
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
                "stable": False,
                "first_separating_round": round_index,
                "stop_reason": "distinguished",
                "elapsed_seconds": time.perf_counter() - started,
                "trace": trace,
            }
        if round_limit is not None and round_index == round_limit:
            return {
                "distinguished": None,
                "stable": False,
                "first_separating_round": None,
                "stop_reason": "round_limit",
                "elapsed_seconds": time.perf_counter() - started,
                "trace": trace,
            }

        # Bytes are used as collision-free compact keys.  Sorting the union of
        # keys makes color IDs deterministic and, critically, joint across sides.
        signature_arrays: list[list[bytes]] = []
        all_signatures: set[bytes] = set()
        for model, model_colors in zip(models, colors, strict=True):
            signatures: list[bytes] = []
            for orbital in range(model.orbital_count):
                source = int(model.orbital_sources[orbital])
                first = model_colors[model.first_relations[orbital]]
                second = model_colors[model.second_relations_by_source[source]]
                codes = first.astype(np.uint64) * np.uint64(color_count) + second.astype(np.uint64)
                values, counts = np.unique(codes, return_counts=True)
                header = np.asarray([model_colors[orbital], len(values)], dtype=np.uint64)
                pairs = np.column_stack((values.astype(np.uint64), counts.astype(np.uint64)))
                signature = header.tobytes() + pairs.tobytes()
                signatures.append(signature)
                all_signatures.add(signature)
            signature_arrays.append(signatures)
        ordered = sorted(all_signatures)
        interner = {signature: color for color, signature in enumerate(ordered)}
        next_colors = [
            np.fromiter(
                (interner[signature] for signature in signatures),
                dtype=np.uint32,
                count=len(signatures),
            )
            for signatures in signature_arrays
        ]
        next_color_count = len(ordered)
        if next_color_count == color_count:
            return {
                "distinguished": False,
                "stable": True,
                "first_separating_round": None,
                "stop_reason": "stable",
                "elapsed_seconds": time.perf_counter() - started,
                "trace": trace,
            }
        colors, color_count = next_colors, next_color_count
    raise AssertionError("unreachable")


def _root_digest(graph: IndexedGraph) -> dict[str, Any]:
    return {
        "vertices": graph.order,
        "edges": graph.edge_count,
        "endpoints_sha256": sha256(graph.endpoints.tobytes()).hexdigest(),
    }


def _predecessor(root: IndexedGraph, depth: int, max_edges: int) -> IndexedGraph:
    if depth < 1:
        raise ValueError("the line-orbital engine requires --depth >= 1")
    levels = iterated_line_graph(
        root,
        depth - 1,
        limits=LineGraphLimits(max_vertices=250_000, max_edges=max_edges),
    )
    return levels[-1].graph


def _result_path(output_dir: Path, depth: int, index: int) -> Path:
    return output_dir / f"r{depth}" / "pairs" / f"pair_{index:06d}.json"


def _array_bytes(value: np.ndarray | tuple[np.ndarray, ...]) -> int:
    if isinstance(value, tuple):
        return sum(int(item.nbytes) for item in value)
    return int(value.nbytes)


def _plan_resident_bytes(plan: OrbitalPlan) -> int:
    """Count retained NumPy payloads after pynauty preflight returns."""

    return sum(
        (
            int(plan.predecessor.endpoints.nbytes),
            _array_bytes(plan.generators),
            _array_bytes(plan.edge_generators),
            int(plan.edge_orbit_labels.nbytes),
            _array_bytes(plan.stabilizer_labels),
            int(plan.orbital_sources.nbytes),
            int(plan.orbital_targets.nbytes),
            int(plan.orbital_weights.nbytes),
        )
    )


def _build_workspace_bytes(plan: OrbitalPlan) -> int:
    permutation_bytes = 2 if plan.predecessor.order < 65535 else 4
    transporters = plan.carrier_order * plan.predecessor.order * permutation_bytes
    source_masks = len(plan.edge_orbit_sizes) * plan.carrier_order
    second_relations = (
        len(plan.edge_orbit_sizes) * plan.carrier_order * plan.relation_dtype.itemsize
    )
    # transformed targets, search keys, positions, and message-code temporaries
    row_temporaries = 48 * plan.carrier_order
    return transporters + source_masks + second_relations + row_temporaries


def _peak_memory_estimate(left: OrbitalPlan, right: OrbitalPlan) -> dict[str, int]:
    """Return a conservative Python/NumPy peak bound used as a hard gate.

    Exact signature keys can in the worst case retain one (code,count) pair
    per replacement vertex.  Charging 48 bytes per relation-table entry covers
    the 16-byte numeric payload plus Python bytes/dict/list overhead with a
    deliberately generous margin for these BREC-scale runs.
    """

    plans = (left, right)
    relation_bytes = sum(plan.relation_bytes for plan in plans)
    relation_entries = sum(plan.relation_entries for plan in plans)
    resident_plan_bytes = sum(_plan_resident_bytes(plan) for plan in plans)
    build_workspace_bytes = max(_build_workspace_bytes(plan) for plan in plans)
    signature_bytes = 48 * relation_entries + 192 * sum(plan.orbital_count for plan in plans)
    estimated_peak_bytes = (
        relation_bytes + resident_plan_bytes + max(build_workspace_bytes, signature_bytes)
    )
    return {
        "relation_entries": relation_entries,
        "relation_bytes": relation_bytes,
        "resident_plan_bytes": resident_plan_bytes,
        "build_workspace_bytes": build_workspace_bytes,
        "signature_workspace_upper_bytes": signature_bytes,
        "estimated_peak_bytes": estimated_peak_bytes,
    }


def _evaluate(
    dataset: Any,
    index: int,
    *,
    depth: int,
    max_relation_bytes: int,
    max_relation_entries: int,
    max_estimated_peak_bytes: int,
    max_tower_edges: int,
    preflight_only: bool,
    round_limit: int | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    left_root = to_indexed_graph(dataset[index, 0])
    right_root = to_indexed_graph(dataset[index, 1])
    base = {
        "index": index,
        "category": category_for_index(index),
        "subcategory": subcategory_for_index(index),
        "depth": depth,
        "left_root": _root_digest(left_root),
        "right_root": _root_digest(right_root),
    }
    try:
        left_predecessor = _predecessor(left_root, depth, max_tower_edges)
        right_predecessor = _predecessor(right_root, depth, max_tower_edges)
        left_plan = preflight_orbital_model("left", left_predecessor)
        right_plan = preflight_orbital_model("right", right_predecessor)
        preflights = {"left": left_plan.audit(), "right": right_plan.audit()}
        memory = _peak_memory_estimate(left_plan, right_plan)
        total_entries = memory["relation_entries"]
        total_bytes = memory["relation_bytes"]
        limits = {
            "max_relation_entries": max_relation_entries,
            "max_relation_bytes": max_relation_bytes,
            "max_estimated_peak_bytes": max_estimated_peak_bytes,
            "predicted_relation_entries": total_entries,
            "predicted_relation_bytes": total_bytes,
            "memory_estimate": memory,
        }
        if preflight_only:
            return {
                **base,
                "status": "preflight",
                "distinguished": None,
                "preflights": preflights,
                "limits": limits,
                "elapsed_seconds": time.perf_counter() - started,
                "runtime": runtime_metadata(),
            }
        if total_entries > max_relation_entries:
            raise OrbitalResourceError(
                f"combined relation tables need {total_entries:,} entries, "
                f"above cap {max_relation_entries:,}"
            )
        if total_bytes > max_relation_bytes:
            raise OrbitalResourceError(
                f"combined relation tables need {total_bytes:,} bytes, "
                f"above cap {max_relation_bytes:,}"
            )
        if memory["estimated_peak_bytes"] > max_estimated_peak_bytes:
            raise OrbitalResourceError(
                "conservative whole-run peak estimate needs "
                f"{memory['estimated_peak_bytes']:,} bytes, above cap "
                f"{max_estimated_peak_bytes:,}"
            )
        left_model = build_orbital_model(left_plan)
        right_model = build_orbital_model(right_plan)
        comparison = exact_joint_refinement(left_model, right_model, round_limit=round_limit)
        return {
            **base,
            "status": "ok" if comparison["distinguished"] is not None else "round_limit",
            "distinguished": comparison["distinguished"],
            "preflights": preflights,
            "models": {"left": left_model.audit(), "right": right_model.audit()},
            "limits": limits,
            "comparison": comparison,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
        }
    except OrbitalResourceError as exc:
        return {
            **base,
            "status": "resource_limit",
            "distinguished": None,
            "error": str(exc),
            "preflights": locals().get("preflights"),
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brec-path", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("results/brec_orbital_exact"))
    parser.add_argument("--indices", default="333")
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--round-limit", type=int)
    parser.add_argument("--max-relation-mb", type=int, default=256)
    parser.add_argument("--max-relation-entries", type=int, default=100_000_000)
    parser.add_argument("--max-estimated-peak-mb", type=int, default=768)
    parser.add_argument("--max-tower-edges", type=int, default=2_000_000)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    if (
        args.depth < 1
        or args.max_relation_mb < 1
        or args.max_relation_entries < 1
        or args.max_estimated_peak_mb < 1
    ):
        parser.error("depth and resource caps must be positive")
    if args.round_limit is not None and args.round_limit < 0:
        parser.error("--round-limit must be nonnegative")

    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    settings = {
        "depth": args.depth,
        "preflight_only": args.preflight_only,
        "round_limit": args.round_limit,
        "max_relation_bytes": args.max_relation_mb * 1024 * 1024,
        "max_relation_entries": args.max_relation_entries,
        "max_estimated_peak_bytes": args.max_estimated_peak_mb * 1024 * 1024,
        "max_tower_edges": args.max_tower_edges,
    }
    dataset = load_brec_artifact(args.brec_path)
    summaries: list[dict[str, Any]] = []
    for index in _parse_indices(args.indices):
        path = _result_path(args.output_dir, args.depth, index)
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
            max_relation_bytes=settings["max_relation_bytes"],
            max_relation_entries=args.max_relation_entries,
            max_estimated_peak_bytes=settings["max_estimated_peak_bytes"],
            max_tower_edges=args.max_tower_edges,
            preflight_only=args.preflight_only,
            round_limit=args.round_limit,
        )
        atomic_write_json(
            path,
            {
                "schema": SCHEMA,
                "dataset_sha256": BREC_ARTIFACT_SHA256,
                "source": source,
                "source_sha256": source["sha256"],
                "settings": settings,
                "result": result,
                "exactness": {
                    "claim": "exact ordered-pair 2-FWL on L^depth(G)",
                    "quotient_domain": "automorphism ordered-pair orbitals only",
                    "initial_colors": "ordinary diagonal/edge/nonedge; never orbital IDs",
                    "messages": "all replacement vertices counted exactly",
                    "namespace": "one deterministic joint signature namespace across both graphs",
                    "hashes": "reporting/provenance only; never equality decisions",
                },
            },
        )
        summaries.append(result)
        print(
            json.dumps(
                {
                    "index": index,
                    "depth": args.depth,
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
