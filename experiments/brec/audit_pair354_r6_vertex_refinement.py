#!/usr/bin/env python3
"""Exact implicit 1-WL audit of the sixth line graphs of BREC pair 354.

The sixth carriers have 1,301,929,854 vertices and are not materialized.  Put
``J=L^4(X)`` and ``K=L(J)=L^5(X)``.  Vertices of ``K`` are the edges of ``J``
and vertices of ``L(K)=L^6(X)`` are adjacent pairs of those edges.  This audit
computes ordinary vertex color refinement on ``L(K)`` exactly by:

* refining the vertices of ``K`` through their two endpoint stars in ``J``;
* aggregating edge-type multiplicities of ``K`` once per exact star type; and
* recursively reconstructing the exact color of every edge type of ``K``.

No probabilistic hashing is used to decide color equality.  Equal output is
only a 1-WL nonseparation result; a mismatch is a sound C^3 separator because
ordinary color refinement is weaker than the paper's joint pair refinement.
"""

from __future__ import annotations

import argparse
import gc
import json
import struct
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments._provenance import atomic_write_json, canonical_sha256, runtime_metadata
from experiments.brec import audit_pair354_r4_cfi_game as r4
from ilg_tower.graphs import LineGraphLimits, line_graph_once_compact

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "results/brec_pair354_r6_vertex_refinement.json"
SCHEMA = "ilg-tower-brec-pair354-r6-implicit-vertex-refinement-v1"
EXPECTED_J_ORDER = 400_110
EXPECTED_J_EDGES = 16_107_534
EXPECTED_K_EDGES = 1_301_929_854
PACK_BITS = 21
PACK_LIMIT = 1 << PACK_BITS


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _u32_bytes(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<u4").tobytes(order="C")


def _decode_u32(key: bytes) -> np.ndarray:
    return np.frombuffer(key, dtype="<u4")


@dataclass(slots=True)
class Side:
    name: str
    order: int
    left_offsets: np.ndarray
    left: np.ndarray
    right: np.ndarray
    right_order: np.ndarray
    right_offsets: np.ndarray
    colors: np.ndarray
    unique_degrees: np.ndarray


def _build_side(name: str, graph: Any) -> Side:
    predecessors = r4._tower_predecessors(r4._indexed_graph(graph))
    compact = line_graph_once_compact(
        predecessors[-1],
        limits=LineGraphLimits(max_vertices=1_000_000, max_edges=30_000_000),
        max_estimated_peak_payload_bytes=1_000_000_000,
    )
    _require(compact.order == EXPECTED_J_ORDER, "L4 order changed")
    _require(compact.edge_count == EXPECTED_J_EDGES, "L4 edge count changed")
    left_offsets = np.asarray(compact.row_offsets, dtype=np.uint64).copy()
    left_counts = np.diff(left_offsets).astype(np.int64, copy=False)
    left = np.repeat(np.arange(compact.order, dtype=np.uint32), left_counts)
    right = np.asarray(compact.upper_neighbors, dtype=np.uint32).copy()
    _require(len(left) == len(right) == EXPECTED_J_EDGES, "bad L4 endpoint stream")

    right_order64 = np.argsort(right, kind="stable")
    right_order = right_order64.astype(np.uint32)
    del right_order64
    right_counts = np.bincount(right, minlength=compact.order).astype(np.uint64)
    right_offsets = np.empty(compact.order + 1, dtype=np.uint64)
    right_offsets[0] = 0
    np.cumsum(right_counts, out=right_offsets[1:])
    degrees = left_counts.astype(np.uint64) + right_counts
    k_degrees = degrees[left] + degrees[right] - 2
    unique_degrees = np.unique(k_degrees)
    colors = np.searchsorted(unique_degrees, k_degrees).astype(np.uint32)
    _require(int(np.max(degrees)) < 1 << 16, "L4 degree no longer fits the audit")
    k_edges = sum(int(degree) * (int(degree) - 1) // 2 for degree in degrees)
    _require(k_edges == EXPECTED_K_EDGES, "L5 edge/L6 vertex count changed")
    side = Side(
        name=name,
        order=compact.order,
        left_offsets=left_offsets,
        left=left,
        right=right,
        right_order=right_order,
        right_offsets=right_offsets,
        colors=colors,
        unique_degrees=unique_degrees,
    )
    return side


def _rebind_initial_degrees(sides: tuple[Side, Side]) -> tuple[list[int], ...]:
    degrees = sorted(
        {
            int(value)
            for side in sides
            for value in side.unique_degrees
        }
    )
    lookup = {degree: color for color, degree in enumerate(degrees)}
    for side in sides:
        local = side.unique_degrees
        remap = np.asarray([lookup[int(value)] for value in local], dtype=np.uint32)
        side.colors = remap[side.colors]
        side.unique_degrees = np.empty(0, dtype=np.uint64)
    return tuple([degree] for degree in degrees)


def _vertex_histograms(
    side: Side,
    *,
    key_to_id: dict[bytes, int],
    keys: list[bytes],
) -> tuple[np.ndarray, np.ndarray]:
    """Intern every exact multiset of incident K-vertex colors in J."""

    output = np.empty(side.order, dtype=np.uint32)
    colors = side.colors
    for vertex in range(side.order):
        left_start = int(side.left_offsets[vertex])
        left_stop = int(side.left_offsets[vertex + 1])
        right_start = int(side.right_offsets[vertex])
        right_stop = int(side.right_offsets[vertex + 1])
        values = np.concatenate(
            (
                colors[left_start:left_stop],
                colors[side.right_order[right_start:right_stop]],
            )
        )
        values.sort()
        key = _u32_bytes(values)
        identifier = key_to_id.get(key)
        if identifier is None:
            identifier = len(keys)
            key_to_id[key] = identifier
            keys.append(key)
        output[vertex] = identifier
    multiplicities = np.bincount(output, minlength=len(keys)).astype(np.uint64)
    return output, multiplicities


def _pack_triples(colors: np.ndarray, left_types: np.ndarray, right_types: np.ndarray) -> np.ndarray:
    _require(int(colors.max(initial=0)) < PACK_LIMIT, "K color packing overflow")
    _require(int(left_types.max(initial=0)) < PACK_LIMIT, "star-type packing overflow")
    _require(int(right_types.max(initial=0)) < PACK_LIMIT, "star-type packing overflow")
    low = np.minimum(left_types, right_types).astype(np.uint64, copy=False)
    high = np.maximum(left_types, right_types).astype(np.uint64, copy=False)
    return (
        (colors.astype(np.uint64) << np.uint64(2 * PACK_BITS))
        | (low << np.uint64(PACK_BITS))
        | high
    )


def _unpack_triple(value: int) -> tuple[int, int, int]:
    mask = PACK_LIMIT - 1
    return value >> (2 * PACK_BITS), (value >> PACK_BITS) & mask, value & mask


def _neighbor_key(old: int, first: bytes, second: bytes) -> bytes:
    values = np.concatenate((_decode_u32(first), _decode_u32(second))).copy()
    values.sort()
    positions = np.flatnonzero(values == old)
    _require(len(positions) >= 2, "an edge color is absent from an endpoint star")
    values = np.delete(values, positions[:2])
    return struct.pack("<I", old) + _u32_bytes(values)


def _assign_refined_colors(
    side: Side,
    vertex_types: np.ndarray,
    *,
    star_keys: list[bytes],
    signature_to_id: dict[bytes, int],
    type_previous: list[int],
    type_neighbors: list[bytes],
    chunk_size: int = 2_000_000,
) -> int:
    packed = _pack_triples(side.colors, vertex_types[side.left], vertex_types[side.right])
    unique = np.unique(packed)
    mapping = np.empty(len(unique), dtype=np.uint32)
    for index, raw in enumerate(unique):
        old, first, second = _unpack_triple(int(raw))
        signature = _neighbor_key(old, star_keys[first], star_keys[second])
        identifier = signature_to_id.get(signature)
        if identifier is None:
            identifier = len(type_previous)
            signature_to_id[signature] = identifier
            type_previous.append(old)
            type_neighbors.append(signature[4:])
        mapping[index] = identifier
    new_colors = np.empty(len(packed), dtype=np.uint32)
    for start in range(0, len(packed), chunk_size):
        stop = min(start + chunk_size, len(packed))
        positions = np.searchsorted(unique, packed[start:stop])
        new_colors[start:stop] = mapping[positions]
    side.colors = new_colors
    return len(unique)


def _edge_type_counts(
    star_keys: list[bytes], multiplicities: np.ndarray
) -> dict[tuple[int, int], int]:
    output: Counter[tuple[int, int]] = Counter()
    for star_type, raw_multiplicity in enumerate(multiplicities):
        multiplicity = int(raw_multiplicity)
        if not multiplicity:
            continue
        colors, counts = np.unique(_decode_u32(star_keys[star_type]), return_counts=True)
        for position, first_raw in enumerate(colors):
            first = int(first_raw)
            first_count = int(counts[position])
            if first_count >= 2:
                output[first, first] += multiplicity * first_count * (first_count - 1) // 2
            for following in range(position + 1, len(colors)):
                second = int(colors[following])
                output[first, second] += multiplicity * first_count * int(counts[following])
    _require(sum(output.values()) == EXPECTED_K_EDGES, "edge-type counts miss L5 edges")
    return dict(output)


def _color_histogram(
    edge_counts: dict[tuple[int, int], int], edge_colors: dict[tuple[int, int], int]
) -> dict[int, int]:
    output: Counter[int] = Counter()
    for pair, count in edge_counts.items():
        output[edge_colors[pair]] += count
    _require(sum(output.values()) == EXPECTED_K_EDGES, "L6 color histogram has wrong order")
    return dict(output)


def _initial_line_colors(
    edge_pairs: set[tuple[int, int]], degree_by_type: list[list[int]]
) -> tuple[dict[tuple[int, int], int], list[tuple[Any, ...]]]:
    signatures = sorted(
        {
            degree_by_type[first][0] + degree_by_type[second][0] - 2
            for first, second in edge_pairs
        }
    )
    lookup = {signature: color for color, signature in enumerate(signatures)}
    mapping = {
        pair: lookup[degree_by_type[pair[0]][0] + degree_by_type[pair[1]][0] - 2]
        for pair in edge_pairs
    }
    return mapping, [(signature,) for signature in signatures]


def _refine_line_colors(
    edge_pairs: set[tuple[int, int]],
    *,
    previous_of_type: list[int],
    neighbors_of_type: list[bytes],
    old_edge_colors: dict[tuple[int, int], int],
) -> tuple[dict[tuple[int, int], int], list[tuple[Any, ...]]]:
    signature_to_id: dict[tuple[int, tuple[int, ...]], int] = {}
    signatures: list[tuple[Any, ...]] = []
    output: dict[tuple[int, int], int] = {}
    for pair in sorted(edge_pairs):
        first, second = pair
        old_first = previous_of_type[first]
        old_second = previous_of_type[second]
        old_pair = tuple(sorted((old_first, old_second)))
        old_color = old_edge_colors[old_pair]
        incident: list[int] = []
        for endpoint, other in ((first, old_second), (second, old_first)):
            previous = previous_of_type[endpoint]
            for neighbor_raw in _decode_u32(neighbors_of_type[endpoint]):
                neighbor = int(neighbor_raw)
                incident.append(old_edge_colors[tuple(sorted((previous, neighbor)))])
            # Exactly the current edge is removed at this endpoint.
            _require(old_edge_colors[tuple(sorted((previous, other)))] == old_color, "bad edge projection")
        incident.sort()
        removed = 0
        retained: list[int] = []
        for color in incident:
            if color == old_color and removed < 2:
                removed += 1
            else:
                retained.append(color)
        _require(removed == 2, "current line vertex is absent from endpoint incidences")
        signature = (old_color, tuple(retained))
        identifier = signature_to_id.get(signature)
        if identifier is None:
            identifier = len(signatures)
            signature_to_id[signature] = identifier
            signatures.append(signature)
        output[pair] = identifier
    return output, signatures


def audit(max_rounds: int) -> dict[str, Any]:
    started = time.monotonic()
    base = r4.decode_graph6(r4.CFI_BASE_GRAPH6[r4.PAIR_INDEX])
    even, _, _ = r4.standard_cfi_with_coordinates(base, twisted=False)
    odd, _, _ = r4.standard_cfi_with_coordinates(base, twisted=True)
    sides = (_build_side("even", even), _build_side("odd", odd))
    p_metadata: list[list[int]] = list(_rebind_initial_degrees(sides))

    rounds: list[dict[str, Any]] = []
    old_line_colors: dict[tuple[int, int], int] | None = None
    old_line_signatures: list[tuple[Any, ...]] = []
    for round_index in range(1, max_rounds + 1):
        star_key_to_id: dict[bytes, int] = {}
        star_keys: list[bytes] = []
        star_data: list[tuple[np.ndarray, np.ndarray]] = []
        for side in sides:
            star_data.append(
                _vertex_histograms(side, key_to_id=star_key_to_id, keys=star_keys)
            )

        edge_counts = [
            _edge_type_counts(star_keys, multiplicities)
            for _vertex_types, multiplicities in star_data
        ]
        edge_pairs = set(edge_counts[0]) | set(edge_counts[1])
        if round_index == 1:
            line_colors, line_signatures = _initial_line_colors(edge_pairs, p_metadata)
        else:
            _require(old_line_colors is not None, "missing preceding line colors")
            line_colors, line_signatures = _refine_line_colors(
                edge_pairs,
                previous_of_type=type_previous,
                neighbors_of_type=type_neighbors,
                old_edge_colors=old_line_colors,
            )
        histograms = [_color_histogram(counts, line_colors) for counts in edge_counts]
        p_histograms = []
        for side in sides:
            values, counts = np.unique(side.colors, return_counts=True)
            p_histograms.append(
                {int(value): int(count) for value, count in zip(values, counts, strict=True)}
            )
        line_equal = histograms[0] == histograms[1]
        p_equal = p_histograms[0] == p_histograms[1]
        rounds.append(
            {
                "round": round_index,
                "k_vertex_colors": len(p_metadata),
                "k_vertex_histograms_equal": p_equal,
                "j_star_types": len(star_keys),
                "k_edge_type_pairs": len(edge_pairs),
                "l6_vertex_colors": len(line_signatures),
                "l6_histograms_equal": line_equal,
                "l6_even_histogram_sha256": canonical_sha256(sorted(histograms[0].items())),
                "l6_odd_histogram_sha256": canonical_sha256(sorted(histograms[1].items())),
                "elapsed_seconds": time.monotonic() - started,
            }
        )
        print(json.dumps(rounds[-1], sort_keys=True), flush=True)
        if not p_equal or not line_equal:
            return {
                "schema": SCHEMA,
                "conclusion": "separable_at_r6_by_1wl",
                "rounds": rounds,
                "runtime": runtime_metadata(),
            }

        # Refine K vertex types for the next reconstruction round.
        signature_to_id: dict[bytes, int] = {}
        type_previous = []
        type_neighbors = []
        for side, (vertex_types, _multiplicities) in zip(sides, star_data, strict=True):
            _assign_refined_colors(
                side,
                vertex_types,
                star_keys=star_keys,
                signature_to_id=signature_to_id,
                type_previous=type_previous,
                type_neighbors=type_neighbors,
            )
        old_line_colors = line_colors
        old_line_signatures = line_signatures
        stable_k = len(type_previous) == len(p_metadata)
        p_metadata = [[index] for index in range(len(type_previous))]
        # Only the initial line-color constructor reads p_metadata values as
        # degrees; later rounds use the explicit projection arrays above.
        gc.collect()
        if stable_k and len(line_signatures) == len(old_line_signatures):
            # The next iteration is still executed unless max_rounds is met;
            # equal color counts alone are recorded, not used as a proof of
            # stability before checking the literal signature projection.
            pass

    return {
        "schema": SCHEMA,
        "conclusion": "no_1wl_separator_within_requested_rounds",
        "rounds": rounds,
        "runtime": runtime_metadata(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    _require(args.max_rounds >= 1, "--max-rounds must be positive")
    result = audit(args.max_rounds)
    atomic_write_json(args.output, result)
    print(json.dumps({"output": str(args.output), "conclusion": result["conclusion"]}, indent=2))


if __name__ == "__main__":
    main()
