"""Certify that BREC pair 354 remains paper-3-WL equivalent at line depth four.

The certificate is a complete bijective three-pebble-game certificate, not a
finite-round color screen.  The repository's joint pair/2-FWL process is the
C^3 process characterized by that game.  Its graph-level equivalence to the
separate-coordinate triple-state presentation called 3-WL is an arity shift,
not an additional counting-logic variable; the local Lean arity-shift theorem
is included in the source binding below.

The decisive compression is that an ``L^4`` history constrains a nonempty set
``M`` of base gadgets which is either a singleton or one base edge.  With two
histories left on the board, deleting their two supports leaves a connected
base graph on at least three vertices.  A one-defect CFI gauge can therefore
move its defect away from the support of any incoming history while agreeing
on both surviving histories.  Choosing one such gauge for every incoming
support class gives the bijection before Spoiler chooses a vertex.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, deque
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path
from typing import Any

import networkx as nx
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
    standard_cfi_with_coordinates,
)
from ilg_tower.graphs import IndexedGraph, LineGraphLimits, line_graph_once

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
DEPTH = 4
SCHEMA = "ilg-tower-brec-pair354-r4-cfi-three-pebble-certificate-v3"
DEFAULT_BACKBONE_MANIFEST = REPO_ROOT / "results/brec_cfi_backbone_manifest.json"
DEFAULT_OUTPUT = REPO_ROOT / "results/brec_pair354_r4_cfi_game_certificate.json"
FORMAL_PROOF = REPO_ROOT / "docs/PAIR354_R4_CFI_GAME_CERTIFICATE.md"
SOURCE_PATHS = (
    "docs/PAIR354_R4_CFI_GAME_CERTIFICATE.md",
    "experiments/_provenance.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_pair354_r4_cfi_game.py",
    "lean/ILGProof/PairRefinement/ArityShift.lean",
    "src/ilg_tower/graphs.py",
)

EXPECTED_BASE_EDGES = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (2, 4),
    (2, 5),
    (2, 6),
    (3, 4),
    (3, 5),
    (3, 6),
    (4, 5),
    (4, 6),
    (5, 6),
)
EXPECTED_PREDECESSOR_DIMENSIONS = (
    (136, 378),
    (378, 1_974),
    (1_974, 19_926),
    (19_926, 400_110),
)
EXPECTED_L4_SIZE = 16_107_534
EXPECTED_SUPPORT_COUNTS = {
    (0,): 342,
    (1,): 7_488,
    (2,): 7_488,
    (3,): 7_488,
    (4,): 113_880,
    (5,): 113_880,
    (6,): 113_880,
    (0, 1): 240,
    (0, 2): 240,
    (0, 3): 240,
    (1, 4): 2_048,
    (1, 5): 2_048,
    (1, 6): 2_048,
    (2, 4): 2_048,
    (2, 5): 2_048,
    (2, 6): 2_048,
    (3, 4): 2_048,
    (3, 5): 2_048,
    (3, 6): 2_048,
    (4, 5): 5_504,
    (4, 6): 5_504,
    (5, 6): 5_504,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _vertices(mask: int, *, order: int = 7) -> tuple[int, ...]:
    return tuple(vertex for vertex in range(order) if mask & (1 << vertex))


def _mask(vertices: tuple[int, ...] | list[int] | set[int]) -> int:
    output = 0
    for vertex in vertices:
        output |= 1 << vertex
    return output


def _array_sha256(array: np.ndarray) -> str:
    normalized = np.ascontiguousarray(array, dtype="<i8")
    return sha256(normalized.tobytes(order="C")).hexdigest()


def _indexed_graph(graph: nx.Graph) -> IndexedGraph:
    _require(set(graph) == set(range(len(graph))), "CFI labels are not canonical integers")
    endpoints = np.asarray(
        sorted(tuple(sorted((int(left), int(right)))) for left, right in graph.edges()),
        dtype=np.int64,
    )
    return IndexedGraph(len(graph), endpoints)


def _tower_predecessors(root: IndexedGraph) -> tuple[IndexedGraph, ...]:
    """Return the root through L3; each endpoint table is the next carrier."""

    limits = LineGraphLimits(max_vertices=1_000_000, max_edges=30_000_000)
    output = [root]
    current = root
    for _ in range(DEPTH - 1):
        current = line_graph_once(current, limits=limits)
        output.append(current)
    dimensions = tuple((graph.order, graph.edge_count) for graph in output)
    _require(
        dimensions == EXPECTED_PREDECESSOR_DIMENSIONS,
        "pair354 predecessor dimensions changed",
    )
    l4_size = sum(int(degree) * (int(degree) - 1) // 2 for degree in output[-1].degrees)
    _require(l4_size == EXPECTED_L4_SIZE, "pair354 L4 edge count changed")
    return tuple(output)


def _incidence_coordinates(
    base: nx.Graph,
    base_edges: tuple[tuple[int, int], ...],
) -> dict[tuple[int, int], int]:
    coordinates: dict[tuple[int, int], int] = {}
    for vertex in sorted(base):
        for edge_index, edge in enumerate(base_edges):
            if vertex in edge:
                coordinates[vertex, edge_index] = len(coordinates)
    _require(len(coordinates) == 2 * len(base_edges), "base incidence count changed")
    _require(len(coordinates) <= 32, "incidence masks no longer fit uint32")
    return coordinates


def _root_support_arrays(
    records: list[dict[str, Any]],
    base: nx.Graph,
    base_edges: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray]:
    incidences = _incidence_coordinates(base, base_edges)
    middle_support = np.zeros(len(records), dtype=np.uint8)
    fixed_incidences = np.zeros(len(records), dtype=np.uint32)
    for index, record in enumerate(records):
        vertex = int(record["base_vertex"])
        if record["kind"] == "middle":
            middle_support[index] = np.uint8(1 << vertex)
            for edge_index, edge in enumerate(base_edges):
                if vertex in edge:
                    fixed_incidences[index] |= np.uint32(1 << incidences[vertex, edge_index])
        else:
            _require(record["kind"] == "port", "unknown CFI coordinate kind")
            edge_index = int(record["base_edge_index"])
            fixed_incidences[index] = np.uint32(1 << incidences[vertex, edge_index])
    return middle_support, fixed_incidences


def _propagate_unions(
    seed: np.ndarray,
    predecessors: tuple[IndexedGraph, ...],
) -> tuple[np.ndarray, ...]:
    levels: list[np.ndarray] = []
    current = seed
    for predecessor in predecessors:
        endpoints = predecessor.endpoints
        current = current[endpoints[:, 0]] | current[endpoints[:, 1]]
        levels.append(current)
    return tuple(levels)


def _star_edge_mask(
    vertex_mask: int,
    base_edges: tuple[tuple[int, int], ...],
) -> int:
    output = 0
    for edge_index, (left, right) in enumerate(base_edges):
        if vertex_mask & ((1 << left) | (1 << right)):
            output |= 1 << edge_index
    return output


def _fixed_edge_masks(
    incidence_masks: np.ndarray,
    base: nx.Graph,
    base_edges: tuple[tuple[int, int], ...],
) -> np.ndarray:
    incidences = _incidence_coordinates(base, base_edges)
    output = np.zeros(len(incidence_masks), dtype=np.uint16)
    for edge_index, (left, right) in enumerate(base_edges):
        used = (
            ((incidence_masks >> incidences[left, edge_index]) & 1)
            | ((incidence_masks >> incidences[right, edge_index]) & 1)
        ).astype(np.uint16)
        output |= used << np.uint16(edge_index)
    return output


def _support_record(
    support: np.ndarray,
    fixed_incidences: np.ndarray,
    *,
    base: nx.Graph,
    base_edges: tuple[tuple[int, int], ...],
) -> dict[str, Any]:
    support_values, counts = np.unique(support, return_counts=True)
    observed = {
        _vertices(int(value)): int(count)
        for value, count in zip(support_values, counts, strict=True)
    }
    _require(observed == EXPECTED_SUPPORT_COUNTS, "L4 support catalogue changed")
    expected_masks = {_mask(vertices) for vertices in EXPECTED_SUPPORT_COUNTS}
    actual_masks = set(map(int, support_values))
    _require(actual_masks == expected_masks, "L4 supports are not all singletons/base edges")
    for value in actual_masks:
        vertices = _vertices(value)
        _require(len(vertices) in (1, 2), "an L4 middle support has invalid order")
        if len(vertices) == 2:
            _require(base.has_edge(*vertices), "a two-gadget L4 support is not a base edge")

    fixed_edges = _fixed_edge_masks(fixed_incidences, base, base_edges)
    star_lookup = np.asarray(
        [_star_edge_mask(mask, base_edges) for mask in range(1 << len(base))],
        dtype=np.uint16,
    )
    _require(
        np.array_equal(fixed_edges, star_lookup[support]),
        "an L4 history fixes an edge outside, or misses an edge inside, its support stars",
    )
    return {
        "history_count": int(len(support)),
        "support_classes": [
            {
                "mask": int(value),
                "vertices": list(_vertices(int(value))),
                "histories": int(count),
                "fixed_base_edge_mask": int(_star_edge_mask(int(value), base_edges)),
            }
            for value, count in zip(support_values, counts, strict=True)
        ],
        "support_histogram_sha256": canonical_sha256(
            [[int(value), int(count)] for value, count in zip(support_values, counts, strict=True)]
        ),
        "support_array_sha256": _array_sha256(support),
        "fixed_incidence_array_sha256": _array_sha256(fixed_incidences),
        "fixed_edge_array_sha256": _array_sha256(fixed_edges),
    }


def _coordinate_key(record: dict[str, Any]) -> tuple[Any, ...]:
    if record["kind"] == "port":
        return (
            "port",
            int(record["base_vertex"]),
            int(record["base_edge_index"]),
            int(record["bit"]),
        )
    _require(record["kind"] == "middle", "unknown CFI coordinate kind")
    return (
        "middle",
        int(record["base_vertex"]),
        tuple(map(int, record["even_subset_edge_indices"])),
    )


def _lex_shortest_path(graph: nx.Graph, source: int, target: int) -> tuple[int, ...]:
    if source == target:
        return (source,)
    parent = {source: -1}
    queue = deque([source])
    while queue:
        current = queue.popleft()
        for neighbor in sorted(graph[current]):
            if neighbor in parent:
                continue
            parent[neighbor] = current
            if neighbor == target:
                path = [target]
                while path[-1] != source:
                    path.append(parent[path[-1]])
                return tuple(reversed(path))
            queue.append(neighbor)
    raise AssertionError("residual base graph is disconnected")


def _path_edge_mask(
    path: tuple[int, ...],
    base_edges: tuple[tuple[int, int], ...],
) -> int:
    edge_to_index = {edge: index for index, edge in enumerate(base_edges)}
    output = 0
    for left, right in pairwise(path):
        edge = tuple(sorted((left, right)))
        _require(edge in edge_to_index, "strategy path uses a base nonedge")
        output |= 1 << edge_to_index[edge]
    return output


def _path_boundary(
    edge_mask: int,
    base_edges: tuple[tuple[int, int], ...],
) -> int:
    output = 0
    for edge_index, (left, right) in enumerate(base_edges):
        if edge_mask & (1 << edge_index):
            output ^= (1 << left) | (1 << right)
    return output


def _defect_assignment(
    defect: int,
    *,
    base: nx.Graph,
    base_edges: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """Return incidence flips from even to odd with the declared sole defect."""

    assignment = np.zeros((len(base), len(base_edges)), dtype=np.uint8)
    twist_index = len(base_edges) - 1
    twist_left, twist_right = base_edges[twist_index]
    assignment[twist_right, twist_index] = 1
    path = _lex_shortest_path(base, twist_right, defect)
    for left, right in pairwise(path):
        edge_index = base_edges.index(tuple(sorted((left, right))))
        assignment[left, edge_index] ^= 1
        assignment[right, edge_index] ^= 1

    parity = []
    for vertex in sorted(base):
        parity.append(
            sum(
                int(assignment[vertex, edge_index])
                for edge_index, edge in enumerate(base_edges)
                if vertex in edge
            )
            % 2
        )
    _require(parity == [int(vertex == defect) for vertex in base], "wrong gauge defect")
    for edge_index, (left, right) in enumerate(base_edges):
        expected = int(edge_index == twist_index)
        _require(
            int(assignment[left, edge_index] ^ assignment[right, edge_index]) == expected,
            "gauge violates a cross-edge equation",
        )
    return assignment


def _root_partial_map(
    source_records: list[dict[str, Any]],
    target_records: list[dict[str, Any]],
    assignment: np.ndarray,
    defect: int,
    base_edges: tuple[tuple[int, int], ...],
) -> np.ndarray:
    target_lookup = {_coordinate_key(record): index for index, record in enumerate(target_records)}
    mapping = np.full(len(source_records), -1, dtype=np.int64)
    for index, record in enumerate(source_records):
        vertex = int(record["base_vertex"])
        if record["kind"] == "port":
            edge_index = int(record["base_edge_index"])
            key = (
                "port",
                vertex,
                edge_index,
                int(record["bit"]) ^ int(assignment[vertex, edge_index]),
            )
            mapping[index] = target_lookup[key]
        elif vertex != defect:
            subset = set(map(int, record["even_subset_edge_indices"]))
            subset ^= {
                edge_index
                for edge_index, edge in enumerate(base_edges)
                if vertex in edge and assignment[vertex, edge_index]
            }
            key = ("middle", vertex, tuple(sorted(subset)))
            mapping[index] = target_lookup[key]
    return mapping


def _verify_induced_partial_isomorphism(
    source: IndexedGraph,
    target: IndexedGraph,
    mapping: np.ndarray,
) -> None:
    domain = mapping >= 0
    image = mapping[domain]
    _require(len(np.unique(image)) == len(image), "root partial gauge is not injective")
    image_mask = np.zeros(target.order, dtype=np.bool_)
    image_mask[image] = True

    source_edges = source.endpoints
    source_kept = domain[source_edges[:, 0]] & domain[source_edges[:, 1]]
    mapped_edges = np.sort(mapping[source_edges[source_kept]], axis=1)
    mapped_codes = np.sort(mapped_edges[:, 0] * target.order + mapped_edges[:, 1])

    target_edges = target.endpoints
    target_kept = image_mask[target_edges[:, 0]] & image_mask[target_edges[:, 1]]
    target_codes = np.sort(
        target_edges[target_kept, 0] * target.order + target_edges[target_kept, 1]
    )
    _require(
        np.array_equal(mapped_codes, target_codes),
        "root gauge is not an induced partial isomorphism",
    )


def _lift_partial_map(
    source: IndexedGraph,
    target: IndexedGraph,
    predecessor_map: np.ndarray,
) -> np.ndarray:
    endpoints = source.endpoints
    valid = (predecessor_map[endpoints[:, 0]] >= 0) & (predecessor_map[endpoints[:, 1]] >= 0)
    mapped = np.sort(predecessor_map[endpoints[valid]], axis=1)
    target_codes = target.endpoints[:, 0] * target.order + target.endpoints[:, 1]
    wanted = mapped[:, 0] * target.order + mapped[:, 1]
    positions = np.searchsorted(target_codes, wanted)
    _require(np.all(positions < len(target_codes)), "partial lift left the line carrier")
    _require(
        np.array_equal(target_codes[positions], wanted),
        "partial lift sent an edge to a nonedge",
    )
    output = np.full(len(endpoints), -1, dtype=np.int64)
    output[valid] = positions
    _require(len(np.unique(positions)) == len(positions), "partial lift is not injective")
    return output


def _gauge_lift_records(
    *,
    base: nx.Graph,
    base_edges: tuple[tuple[int, int], ...],
    even_records: list[dict[str, Any]],
    odd_records: list[dict[str, Any]],
    even_predecessors: tuple[IndexedGraph, ...],
    odd_predecessors: tuple[IndexedGraph, ...],
    even_supports: tuple[np.ndarray, ...],
    odd_supports: tuple[np.ndarray, ...],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for defect in sorted(base):
        assignment = _defect_assignment(defect, base=base, base_edges=base_edges)
        mapping = _root_partial_map(
            even_records,
            odd_records,
            assignment,
            defect,
            base_edges,
        )
        _verify_induced_partial_isomorphism(even_predecessors[0], odd_predecessors[0], mapping)
        root_digest = _array_sha256(mapping)
        level_digests: list[str] = []
        domain_orders: list[int] = []
        for depth, (source, target) in enumerate(
            zip(even_predecessors, odd_predecessors, strict=True), start=1
        ):
            mapping = _lift_partial_map(source, target, mapping)
            expected_domain = ((even_supports[depth - 1] >> defect) & 1) == 0
            expected_image = np.flatnonzero(((odd_supports[depth - 1] >> defect) & 1) == 0)
            _require(
                np.array_equal(mapping >= 0, expected_domain),
                "partial line lift domain is not exactly the defect-avoiding histories",
            )
            _require(
                np.array_equal(np.sort(mapping[mapping >= 0]), expected_image),
                "partial line lift is not onto the target defect-avoiding histories",
            )
            domain_orders.append(int(np.count_nonzero(mapping >= 0)))
            level_digests.append(_array_sha256(mapping))
        records.append(
            {
                "defect": defect,
                "incidence_assignment_sha256": _array_sha256(assignment),
                "root_partial_map_sha256": root_digest,
                "line_level_domain_orders": domain_orders,
                "line_level_partial_map_sha256": level_digests,
            }
        )
    return records


def _load_backbone_binding(path: Path, fresh_coordinates: list[dict[str, Any]]) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    _require(
        manifest.get("content_sha256") == content_sha256(manifest),
        "backbone manifest content hash is invalid",
    )
    _require(
        manifest.get("schema") == "ilg-tower-brec-cfi-backbone-manifest-v2",
        "bad backbone schema",
    )
    entries = manifest.get("result", {}).get("entries", [])
    entry = next((item for item in entries if item.get("index") == PAIR_INDEX), None)
    _require(entry is not None, "backbone manifest omits pair354")
    _require(entry.get("base_graph6") == CFI_BASE_GRAPH6[PAIR_INDEX], "base graph6 changed")
    _require(
        entry.get("dataset_orientation") == "left=even, right=one-edge-twisted-odd",
        "pair orientation changed",
    )
    _require(entry.get("exact_isomorphism_checked") is True, "pair binding lacks exact isomorphism")
    expected_matrix = {
        "generated_even_to_brec_left": True,
        "generated_even_to_brec_right": False,
        "generated_odd_to_brec_left": False,
        "generated_odd_to_brec_right": True,
    }
    _require(
        entry.get("exact_isomorphism_matrix") == expected_matrix,
        "pair binding matrix changed",
    )
    coordinate_system = entry.get("coordinate_system", {})
    _require(
        coordinate_system.get("base_edges_by_index")
        == [list(edge) for edge in EXPECTED_BASE_EDGES],
        "manifest base-edge coordinates changed",
    )
    _require(
        coordinate_system.get("generated_vertex_coordinates") == fresh_coordinates,
        "fresh and pinned CFI coordinates disagree",
    )
    certificates = entry.get("canonical_certificate_sha256", {})
    _require(
        certificates.get("generated_even") == certificates.get("brec_left")
        and certificates.get("generated_odd") == certificates.get("brec_right")
        and certificates.get("generated_even") != certificates.get("generated_odd"),
        "manifest canonical certificates do not bind the two mates",
    )
    return {
        "path": str(path.resolve()),
        "file_sha256": file_sha256(path),
        "content_sha256": manifest["content_sha256"],
        "dataset_sha256": manifest["result"]["dataset_sha256"],
        "generated_even_brec_left_certificate_sha256": certificates["generated_even"],
        "generated_odd_brec_right_certificate_sha256": certificates["generated_odd"],
        "exact_isomorphism_orientation": expected_matrix,
    }


def _strategy_certificate(
    base: nx.Graph,
    base_edges: tuple[tuple[int, int], ...],
    supports: tuple[int, ...],
) -> dict[str, Any]:
    blocks = (0, *supports)
    residual_records: list[list[Any]] = []
    survivor_unions = sorted({left | right for left, right in product(blocks, repeat=2)})
    for left, right in product(blocks, repeat=2):
        union = left | right
        remaining = tuple(vertex for vertex in base if not (union & (1 << vertex)))
        _require(len(remaining) >= 3, "two history supports leave fewer than three vertices")
        residual = base.subgraph(remaining)
        _require(nx.is_connected(residual), "two history supports disconnect the residual base")
        residual_records.append([left, right, union, list(remaining)])

    kernel: list[list[int]] = []
    kernel_lookup: dict[tuple[int, int, int], tuple[int, int]] = {}
    for union in survivor_unions:
        remaining = tuple(vertex for vertex in base if not (union & (1 << vertex)))
        residual = base.subgraph(remaining)
        forbidden_edges = _star_edge_mask(union, base_edges)
        for current_defect in remaining:
            for incoming in supports:
                choices = tuple(vertex for vertex in remaining if not (incoming & (1 << vertex)))
                _require(choices, "incoming support covers the residual defect component")
                new_defect = min(choices)
                path = _lex_shortest_path(residual, current_defect, new_defect)
                path_edges = _path_edge_mask(path, base_edges)
                _require(
                    not (path_edges & forbidden_edges),
                    "defect path changes a surviving-history incidence",
                )
                expected_boundary = (1 << current_defect) ^ (1 << new_defect)
                _require(
                    _path_boundary(path_edges, base_edges) == expected_boundary,
                    "defect path has the wrong parity boundary",
                )
                record = [union, current_defect, incoming, new_defect, path_edges]
                kernel.append(record)
                kernel_lookup[union, current_defect, incoming] = (new_defect, path_edges)

    states: list[list[int]] = []
    replacement_obligations = 0
    for first, second, third in product(blocks, repeat=3):
        joined = first | second | third
        for defect in base:
            if joined & (1 << defect):
                continue
            state = [first, second, third, defect]
            states.append(state)
            current = (first, second, third)
            for removed in range(3):
                survivors = [current[index] for index in range(3) if index != removed]
                union = survivors[0] | survivors[1]
                for incoming in supports:
                    key = (union, defect, incoming)
                    _require(key in kernel_lookup, "strategy kernel misses a replacement")
                    new_defect, _ = kernel_lookup[key]
                    replacement = list(current)
                    replacement[removed] = incoming
                    _require(
                        not (
                            (replacement[0] | replacement[1] | replacement[2]) & (1 << new_defect)
                        ),
                        "strategy leaves its new defect inside a pebbled support",
                    )
                    replacement_obligations += 1

    _require(len(states) == 39_094, "valid finite-game state count changed")
    _require(len(kernel) == 8_360, "finite strategy-kernel size changed")
    _require(
        replacement_obligations == 2_580_204,
        "finite replacement-obligation count changed",
    )
    return {
        "support_blocks_include_empty": len(blocks),
        "ordered_survivor_support_pairs": len(blocks) ** 2,
        "distinct_survivor_unions": len(survivor_unions),
        "minimum_residual_order": min(len(record[3]) for record in residual_records),
        "all_residuals_connected": True,
        "residual_table_sha256": canonical_sha256(residual_records),
        "valid_state_count": len(states),
        "valid_states_sha256": canonical_sha256(states),
        "strategy_kernel_count": len(kernel),
        "strategy_kernel_sha256": canonical_sha256(kernel),
        "replacement_obligations_checked": replacement_obligations,
        "eliminated_states": 0,
        "state_encoding": "[M0_mask,M1_mask,M2_mask,current_defect]",
        "kernel_encoding": (
            "[survivor_union_mask,current_defect,incoming_support_mask,"
            "new_defect,path_base_edge_mask]"
        ),
        "valid_states": states,
        "strategy_kernel": kernel,
    }


def audit(backbone_manifest: Path) -> dict[str, Any]:
    base = decode_graph6(CFI_BASE_GRAPH6[PAIR_INDEX])
    base_edges = tuple(sorted(tuple(sorted(edge)) for edge in base.edges()))
    _require(base_edges == EXPECTED_BASE_EDGES, "pair354 base edge set changed")
    _require(nx.is_connected(base), "pair354 base is disconnected")

    even, even_records, even_base_edges = standard_cfi_with_coordinates(base, twisted=False)
    odd, odd_records, odd_base_edges = standard_cfi_with_coordinates(base, twisted=True)
    _require(even_records == odd_records, "the CFI mates use different coordinates")
    _require(
        even_base_edges == odd_base_edges == base_edges,
        "the CFI mates use different base edges",
    )
    binding = _load_backbone_binding(backbone_manifest, even_records)

    even_predecessors = _tower_predecessors(_indexed_graph(even))
    odd_predecessors = _tower_predecessors(_indexed_graph(odd))
    even_middle, even_fixed = _root_support_arrays(even_records, base, base_edges)
    odd_middle, odd_fixed = _root_support_arrays(odd_records, base, base_edges)
    even_supports = _propagate_unions(even_middle, even_predecessors)
    odd_supports = _propagate_unions(odd_middle, odd_predecessors)
    even_fixed_levels = _propagate_unions(even_fixed, even_predecessors)
    odd_fixed_levels = _propagate_unions(odd_fixed, odd_predecessors)

    even_support_record = _support_record(
        even_supports[-1],
        even_fixed_levels[-1],
        base=base,
        base_edges=base_edges,
    )
    odd_support_record = _support_record(
        odd_supports[-1],
        odd_fixed_levels[-1],
        base=base,
        base_edges=base_edges,
    )
    _require(
        Counter(map(int, even_supports[-1])) == Counter(map(int, odd_supports[-1])),
        "the two L4 support-class cardinalities differ",
    )

    gauge_records = _gauge_lift_records(
        base=base,
        base_edges=base_edges,
        even_records=even_records,
        odd_records=odd_records,
        even_predecessors=even_predecessors,
        odd_predecessors=odd_predecessors,
        even_supports=even_supports,
        odd_supports=odd_supports,
    )
    supports = tuple(sorted(map(int, np.unique(even_supports[-1]))))
    strategy = _strategy_certificate(base, base_edges, supports)

    return {
        "claim": (
            "The fourth iterated line graphs of BREC pair354 are equivalent in "
            "C^3 and therefore indistinguishable by the paper's joint ordered-pair "
            "paper-3-WL refinement."
        ),
        "conclusion": "nonseparable_at_r4",
        "pair_index": PAIR_INDEX,
        "line_depth": DEPTH,
        "logic": "C^3",
        "game": "bijective_three_pebble",
        "paper_convention": (
            "joint pair/2-FWL is C^3 / the bijective three-pebble game and is "
            "graph-equivalent, by the (k-1)-FWL to k-WL arity shift, to the "
            "separate-coordinate triple-state presentation called paper-3-WL"
        ),
        "arity_shift_binding": {
            "path": str((REPO_ROOT / "lean/ILGProof/PairRefinement/ArityShift.lean").resolve()),
            "theorem": (
                "ILGProof.PairRefinement."
                "exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent"
            ),
            "sha256": file_sha256(REPO_ROOT / "lean/ILGProof/PairRefinement/ArityShift.lean"),
            "external_reference": {
                "title": "A Short Tutorial on the Weisfeiler-Lehman Test and Its Variants",
                "arxiv": "2201.07083",
                "location": "Remark 2",
                "statement": "(k-1)-FWL is graph-equivalent to k-WL and C^k",
            },
        },
        "formal_proof": {
            "path": str(FORMAL_PROOF.resolve()),
            "sha256": file_sha256(FORMAL_PROOF),
        },
        "backbone_binding": binding,
        "base": {
            "graph6": CFI_BASE_GRAPH6[PAIR_INDEX],
            "vertices": len(base),
            "edges": [list(edge) for edge in base_edges],
            "degrees": [int(base.degree(vertex)) for vertex in sorted(base)],
        },
        "tower": {
            "predecessor_dimensions": [list(item) for item in EXPECTED_PREDECESSOR_DIMENSIONS],
            "l4": {"vertices": 400_110, "edges": EXPECTED_L4_SIZE},
        },
        "even_l4_support": even_support_record,
        "odd_l4_support": odd_support_record,
        "one_defect_partial_lifts": gauge_records,
        "finite_game": strategy,
        "proof_obligations": {
            "l4_support_partition_exhaustive": True,
            "support_is_singleton_or_base_edge": True,
            "fixed_edges_equal_support_stars": True,
            "all_seven_one_defect_gauges_are_induced_partial_isomorphisms": True,
            "all_partial_gauges_lift_bijectively_on_defect_avoiding_l4_classes": True,
            "all_two_support_residuals_connected_with_order_at_least_three": True,
            "every_three_pebble_replacement_has_a_preannounced_piecewise_bijection": True,
            "equality_and_adjacency_follow_from_one_common_partial_lift_after_selection": True,
        },
        "runtime": runtime_metadata(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backbone-manifest",
        type=Path,
        default=DEFAULT_BACKBONE_MANIFEST,
        help="source-bound CFI-to-BREC coordinate manifest",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = audit(args.backbone_manifest.resolve())
    payload = {
        "schema": SCHEMA,
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "result": result,
    }
    atomic_write_json(args.output, payload)
    receipt = {
        "schema": SCHEMA,
        "output": str(args.output.resolve()),
        "content_sha256": content_sha256(payload),
        "conclusion": result["conclusion"],
        "valid_state_count": result["finite_game"]["valid_state_count"],
        "replacement_obligations_checked": result["finite_game"]["replacement_obligations_checked"],
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
