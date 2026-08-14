"""Exact postprocessing closure under one-point unions of rooted graphs.

Suppose ``C[i, j]`` is the number, modulo a prime, of homomorphisms from a
rooted graph ``F_i`` whose root is fixed to one representative of host point
orbit ``j``.  If ``s[j]`` is that orbit's size, then

``sum_j s[j] * product_t C[i_t, j]``

is the homomorphism count of the graph obtained from disjoint copies of the
``F_i_t`` by identifying only their roots.  This module evaluates that
identity without touching the host graph.  Its canonical enumeration is by
increasing union degree and then lexicographic combinations with replacement.

The production pair-354 closure uses 32 candidates, 1,061 point orbits, and
degrees two through four.  It therefore covers exactly 58,872 new explicit
width-two graphs while keeping the complete active numeric payload below one
MiB.  Hashes bind inputs and enumeration only; they never decide equality.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement, islice
from typing import Any

import numpy as np

from .line_hom_column import UINT64_MAX, _validate_modulus

CANONICAL_DEGREES = (2, 3, 4)
CANONICAL_CANDIDATES = 32
CANONICAL_POINT_ORBITS = 1_061
CANONICAL_DEGREE_COUNTS = (528, 5_984, 52_360)
CANONICAL_TOTAL_MONOMIALS = sum(CANONICAL_DEGREE_COUNTS)
ONE_MIB = 1024**2


class RootedGluingError(RuntimeError):
    """A rooted input, enumeration, arithmetic, or certificate is invalid."""


class RootedGluingResourceError(RootedGluingError):
    """A declared work or memory gate refused the closure."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RootedGluingError(message)


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate_degrees(degrees: object) -> tuple[int, ...]:
    if not isinstance(degrees, tuple) or not degrees:
        raise ValueError("degrees must be a nonempty tuple")
    if any(type(degree) is not int or degree < 2 for degree in degrees):
        raise ValueError("every gluing degree must be an integer at least two")
    if tuple(sorted(set(degrees))) != degrees:
        raise ValueError("gluing degrees must be strictly increasing")
    return degrees


def degree_count(candidate_count: int, degree: int) -> int:
    """Return the number of degree-``degree`` multisets of candidates."""

    checked_candidates = _require_int("candidate_count", candidate_count, minimum=1)
    checked_degree = _require_int("degree", degree, minimum=2)
    return math.comb(checked_candidates + checked_degree - 1, checked_degree)


def enumeration_record(
    candidate_identifiers: Sequence[str],
    degrees: tuple[int, ...] = CANONICAL_DEGREES,
) -> dict[str, Any]:
    """Return the complete reproducibility contract for every monomial."""

    checked_degrees = _validate_degrees(degrees)
    identifiers = tuple(candidate_identifiers)
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("candidate identifiers must be nonempty and unique")
    if any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
        raise ValueError("candidate identifiers must be nonempty strings")
    offset = 0
    degree_records: list[dict[str, int]] = []
    for degree in checked_degrees:
        count = degree_count(len(identifiers), degree)
        degree_records.append({"degree": degree, "offset": offset, "count": count})
        offset += count
    record: dict[str, Any] = {
        "schema": "ilg-tower-rooted-gluing-enumeration-v1",
        "candidate_identifiers": list(identifiers),
        "candidate_count": len(identifiers),
        "degrees": list(checked_degrees),
        "degree_records": degree_records,
        "total_monomials": offset,
        "order": (
            "increasing degree; within each degree, Python-compatible lexicographic "
            "combinations_with_replacement over candidate priorities"
        ),
        "priority_semantics": "zero-based row index in the physical residue receipt",
    }
    record["enumeration_sha256"] = _canonical_sha256(record)
    return record


def monomial_descriptor(
    candidate_identifiers: Sequence[str],
    priority: int,
    degrees: tuple[int, ...] = CANONICAL_DEGREES,
) -> dict[str, Any]:
    """Recover one canonical multiset descriptor from its global priority."""

    record = enumeration_record(candidate_identifiers, degrees)
    checked_priority = _require_int("priority", priority)
    if checked_priority >= int(record["total_monomials"]):
        raise ValueError("priority is outside the rooted-gluing enumeration")
    chosen: dict[str, int] | None = None
    for degree_record in record["degree_records"]:
        start = int(degree_record["offset"])
        stop = start + int(degree_record["count"])
        if start <= checked_priority < stop:
            chosen = degree_record
            break
    if chosen is None:  # pragma: no cover - guarded by total range above
        raise AssertionError("enumeration offsets do not cover their declared total")
    degree = int(chosen["degree"])
    local_rank = checked_priority - int(chosen["offset"])
    iterator = combinations_with_replacement(range(len(candidate_identifiers)), degree)
    indices = next(islice(iterator, local_rank, None))
    descriptor: dict[str, Any] = {
        "schema": "ilg-tower-rooted-gluing-monomial-v1",
        "priority": checked_priority,
        "degree": degree,
        "degree_rank": local_rank,
        "candidate_indices": list(indices),
        "candidate_identifiers": [candidate_identifiers[index] for index in indices],
        "enumeration_sha256": record["enumeration_sha256"],
    }
    descriptor["descriptor_sha256"] = _canonical_sha256(descriptor)
    return descriptor


@dataclass(frozen=True, slots=True)
class RootedGluingLimits:
    """Hard admission limits for the exact modular postprocessor."""

    max_candidates: int = CANONICAL_CANDIDATES
    max_point_orbits: int = CANONICAL_POINT_ORBITS
    max_monomials: int = CANONICAL_TOTAL_MONOMIALS
    max_monomial_orbit_updates: int = 70_000_000
    max_modular_multiplications: int = 70_000_000
    max_working_tile_bytes: int = ONE_MIB
    max_active_side_payload_bytes: int = ONE_MIB
    max_pair_output_bytes: int = ONE_MIB

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _require_int(name, getattr(self, name), minimum=1)


@dataclass(frozen=True, slots=True)
class RootedGluingPreflight:
    candidate_count: int
    point_orbits: int
    modulus: int
    degrees: tuple[int, ...]
    degree_counts: tuple[int, ...]
    degree_offsets: tuple[int, ...]
    monomials: int
    monomial_orbit_updates: int
    literal_modular_multiplications: int
    modular_multiplications: int
    modular_additions: int
    shared_subexpression_multiplications_saved: int
    dot_orbit_chunk: int
    tile_size: int
    candidate_index_bytes: int
    input_contribution_bytes: int
    input_orbit_weight_bytes: int
    output_bytes_per_side: int
    pair_output_bytes: int
    working_tile_bytes: int
    active_side_payload_bytes: int
    enumeration_sha256: str
    admitted: bool
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in (
                (field, getattr(self, field)) for field in self.__dataclass_fields__
            )
        }


def _validate_orbit_weights(weights: object, point_orbits: int) -> np.ndarray:
    array = np.asarray(weights)
    if array.ndim != 1 or len(array) != point_orbits or array.dtype.kind not in {"i", "u"}:
        raise ValueError("orbit weights must be a one-dimensional integer array")
    if array.size and (array.dtype.kind == "i" and int(array.min()) <= 0):
        raise ValueError("orbit weights must be positive")
    normalized = np.asarray(array, dtype="<u8")
    if normalized.size and int(normalized.min()) == 0:
        raise ValueError("orbit weights must be positive")
    if sum(map(int, normalized)) > UINT64_MAX:
        raise ValueError("the sum of orbit weights exceeds uint64")
    return normalized


def preflight_rooted_gluing(
    candidate_identifiers: Sequence[str],
    orbit_weights: object,
    *,
    modulus: int,
    degrees: tuple[int, ...] = CANONICAL_DEGREES,
    tile_size: int = 4_096,
    limits: RootedGluingLimits | None = None,
) -> RootedGluingPreflight:
    """Return exact work and conservative numeric-payload accounting."""

    limits = limits or RootedGluingLimits()
    checked_modulus = _validate_modulus(modulus)
    checked_degrees = _validate_degrees(degrees)
    if checked_degrees != CANONICAL_DEGREES:
        raise ValueError("the shared-prefix executor supports exactly degrees two through four")
    checked_tile = _require_int("tile_size", tile_size, minimum=1)
    identifiers = tuple(candidate_identifiers)
    record = enumeration_record(identifiers, checked_degrees)
    raw_weights = np.asarray(orbit_weights)
    if raw_weights.ndim != 1 or not len(raw_weights):
        raise ValueError("orbit weights must be a nonempty one-dimensional integer array")
    point_orbits = len(raw_weights)
    weights = _validate_orbit_weights(orbit_weights, point_orbits)
    counts = tuple(degree_count(len(identifiers), degree) for degree in checked_degrees)
    offsets: list[int] = []
    cursor = 0
    for count in counts:
        offsets.append(cursor)
        cursor += count
    monomials = sum(counts)
    orbit_updates = monomials * point_orbits
    # A literal evaluator performs d multiplications per degree-d monomial:
    # d-1 candidate factors followed by its orbit weight.  The executor below
    # shares the weighted first factor across each fixed first index, shares
    # every degree-two prefix, and shares every degree-three prefix.  Only the
    # final degree-four extensions are matrix-vector products.
    literal_multiplications = point_orbits * sum(
        degree * count for degree, count in zip(checked_degrees, counts, strict=True)
    )
    pair_count, triple_count, degree_four_count = counts
    multiplications = point_orbits * (
        len(identifiers) + pair_count + triple_count + degree_four_count
    )
    additions = monomials * (point_orbits - 1)
    saved_multiplications = literal_multiplications - multiplications
    # Integer matrix-vector accumulation is exact so long as a dot-product
    # chunk cannot overflow uint64 before its modular reduction.
    dot_orbit_chunk = min(
        point_orbits,
        max(1, UINT64_MAX // ((checked_modulus - 1) ** 2)),
    )
    index_bytes = 1 if len(identifiers) <= 256 else 2 if len(identifiers) <= 65_536 else 4
    contribution_bytes = len(identifiers) * point_orbits * 8
    weight_bytes = int(weights.nbytes)
    output_bytes = monomials * 8
    pair_output_bytes = 2 * output_bytes
    # The shared-prefix executor retains reduced orbit weights, a weighted
    # first-factor vector, degree-two and degree-three prefixes, and at most
    # one candidate-sized dot-product result.  The comparison scan separately
    # retains a bool tile and, in the worst case, one int64 index per row.
    executor_workspace = 4 * point_orbits * 8 + len(identifiers) * 8
    comparison_workspace = checked_tile * (1 + 8)
    working_tile = max(executor_workspace, comparison_workspace)
    active_payload = contribution_bytes + weight_bytes + output_bytes + executor_workspace

    reasons: list[str] = []
    if len(identifiers) > limits.max_candidates:
        reasons.append(f"{len(identifiers):,} candidates exceed cap {limits.max_candidates:,}")
    if point_orbits > limits.max_point_orbits:
        reasons.append(f"{point_orbits:,} point orbits exceed cap {limits.max_point_orbits:,}")
    if monomials > limits.max_monomials:
        reasons.append(f"{monomials:,} monomials exceed cap {limits.max_monomials:,}")
    if orbit_updates > limits.max_monomial_orbit_updates:
        reasons.append(
            f"{orbit_updates:,} monomial-orbit updates exceed cap "
            f"{limits.max_monomial_orbit_updates:,}"
        )
    if multiplications > limits.max_modular_multiplications:
        reasons.append(
            f"{multiplications:,} modular multiplications exceed cap "
            f"{limits.max_modular_multiplications:,}"
        )
    if working_tile >= limits.max_working_tile_bytes:
        reasons.append(
            f"working tile {working_tile:,} bytes reaches cap {limits.max_working_tile_bytes:,}"
        )
    if active_payload >= limits.max_active_side_payload_bytes:
        reasons.append(
            f"active side payload {active_payload:,} bytes reaches cap "
            f"{limits.max_active_side_payload_bytes:,}"
        )
    if pair_output_bytes >= limits.max_pair_output_bytes:
        reasons.append(
            f"pair output {pair_output_bytes:,} bytes reaches cap {limits.max_pair_output_bytes:,}"
        )
    return RootedGluingPreflight(
        candidate_count=len(identifiers),
        point_orbits=point_orbits,
        modulus=checked_modulus,
        degrees=checked_degrees,
        degree_counts=counts,
        degree_offsets=tuple(offsets),
        monomials=monomials,
        monomial_orbit_updates=orbit_updates,
        literal_modular_multiplications=literal_multiplications,
        modular_multiplications=multiplications,
        modular_additions=additions,
        shared_subexpression_multiplications_saved=saved_multiplications,
        dot_orbit_chunk=dot_orbit_chunk,
        tile_size=checked_tile,
        candidate_index_bytes=index_bytes,
        input_contribution_bytes=contribution_bytes,
        input_orbit_weight_bytes=weight_bytes,
        output_bytes_per_side=output_bytes,
        pair_output_bytes=pair_output_bytes,
        working_tile_bytes=working_tile,
        active_side_payload_bytes=active_payload,
        enumeration_sha256=str(record["enumeration_sha256"]),
        admitted=not reasons,
        rejection_reasons=tuple(reasons),
    )


def _exact_suffix_dot(
    contributions: np.ndarray,
    first_candidate: int,
    vector: np.ndarray,
    *,
    modulus: np.uint64,
    orbit_chunk: int,
    output: np.ndarray,
) -> None:
    """Compute candidate-suffix dot products without uint64 overflow."""

    output.fill(0)
    for start in range(0, contributions.shape[1], orbit_chunk):
        stop = min(contributions.shape[1], start + orbit_chunk)
        partial = contributions[first_candidate:, start:stop] @ vector[start:stop]
        partial %= modulus
        if start == 0:
            output[:] = partial
        else:
            output += partial
            output %= modulus


def _validate_contributions(
    contributions: object,
    plan: RootedGluingPreflight,
) -> np.ndarray:
    array = np.asarray(contributions)
    if array.shape != (plan.candidate_count, plan.point_orbits):
        raise ValueError("contribution matrix does not match the admitted preflight")
    if array.dtype != np.dtype("<u8"):
        raise ValueError("contribution matrix must have exact little-endian uint64 dtype")
    if array.size and int(array.max()) >= plan.modulus:
        raise ValueError("a contribution is not reduced modulo the declared prime")
    return array


def evaluate_rooted_gluing_side(
    contributions: object,
    orbit_weights: object,
    plan: RootedGluingPreflight,
    *,
    output: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate one side in canonical monomial order.

    ``output`` may be a writable memory-map row.  This permits production to
    retain only one side's input matrix and one sub-MiB output row at a time.
    """

    if not isinstance(plan, RootedGluingPreflight) or not plan.admitted:
        raise RootedGluingResourceError("rooted-gluing preflight was not admitted")
    array = _validate_contributions(contributions, plan)
    weights = _validate_orbit_weights(orbit_weights, plan.point_orbits)
    if output is None:
        totals = np.zeros(plan.monomials, dtype="<u8")
    else:
        totals = np.asarray(output)
        if totals.shape != (plan.monomials,) or totals.dtype != np.dtype("<u8"):
            raise ValueError("output must be a writable little-endian uint64 monomial row")
        if not totals.flags.writeable:
            raise ValueError("output monomial row is read-only")
        totals.fill(0)
    modulus = np.uint64(plan.modulus)
    pair_offset, triple_offset, degree_four_offset = plan.degree_offsets
    pair_cursor = pair_offset
    triple_cursor = triple_offset
    degree_four_cursor = degree_four_offset
    weighted_first = np.empty(plan.point_orbits, dtype="<u8")
    pair_prefix = np.empty(plan.point_orbits, dtype="<u8")
    triple_prefix = np.empty(plan.point_orbits, dtype="<u8")
    reduced_weights = np.empty(plan.point_orbits, dtype="<u8")
    np.remainder(weights, modulus, out=reduced_weights)

    # These nested loops are exactly the lexicographic order produced by
    # combinations_with_replacement.  The expensive final extensions are
    # vectorized across every admissible fourth candidate at once.
    for first in range(plan.candidate_count):
        np.multiply(reduced_weights, array[first], out=weighted_first)
        weighted_first %= modulus
        for second in range(first, plan.candidate_count):
            np.multiply(weighted_first, array[second], out=pair_prefix)
            pair_prefix %= modulus
            totals[pair_cursor] = np.sum(pair_prefix, dtype=np.uint64) % modulus
            pair_cursor += 1
            for third in range(second, plan.candidate_count):
                np.multiply(pair_prefix, array[third], out=triple_prefix)
                triple_prefix %= modulus
                totals[triple_cursor] = np.sum(triple_prefix, dtype=np.uint64) % modulus
                triple_cursor += 1
                count = plan.candidate_count - third
                _exact_suffix_dot(
                    array,
                    third,
                    triple_prefix,
                    modulus=modulus,
                    orbit_chunk=plan.dot_orbit_chunk,
                    output=totals[degree_four_cursor : degree_four_cursor + count],
                )
                degree_four_cursor += count
    expected_pair_stop = pair_offset + plan.degree_counts[0]
    expected_triple_stop = triple_offset + plan.degree_counts[1]
    expected_degree_four_stop = degree_four_offset + plan.degree_counts[2]
    if (
        pair_cursor != expected_pair_stop
        or triple_cursor != expected_triple_stop
        or degree_four_cursor != expected_degree_four_stop
        or expected_degree_four_stop != plan.monomials
    ):
        raise AssertionError("canonical multiset enumeration changed total length")
    return totals


@dataclass(frozen=True, slots=True)
class RootedGraphInput:
    """One explicit rooted graph and a checked width-two decomposition."""

    identifier: str
    vertices: int
    edges: tuple[tuple[int, int], ...]
    root: int
    bags: tuple[tuple[int, ...], ...]
    tree_edges: tuple[tuple[int, int], ...]
    graph_sha256: str
    decomposition_sha256: str


def _validate_width_two_decomposition(
    vertices: int,
    edges: tuple[tuple[int, int], ...],
    bags: tuple[tuple[int, ...], ...],
    tree_edges: tuple[tuple[int, int], ...],
) -> None:
    _require(vertices >= 1, "a rooted graph must have a vertex")
    _require(bool(bags), "a rooted graph decomposition has no bags")
    _require(all(1 <= len(bag) <= 3 for bag in bags), "a decomposition bag exceeds width two")
    _require(
        all(tuple(sorted(set(bag))) == bag for bag in bags),
        "decomposition bags are not canonical sets",
    )
    _require(
        all(0 <= vertex < vertices for bag in bags for vertex in bag),
        "a decomposition bag vertex is outside the graph",
    )
    adjacency = [set() for _ in bags]
    for left, right in tree_edges:
        _require(0 <= left < len(bags) and 0 <= right < len(bags), "bad bag-tree edge")
        _require(left != right, "bag tree has a loop")
        adjacency[left].add(right)
        adjacency[right].add(left)
    _require(len(tree_edges) == len(bags) - 1, "decomposition edges do not form a tree")
    seen = {0}
    stack = [0]
    while stack:
        current = stack.pop()
        for neighbor in adjacency[current]:
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    _require(len(seen) == len(bags), "decomposition bag tree is disconnected")
    bag_sets = tuple(set(bag) for bag in bags)
    for left, right in edges:
        _require(
            any(left in bag and right in bag for bag in bag_sets),
            "decomposition misses a graph edge",
        )
    for vertex in range(vertices):
        containing = {index for index, bag in enumerate(bag_sets) if vertex in bag}
        _require(bool(containing), "a graph vertex is absent from every decomposition bag")
        reached = {next(iter(containing))}
        stack = list(reached)
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor in containing and neighbor not in reached:
                    reached.add(neighbor)
                    stack.append(neighbor)
        _require(reached == containing, "decomposition running intersection failed")


def validate_rooted_graph(graph: RootedGraphInput) -> None:
    if not isinstance(graph, RootedGraphInput):
        raise TypeError("graph must be a RootedGraphInput")
    _require(bool(graph.identifier), "rooted graph identifier is empty")
    _require(0 <= graph.root < graph.vertices, "rooted graph root is outside the graph")
    canonical_edges = tuple(sorted(tuple(sorted(edge)) for edge in graph.edges))
    _require(canonical_edges == graph.edges, "rooted graph edges are not canonical")
    _require(len(set(canonical_edges)) == len(canonical_edges), "rooted graph has duplicate edges")
    _require(
        all(0 <= left < right < graph.vertices for left, right in canonical_edges),
        "rooted graph is not finite simple on consecutive labels",
    )
    adjacency = [set() for _ in range(graph.vertices)]
    for left, right in canonical_edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    reached = {graph.root}
    stack = [graph.root]
    while stack:
        current = stack.pop()
        for neighbor in adjacency[current]:
            if neighbor not in reached:
                reached.add(neighbor)
                stack.append(neighbor)
    _require(len(reached) == graph.vertices, "rooted graph is disconnected")
    _require(_canonical_sha256(canonical_edges) == graph.graph_sha256, "graph digest changed")
    _validate_width_two_decomposition(
        graph.vertices,
        graph.edges,
        graph.bags,
        graph.tree_edges,
    )
    decomposition_payload = {
        "bags": graph.bags,
        "tree_edges": graph.tree_edges,
    }
    _require(
        _canonical_sha256(decomposition_payload) == graph.decomposition_sha256,
        "decomposition digest changed",
    )


def one_point_union_certificate(
    inputs: Sequence[RootedGraphInput],
    monomial: dict[str, Any],
) -> dict[str, Any]:
    """Expand and certify the explicit one-point union for one mismatch."""

    graphs = tuple(inputs)
    _require(len(graphs) >= 2, "a rooted-gluing witness needs at least two copies")
    for graph in graphs:
        validate_rooted_graph(graph)
    _require(
        monomial.get("candidate_identifiers") == [graph.identifier for graph in graphs],
        "monomial and rooted graph inputs disagree",
    )
    next_vertex = 1
    union_edges: list[tuple[int, int]] = []
    union_bags: list[tuple[int, ...]] = []
    union_tree_edges: list[tuple[int, int]] = []
    root_bags: list[int] = []
    copy_records: list[dict[str, Any]] = []
    for copy_index, graph in enumerate(graphs):
        mapping = {graph.root: 0}
        for vertex in range(graph.vertices):
            if vertex != graph.root:
                mapping[vertex] = next_vertex
                next_vertex += 1
        edge_offset = len(union_edges)
        mapped_edges = tuple(
            sorted(tuple(sorted((mapping[left], mapping[right]))) for left, right in graph.edges)
        )
        union_edges.extend(mapped_edges)
        bag_offset = len(union_bags)
        mapped_bags = tuple(tuple(sorted(mapping[vertex] for vertex in bag)) for bag in graph.bags)
        union_bags.extend(mapped_bags)
        union_tree_edges.extend(
            (bag_offset + left, bag_offset + right) for left, right in graph.tree_edges
        )
        local_root_bag = next(index for index, bag in enumerate(mapped_bags) if 0 in bag)
        root_bags.append(bag_offset + local_root_bag)
        copy_records.append(
            {
                "copy": copy_index,
                "candidate_identifier": graph.identifier,
                "candidate_graph_sha256": graph.graph_sha256,
                "candidate_decomposition_sha256": graph.decomposition_sha256,
                "vertex_mapping": [mapping[vertex] for vertex in range(graph.vertices)],
                "edge_offset": edge_offset,
                "bag_offset": bag_offset,
            }
        )
    for root_bag in root_bags[1:]:
        union_tree_edges.append((root_bags[0], root_bag))
    edges = tuple(sorted(union_edges))
    _require(len(set(edges)) == len(edges), "one-point union created a duplicate edge")
    bags = tuple(union_bags)
    tree_edges = tuple(union_tree_edges)
    _validate_width_two_decomposition(next_vertex, edges, bags, tree_edges)
    graph_record: dict[str, Any] = {
        "vertices": next_vertex,
        "edges": len(edges),
        "cyclomatic_number": len(edges) - next_vertex + 1,
        "root": 0,
        "edge_list": [list(edge) for edge in edges],
        "edge_list_sha256": _canonical_sha256(edges),
    }
    decomposition_record: dict[str, Any] = {
        "width": max(len(bag) for bag in bags) - 1,
        "bags": [list(bag) for bag in bags],
        "tree_edges": [list(edge) for edge in tree_edges],
    }
    decomposition_record["certificate_sha256"] = _canonical_sha256(
        {"bags": bags, "tree_edges": tree_edges}
    )
    certificate: dict[str, Any] = {
        "schema": "ilg-tower-rooted-one-point-union-certificate-v1",
        "monomial": monomial,
        "construction": (
            "take disjoint copies in monomial order and identify only their "
            "distinguished roots as union vertex zero"
        ),
        "copies": copy_records,
        "graph": graph_record,
        "tree_decomposition": decomposition_record,
        "hom_identity": ("hom(union,H)=sum_v product_t hom((F_t,r_t),(H,v))"),
        "finite_simple_connected": True,
        "treewidth_upper_bound": 2,
    }
    certificate["certificate_sha256"] = _canonical_sha256(certificate)
    return certificate


def rooted_graph_input_from_record(record: dict[str, Any]) -> RootedGraphInput:
    """Load one frozen PHC candidate record into the generic certificate core."""

    try:
        candidate = record["candidate"]
        graph = record["graph"]
        decomposition = record["tree_decomposition"]
        rooted = record["rooted_hom_semantics"]
        root = int(rooted["fixed_right_root_vertex"])
        bags = tuple(tuple(sorted(map(int, bag))) for bag in decomposition["bags"])
        tree_edges = tuple(tuple(map(int, edge)) for edge in decomposition["tree_edges"])
        payload = {"bags": bags, "tree_edges": tree_edges}
        return RootedGraphInput(
            identifier=str(candidate["identifier"]),
            vertices=int(graph["vertices"]),
            edges=tuple(tuple(map(int, edge)) for edge in graph["edge_list"]),
            root=root,
            bags=bags,
            tree_edges=tree_edges,
            graph_sha256=str(graph["edge_list_sha256"]),
            decomposition_sha256=_canonical_sha256(payload),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RootedGluingError("invalid rooted candidate record") from error


def first_residue_mismatch(
    left: np.ndarray,
    right: np.ndarray,
    *,
    tile_size: int = 4_096,
) -> tuple[int | None, int]:
    """Return the first unequal priority and the exact number of mismatches."""

    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if (
        left_array.shape != right_array.shape
        or left_array.ndim != 1
        or left_array.dtype != np.dtype("<u8")
        or right_array.dtype != np.dtype("<u8")
    ):
        raise ValueError("residue rows must be equal-shaped little-endian uint64 vectors")
    checked_tile = _require_int("tile_size", tile_size, minimum=1)
    first: int | None = None
    mismatches = 0
    for start in range(0, len(left_array), checked_tile):
        stop = min(len(left_array), start + checked_tile)
        local = np.flatnonzero(left_array[start:stop] != right_array[start:stop])
        if len(local) and first is None:
            first = start + int(local[0])
        mismatches += len(local)
    return first, mismatches


def contribution_input_sha256(
    candidate_identifiers: Sequence[str],
    orbit_weights: np.ndarray,
    contributions: np.ndarray,
    modulus: int,
) -> str:
    """Bind one exact rooted input without treating its hash as mathematics."""

    digest = hashlib.sha256()
    digest.update(enumeration_record(candidate_identifiers)["enumeration_sha256"].encode("ascii"))
    digest.update(np.asarray([modulus, *contributions.shape], dtype="<u8").tobytes())
    digest.update(np.asarray(orbit_weights, dtype="<u8").tobytes())
    digest.update(np.asarray(contributions, dtype="<u8").tobytes(order="C"))
    return digest.hexdigest()


def validate_canonical_pair354_plan(plan: RootedGluingPreflight) -> None:
    """Fail closed unless a plan is exactly the frozen 32-by-1,061 closure."""

    _require(plan.candidate_count == CANONICAL_CANDIDATES, "closure does not have 32 candidates")
    _require(plan.point_orbits == CANONICAL_POINT_ORBITS, "closure does not have 1,061 orbits")
    _require(plan.degrees == CANONICAL_DEGREES, "closure degrees changed")
    _require(plan.degree_counts == CANONICAL_DEGREE_COUNTS, "closure counts changed")
    _require(plan.monomials == CANONICAL_TOTAL_MONOMIALS, "closure total changed")
    _require(plan.admitted, "canonical pair-354 closure was not admitted")
