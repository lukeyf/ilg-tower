#!/usr/bin/env python3
"""Phase-one exact treewidth-two witness bank for a depth-four ILG scan.

The source bank is the exact integer ``h_26`` direction maintained in the
positive homomorphism-pullback workspace.  This module reads its ``TERMS``
literal without importing or executing that workspace, independently applies
the audited pure-``K4`` absorbing transition, and extracts the first-hit
boundary at depth four.

Every boundary key denotes one of two ordinary simple, series-parallel graphs:

``("one", (p, q), (r, s), t)``
    Three terminals.  There are paths of lengths ``p,q`` between terminals
    0--1, paths ``r,s`` between 0--2, and one path ``t`` between 1--2.

``("two", p, q, r, s)``
    Two terminals joined by four internally disjoint paths.

The key normalization is the exact unlabelled normalization used by the
source transition.  Expansion uses fresh internal vertices for every path.
The module constructs and checks an explicit width-at-most-two tree
decomposition, and supplies both a generic small-host backtracker and the
closed path-matrix homomorphism contraction for the two grammars.

Every pattern in this bank has cyclomatic number three.  It is therefore not
a candidate for BREC pair 354: that pair is a standard CFI pair on a
treewidth-four base and its two roots agree on all treewidth-at-most-three
homomorphism counts.  Iterated-line pullback does not increase cyclomatic
number, so the bank is structurally blind to that pair at every line depth.

The final section records the exact incidence identity required by a future
implicit ``L^4`` evaluator:

    A_L**ell = (-2)**ell I + B.T P_ell(D + A) B,

where ``B`` is the unoriented vertex-edge incidence matrix and

    P_ell(x) = ((x - 2)**ell - (-2)**ell) / x.

That identity is implemented and testable on small graphs.  A production
four-level tensor compiler is deliberately *not* claimed here: recursively
expanding the signless-Laplacian factors needs canonical equality/incidence
states and early variable elimination.  ``implicit_l4_design`` returns a
fail-closed compile plan and raw term bounds; it never constructs a line
graph or launches a BREC evaluation.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from itertools import permutations, product
from math import comb
from pathlib import Path
from typing import Any, Literal, TypeAlias

import networkx as nx
import numpy as np

SCHEMA = "ilg-tower-r4-tw2-witness-bank-phase1-v1"
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
PULLBACK_ROOT = WORKSPACE_ROOT / "tower_conjecture" / "attacks" / "positive_hom_pullback"
DEFAULT_H26_SOURCE = PULLBACK_ROOT / "pure_k4_k3_first_nond_shell.py"
DEFAULT_ABSORBING_SOURCE = PULLBACK_ROOT / "pure_k4_absorbing_probe.py"

EXPECTED_H26_SOURCE_SHA256 = "6fdb46771a1f316c0f584d2347c25590548dc029066454720a933b7f82ec288e"
EXPECTED_ABSORBING_SOURCE_SHA256 = (
    "9b44d2b4eccd3c2fdbf5a040356d4d264e73ab1739992c5e3abcfb00af126dd4"
)

K4_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
K4_EDGE_INDEX = {edge: index for index, edge in enumerate(K4_EDGES)}
K4_INCIDENT = tuple(
    tuple(index for index, edge in enumerate(K4_EDGES) if vertex in edge) for vertex in range(4)
)

H26_EXPECTED_TERM_COUNT = 32
H26_EXPECTED_COEFFICIENT_PROFILE = {1: 16, -1: 14, -2: 2}
H26_EXPECTED_BOUNDARY_COUNTS = (0, 0, 0, 639)
H26_PRIORITY_KEY = ("one", (1, 9), (10, 10), 4)
H26_PRIORITY_COEFFICIENT = -48

PAIR333_KEY = ("one", (3, 6), (3, 6), 9)
PAIR336_KEY = ("one", (4, 9), (4, 9), 4)

OneBoundaryKey: TypeAlias = tuple[Literal["one"], tuple[int, int], tuple[int, int], int]
TwoBoundaryKey: TypeAlias = tuple[Literal["two"], int, int, int, int]
BoundaryKey: TypeAlias = OneBoundaryKey | TwoBoundaryKey
H26Term: TypeAlias = tuple[tuple[int, int, int, int, int, int], int]


class WitnessBankError(RuntimeError):
    """A source, graph, decomposition, or arithmetic invariant failed."""


class ResourceRefusal(WitnessBankError):
    """A requested phase exceeds an explicit phase-one resource contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise WitnessBankError(message)


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _literal_assignment(path: Path, name: str) -> Any:
    """Read one top-level literal assignment without importing its module."""

    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise WitnessBankError(f"cannot read source file: {path}") from exc
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise WitnessBankError(f"cannot parse source file: {path}") from exc
    matches: list[ast.AST] = []
    for statement in tree.body:
        if (
            isinstance(statement, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == name for target in statement.targets
            )
        ) or (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == name
            and statement.value is not None
        ):
            matches.append(statement.value)
    if len(matches) != 1:
        raise WitnessBankError(f"expected one literal assignment to {name!r} in {path}")
    try:
        return ast.literal_eval(matches[0])
    except (ValueError, TypeError) as exc:
        raise WitnessBankError(f"assignment {name!r} is not a literal") from exc


def load_h26_terms(
    path: Path = DEFAULT_H26_SOURCE,
    *,
    expected_sha256: str | None = EXPECTED_H26_SOURCE_SHA256,
) -> tuple[H26Term, ...]:
    """Extract and validate the exact ``h_26`` orbit-sum coefficients."""

    observed_sha256 = file_sha256(path)
    if expected_sha256 is not None and observed_sha256 != expected_sha256:
        raise WitnessBankError(f"h26 source digest changed: {observed_sha256} != {expected_sha256}")
    raw = _literal_assignment(path, "TERMS")
    if not isinstance(raw, tuple):
        raise WitnessBankError("h26 TERMS must be a tuple")
    output: list[H26Term] = []
    for item in raw:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], tuple)
            or len(item[0]) != 6
            or any(type(value) is not int or value <= 0 for value in item[0])
            or type(item[1]) is not int
            or item[1] == 0
        ):
            raise WitnessBankError("h26 TERMS contains a malformed term")
        lengths = tuple(int(value) for value in item[0])
        coefficient = int(item[1])
        if sum(lengths) != 26:
            raise WitnessBankError("h26 term changed branch mass")
        output.append((lengths, coefficient))  # type: ignore[arg-type]
    if len(output) != H26_EXPECTED_TERM_COUNT:
        raise WitnessBankError("h26 term count changed")
    if dict(Counter(coefficient for _, coefficient in output)) != (
        H26_EXPECTED_COEFFICIENT_PROFILE
    ):
        raise WitnessBankError("h26 coefficient profile changed")
    if len({lengths for lengths, _ in output}) != len(output):
        raise WitnessBankError("h26 TERMS contains a duplicate orbit representative")
    return tuple(output)


def verify_absorbing_source(
    path: Path = DEFAULT_ABSORBING_SOURCE,
    *,
    expected_sha256: str | None = EXPECTED_ABSORBING_SOURCE_SHA256,
) -> str:
    """Bind the locally mirrored transition to the audited source revision."""

    observed_sha256 = file_sha256(path)
    if expected_sha256 is not None and observed_sha256 != expected_sha256:
        raise WitnessBankError(
            f"absorbing-transition source digest changed: {observed_sha256} != {expected_sha256}"
        )
    return observed_sha256


def _edge_permutation(vertex_permutation: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(
        K4_EDGE_INDEX[tuple(sorted((vertex_permutation[left], vertex_permutation[right])))]
        for left, right in K4_EDGES
    )


S4_EDGE_PERMUTATIONS = tuple(
    _edge_permutation(vertex_permutation) for vertex_permutation in permutations(range(4))
)


def _permute_lengths(
    lengths: tuple[int, ...], edge_permutation: tuple[int, ...]
) -> tuple[int, ...]:
    output = [0] * 6
    for old, new in enumerate(edge_permutation):
        output[new] = lengths[old]
    return tuple(output)


@cache
def k4_length_orbit(lengths: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(
        sorted(
            {
                _permute_lengths(lengths, edge_permutation)
                for edge_permutation in S4_EDGE_PERMUTATIONS
            }
        )
    )


def canonical_pure(lengths: tuple[int, ...]) -> tuple[int, ...]:
    return k4_length_orbit(lengths)[0]


def _increment(centres: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(
        1 - sum(centres[vertex] == edge_index for vertex in edge)
        for edge_index, edge in enumerate(K4_EDGES)
    )


K4_INCREMENTS = Counter(_increment(centres) for centres in product(*K4_INCIDENT))


def normalize_boundary_key(key: Sequence[Any]) -> BoundaryKey:
    """Validate and canonically normalize one boundary grammar key."""

    if not isinstance(key, (tuple, list)) or not key:
        raise WitnessBankError("boundary key must be a nonempty sequence")
    if key[0] == "one" and len(key) == 4:
        raw_pairs = key[1:3]
        pairs: list[tuple[int, int]] = []
        for raw in raw_pairs:
            if (
                not isinstance(raw, (tuple, list))
                or len(raw) != 2
                or any(type(value) is not int or value <= 0 for value in raw)
            ):
                raise WitnessBankError("one-boundary parallel lengths are invalid")
            pair = tuple(sorted((int(raw[0]), int(raw[1]))))
            if pair == (1, 1):
                raise WitnessBankError("one-boundary key would create duplicate direct edges")
            pairs.append(pair)
        cross = key[3]
        if type(cross) is not int or cross <= 0:
            raise WitnessBankError("one-boundary cross length is invalid")
        first, second = sorted(pairs)
        return ("one", first, second, int(cross))
    if key[0] == "two" and len(key) == 5:
        raw_lengths = key[1:]
        if any(type(value) is not int or value < 2 for value in raw_lengths):
            raise WitnessBankError("two-boundary paths must all have length at least two")
        lengths = tuple(sorted(int(value) for value in raw_lengths))
        return ("two", *lengths)  # type: ignore[return-value]
    raise WitnessBankError("unknown boundary grammar key")


def _boundary_key_from_k4_lengths(lengths: tuple[int, ...]) -> BoundaryKey:
    """Mirror ``pure_k4_absorbing_probe.boundary_key`` exactly."""

    zero = tuple(index for index, value in enumerate(lengths) if value == 0)
    if len(zero) == 1:
        edge_index = zero[0]
        u, v = K4_EDGES[edge_index]
        w, z = (vertex for vertex in range(4) if vertex not in (u, v))
        pair_w = tuple(
            sorted(
                (
                    lengths[K4_EDGE_INDEX[tuple(sorted((u, w)))]],
                    lengths[K4_EDGE_INDEX[tuple(sorted((v, w)))]],
                )
            )
        )
        pair_z = tuple(
            sorted(
                (
                    lengths[K4_EDGE_INDEX[tuple(sorted((u, z)))]],
                    lengths[K4_EDGE_INDEX[tuple(sorted((v, z)))]],
                )
            )
        )
        cross = lengths[K4_EDGE_INDEX[tuple(sorted((w, z)))]]
        return normalize_boundary_key(("one", pair_w, pair_z, cross))
    if len(zero) == 2 and not set(K4_EDGES[zero[0]]) & set(K4_EDGES[zero[1]]):
        remaining = tuple(sorted(value for value in lengths if value > 0))
        if len(remaining) != 4:
            raise WitnessBankError("invalid double-contraction boundary")
        return normalize_boundary_key(("two", *remaining))
    raise WitnessBankError(f"invalid K4 contraction boundary: {lengths!r}")


@cache
def pure_k4_transition(
    state: tuple[int, ...],
) -> tuple[
    tuple[tuple[tuple[int, ...], int], ...],
    tuple[tuple[BoundaryKey, int], ...],
]:
    """Exact orbit-sum positive and first-hit boundary transition."""

    if len(state) != 6 or any(type(value) is not int or value <= 0 for value in state):
        raise WitnessBankError("pure K4 state must contain six positive lengths")
    if canonical_pure(state) != state:
        raise WitnessBankError("pure K4 state is not its S4-canonical representative")
    pure_totals: Counter[tuple[int, ...]] = Counter()
    boundary_totals: Counter[BoundaryKey] = Counter()
    for labelled in k4_length_orbit(state):
        for increment, multiplicity in K4_INCREMENTS.items():
            output = tuple(value + delta for value, delta in zip(labelled, increment, strict=True))
            if min(output) > 0:
                pure_totals[canonical_pure(output)] += multiplicity
            elif min(output) == 0:
                boundary_totals[_boundary_key_from_k4_lengths(output)] += multiplicity
            else:
                raise WitnessBankError("one transition dropped a branch below zero")
    pure_coefficients: list[tuple[tuple[int, ...], int]] = []
    for target, total in pure_totals.items():
        coefficient, remainder = divmod(total, len(k4_length_orbit(target)))
        if remainder:
            raise WitnessBankError("orbit-sum transition coefficient was not integral")
        pure_coefficients.append((target, coefficient))
    return (
        tuple(sorted(pure_coefficients)),
        tuple(sorted(boundary_totals.items(), key=lambda item: repr(item[0]))),
    )


@dataclass(frozen=True, slots=True)
class FirstHitRecord:
    depth: int
    pure_support: int
    boundary: tuple[tuple[BoundaryKey, int], ...]


def h26_first_hits(terms: Sequence[H26Term]) -> tuple[FirstHitRecord, ...]:
    """Propagate ``h_26`` through four exact positive/absorbing steps."""

    current: Counter[tuple[int, ...]] = Counter(dict(terms))
    records: list[FirstHitRecord] = []
    for depth in range(1, 5):
        following: Counter[tuple[int, ...]] = Counter()
        boundary: Counter[BoundaryKey] = Counter()
        for state, coefficient in current.items():
            pure, absorbed = pure_k4_transition(state)
            for target, scalar in pure:
                following[target] += coefficient * scalar
            for target, scalar in absorbed:
                boundary[target] += coefficient * scalar
        following = Counter({key: value for key, value in following.items() if value})
        boundary = Counter({key: value for key, value in boundary.items() if value})
        records.append(
            FirstHitRecord(
                depth=depth,
                pure_support=len(following),
                boundary=tuple(sorted(boundary.items(), key=lambda item: repr(item[0]))),
            )
        )
        current = following
    observed_counts = tuple(len(record.boundary) for record in records)
    if observed_counts != H26_EXPECTED_BOUNDARY_COUNTS:
        raise WitnessBankError(f"h26 first-hit counts changed: {observed_counts!r}")
    final = dict(records[-1].boundary)
    if final.get(H26_PRIORITY_KEY) != H26_PRIORITY_COEFFICIENT:
        raise WitnessBankError("h26 priority boundary coefficient changed")
    return tuple(records)


@dataclass(frozen=True, slots=True)
class ExpandedBoundary:
    key: BoundaryKey
    graph: nx.Graph
    terminals: tuple[int, ...]
    internal_vertices: tuple[int, ...]


def expand_boundary(key: Sequence[Any]) -> ExpandedBoundary:
    """Expand a canonical boundary key as an ordinary simple graph."""

    canonical = normalize_boundary_key(key)
    terminal_count = 3 if canonical[0] == "one" else 2
    graph = nx.Graph()
    terminals = tuple(range(terminal_count))
    graph.add_nodes_from(terminals)
    next_vertex = terminal_count
    internal: list[int] = []

    def add_path(left: int, right: int, length: int) -> None:
        nonlocal next_vertex
        path = [left]
        for _ in range(length - 1):
            path.append(next_vertex)
            internal.append(next_vertex)
            next_vertex += 1
        path.append(right)
        for source, target in zip(path, path[1:], strict=False):
            if graph.has_edge(source, target):
                raise WitnessBankError("boundary expansion created a parallel direct edge")
            graph.add_edge(source, target)

    if canonical[0] == "one":
        _, pair_one, pair_two, cross = canonical
        for length in pair_one:
            add_path(0, 1, length)
        for length in pair_two:
            add_path(0, 2, length)
        add_path(1, 2, cross)
    else:
        for length in canonical[1:]:
            add_path(0, 1, length)

    _require(not nx.number_of_selfloops(graph), "boundary expansion has a loop")
    _require(nx.is_connected(graph), "boundary expansion is disconnected")
    _require(
        graph.number_of_edges() - graph.number_of_nodes() + 1 == 3,
        "boundary expansion changed cyclomatic number",
    )
    return ExpandedBoundary(
        key=canonical,
        graph=graph,
        terminals=terminals,
        internal_vertices=tuple(internal),
    )


def suppressed_boundary_key(graph: nx.Graph) -> BoundaryKey:
    """Recover the exact canonical boundary key from an expanded graph."""

    if not nx.is_connected(graph) or nx.number_of_selfloops(graph):
        raise WitnessBankError("suppression requires a connected loopless graph")
    terminals = tuple(sorted(vertex for vertex, degree in graph.degree() if degree != 2))
    seen: set[tuple[int, int]] = set()
    branches: dict[tuple[int, int], list[int]] = {}
    for source in terminals:
        for neighbor in sorted(graph.neighbors(source)):
            first_edge = tuple(sorted((source, neighbor)))
            if first_edge in seen:
                continue
            seen.add(first_edge)
            previous = source
            current = neighbor
            length = 1
            while graph.degree(current) == 2:
                following = next(value for value in graph.neighbors(current) if value != previous)
                previous, current = current, following
                seen.add(tuple(sorted((previous, current))))
                length += 1
            if current not in terminals or current == source:
                raise WitnessBankError("suppression found an invalid terminal path")
            pair = tuple(sorted((source, current)))
            branches.setdefault(pair, []).append(length)
    if len(seen) != graph.number_of_edges():
        raise WitnessBankError("suppression did not cover every graph edge")
    normalized = {pair: tuple(sorted(values)) for pair, values in branches.items()}
    degrees = sorted(graph.degree(vertex) for vertex in terminals)
    if degrees == [3, 3, 4] and len(terminals) == 3:
        centre = next(vertex for vertex in terminals if graph.degree(vertex) == 4)
        others = tuple(vertex for vertex in terminals if vertex != centre)
        pair_one = normalized[tuple(sorted((centre, others[0])))]
        pair_two = normalized[tuple(sorted((centre, others[1])))]
        cross_values = normalized[tuple(sorted(others))]
        if len(pair_one) != 2 or len(pair_two) != 2 or len(cross_values) != 1:
            raise WitnessBankError("one-boundary suppression has the wrong multiplicities")
        return normalize_boundary_key(("one", pair_one, pair_two, cross_values[0]))
    if degrees == [4, 4] and len(terminals) == 2:
        lengths = normalized[tuple(sorted(terminals))]
        if len(lengths) != 4:
            raise WitnessBankError("two-boundary suppression has the wrong multiplicity")
        return normalize_boundary_key(("two", *lengths))
    raise WitnessBankError("expanded graph is not one of the boundary grammar types")


@dataclass(frozen=True, slots=True)
class TreeDecomposition:
    width: int
    bags: tuple[frozenset[int], ...]
    tree_edges: tuple[tuple[int, int], ...]
    elimination_order: tuple[int, ...]


def boundary_tree_decomposition(expanded: ExpandedBoundary) -> TreeDecomposition:
    """Construct a checked width-two decomposition by path elimination."""

    graph = expanded.graph
    order = expanded.internal_vertices + expanded.terminals
    if set(order) != set(graph) or len(order) != len(graph):
        raise WitnessBankError("elimination order is not a vertex permutation")
    position = {vertex: index for index, vertex in enumerate(order)}
    neighbors = {vertex: set(graph.neighbors(vertex)) for vertex in graph}
    bags: list[frozenset[int]] = []
    tree_edges: list[tuple[int, int]] = []
    for index, vertex in enumerate(order):
        active = set(neighbors[vertex])
        bag = frozenset({vertex, *active})
        bags.append(bag)
        if active:
            parent_vertex = min(active, key=position.__getitem__)
            parent = position[parent_vertex]
            if parent <= index:
                raise WitnessBankError("elimination parent was not later in the order")
            tree_edges.append((index, parent))
        for left in active:
            neighbors[left].update(active - {left})
            neighbors[left].discard(vertex)
        neighbors[vertex].clear()
    width = max(len(bag) - 1 for bag in bags)
    decomposition = TreeDecomposition(
        width=width,
        bags=tuple(bags),
        tree_edges=tuple(tree_edges),
        elimination_order=order,
    )
    verify_tree_decomposition(graph, decomposition)
    if width > 2:
        raise WitnessBankError(f"boundary decomposition has width {width}, not at most two")
    return decomposition


def verify_tree_decomposition(graph: nx.Graph, decomposition: TreeDecomposition) -> None:
    """Verify bag coverage, tree structure, and running intersection exactly."""

    bags = decomposition.bags
    tree = nx.Graph()
    tree.add_nodes_from(range(len(bags)))
    tree.add_edges_from(decomposition.tree_edges)
    if len(bags) != graph.number_of_nodes():
        raise WitnessBankError("decomposition has an unexpected bag count")
    if not nx.is_tree(tree):
        raise WitnessBankError("decomposition incidence graph is not a tree")
    covered = set().union(*(set(bag) for bag in bags))
    if covered != set(graph):
        raise WitnessBankError("decomposition does not cover every vertex")
    for left, right in graph.edges():
        if not any(left in bag and right in bag for bag in bags):
            raise WitnessBankError("decomposition does not cover every graph edge")
    for vertex in graph:
        containing = [index for index, bag in enumerate(bags) if vertex in bag]
        if not containing or not nx.is_connected(tree.subgraph(containing)):
            raise WitnessBankError("decomposition violates running intersection")
    if decomposition.width != max(len(bag) - 1 for bag in bags):
        raise WitnessBankError("recorded decomposition width is inconsistent")


def _canonical_graph_record(expanded: ExpandedBoundary) -> dict[str, Any]:
    """Content-address the deterministic expansion of an exact canonical key."""

    edges = [list(edge) for edge in sorted(tuple(sorted(edge)) for edge in expanded.graph.edges())]
    record = {
        "key": boundary_key_json(expanded.key),
        "vertices": expanded.graph.number_of_nodes(),
        "edges": edges,
    }
    return {**record, "sha256": canonical_sha256(record)}


def boundary_key_json(key: BoundaryKey) -> list[Any]:
    if key[0] == "one":
        return ["one", list(key[1]), list(key[2]), key[3]]
    return ["two", *key[1:]]


def _host_adjacency(host: nx.Graph) -> np.ndarray:
    if nx.number_of_selfloops(host):
        raise WitnessBankError("host must be loopless")
    nodes = tuple(sorted(host.nodes(), key=lambda node: (type(node).__name__, repr(node))))
    return nx.to_numpy_array(host, nodelist=nodes, dtype=object)


def _matrix_product(
    left: np.ndarray,
    right: np.ndarray,
    modulus: int | None,
) -> np.ndarray:
    output = left @ right
    return output if modulus is None else output % modulus


def integer_walk_powers(
    host: nx.Graph,
    maximum_length: int,
    *,
    modulus: int | None = None,
) -> tuple[np.ndarray, ...]:
    """Return exact Python-integer adjacency powers for a small host."""

    if type(maximum_length) is not int or maximum_length < 0:
        raise ValueError("maximum_length must be a nonnegative integer")
    if modulus is not None and (type(modulus) is not int or modulus <= 1):
        raise ValueError("modulus must be an integer greater than one")
    adjacency = _host_adjacency(host)
    order = len(adjacency)
    identity = np.eye(order, dtype=object)
    powers = [identity]
    for _ in range(maximum_length):
        powers.append(_matrix_product(powers[-1], adjacency, modulus))
    return tuple(powers)


def boundary_formula_hom_count(
    key: Sequence[Any],
    host: nx.Graph,
    *,
    modulus: int | None = None,
) -> int:
    """Evaluate either boundary grammar by its exact walk-matrix formula."""

    canonical = normalize_boundary_key(key)
    lengths: tuple[int, ...]
    if canonical[0] == "one":
        lengths = (*canonical[1], *canonical[2], canonical[3])
    else:
        lengths = canonical[1:]
    powers = integer_walk_powers(host, max(lengths), modulus=modulus)
    if canonical[0] == "one":
        _, pair_one, pair_two, cross = canonical
        first = powers[pair_one[0]] * powers[pair_one[1]]
        second = powers[pair_two[0]] * powers[pair_two[1]]
        contracted = _matrix_product(first, powers[cross], modulus)
        value = sum(int(item) for item in (contracted * second).flat)
    else:
        product_matrix = np.ones_like(powers[0], dtype=object)
        for length in canonical[1:]:
            product_matrix *= powers[length]
            if modulus is not None:
                product_matrix %= modulus
        value = sum(int(item) for item in product_matrix.flat)
    return value if modulus is None else value % modulus


def direct_hom_count(
    pattern: nx.Graph,
    host: nx.Graph,
    *,
    max_search_nodes: int = 2_000_000,
) -> int:
    """Count homomorphisms exactly by guarded backtracking on small hosts."""

    if max_search_nodes < 1:
        raise ValueError("max_search_nodes must be positive")
    if nx.number_of_selfloops(pattern) or nx.number_of_selfloops(host):
        raise WitnessBankError("small-host evaluator accepts loopless graphs only")
    pattern_vertices = tuple(pattern)
    host_vertices = tuple(host)
    host_neighbors = {vertex: set(host.neighbors(vertex)) for vertex in host_vertices}
    assigned: dict[Any, Any] = {}
    search_nodes = 0

    def choose_vertex() -> Any:
        remaining = [vertex for vertex in pattern_vertices if vertex not in assigned]
        return max(
            remaining,
            key=lambda vertex: (
                sum(neighbor in assigned for neighbor in pattern.neighbors(vertex)),
                pattern.degree(vertex),
                -pattern_vertices.index(vertex),
            ),
        )

    def visit() -> int:
        nonlocal search_nodes
        search_nodes += 1
        if search_nodes > max_search_nodes:
            raise ResourceRefusal(
                f"small-host backtracking exceeded {max_search_nodes:,} search nodes"
            )
        if len(assigned) == len(pattern_vertices):
            return 1
        vertex = choose_vertex()
        constrained = [neighbor for neighbor in pattern.neighbors(vertex) if neighbor in assigned]
        total = 0
        for image in host_vertices:
            if all(assigned[neighbor] in host_neighbors[image] for neighbor in constrained):
                assigned[vertex] = image
                total += visit()
                del assigned[vertex]
        return total

    if not pattern_vertices:
        return 1
    return visit()


@dataclass(frozen=True, slots=True)
class BankLimits:
    max_patterns: int = 1_000
    max_vertices_per_pattern: int = 64
    max_edges_per_pattern: int = 64
    max_total_payload_bytes: int = 64 * 1024 * 1024


DEFAULT_BANK_LIMITS = BankLimits()


@dataclass(frozen=True, slots=True)
class BankPreflight:
    patterns: int
    one_patterns: int
    two_patterns: int
    maximum_vertices: int
    maximum_edges: int
    maximum_path_length: int
    maximum_width: int
    estimated_total_payload_bytes: int
    bank_sha256: str
    expanded_graphs_sha256: str


def preflight_boundary_bank(
    boundary: Mapping[BoundaryKey, int],
    *,
    limits: BankLimits = DEFAULT_BANK_LIMITS,
) -> BankPreflight:
    """Expand and validate the complete bank sequentially under hard gates."""

    if len(boundary) > limits.max_patterns:
        raise ResourceRefusal("boundary bank exceeds the pattern-count gate")
    one_patterns = 0
    two_patterns = 0
    maximum_vertices = 0
    maximum_edges = 0
    maximum_path_length = 0
    maximum_width = 0
    estimated_payload = 0
    graph_records: list[dict[str, Any]] = []
    bank_records: list[dict[str, Any]] = []
    for key, coefficient in sorted(boundary.items(), key=lambda item: repr(item[0])):
        if type(coefficient) is not int or coefficient == 0:
            raise WitnessBankError("boundary bank contains a zero or non-integer coefficient")
        canonical = normalize_boundary_key(key)
        expanded = expand_boundary(canonical)
        if suppressed_boundary_key(expanded.graph) != canonical:
            raise WitnessBankError("expanded boundary failed canonical suppression roundtrip")
        decomposition = boundary_tree_decomposition(expanded)
        order = expanded.graph.number_of_nodes()
        size = expanded.graph.number_of_edges()
        if order > limits.max_vertices_per_pattern or size > limits.max_edges_per_pattern:
            raise ResourceRefusal("boundary pattern exceeds an order/size gate")
        lengths = (
            (*canonical[1], *canonical[2], canonical[3]) if canonical[0] == "one" else canonical[1:]
        )
        one_patterns += canonical[0] == "one"
        two_patterns += canonical[0] == "two"
        maximum_vertices = max(maximum_vertices, order)
        maximum_edges = max(maximum_edges, size)
        maximum_path_length = max(maximum_path_length, *lengths)
        maximum_width = max(maximum_width, decomposition.width)
        # Conservative retained CSR plus decomposition-index payload.  Python
        # object overhead is covered by the deliberately loose 64 MiB gate.
        estimated_payload += (order + 1) * 8 + 2 * size * 4
        estimated_payload += sum(len(bag) for bag in decomposition.bags) * 4
        estimated_payload += 2 * len(decomposition.tree_edges) * 4
        graph_records.append(_canonical_graph_record(expanded))
        bank_records.append({"key": boundary_key_json(canonical), "coefficient": coefficient})
    if estimated_payload > limits.max_total_payload_bytes:
        raise ResourceRefusal("boundary bank exceeds the estimated payload gate")
    return BankPreflight(
        patterns=len(boundary),
        one_patterns=one_patterns,
        two_patterns=two_patterns,
        maximum_vertices=maximum_vertices,
        maximum_edges=maximum_edges,
        maximum_path_length=maximum_path_length,
        maximum_width=maximum_width,
        estimated_total_payload_bytes=estimated_payload,
        bank_sha256=canonical_sha256(bank_records),
        expanded_graphs_sha256=canonical_sha256(graph_records),
    )


@dataclass(frozen=True, slots=True)
class LinePowerPullback:
    length: int
    diagonal_coefficient: int
    signless_polynomial_coefficients: tuple[int, ...]


def line_power_pullback(length: int) -> LinePowerPullback:
    """Compile the exact one-step incidence identity for ``A_L**length``.

    Coefficient ``j`` multiplies ``Q**j`` in ``P_length(Q)``.
    """

    if type(length) is not int or length < 1:
        raise ValueError("line-power length must be a positive integer")
    coefficients = tuple(
        comb(length, exponent + 1) * (-2) ** (length - exponent - 1) for exponent in range(length)
    )
    return LinePowerPullback(
        length=length,
        diagonal_coefficient=(-2) ** length,
        signless_polynomial_coefficients=coefficients,
    )


def incidence_line_power(host: nx.Graph, length: int) -> np.ndarray:
    """Evaluate the incidence identity exactly on one small explicit host."""

    compiled = line_power_pullback(length)
    nodes = tuple(sorted(host.nodes(), key=lambda node: (type(node).__name__, repr(node))))
    edges = tuple(sorted((nodes.index(left), nodes.index(right)) for left, right in host.edges()))
    incidence = np.zeros((len(nodes), len(edges)), dtype=object)
    for index, (left, right) in enumerate(edges):
        incidence[left, index] = 1
        incidence[right, index] = 1
    signless = incidence @ incidence.T
    polynomial = np.zeros_like(signless, dtype=object)
    power = np.eye(len(nodes), dtype=object)
    for coefficient in compiled.signless_polynomial_coefficients:
        polynomial += coefficient * power
        power = power @ signless
    return (
        compiled.diagonal_coefficient * np.eye(len(edges), dtype=object)
        + incidence.T @ polynomial @ incidence
    )


@dataclass(frozen=True, slots=True)
class ImplicitL4Design:
    key: BoundaryKey
    depth: int
    branch_factors: int
    branch_lengths: tuple[int, ...]
    one_step_binary_summands: int
    naive_outer_choice_sequences: int
    exact_identity: str
    compiler_state: str
    executable: bool
    refusal_reason: str


def implicit_l4_design(key: Sequence[Any], *, depth: int = 4) -> ImplicitL4Design:
    """Return the compile plan for an exact, non-materializing evaluator.

    The returned plan is intentionally non-executable in phase one.  The
    incidence identity is exact, but substituting it recursively introduces
    signless-Laplacian walks, diagonal degree factors, endpoint incidences,
    and equality components.  A sound evaluator must canonicalize those
    tensors and eliminate completed indices after every step.  Merely
    multiplying the displayed raw summand count would omit these factors.
    """

    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be positive")
    canonical = normalize_boundary_key(key)
    lengths = (
        (*canonical[1], *canonical[2], canonical[3]) if canonical[0] == "one" else canonical[1:]
    )
    factors = len(lengths)
    return ImplicitL4Design(
        key=canonical,
        depth=depth,
        branch_factors=factors,
        branch_lengths=tuple(lengths),
        one_step_binary_summands=2**factors,
        naive_outer_choice_sequences=2 ** (factors * depth),
        exact_identity=("A_L^ell=(-2)^ell*I+B^T*P_ell(D+A)*B; P_ell(x)=((x-2)^ell-(-2)^ell)/x"),
        compiler_state=(
            "canonical equality partition + endpoint-incidence atoms + "
            "signless-walk factors + diagonal degree monomials + modular coefficient"
        ),
        executable=False,
        refusal_reason=(
            "phase one validates the exact one-step identity only; recursive tensor "
            "canonicalization, early elimination, and a measured memory gate are required"
        ),
    )


def known_witness_controls() -> dict[str, dict[str, Any]]:
    return {
        "pair333": {
            "key": boundary_key_json(normalize_boundary_key(PAIR333_KEY)),
            "published_right_minus_left": -64,
        },
        "pair336": {
            "key": boundary_key_json(normalize_boundary_key(PAIR336_KEY)),
            "published_right_minus_left": -144,
        },
    }


def audit(
    *,
    h26_source: Path = DEFAULT_H26_SOURCE,
    absorbing_source: Path = DEFAULT_ABSORBING_SOURCE,
    limits: BankLimits = DEFAULT_BANK_LIMITS,
) -> dict[str, Any]:
    """Build and validate the phase-one bank; perform no BREC evaluation."""

    terms = load_h26_terms(h26_source)
    absorbing_sha256 = verify_absorbing_source(absorbing_source)
    hits = h26_first_hits(terms)
    boundary = dict(hits[-1].boundary)
    preflight = preflight_boundary_bank(boundary, limits=limits)
    priority = expand_boundary(H26_PRIORITY_KEY)
    priority_decomposition = boundary_tree_decomposition(priority)
    design = implicit_l4_design(H26_PRIORITY_KEY)
    return {
        "schema": SCHEMA,
        "source": {
            "h26": {"path": str(h26_source), "sha256": file_sha256(h26_source)},
            "absorbing_transition": {
                "path": str(absorbing_source),
                "sha256": absorbing_sha256,
            },
        },
        "h26": {
            "terms": len(terms),
            "coefficient_profile": dict(
                sorted(Counter(coefficient for _, coefficient in terms).items())
            ),
            "first_hits": [
                {
                    "depth": record.depth,
                    "pure_support": record.pure_support,
                    "boundary_support": len(record.boundary),
                }
                for record in hits
            ],
            "priority": {
                "key": boundary_key_json(H26_PRIORITY_KEY),
                "coefficient": boundary[H26_PRIORITY_KEY],
                "vertices": priority.graph.number_of_nodes(),
                "edges": priority.graph.number_of_edges(),
                "treewidth_upper_bound": priority_decomposition.width,
            },
        },
        "preflight": {
            field: getattr(preflight, field) for field in BankPreflight.__dataclass_fields__
        },
        "known_r3_controls": known_witness_controls(),
        "implicit_l4_design": {
            field: (boundary_key_json(design.key) if field == "key" else getattr(design, field))
            for field in ImplicitL4Design.__dataclass_fields__
        },
        "scope": (
            "Exact phase-one source bank, simple-graph expansion, width-two decompositions, "
            "and small-host evaluators only. No pair326 run and no implicit L4 production "
            "evaluation are claimed. The cyclomatic-three bank is inapplicable to the "
            "treewidth-four CFI pair354."
        ),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h26-source", type=Path, default=DEFAULT_H26_SOURCE)
    parser.add_argument("--absorbing-source", type=Path, default=DEFAULT_ABSORBING_SOURCE)
    parser.add_argument("--max-patterns", type=int, default=DEFAULT_BANK_LIMITS.max_patterns)
    parser.add_argument(
        "--max-vertices-per-pattern",
        type=int,
        default=DEFAULT_BANK_LIMITS.max_vertices_per_pattern,
    )
    parser.add_argument(
        "--max-edges-per-pattern",
        type=int,
        default=DEFAULT_BANK_LIMITS.max_edges_per_pattern,
    )
    parser.add_argument(
        "--max-total-payload-bytes",
        type=int,
        default=DEFAULT_BANK_LIMITS.max_total_payload_bytes,
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    limits = BankLimits(
        max_patterns=args.max_patterns,
        max_vertices_per_pattern=args.max_vertices_per_pattern,
        max_edges_per_pattern=args.max_edges_per_pattern,
        max_total_payload_bytes=args.max_total_payload_bytes,
    )
    print(
        json.dumps(
            audit(
                h26_source=args.h26_source,
                absorbing_source=args.absorbing_source,
                limits=limits,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
