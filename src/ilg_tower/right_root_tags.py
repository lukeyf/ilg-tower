"""Exact rooted tag banks for endpoint-native line-graph hosts.

Let ``Y=L(H)`` and let ``B`` be the unsigned vertex--edge incidence matrix
of the finite simple graph ``H``.  The adjacency matrix of ``Y`` is

``X = B.T @ B - 2 I``.

This module evaluates a deterministic bank of small rooted trees and
unicyclic graphs on point-orbit representatives of ``Y``.  Tree messages are
shared by canonical rooted subtree, and the rooted cycle counts for lengths
three through five share three batched applications of ``X``.  Arithmetic is
exact modulo the declared modulus.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from .line_hom_column import UINT64_MAX, _validate_modulus
from .rooted_gluing import RootedGraphInput, validate_rooted_graph

TreeShape = tuple["TreeShape", ...]

TREE_MAX_VERTICES = 7
ATTACHMENT_MAX_VERTICES = 4
CYCLE_LENGTHS = (3, 4, 5)
CANONICAL_POINT_ORBITS = 1_061
CANONICAL_TARGET_VERTICES = 400_110
CANONICAL_ROOT_VERTICES = 19_926
CANONICAL_BASE_CANDIDATES = 32
INCIDENCE_GATHER_CHUNK = 65_536


class RightRootTagError(RuntimeError):
    """A tag, endpoint carrier, orbit partition, or arithmetic gate failed."""


class RightRootTagResourceError(RightRootTagError):
    """A declared work or memory gate refused a tag-bank evaluation."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RightRootTagError(message)


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def tree_vertices(shape: TreeShape) -> int:
    return 1 + sum(tree_vertices(child) for child in shape)


def tree_code(shape: TreeShape) -> str:
    children = sorted(tree_code(child) for child in shape)
    return "(" + "".join(children) + ")"


def parse_tree_code(code: str) -> TreeShape:
    """Parse and canonically validate one balanced-parenthesis rooted tree."""

    if not isinstance(code, str) or not code:
        raise ValueError("tree code must be a nonempty string")

    def parse(offset: int) -> tuple[TreeShape, int]:
        if offset >= len(code) or code[offset] != "(":
            raise ValueError("tree code must start every node with '('")
        offset += 1
        children: list[TreeShape] = []
        while offset < len(code) and code[offset] == "(":
            child, offset = parse(offset)
            children.append(child)
        if offset >= len(code) or code[offset] != ")":
            raise ValueError("tree code has unbalanced parentheses")
        shape = tuple(children)
        if tuple(sorted(shape, key=tree_code)) != shape:
            raise ValueError("rooted children are not in canonical order")
        return shape, offset + 1

    shape, stop = parse(0)
    if stop != len(code) or tree_code(shape) != code:
        raise ValueError("tree code has trailing or noncanonical content")
    return shape


@cache
def rooted_tree_shapes(vertices: int) -> tuple[TreeShape, ...]:
    """Enumerate all unlabeled rooted trees of one exact order canonically."""

    if type(vertices) is not int or vertices < 1:
        raise ValueError("vertices must be a positive integer")
    if vertices == 1:
        return ((),)
    catalog = tuple(shape for order in range(1, vertices) for shape in rooted_tree_shapes(order))
    sizes = tuple(tree_vertices(shape) for shape in catalog)
    output: set[TreeShape] = set()

    def visit(start: int, remaining: int, children: tuple[TreeShape, ...]) -> None:
        if remaining == 0:
            output.add(tuple(sorted(children, key=tree_code)))
            return
        for index in range(start, len(catalog)):
            size = sizes[index]
            if size <= remaining:
                visit(index, remaining - size, (*children, catalog[index]))

    visit(0, vertices - 1, ())
    return tuple(sorted(output, key=tree_code))


def _tree_graph(shape: TreeShape) -> tuple[int, tuple[tuple[int, int], ...]]:
    edges: list[tuple[int, int]] = []
    cursor = 0

    def expand(node: TreeShape, parent: int | None) -> int:
        nonlocal cursor
        vertex = cursor
        cursor += 1
        if parent is not None:
            edges.append(tuple(sorted((parent, vertex))))
        for child in node:
            expand(child, vertex)
        return vertex

    root = expand(shape, None)
    _require(root == 0 and cursor == tree_vertices(shape), "tree expansion changed order")
    return cursor, tuple(sorted(edges))


def _tree_decomposition(
    vertices: int,
    edges: tuple[tuple[int, int], ...],
    *,
    root: int = 0,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...]]:
    if vertices == 1:
        return ((root,),), ()
    adjacency = [[] for _ in range(vertices)]
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    parent = [-1] * vertices
    order = [root]
    for vertex in order:
        for neighbor in sorted(adjacency[vertex]):
            if neighbor != parent[vertex]:
                _require(parent[neighbor] == -1, "tree decomposition input contains a cycle")
                parent[neighbor] = vertex
                order.append(neighbor)
    _require(len(order) == vertices, "tree decomposition input is disconnected")
    children = tuple(vertex for vertex in range(vertices) if vertex != root)
    bags = tuple(tuple(sorted((parent[child], child))) for child in children)
    bag_of = {child: index for index, child in enumerate(children)}
    tree_edges: list[tuple[int, int]] = []
    root_children = sorted(vertex for vertex in adjacency[root] if parent[vertex] == root)
    for child in root_children[1:]:
        tree_edges.append(tuple(sorted((bag_of[root_children[0]], bag_of[child]))))
    for vertex in range(vertices):
        if vertex == root:
            continue
        vertex_children = sorted(
            neighbor for neighbor in adjacency[vertex] if parent[neighbor] == vertex
        )
        for child in vertex_children:
            tree_edges.append(tuple(sorted((bag_of[vertex], bag_of[child]))))
    return bags, tuple(sorted(tree_edges))


def _rooted_graph(
    identifier: str,
    vertices: int,
    edges: tuple[tuple[int, int], ...],
    bags: tuple[tuple[int, ...], ...],
    tree_edges: tuple[tuple[int, int], ...],
) -> RootedGraphInput:
    graph = RootedGraphInput(
        identifier=identifier,
        vertices=vertices,
        edges=edges,
        root=0,
        bags=bags,
        tree_edges=tree_edges,
        graph_sha256=_canonical_sha256(edges),
        decomposition_sha256=_canonical_sha256({"bags": bags, "tree_edges": tree_edges}),
    )
    validate_rooted_graph(graph)
    return graph


def rooted_tree_graph(identifier: str, shape: TreeShape) -> RootedGraphInput:
    vertices, edges = _tree_graph(shape)
    bags, tree_edges = _tree_decomposition(vertices, edges)
    return _rooted_graph(identifier, vertices, edges, bags, tree_edges)


def rooted_unicyclic_graph(
    identifier: str,
    cycle_length: int,
    attachment: TreeShape,
) -> RootedGraphInput:
    """Return ``C_cycle_length`` one-point-unioned with a rooted tree at root zero."""

    if type(cycle_length) is not int or cycle_length < 3:
        raise ValueError("a simple cycle must have length at least three")
    tree_order, tree_edges = _tree_graph(attachment)
    mapping = {0: 0}
    for vertex in range(1, tree_order):
        mapping[vertex] = cycle_length + vertex - 1
    cycle_edges = [tuple(sorted((vertex, vertex + 1))) for vertex in range(cycle_length - 1)]
    cycle_edges.append((0, cycle_length - 1))
    mapped_tree_edges = [
        tuple(sorted((mapping[left], mapping[right]))) for left, right in tree_edges
    ]
    edges = tuple(sorted((*cycle_edges, *mapped_tree_edges)))
    cycle_bags = tuple(
        tuple(sorted((0, vertex, vertex + 1))) for vertex in range(1, cycle_length - 1)
    )
    cycle_tree_edges = tuple((index, index + 1) for index in range(len(cycle_bags) - 1))
    if tree_order == 1:
        bags = cycle_bags
        decomposition_edges = cycle_tree_edges
    else:
        raw_tree_bags, raw_tree_decomposition = _tree_decomposition(tree_order, tree_edges)
        mapped_bags = tuple(
            tuple(sorted(mapping[vertex] for vertex in bag)) for bag in raw_tree_bags
        )
        offset = len(cycle_bags)
        mapped_decomposition = tuple(
            tuple(sorted((offset + left, offset + right))) for left, right in raw_tree_decomposition
        )
        root_bag = next(index for index, bag in enumerate(mapped_bags) if 0 in bag)
        bags = (*cycle_bags, *mapped_bags)
        decomposition_edges = tuple(
            sorted((*cycle_tree_edges, *mapped_decomposition, (0, offset + root_bag)))
        )
    vertices = cycle_length + tree_order - 1
    return _rooted_graph(identifier, vertices, edges, bags, decomposition_edges)


def _tree_family(graph: RootedGraphInput) -> str:
    degrees = [0] * graph.vertices
    for left, right in graph.edges:
        degrees[left] += 1
        degrees[right] += 1
    if max(degrees) <= 2:
        return "rooted_path"
    if sum(degree > 1 for degree in degrees) == 1:
        return "rooted_star"
    return "rooted_tree"


@dataclass(frozen=True, slots=True)
class RightRootTag:
    identifier: str
    priority: int
    family: str
    tree_code: str
    cycle_length: int | None
    graph: RootedGraphInput

    @property
    def cyclomatic_number(self) -> int:
        return len(self.graph.edges) - self.graph.vertices + 1

    def record(self) -> dict[str, Any]:
        return {
            "identifier": self.identifier,
            "priority": self.priority,
            "family": self.family,
            "tree_code": self.tree_code,
            "cycle_length": self.cycle_length,
            "graph": {
                "vertices": self.graph.vertices,
                "edges": len(self.graph.edges),
                "cyclomatic_number": self.cyclomatic_number,
                "root": self.graph.root,
                "edge_list": [list(edge) for edge in self.graph.edges],
                "edge_list_sha256": self.graph.graph_sha256,
            },
            "tree_decomposition": {
                "width": max(len(bag) for bag in self.graph.bags) - 1,
                "bags": [list(bag) for bag in self.graph.bags],
                "tree_edges": [list(edge) for edge in self.graph.tree_edges],
                "certificate_sha256": self.graph.decomposition_sha256,
            },
        }


def build_right_root_tag_bank() -> tuple[RightRootTag, ...]:
    specifications: list[tuple[str, TreeShape, int | None, RootedGraphInput]] = []
    for vertices in range(2, TREE_MAX_VERTICES + 1):
        provisional: list[tuple[str, TreeShape, int | None, RootedGraphInput]] = []
        for shape in rooted_tree_shapes(vertices):
            code = tree_code(shape)
            digest = hashlib.sha256(code.encode("ascii")).hexdigest()[:12]
            identifier = f"tag_tree_n{vertices:02d}_{digest}"
            graph = rooted_tree_graph(identifier, shape)
            provisional.append((_tree_family(graph), shape, None, graph))
        family_order = {"rooted_path": 0, "rooted_star": 1, "rooted_tree": 2}
        specifications.extend(
            sorted(provisional, key=lambda item: (family_order[item[0]], tree_code(item[1])))
        )
    for total_vertices in range(3, 3 + ATTACHMENT_MAX_VERTICES + max(CYCLE_LENGTHS)):
        for cycle_length in CYCLE_LENGTHS:
            for attachment_vertices in range(1, ATTACHMENT_MAX_VERTICES + 1):
                if cycle_length + attachment_vertices - 1 != total_vertices:
                    continue
                for shape in rooted_tree_shapes(attachment_vertices):
                    code = tree_code(shape)
                    payload = f"C{cycle_length}:{code}"
                    digest = hashlib.sha256(payload.encode("ascii")).hexdigest()[:12]
                    identifier = f"tag_unicycle_c{cycle_length}_t{attachment_vertices:02d}_{digest}"
                    graph = rooted_unicyclic_graph(identifier, cycle_length, shape)
                    specifications.append(("rooted_unicyclic", shape, cycle_length, graph))
    output = tuple(
        RightRootTag(
            identifier=graph.identifier,
            priority=priority,
            family=family,
            tree_code=tree_code(shape),
            cycle_length=cycle_length,
            graph=graph,
        )
        for priority, (family, shape, cycle_length, graph) in enumerate(specifications)
    )
    _require(len({tag.identifier for tag in output}) == len(output), "tag identifiers collide")
    _require(len({tag.graph.graph_sha256 for tag in output}) == len(output), "rooted tags collide")
    for tag in output:
        validate_rooted_graph(tag.graph)
        _require(tag.graph.root == 0 and tag.cyclomatic_number in {0, 1}, "bad tag graph")
    return output


@dataclass(frozen=True, slots=True)
class RightRootTagLimits:
    max_tags: int = 128
    max_combined_candidates: int = 4_096
    max_q_scalar_matvecs: int = 4_000
    max_q_block_matvecs: int = 512
    max_endpoint_column_updates: int = 3_500_000_000
    max_cycle_dot_multiplications: int = 1_500_000_000
    max_active_numeric_bytes: int = 128 * 1024**2
    max_receipt_bytes: int = 4 * 1024**2

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class RightRootTagPreflight:
    root_vertices: int
    target_vertices: int
    point_orbits: int
    base_candidates: int
    tree_tags: int
    path_tags: int
    star_tags: int
    other_tree_tags: int
    unicyclic_tags: int
    tags: int
    combined_candidates: int
    invariant_batch_size: int
    cycle_batch_size: int
    invariant_q_scalar_matvecs: int
    invariant_q_block_matvecs: int
    cycle_q_scalar_matvecs: int
    cycle_q_block_matvecs: int
    q_scalar_matvecs: int
    q_block_matvecs: int
    endpoint_column_updates: int
    cycle_dot_multiplications: int
    tag_orbit_hadamard_multiplications: int
    weighted_combination_multiplications: int
    incidence_phase_bytes: int
    cycle_dot_phase_bytes: int
    other_retained_bytes: int
    active_numeric_bytes: int
    tag_receipt_bytes_per_side: int
    residue_receipt_bytes: int
    admitted: bool
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            field: list(value) if isinstance(value, tuple) else value
            for field, value in ((name, getattr(self, name)) for name in self.__dataclass_fields__)
        }


def preflight_right_root_tags(
    root_vertices: int,
    target_vertices: int,
    point_orbits: int,
    *,
    base_candidates: int,
    invariant_batch_size: int = 8,
    cycle_batch_size: int = 8,
    limits: RightRootTagLimits | None = None,
) -> RightRootTagPreflight:
    limits = limits or RightRootTagLimits()
    values = (
        root_vertices,
        target_vertices,
        point_orbits,
        base_candidates,
        invariant_batch_size,
        cycle_batch_size,
    )
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("carrier sizes, candidate count, and batches must be positive integers")
    tags = build_right_root_tag_bank()
    tree_tags = sum(tag.cyclomatic_number == 0 for tag in tags)
    path_tags = sum(tag.family == "rooted_path" for tag in tags)
    star_tags = sum(tag.family == "rooted_star" for tag in tags)
    other_tree_tags = sum(tag.family == "rooted_tree" for tag in tags)
    unicyclic_tags = sum(tag.cyclomatic_number == 1 for tag in tags)
    invariant_counts = tuple(
        len(rooted_tree_shapes(order)) for order in range(1, TREE_MAX_VERTICES)
    )
    invariant_scalar = sum(invariant_counts)
    invariant_blocks = sum(math.ceil(count / invariant_batch_size) for count in invariant_counts)
    cycle_scalar = len(CYCLE_LENGTHS) * point_orbits
    cycle_blocks = len(CYCLE_LENGTHS) * math.ceil(point_orbits / cycle_batch_size)
    scalar_matvecs = invariant_scalar + cycle_scalar
    block_matvecs = invariant_blocks + cycle_blocks
    endpoint_updates = 2 * target_vertices * scalar_matvecs
    cycle_dot_multiplications = len(CYCLE_LENGTHS) * target_vertices * point_orbits
    tree_shapes = tuple(
        shape for order in range(2, TREE_MAX_VERTICES + 1) for shape in rooted_tree_shapes(order)
    )
    tree_hadamards = point_orbits * sum(len(shape) for shape in tree_shapes)
    unicycle_hadamards = point_orbits * unicyclic_tags
    tag_hadamards = tree_hadamards + unicycle_hadamards
    combined = len(tags) * base_candidates
    weighted_multiplications = len(tags) * point_orbits * (base_candidates + 1)
    dense_block = target_vertices * cycle_batch_size * 8
    incidence_accumulator = root_vertices * cycle_batch_size * 8
    incidence_gather_chunk = min(target_vertices, INCIDENCE_GATHER_CHUNK) * cycle_batch_size * 8
    carrier_arrays = 2 * target_vertices * 8 + target_vertices * 8 + point_orbits * 16
    tag_arrays = len(tags) * point_orbits * 8
    base_array = base_candidates * point_orbits * 8
    output_array = combined * 8
    incidence_phase = 2 * dense_block + incidence_accumulator + incidence_gather_chunk
    cycle_dot_phase = 3 * dense_block
    other_retained = carrier_arrays + tag_arrays + base_array + output_array
    active_bytes = max(incidence_phase, cycle_dot_phase) + other_retained
    tag_receipt = tag_arrays
    residue_receipt = 2 * output_array
    reasons: list[str] = []
    checks = (
        (len(tags), limits.max_tags, "tags"),
        (combined, limits.max_combined_candidates, "combined candidates"),
        (scalar_matvecs, limits.max_q_scalar_matvecs, "scalar Q matvecs"),
        (block_matvecs, limits.max_q_block_matvecs, "block Q matvecs"),
        (endpoint_updates, limits.max_endpoint_column_updates, "endpoint-column updates"),
        (
            cycle_dot_multiplications,
            limits.max_cycle_dot_multiplications,
            "cycle dot multiplications",
        ),
        (active_bytes, limits.max_active_numeric_bytes, "active numeric bytes"),
        (2 * tag_receipt + residue_receipt, limits.max_receipt_bytes, "receipt bytes"),
    )
    for observed, maximum, label in checks:
        if observed > maximum:
            reasons.append(f"{observed:,} {label} exceed cap {maximum:,}")
    return RightRootTagPreflight(
        root_vertices=root_vertices,
        target_vertices=target_vertices,
        point_orbits=point_orbits,
        base_candidates=base_candidates,
        tree_tags=tree_tags,
        path_tags=path_tags,
        star_tags=star_tags,
        other_tree_tags=other_tree_tags,
        unicyclic_tags=unicyclic_tags,
        tags=len(tags),
        combined_candidates=combined,
        invariant_batch_size=invariant_batch_size,
        cycle_batch_size=cycle_batch_size,
        invariant_q_scalar_matvecs=invariant_scalar,
        invariant_q_block_matvecs=invariant_blocks,
        cycle_q_scalar_matvecs=cycle_scalar,
        cycle_q_block_matvecs=cycle_blocks,
        q_scalar_matvecs=scalar_matvecs,
        q_block_matvecs=block_matvecs,
        endpoint_column_updates=endpoint_updates,
        cycle_dot_multiplications=cycle_dot_multiplications,
        tag_orbit_hadamard_multiplications=tag_hadamards,
        weighted_combination_multiplications=weighted_multiplications,
        incidence_phase_bytes=incidence_phase,
        cycle_dot_phase_bytes=cycle_dot_phase,
        other_retained_bytes=other_retained,
        active_numeric_bytes=active_bytes,
        tag_receipt_bytes_per_side=tag_receipt,
        residue_receipt_bytes=residue_receipt,
        admitted=not reasons,
        rejection_reasons=tuple(reasons),
    )


def _validate_carrier(
    endpoints: object,
    orbit_labels: object,
    orbit_representatives: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    raw_endpoints = np.asarray(endpoints)
    raw_labels = np.asarray(orbit_labels)
    raw_representatives = np.asarray(orbit_representatives)
    _require(
        raw_endpoints.ndim == 2
        and raw_endpoints.shape[1] == 2
        and raw_endpoints.dtype.kind in {"i", "u"},
        "endpoints must be an integer E-by-2 array",
    )
    _require(
        raw_labels.ndim == 1
        and len(raw_labels) == len(raw_endpoints)
        and raw_labels.dtype.kind in {"i", "u"},
        "orbit labels must cover every target vertex",
    )
    _require(
        raw_representatives.ndim == 1
        and len(raw_representatives)
        and raw_representatives.dtype.kind in {"i", "u"},
        "orbit representatives must be a nonempty integer vector",
    )
    checked_endpoints = np.asarray(raw_endpoints, dtype=np.int64)
    checked_labels = np.asarray(raw_labels, dtype=np.int64)
    checked_representatives = np.asarray(raw_representatives, dtype=np.int64)
    _require(
        len(checked_endpoints)
        and int(checked_endpoints.min()) >= 0
        and bool(np.all(checked_endpoints[:, 0] < checked_endpoints[:, 1])),
        "endpoint rows must be canonical nonloops",
    )
    permutation = np.lexsort((checked_endpoints[:, 1], checked_endpoints[:, 0]))
    _require(
        np.array_equal(permutation, np.arange(len(checked_endpoints))),
        "endpoint carrier is not in canonical lexicographic order",
    )
    duplicates = len(checked_endpoints) > 1 and bool(
        np.any(np.all(checked_endpoints[1:] == checked_endpoints[:-1], axis=1))
    )
    _require(not duplicates, "endpoint carrier has duplicate edges")
    root_vertices = int(checked_endpoints.max()) + 1
    orbit_count = len(checked_representatives)
    _require(
        int(checked_labels.min()) == 0
        and int(checked_labels.max()) == orbit_count - 1
        and np.array_equal(
            checked_labels[checked_representatives], np.arange(orbit_count, dtype=np.int64)
        ),
        "orbit labels and representatives disagree",
    )
    return checked_endpoints, checked_labels, checked_representatives, root_vertices


def incidence_line_matvec(
    endpoints: np.ndarray,
    values: np.ndarray,
    modulus: int,
    *,
    root_vertices: int | None = None,
) -> np.ndarray:
    """Compute ``(B.T B - 2I) values`` exactly modulo ``modulus``."""

    checked_modulus = _validate_modulus(modulus)
    edge_array = np.asarray(endpoints, dtype=np.int64)
    matrix = np.asarray(values, dtype=np.uint64)
    was_vector = matrix.ndim == 1
    if was_vector:
        matrix = matrix[:, None]
    _require(
        matrix.ndim == 2 and len(matrix) == len(edge_array),
        "line-matvec values must have one row per endpoint edge",
    )
    _require(not matrix.size or int(matrix.max()) < checked_modulus, "values are not reduced")
    vertices = int(edge_array.max()) + 1 if root_vertices is None else root_vertices
    _require(vertices >= int(edge_array.max()) + 1, "root vertex count truncates endpoints")
    accumulator = np.zeros((vertices, matrix.shape[1]), dtype=np.uint64)
    np.add.at(accumulator, edge_array[:, 0], matrix)
    np.add.at(accumulator, edge_array[:, 1], matrix)
    output = np.take(accumulator, edge_array[:, 0], axis=0)
    for start in range(0, len(edge_array), INCIDENCE_GATHER_CHUNK):
        stop = min(len(edge_array), start + INCIDENCE_GATHER_CHUNK)
        output[start:stop] += accumulator[edge_array[start:stop, 1]]
    _require(bool(np.all(output >= matrix)), "first incidence subtraction would underflow")
    output -= matrix
    _require(bool(np.all(output >= matrix)), "second incidence subtraction would underflow")
    output -= matrix
    output %= np.uint64(checked_modulus)
    return output[:, 0] if was_vector else output


def _invariant_line_matvec(
    endpoints: np.ndarray,
    labels: np.ndarray,
    representatives: np.ndarray,
    values: np.ndarray,
    modulus: int,
    *,
    root_vertices: int,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.uint64)
    was_vector = matrix.ndim == 1
    if was_vector:
        matrix = matrix[:, None]
    _require(matrix.shape[0] == len(representatives), "orbit-vector row count changed")
    full = matrix[labels]
    transformed = incidence_line_matvec(
        endpoints,
        full,
        modulus,
        root_vertices=root_vertices,
    )
    orbit_values = transformed[representatives]
    _require(
        np.array_equal(transformed, orbit_values[labels]),
        "declared point partition is not invariant under line adjacency",
    )
    return orbit_values[:, 0] if was_vector else orbit_values


def _column_dot_mod(left: np.ndarray, right: np.ndarray, modulus: int) -> np.ndarray:
    _require(left.shape == right.shape and left.ndim == 2, "column dot shapes disagree")
    safe_chunk = max(1, UINT64_MAX // ((modulus - 1) ** 2))
    totals = np.zeros(left.shape[1], dtype=np.uint64)
    word = np.uint64(modulus)
    for start in range(0, left.shape[0], safe_chunk):
        stop = min(left.shape[0], start + safe_chunk)
        products = left[start:stop] * right[start:stop]
        totals += np.sum(products, axis=0, dtype=np.uint64) % word
        totals %= word
    return totals


def evaluate_right_root_tag_orbits(
    endpoints: object,
    orbit_labels: object,
    orbit_representatives: object,
    *,
    modulus: int,
    invariant_batch_size: int = 8,
    cycle_batch_size: int = 8,
) -> np.ndarray:
    """Return the canonical tag-by-orbit rooted homomorphism matrix."""

    checked_modulus = _validate_modulus(modulus)
    if type(invariant_batch_size) is not int or invariant_batch_size < 1:
        raise ValueError("invariant_batch_size must be positive")
    if type(cycle_batch_size) is not int or cycle_batch_size < 1:
        raise ValueError("cycle_batch_size must be positive")
    edge_array, labels, representatives, root_vertices = _validate_carrier(
        endpoints, orbit_labels, orbit_representatives
    )
    orbit_count = len(representatives)
    word = np.uint64(checked_modulus)
    leaf: TreeShape = ()
    tree_values: dict[TreeShape, np.ndarray] = {leaf: np.ones(orbit_count, dtype=np.uint64)}
    messages: dict[TreeShape, np.ndarray] = {}
    for order in range(1, TREE_MAX_VERTICES + 1):
        current = rooted_tree_shapes(order)
        if order > 1:
            for shape in current:
                value = np.ones(orbit_count, dtype=np.uint64)
                for child in shape:
                    value *= messages[child]
                    value %= word
                tree_values[shape] = value
        if order < TREE_MAX_VERTICES:
            for start in range(0, len(current), invariant_batch_size):
                batch = current[start : start + invariant_batch_size]
                matrix = np.column_stack([tree_values[shape] for shape in batch])
                transformed = _invariant_line_matvec(
                    edge_array,
                    labels,
                    representatives,
                    matrix,
                    checked_modulus,
                    root_vertices=root_vertices,
                )
                for column, shape in enumerate(batch):
                    messages[shape] = np.asarray(transformed[:, column], dtype=np.uint64).copy()

    bank = build_right_root_tag_bank()
    output = np.empty((len(bank), orbit_count), dtype=np.uint64)
    tree_priority: dict[TreeShape, int] = {}
    cycle_priority: dict[int, int] = {}
    for tag in bank:
        shape = parse_tree_code(tag.tree_code)
        if tag.cycle_length is None:
            output[tag.priority] = tree_values[shape]
            tree_priority[shape] = tag.priority
        elif shape == leaf:
            cycle_priority[tag.cycle_length] = tag.priority
    _require(
        set(cycle_priority) == set(CYCLE_LENGTHS),
        "the cycle-only output rows are missing",
    )
    # The large three-dense-array cycle phase retains only the final tag
    # matrix.  Tree dictionaries are deliberately released first so the
    # production payload bound is a true simultaneous-live bound.
    del messages, tree_values

    for start in range(0, orbit_count, cycle_batch_size):
        stop = min(orbit_count, start + cycle_batch_size)
        batch = stop - start
        delta = np.zeros((len(edge_array), batch), dtype=np.uint64)
        delta[representatives[start:stop], np.arange(batch)] = 1
        first = incidence_line_matvec(
            edge_array, delta, checked_modulus, root_vertices=root_vertices
        )
        del delta
        second = incidence_line_matvec(
            edge_array, first, checked_modulus, root_vertices=root_vertices
        )
        output[cycle_priority[3], start:stop] = _column_dot_mod(first, second, checked_modulus)
        output[cycle_priority[4], start:stop] = _column_dot_mod(second, second, checked_modulus)
        del first
        third = incidence_line_matvec(
            edge_array, second, checked_modulus, root_vertices=root_vertices
        )
        output[cycle_priority[5], start:stop] = _column_dot_mod(second, third, checked_modulus)
        del second, third

    for tag in bank:
        shape = parse_tree_code(tag.tree_code)
        if tag.cycle_length is None or shape == leaf:
            continue
        np.multiply(
            output[cycle_priority[tag.cycle_length]],
            output[tree_priority[shape]],
            out=output[tag.priority],
        )
        output[tag.priority] %= word
    return output


def combine_tagged_contributions(
    base_contributions: object,
    tag_contributions: object,
    orbit_weights: object,
    modulus: int,
) -> np.ndarray:
    """Return tag-major/base-minor hom residues for root-attached witnesses."""

    checked_modulus = _validate_modulus(modulus)
    base = np.asarray(base_contributions, dtype=np.uint64)
    tags = np.asarray(tag_contributions, dtype=np.uint64)
    weights = np.asarray(orbit_weights, dtype=np.uint64)
    _require(
        base.ndim == tags.ndim == 2
        and weights.ndim == 1
        and base.shape[1] == tags.shape[1] == len(weights),
        "base, tag, and orbit-weight axes disagree",
    )
    _require(
        (not base.size or int(base.max()) < checked_modulus)
        and (not tags.size or int(tags.max()) < checked_modulus),
        "a rooted contribution is not reduced",
    )
    safe_terms = UINT64_MAX // ((checked_modulus - 1) ** 2)
    _require(len(weights) <= safe_terms, "uint64 matrix products need orbit chunking")
    weighted_tags = tags * (weights[None, :] % np.uint64(checked_modulus))
    weighted_tags %= np.uint64(checked_modulus)
    totals = weighted_tags @ base.T
    totals %= np.uint64(checked_modulus)
    return np.asarray(totals, dtype="<u8", order="C").reshape(-1)


def right_root_tag_bank_record() -> dict[str, Any]:
    tags = build_right_root_tag_bank()
    records = [tag.record() for tag in tags]
    record: dict[str, Any] = {
        "schema": "ilg-tower-right-root-tag-bank-v1",
        "grammar": {
            "tree": "all unlabeled rooted trees on 2 through 7 vertices",
            "unicyclic": (
                "one-point union at root zero of C_l, l in {3,4,5}, and every "
                "unlabeled rooted tree on 1 through 4 vertices"
            ),
            "tree_message": "t_(rooted tree)=product_child X t_child",
            "line_adjacency": "X=B^T B-2I on the L3 endpoint carrier",
            "cycle_message": {
                "C3": "diag(X^3)=column_dot(Xe,X^2e)",
                "C4": "diag(X^4)=column_dot(X^2e,X^2e)",
                "C5": "diag(X^5)=column_dot(X^2e,X^3e)",
            },
        },
        "ordering": (
            "trees by vertex count, then rooted path/star/other family, then canonical "
            "rooted-tree code; unicyclic tags by total vertices, cycle length, attachment "
            "order, and canonical rooted-tree code"
        ),
        "root_semantics": (
            "identify tag vertex zero only with the PHC fixed right-root vertex one"
        ),
        "counts": {
            "tree": sum(tag.cyclomatic_number == 0 for tag in tags),
            "unicyclic": sum(tag.cyclomatic_number == 1 for tag in tags),
            "total": len(tags),
        },
        "tags": records,
    }
    record["bank_sha256"] = _canonical_sha256(record)
    return record
