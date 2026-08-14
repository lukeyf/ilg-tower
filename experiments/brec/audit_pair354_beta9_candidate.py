#!/usr/bin/env python3
"""Build a deterministic depth-four, treewidth-two source candidate for BREC 354.

This audit is source-only.  It starts from the uniform length-two edge subdivision of
pair 354's recovered seven-vertex CFI backbone and applies four explicit
center-star leading transitions.  The second and fourth transitions contract
two adjacent triangle branches.  The resulting graph has cyclomatic number
nine and an explicit width-two decomposition.

The construction proves only that the root pattern occurs with a positive
leading coefficient in the four-step homomorphism pullback of the final
source.  It does *not* prove that the source distinguishes the BREC mates.
Indeed, the audit evaluates the root pattern on freshly generated standard
CFI mates and records that this particular leading coordinate is equal.
No BREC data and no line-graph carrier are loaded or constructed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations, permutations, product
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from experiments._provenance import atomic_write_json, canonical_sha256, source_manifest
from experiments.brec.audit_cfi_backbones import decode_graph6, standard_cfi

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("results/brec_pair354_beta9_candidate.json")
SCHEMA = "ilg-tower-brec-pair354-beta9-candidate-v1"

PAIR_INDEX = 354
BASE_GRAPH6 = "Fs\\zw"
BASE_VERTICES = tuple(range(7))
BASE_EDGES = (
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
BASE_EDGE_INDEX = {edge: index for index, edge in enumerate(BASE_EDGES)}
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
)


class CandidateError(RuntimeError):
    """A source-chain, decomposition, or arithmetic invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CandidateError(message)


def _edges(graph: nx.Graph) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(tuple(sorted(edge)) for edge in graph.edges()))


def _cyclomatic_number(graph: nx.Graph) -> int:
    return graph.number_of_edges() - graph.number_of_nodes() + nx.number_connected_components(graph)


def _graph_record(graph: nx.Graph) -> dict[str, Any]:
    nodes = tuple(sorted(graph))
    _require(nodes == tuple(range(len(nodes))), "candidate graph labels are not consecutive")
    edges = _edges(graph)
    return {
        "vertices": len(nodes),
        "edges": len(edges),
        "cyclomatic_number": _cyclomatic_number(graph),
        "edge_list": [list(edge) for edge in edges],
        "edge_list_sha256": canonical_sha256(edges),
        "graph6": nx.to_graph6_bytes(graph, header=False).decode("ascii").strip(),
    }


def base_graph() -> nx.Graph:
    """Return and pin pair 354's recovered CFI backbone."""

    graph = decode_graph6(BASE_GRAPH6)
    _require(tuple(graph) == BASE_VERTICES, "pair354 base labels changed")
    _require(_edges(graph) == BASE_EDGES, "pair354 base edges changed")
    _require(
        tuple(sorted(degree for _, degree in graph.degree())) == (3, 4, 4, 4, 5, 5, 5),
        "pair354 base degrees changed",
    )
    return graph


def base_automorphisms() -> tuple[tuple[int, ...], ...]:
    """Return the exact ``S3 x S3`` action on the labelled backbone."""

    output: list[tuple[int, ...]] = []
    for left in permutations((1, 2, 3)):
        for right in permutations((4, 5, 6)):
            permutation = (0, *left, *right)
            image_edges = {
                tuple(sorted((permutation[source], permutation[target])))
                for source, target in BASE_EDGES
            }
            _require(image_edges == set(BASE_EDGES), "declared base action is not an automorphism")
            output.append(permutation)
    _require(len(set(output)) == 36, "pair354 base action changed order")
    return tuple(output)


def canonical_branch_lengths(lengths: tuple[int, ...]) -> tuple[int, ...]:
    """Canonicalize one backbone subdivision under ``Aut(B)=S3 x S3``."""

    _require(len(lengths) == len(BASE_EDGES), "branch vector has the wrong length")
    _require(all(type(length) is int and length >= 1 for length in lengths), "bad branch length")
    images: list[tuple[int, ...]] = []
    for permutation in base_automorphisms():
        image = [0] * len(BASE_EDGES)
        for edge, length in zip(BASE_EDGES, lengths, strict=True):
            mapped = tuple(sorted((permutation[edge[0]], permutation[edge[1]])))
            image[BASE_EDGE_INDEX[mapped]] = length
        images.append(tuple(image))
    return min(images)


def exact_treewidth_small(graph: nx.Graph) -> tuple[int, tuple[int, ...]]:
    """Compute treewidth by exhaustive elimination for a tiny graph."""

    nodes = tuple(sorted(graph))
    _require(len(nodes) <= 8, "exhaustive treewidth is restricted to at most eight vertices")
    best_width = len(nodes)
    best_order: tuple[int, ...] | None = None
    for order in permutations(nodes):
        working = nx.Graph(graph)
        width = 0
        for vertex in order:
            neighbors = tuple(working[vertex])
            width = max(width, len(neighbors))
            if width >= best_width:
                break
            for left, right in combinations(neighbors, 2):
                working.add_edge(left, right)
            working.remove_node(vertex)
        if width < best_width:
            best_width = width
            best_order = order
    _require(best_order is not None, "tiny treewidth search found no elimination order")
    return best_width, best_order


@dataclass(frozen=True, slots=True)
class ChainState:
    graph: nx.Graph
    core_images: tuple[int, ...]
    branch_paths: tuple[tuple[int, ...], ...]


def initial_state() -> ChainState:
    """Replace every backbone edge by a path of exactly two edges."""

    graph = nx.Graph()
    graph.add_nodes_from(BASE_VERTICES)
    next_vertex = len(BASE_VERTICES)
    paths: list[tuple[int, ...]] = []
    for left, right in BASE_EDGES:
        path = (left, next_vertex, right)
        next_vertex += 1
        graph.add_edges_from(zip(path, path[1:], strict=False))
        paths.append(path)
    _require(nx.is_connected(graph), "initial subdivision is disconnected")
    _require(
        (graph.number_of_nodes(), graph.number_of_edges()) == (22, 30),
        "bad uniform length-two subdivision size",
    )
    return ChainState(graph, BASE_VERTICES, tuple(paths))


def _core_classes(core_images: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    classes: dict[int, list[int]] = {}
    for base_vertex, image in enumerate(core_images):
        classes.setdefault(image, []).append(base_vertex)
    return tuple(sorted(tuple(vertices) for vertices in classes.values()))


def _desired_branch(base_vertices: tuple[int, ...], depth: int) -> tuple[int, int]:
    vertices = set(base_vertices)
    if vertices >= {4, 5}:
        return (4, 6)
    choices = {
        0: (0, 1),
        1: (1, 4),
        2: (2, 4),
        3: (3, 4),
        4: (4, 5) if depth <= 2 else (4, 6),
        5: (4, 5) if depth <= 2 else (4, 6),
        6: (4, 6),
    }
    return choices[min(base_vertices)]


def _branch_endpoint_edge(
    path: tuple[int, ...],
    endpoint: int,
) -> tuple[int, int]:
    _require(len(path) >= 2, "cannot choose a centre on a contracted branch")
    if path[0] == endpoint:
        return tuple(sorted((path[0], path[1])))
    if path[-1] == endpoint:
        return tuple(sorted((path[-1], path[-2])))
    raise CandidateError("declared core image is not an endpoint of its desired branch")


def _verify_local_tree_support(
    target: nx.Graph,
    source: nx.Graph,
    target_edges: tuple[tuple[int, int], ...],
    centers: tuple[int, ...],
) -> None:
    """Verify one beta-preserving leading local-tree support exactly."""

    edge_index = {edge: index for index, edge in enumerate(target_edges)}
    expected_edges: set[tuple[int, int]] = set()
    for vertex in target:
        incident = tuple(
            sorted(edge_index[tuple(sorted((vertex, neighbor)))] for neighbor in target[vertex])
        )
        center = centers[vertex]
        _require(center in incident, "local centre is not incident with its target vertex")
        local_edges = {tuple(sorted((center, other))) for other in incident if other != center}
        expected_edges.update(local_edges)
        local = nx.Graph()
        local.add_nodes_from(incident)
        local.add_edges_from(local_edges)
        _require(nx.is_tree(local) or len(incident) == 1, "local support is not a tree")
    _require(_edges(source) == tuple(sorted(expected_edges)), "source is not the local-star union")
    _require(source.number_of_nodes() == target.number_of_edges(), "bad leading-source order")
    _require(nx.is_connected(source), "leading source is disconnected")
    _require(
        _cyclomatic_number(source) == _cyclomatic_number(target),
        "local-tree transition changed cyclomatic number",
    )


def center_star_step(state: ChainState, depth: int) -> tuple[ChainState, dict[str, Any]]:
    """Apply the pinned center-star transition at depth ``1..4``."""

    _require(1 <= depth <= 4, "candidate transition depth must lie in [1,4]")
    target = state.graph
    target_edges = _edges(target)
    edge_index = {edge: index for index, edge in enumerate(target_edges)}
    classes: dict[int, list[int]] = {}
    for base_vertex, image in enumerate(state.core_images):
        classes.setdefault(image, []).append(base_vertex)

    centers: dict[int, int] = {}
    for image, raw_class in classes.items():
        base_class = tuple(sorted(raw_class))
        desired = _desired_branch(base_class, depth)
        path = state.branch_paths[BASE_EDGE_INDEX[desired]]
        centers[image] = edge_index[_branch_endpoint_edge(path, image)]
    for vertex in target:
        if vertex not in centers:
            centers[vertex] = min(
                edge_index[tuple(sorted((vertex, neighbor)))] for neighbor in target[vertex]
            )
    center_tuple = tuple(centers[vertex] for vertex in range(target.number_of_nodes()))

    source = nx.Graph()
    source.add_nodes_from(range(len(target_edges)))
    for vertex in target:
        incident = tuple(
            edge_index[tuple(sorted((vertex, neighbor)))] for neighbor in target[vertex]
        )
        center = centers[vertex]
        source.add_edges_from((center, other) for other in incident if other != center)
    _verify_local_tree_support(target, source, target_edges, center_tuple)

    new_core = tuple(centers[image] for image in state.core_images)
    new_paths: list[tuple[int, ...]] = []
    for base_edge, path in zip(BASE_EDGES, state.branch_paths, strict=True):
        if len(path) == 1:
            _require(
                new_core[base_edge[0]] == new_core[base_edge[1]],
                "contracted branch endpoints separated",
            )
            new_paths.append((new_core[base_edge[0]],))
            continue
        source_path = [
            edge_index[tuple(sorted(edge))] for edge in zip(path, path[1:], strict=False)
        ]
        left = new_core[base_edge[0]]
        right = new_core[base_edge[1]]
        transformed: list[int] = []
        if left != source_path[0]:
            transformed.append(left)
        transformed.extend(source_path)
        if right != source_path[-1]:
            transformed.append(right)
        _require(
            transformed[0] == left and transformed[-1] == right,
            "transformed branch lost a core endpoint",
        )
        _require(
            all(source.has_edge(a, b) for a, b in zip(transformed, transformed[1:], strict=False)),
            "transformed branch is not a source walk",
        )
        new_paths.append(tuple(transformed))

    record = {
        "depth": depth,
        "target_edge_order": [list(edge) for edge in target_edges],
        "centers_by_target_vertex": list(center_tuple),
        "centers_sha256": canonical_sha256(center_tuple),
        "local_support": "one spanning star tree at every target vertex",
        "leading_coefficient": "strictly positive",
        "coefficient_basis": (
            "all selected pullback states are single equalities with coefficient +1; "
            "the beta-preserving leading-tree coefficient formula is a positive sum"
        ),
    }
    return ChainState(source, new_core, tuple(new_paths)), record


def build_chain() -> tuple[tuple[ChainState, ...], tuple[dict[str, Any], ...]]:
    states = [initial_state()]
    transitions: list[dict[str, Any]] = []
    for depth in range(1, 5):
        following, record = center_star_step(states[-1], depth)
        states.append(following)
        transitions.append(record)
    expected_sizes = ((22, 30), (30, 38), (38, 46), (46, 54), (54, 62))
    expected_classes = (
        ((0,), (1,), (2,), (3,), (4,), (5,), (6,)),
        ((0,), (1,), (2,), (3,), (4,), (5,), (6,)),
        ((0,), (1,), (2,), (3,), (4, 5), (6,)),
        ((0,), (1,), (2,), (3,), (4, 5), (6,)),
        ((0,), (1,), (2,), (3,), (4, 5, 6)),
    )
    for state, size, classes in zip(states, expected_sizes, expected_classes, strict=True):
        _require(
            (state.graph.number_of_nodes(), state.graph.number_of_edges()) == size,
            "candidate chain size changed",
        )
        _require(_cyclomatic_number(state.graph) == 9, "candidate left beta-nine layer")
        _require(_core_classes(state.core_images) == classes, "candidate core quotient changed")
    return tuple(states), tuple(transitions)


def width_two_elimination(
    graph: nx.Graph,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]] | None:
    """Return a certified width-two elimination order and its bags, if found."""

    working = nx.Graph(graph)
    order: list[int] = []
    bags: list[tuple[int, ...]] = []
    while working:
        candidates = tuple(sorted(vertex for vertex, degree in working.degree() if degree <= 2))
        if not candidates:
            return None
        vertex = candidates[0]
        neighbors = tuple(sorted(working[vertex]))
        order.append(vertex)
        # Keep the eliminated vertex first; the remaining entries are its
        # later neighbors in the chordal completion.
        bags.append((vertex, *neighbors))
        if len(neighbors) == 2:
            working.add_edge(*neighbors)
        working.remove_node(vertex)
    return tuple(order), tuple(bags)


def _decomposition_from_elimination(
    graph: nx.Graph,
    order: tuple[int, ...],
    bags: tuple[tuple[int, ...], ...],
) -> dict[str, Any]:
    _require(len(order) == graph.number_of_nodes() == len(bags), "bad elimination length")
    position = {vertex: index for index, vertex in enumerate(order)}
    tree_edges: list[tuple[int, int]] = []
    for bag_index, (_vertex, *raw_later) in enumerate(bags):
        later = tuple(raw_later)
        _require(all(position[item] > bag_index for item in later), "bag has an early neighbor")
        if later:
            parent_vertex = min(later, key=position.__getitem__)
            tree_edges.append((bag_index, position[parent_vertex]))
    tree = nx.Graph()
    tree.add_nodes_from(range(len(bags)))
    tree.add_edges_from(tree_edges)
    _require(nx.is_tree(tree), "elimination bags do not form a tree")
    for left, right in graph.edges():
        _require(any(left in bag and right in bag for bag in bags), "decomposition misses an edge")
    for vertex in graph:
        containing = [index for index, bag in enumerate(bags) if vertex in bag]
        _require(nx.is_connected(tree.subgraph(containing)), "running intersection failed")
    width = max(len(bag) for bag in bags) - 1
    _require(width <= 2, "candidate decomposition exceeds width two")
    return {
        "width": width,
        "elimination_order": list(order),
        "bags": [list(bag) for bag in bags],
        "tree_edges": [list(edge) for edge in tree_edges],
        "certificate_sha256": canonical_sha256(
            {"order": order, "bags": bags, "tree_edges": tree_edges}
        ),
    }


def exact_width_two_decomposition(graph: nx.Graph) -> dict[str, Any]:
    candidate = width_two_elimination(graph)
    if candidate is None:
        raise CandidateError("graph does not admit the pinned width-two elimination")
    return _decomposition_from_elimination(graph, *candidate)


def _direct_core_count(host: nx.Graph) -> int:
    """Small-host reference for the uniform length-two subdivision count."""

    nodes = tuple(sorted(host))
    adjacency = nx.to_numpy_array(host, nodelist=nodes, dtype=np.int64)
    square = adjacency @ adjacency
    total = 0
    for assignment in product(range(len(nodes)), repeat=len(BASE_VERTICES)):
        value = 1
        for left, right in BASE_EDGES:
            value *= int(square[assignment[left], assignment[right]])
            if value == 0:
                break
        total += value
    return total


def length_two_backbone_hom_count(host: nx.Graph) -> int:
    """Count the uniform length-two backbone subdivision by exact contraction.

    With ``M=A_host^2``, vertices 1,2,3 have identical independent
    neighborhoods once the images of 0,4,5,6 are fixed.  Therefore

    ``sum_{c,d,e} M_cd M_ce M_de * sum_x (sum_u M_xu M_uc M_ud M_ue)^3``

    is exactly the desired homomorphism count.
    """

    nodes = tuple(sorted(host))
    _require(nodes == tuple(range(len(nodes))), "root host labels must be consecutive")
    order = len(nodes)
    adjacency = nx.to_numpy_array(host, nodelist=nodes, dtype=np.int64)
    maximum_degree = max(dict(host.degree()).values(), default=0)
    square = adjacency @ adjacency
    # Every entry of the three-factor product vector is at most Delta^3.
    # Each row sum of A^2 is at most Delta^2, so every rooted entry is at
    # most Delta^5.  Consequently its cube sum is at most n*Delta^15.
    # For the bounded CFI roots below this fits signed int64.  The outer
    # accumulator is a Python integer.
    cube_sum_bound = order * maximum_degree**15
    _require(cube_sum_bound < 2**63, "root contraction can overflow int64")
    support = tuple(np.flatnonzero(square[:, vertex]) for vertex in range(order))
    support_sets = tuple(set(map(int, values)) for values in support)
    total = 0
    for fourth in range(order):
        for fifth_raw in support[fourth]:
            fifth = int(fifth_raw)
            for sixth_raw in support[fifth]:
                sixth = int(sixth_raw)
                if sixth not in support_sets[fourth]:
                    continue
                triangle = (
                    int(square[fourth, fifth])
                    * int(square[fourth, sixth])
                    * int(square[fifth, sixth])
                )
                product_vector = square[:, fourth] * square[:, fifth] * square[:, sixth]
                rooted = square @ product_vector
                rooted_cube_sum = int(np.sum(rooted * rooted * rooted, dtype=np.int64))
                total += triangle * rooted_cube_sum
    return total


def root_formula_self_test() -> int:
    cases = (nx.path_graph(1), nx.path_graph(2), nx.path_graph(3), nx.cycle_graph(3))
    for host in cases:
        host = nx.convert_node_labels_to_integers(host)
        _require(
            length_two_backbone_hom_count(host) == _direct_core_count(host),
            "length-two backbone contraction failed its small-host reference",
        )
    return len(cases)


def generated_root_diagnostic() -> dict[str, Any]:
    """Evaluate the leading root coordinate without loading BREC."""

    backbone = base_graph()
    even = standard_cfi(backbone, twisted=False)
    odd = standard_cfi(backbone, twisted=True)
    _require((len(even), even.number_of_edges()) == (136, 378), "bad even CFI root")
    _require((len(odd), odd.number_of_edges()) == (136, 378), "bad odd CFI root")
    even_count = length_two_backbone_hom_count(even)
    odd_count = length_two_backbone_hom_count(odd)
    _require(even_count == odd_count, "pinned root diagnostic changed")
    return {
        "host_source": "fresh standard CFI generation; no BREC artifact loaded",
        "pattern": "every backbone edge replaced by a path of exactly two edges",
        "formula_self_test_cases": root_formula_self_test(),
        "even_hom_count": even_count,
        "odd_hom_count": odd_count,
        "odd_minus_even": odd_count - even_count,
        "interpretation": (
            "the selected positive leading coordinate is parity-blind; the complete "
            "four-step pullback must be evaluated before any separation claim"
        ),
    }


def final_candidate_branch_profile(state: ChainState) -> dict[str, Any]:
    """Verify and return the suppressed branch profile of the final source."""

    lengths = {
        edge: len(path) - 1 for edge, path in zip(BASE_EDGES, state.branch_paths, strict=True)
    }
    expected = {
        (0, 1): 2,
        (0, 2): 6,
        (0, 3): 6,
        (1, 4): 2,
        (1, 5): 6,
        (1, 6): 6,
        (2, 4): 2,
        (2, 5): 6,
        (2, 6): 6,
        (3, 4): 2,
        (3, 5): 6,
        (3, 6): 6,
        (4, 5): 0,
        (4, 6): 0,
        (5, 6): 6,
    }
    _require(lengths == expected, "final candidate branch profile changed")
    _require(
        state.core_images[4] == state.core_images[5] == state.core_images[6],
        "final triangle junction did not contract",
    )
    path_edges = [
        tuple(sorted(edge))
        for path in state.branch_paths
        for edge in zip(path, path[1:], strict=False)
    ]
    interior_vertices = [vertex for path in state.branch_paths for vertex in path[1:-1]]
    _require(tuple(sorted(path_edges)) == _edges(state.graph), "branch paths do not partition Q4")
    _require(
        len(interior_vertices) == len(set(interior_vertices)),
        "two final branches share an interior vertex",
    )
    _require(
        not set(interior_vertices).intersection(state.core_images),
        "a final branch interior contains a core junction",
    )
    for edge, path in zip(BASE_EDGES, state.branch_paths, strict=True):
        _require(
            (path[0], path[-1]) == (state.core_images[edge[0]], state.core_images[edge[1]]),
            "a final branch has the wrong core endpoints",
        )
    return {
        "junctions": {
            "x": "the image of base vertex 0",
            "m": "the common image of base vertices 4,5,6",
        },
        "x_to_u_path_lengths": [2, 6, 6],
        "each_u_to_m_path_lengths": [2, 6, 6],
        "closed_walk_length_at_m": 6,
        "contracted_base_edges": [[4, 5], [4, 6]],
        "path_partition_certificate": {
            "edge_disjoint": True,
            "interior_vertex_disjoint": True,
            "covered_edges": len(path_edges),
        },
    }


def line_graph_power_pullback_reference(host: nx.Graph, exponent: int) -> np.ndarray:
    """Return ``A_L^exponent`` from the predecessor's unsigned incidence matrix.

    This is a small exact reference for the production identity

    ``A_L^k=(-2)^k I+B.T P_k(B B.T) B``, where
    ``P_k(t)=((t-2)^k-(-2)^k)/t``.

    Only the two powers needed by the final candidate are exposed.  A scalable
    implementation should evaluate the polynomial in the predecessor's
    coherent/orbital algebra and must not form these dense matrices.
    """

    _require(exponent in (2, 6), "the candidate circuit only needs powers two and six")
    nodes = tuple(sorted(host))
    _require(nodes == tuple(range(len(nodes))), "predecessor host labels must be consecutive")
    edges = _edges(host)
    incidence = np.zeros((len(nodes), len(edges)), dtype=object)
    for edge_index, (left, right) in enumerate(edges):
        incidence[left, edge_index] = 1
        incidence[right, edge_index] = 1
    signless_laplacian = incidence @ incidence.T
    vertex_identity = np.eye(len(nodes), dtype=object)
    if exponent == 2:
        polynomial = signless_laplacian - 4 * vertex_identity
    else:
        # P_6(t)=t^5-12t^4+60t^3-160t^2+240t-192.
        polynomial = signless_laplacian - 12 * vertex_identity
        polynomial = polynomial @ signless_laplacian + 60 * vertex_identity
        polynomial = polynomial @ signless_laplacian - 160 * vertex_identity
        polynomial = polynomial @ signless_laplacian + 240 * vertex_identity
        polynomial = polynomial @ signless_laplacian - 192 * vertex_identity
    edge_identity = np.eye(len(edges), dtype=object)
    return (-2) ** exponent * edge_identity + incidence.T @ polynomial @ incidence


def final_candidate_hom_count(
    host: nx.Graph,
    *,
    modulus: int | None = None,
    dense_byte_cap: int = 64 * 1024 * 1024,
) -> int:
    """Evaluate the final 54-vertex source by its exact five-product circuit.

    Put ``X=A_host``, ``K2=X^2``, ``K6=X^6``, and

    ``U = K2 Hadamard K6 Hadamard K6``.

    The three degree-three junctions can then be eliminated independently:

    ``F2=K2@U``, ``F6=K6@U``, and

    ``hom(Q4,host)=sum_{x,m} F2[x,m] F6[x,m]^2 K6[m,m]``.

    The five ordinary matrix products are those forming ``K2``, ``K4``,
    ``K6``, ``F2``, and ``F6``.  This dense reference evaluator is gated; a
    production L4 evaluation must realize the same circuit in an implicit or
    symmetry-compressed algebra.
    """

    nodes = tuple(sorted(host))
    _require(nodes == tuple(range(len(nodes))), "circuit host labels must be consecutive")
    order = len(nodes)
    retained_matrices = 7
    estimated_dense_bytes = retained_matrices * order * order * 8
    _require(estimated_dense_bytes <= dense_byte_cap, "dense circuit exceeds its byte cap")
    if modulus is not None:
        _require(type(modulus) is int and modulus >= 2, "bad circuit modulus")
        _require(
            order * (modulus - 1) ** 2 < 2**63,
            "one modular matrix product can overflow int64",
        )
        adjacency = nx.to_numpy_array(host, nodelist=nodes, dtype=np.int64) % modulus

        def multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            return (left @ right) % modulus

        square = multiply(adjacency, adjacency)
        fourth = multiply(square, square)
        sixth = multiply(fourth, square)
        kernel = (square * sixth) % modulus
        kernel = (kernel * sixth) % modulus
        factor_two = multiply(square, kernel)
        factor_six = multiply(sixth, kernel)
        summands = (factor_two * factor_six) % modulus
        summands = (summands * factor_six) % modulus
        summands = (summands * np.diag(sixth)[None, :]) % modulus
        return int(np.sum(summands, dtype=np.int64) % modulus)

    adjacency = nx.to_numpy_array(host, nodelist=nodes, dtype=object)
    square = adjacency @ adjacency
    fourth = square @ square
    sixth = fourth @ square
    kernel = square * sixth * sixth
    factor_two = square @ kernel
    factor_six = sixth @ kernel
    return sum(
        int(factor_two[x, middle]) * int(factor_six[x, middle]) ** 2 * int(sixth[middle, middle])
        for x in range(order)
        for middle in range(order)
    )


def final_circuit_record(state: ChainState) -> dict[str, Any]:
    profile = final_candidate_branch_profile(state)
    small_hosts = {
        "isolated_vertex": nx.empty_graph(1),
        "single_edge": nx.path_graph(2),
        "triangle": nx.cycle_graph(3),
    }
    return {
        "branch_profile": profile,
        "definitions": [
            "X=A_host",
            "K2=X^2",
            "K6=X^6=(X^2)^2 X^2",
            "U=K2 hadamard K6 hadamard K6",
            "F2=K2 U",
            "F6=K6 U",
        ],
        "formula": "sum_(x,m) F2[x,m] * F6[x,m]^2 * K6[m,m]",
        "ordinary_matrix_products": 5,
        "dense_reference_retained_matrices": 7,
        "predecessor_power_pullback": {
            "incidence_convention": "B is the unsigned vertex-edge incidence matrix",
            "definitions": ["Q=B B^T", "X=A_L=B^T B-2I"],
            "identity": "X^k=(-2)^k I+B^T P_k(Q)B",
            "polynomial_definition": "P_k(t)=((t-2)^k-(-2)^k)/t",
            "needed_polynomials": {
                "P2": "t-4",
                "P6": "t^5-12t^4+60t^3-160t^2+240t-192",
            },
            "compile_target": (
                "derive K2 and K6 in the predecessor L3 orbital algebra; only F2=K2 U "
                "and F6=K6 U remain as L4 products"
            ),
        },
        "small_host_counts": {
            name: final_candidate_hom_count(host) for name, host in small_hosts.items()
        },
        "production_requirement": (
            "evaluate this same circuit in an implicit line-history, coherent, or "
            "root-CFI Fourier algebra; do not materialize dense L4 matrices"
        ),
    }


def audit() -> dict[str, Any]:
    backbone = base_graph()
    automorphisms = base_automorphisms()
    base_treewidth, base_elimination = exact_treewidth_small(backbone)
    _require(base_treewidth == 4, "pair354 base treewidth changed")
    states, transitions = build_chain()
    width_two_status = [width_two_elimination(state.graph) is not None for state in states]
    _require(width_two_status == [False, False, False, False, True], "width-two depth changed")
    decomposition = exact_width_two_decomposition(states[-1].graph)
    state_records = []
    for depth, state in enumerate(states):
        record = _graph_record(state.graph)
        record.update(
            {
                "depth": depth,
                "core_partition": [list(block) for block in _core_classes(state.core_images)],
                "branch_lengths": [len(path) - 1 for path in state.branch_paths],
                "treewidth_at_most_two": width_two_status[depth],
            }
        )
        state_records.append(record)
    return {
        "schema": SCHEMA,
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "pair": {
            "index": PAIR_INDEX,
            "base_graph6": BASE_GRAPH6,
            "base": _graph_record(backbone),
            "base_automorphism_group": "S3 x S3",
            "base_automorphism_order": len(automorphisms),
            "base_cycle_rank": _cyclomatic_number(backbone),
            "base_treewidth": base_treewidth,
            "base_treewidth_elimination_order": list(base_elimination),
        },
        "candidate": {
            "description": (
                "four center-star descendants of the uniform length-two edge subdivision"
            ),
            "initial_branch_key": list(canonical_branch_lengths((2,) * len(BASE_EDGES))),
            "states": state_records,
            "transitions": list(transitions),
            "final_tree_decomposition": decomposition,
            "final_matrix_circuit": final_circuit_record(states[-1]),
        },
        "root_diagnostic": generated_root_diagnostic(),
        "beta_three_bank_obstruction": {
            "conclusion": (
                "no source graph of cyclomatic number at most three can distinguish "
                "these standard CFI mates at any iterated-line depth"
            ),
            "argument": [
                "the recovered base has exact treewidth four",
                "the standard CFI lower bound gives root C^4-equivalence",
                (
                    "C^4-equivalence fixes all homomorphism counts from "
                    "treewidth-at-most-three patterns"
                ),
                (
                    "every term in every iterated line-hom pullback has cyclomatic "
                    "number no larger than its source"
                ),
                "every graph of cyclomatic number at most three has treewidth at most three",
            ],
            "applies_to": "the complete 639-pattern h26 fourth-boundary bank",
        },
        "scope": {
            "brec_loaded": False,
            "line_graph_built": False,
            "separation_claim": False,
            "certified": (
                "an explicit beta-nine local-tree chain, a positive leading pullback "
                "support, and a width-two final source"
            ),
            "not_certified": (
                "hom-count separation at L^4, minimum separation depth four, or any "
                "nonseparation conclusion"
            ),
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = _parser().parse_args()
    report = audit()
    atomic_write_json(args.output, report)
    print(json.dumps({"output": str(args.output), "schema": SCHEMA}, sort_keys=True))


if __name__ == "__main__":
    main()
