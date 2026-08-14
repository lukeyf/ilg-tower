#!/usr/bin/env python3
"""Build the bounded exact path--Hadamard witness bank for BREC pair 354.

The bank contains twelve nested two-terminal series-parallel circuits followed
by twenty low-symmetry members of the four-round subdivision/star theta
family.  It uses five shared path powers, four shared parallel kernels, and
exactly thirty-two distinct series recurrences.  Every candidate is expanded
to an explicit finite simple graph with cyclomatic number nine and an explicit
width-two tree decomposition.

This audit is source-only.  It does not load BREC, the full-automorphism NPZs,
or any line-graph carrier, and it never evaluates pair 354.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from experiments._provenance import atomic_write_json, canonical_sha256, source_manifest
from experiments.brec.audit_pair354_beta9_candidate import (
    BASE_EDGE_INDEX,
    BASE_EDGES,
    ChainState,
    _branch_endpoint_edge,
    _core_classes,
    _edges,
    _graph_record,
    _verify_local_tree_support,
    exact_width_two_decomposition,
    initial_state,
)
from ilg_tower.line_hom_bank import (
    PathHadamardBank,
    PathHadamardCandidate,
    PathHadamardNode,
    path_hadamard_bank_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("results/brec_pair354_phc_witness_bank.json")
SCHEMA = "ilg-tower-brec-pair354-phc-witness-bank-v1"
PAIR_INDEX = 354
PATH_POWERS = (2, 3, 4, 5, 6)
BRANCH_PROFILES = (
    (2, 6, 6),
    (3, 5, 6),
    (4, 4, 6),
    (4, 5, 5),
)
MAX_SERIES_RECURRENCES = 32
NESTED_CANDIDATES = 12
THETA_CANDIDATES = 20
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_phc_witness_bank.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_pair_round.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_hom_bank.py",
)


class PHCBankAuditError(RuntimeError):
    """A grammar, graph, decomposition, or star-chain certificate failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PHCBankAuditError(message)


@dataclass(frozen=True, slots=True)
class TwoTerminalGraph:
    graph: nx.Graph
    left: int
    right: int
    cyclomatic_number: int


def _path(length: int) -> TwoTerminalGraph:
    _require(type(length) is int and length >= 2, "bank paths must have length at least two")
    graph = nx.path_graph(length + 1)
    return TwoTerminalGraph(graph, 0, length, 0)


def _copy_into(
    target: nx.Graph,
    source: TwoTerminalGraph,
    *,
    left: int,
    right: int,
    next_vertex: int,
) -> int:
    mapping = {source.left: left, source.right: right}
    for vertex in sorted(source.graph):
        if vertex not in mapping:
            mapping[vertex] = next_vertex
            next_vertex += 1
    target.add_nodes_from(mapping.values())
    target.add_edges_from((mapping[u], mapping[v]) for u, v in source.graph.edges())
    return next_vertex


def _parallel(children: tuple[TwoTerminalGraph, ...]) -> TwoTerminalGraph:
    _require(len(children) >= 2, "parallel composition needs at least two children")
    graph = nx.Graph()
    graph.add_nodes_from((0, 1))
    next_vertex = 2
    for child in children:
        before = graph.number_of_edges()
        next_vertex = _copy_into(
            graph,
            child,
            left=0,
            right=1,
            next_vertex=next_vertex,
        )
        _require(
            graph.number_of_edges() == before + child.graph.number_of_edges(),
            "parallel composition introduced a duplicate edge",
        )
    beta = sum(child.cyclomatic_number for child in children) + len(children) - 1
    _require(nx.is_connected(graph), "parallel expansion is disconnected")
    _require(graph.number_of_edges() - graph.number_of_nodes() + 1 == beta, "bad parallel beta")
    return TwoTerminalGraph(graph, 0, 1, beta)


def _series_path(length: int, child: TwoTerminalGraph) -> TwoTerminalGraph:
    prefix = _path(length)
    graph = nx.Graph(prefix.graph)
    junction = prefix.right
    right = graph.number_of_nodes()
    next_vertex = right + 1
    # Give the copied right terminal a fresh label; all other child-internal
    # vertices follow it deterministically.
    next_vertex = _copy_into(
        graph,
        child,
        left=junction,
        right=right,
        next_vertex=next_vertex,
    )
    _require(tuple(sorted(graph)) == tuple(range(next_vertex)), "series labels are not consecutive")
    _require(nx.is_connected(graph), "series expansion is disconnected")
    beta = child.cyclomatic_number
    _require(graph.number_of_edges() - graph.number_of_nodes() + 1 == beta, "bad series beta")
    return TwoTerminalGraph(graph, prefix.left, right, beta)


def _close_candidate(
    factors: tuple[TwoTerminalGraph, ...],
    rooted_cycles: tuple[int, ...],
) -> nx.Graph:
    terminal = factors[0] if len(factors) == 1 else _parallel(factors)
    graph = nx.Graph(terminal.graph)
    next_vertex = graph.number_of_nodes()
    for length in rooted_cycles:
        _require(length >= 3, "a simple rooted cycle needs length at least three")
        cycle_vertices = [terminal.right, *range(next_vertex, next_vertex + length - 1)]
        next_vertex += length - 1
        graph.add_edges_from(zip(cycle_vertices, cycle_vertices[1:], strict=False))
        graph.add_edge(cycle_vertices[-1], terminal.right)
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    _require(nx.is_connected(graph) and not nx.number_of_selfloops(graph), "bad closed PHC graph")
    _require(
        graph.number_of_edges() - graph.number_of_nodes() + 1
        == terminal.cyclomatic_number + len(rooted_cycles),
        "closed PHC beta changed",
    )
    return graph


class _DAGBuilder:
    def __init__(self) -> None:
        self.nodes: list[PathHadamardNode] = []
        self.by_key: dict[tuple[object, ...], str] = {}
        self.beta = {f"K{power}": 0 for power in PATH_POWERS}

    def parallel(self, children: tuple[str, ...]) -> str:
        canonical = tuple(sorted(children))
        _require(len(canonical) >= 2, "parallel DAG node needs two children")
        key = ("parallel", canonical)
        if key in self.by_key:
            return self.by_key[key]
        identifier = "P[" + ",".join(canonical) + "]"
        beta = sum(self.beta[child] for child in canonical) + len(canonical) - 1
        self.nodes.append(PathHadamardNode(identifier, "parallel", canonical, None, beta))
        self.by_key[key] = identifier
        self.beta[identifier] = beta
        return identifier

    def series(self, power: int, child: str) -> str:
        _require(power in PATH_POWERS, "series power is outside the bank")
        key = ("series", power, child)
        if key in self.by_key:
            return self.by_key[key]
        identifier = f"S[K{power};{child}]"
        self.nodes.append(PathHadamardNode(identifier, "series", (child,), power, self.beta[child]))
        self.by_key[key] = identifier
        self.beta[identifier] = self.beta[child]
        return identifier


def _expand_node(
    identifier: str,
    nodes: dict[str, PathHadamardNode],
    cache: dict[str, TwoTerminalGraph],
) -> TwoTerminalGraph:
    if identifier in cache:
        return cache[identifier]
    if identifier.startswith("K") and identifier[1:].isdigit():
        output = _path(int(identifier[1:]))
    else:
        node = nodes[identifier]
        if node.operation == "parallel":
            output = _parallel(tuple(_expand_node(child, nodes, cache) for child in node.children))
        else:
            output = _series_path(
                int(node.power),
                _expand_node(node.children[0], nodes, cache),
            )
    cache[identifier] = output
    return output


def _automorphism_proxy(rows: tuple[tuple[int, int], ...]) -> int:
    """Exact obvious symmetry order for the theta suppressed profile."""

    order = 2  # Reflection of the rooted length-six cycle.
    for _power, branch_index in rows:
        profile = BRANCH_PROFILES[branch_index]
        for length in set(profile):
            order *= math.factorial(profile.count(length))
    for row in set(rows):
        order *= math.factorial(rows.count(row))
    return order


def _theta_pool() -> tuple[tuple[tuple[int, int], ...], ...]:
    records: list[tuple[tuple[object, ...], tuple[tuple[int, int], ...]]] = []
    for outer_lengths in BRANCH_PROFILES:
        seen: set[tuple[tuple[int, int], ...]] = set()
        for branch_indices in product(range(len(BRANCH_PROFILES)), repeat=3):
            rows = tuple(sorted(zip(outer_lengths, branch_indices, strict=True)))
            if rows in seen:
                continue
            seen.add(rows)
            flattened = outer_lengths + sum((BRANCH_PROFILES[index] for _power, index in rows), ())
            q4_flattened = BRANCH_PROFILES[0] * 4
            distance = sum(
                left != right
                for left, right in zip(
                    sorted(flattened),
                    sorted(q4_flattened),
                    strict=True,
                )
            )
            score = (
                _automorphism_proxy(rows),
                -len({index for _power, index in rows}),
                -len(set(rows)),
                -len(set(flattened)),
                -distance,
                rows,
            )
            records.append((score, rows))
    records.sort()
    _require(len(records) == 184, "theta closure changed size")
    return tuple(rows for _score, rows in records)


NESTED_BLUEPRINTS: tuple[tuple[int, tuple[int, int], tuple[int, int], tuple[int, int]], ...] = (
    (2, (2, 0), (5, 1), (6, 2)),
    (3, (2, 1), (4, 2), (6, 3)),
    (4, (3, 0), (5, 2), (6, 3)),
    (5, (3, 1), (4, 3), (6, 0)),
    (6, (2, 2), (5, 3), (6, 1)),
    (2, (3, 2), (6, 0), (5, 1)),
    (3, (4, 0), (6, 3), (5, 2)),
    (4, (2, 3), (6, 1), (4, 2)),
    (5, (3, 3), (5, 0), (6, 2)),
    (6, (4, 1), (6, 2), (5, 3)),
    (2, (4, 2), (5, 0), (6, 3)),
    (3, (2, 0), (6, 2), (5, 3)),
)


def _scheduled_star_step(
    state: ChainState,
    selectors: dict[tuple[int, ...], tuple[int, int]],
    depth: int,
) -> tuple[ChainState, dict[str, object]]:
    target = state.graph
    target_edges = _edges(target)
    edge_index = {edge: index for index, edge in enumerate(target_edges)}
    classes: dict[int, list[int]] = {}
    for base_vertex, image in enumerate(state.core_images):
        classes.setdefault(image, []).append(base_vertex)
    centers: dict[int, int] = {}
    for image, raw_class in classes.items():
        base_class = tuple(sorted(raw_class))
        desired = selectors[base_class]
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
            transformed[0] == left
            and transformed[-1] == right
            and all(
                source.has_edge(a, b) for a, b in zip(transformed, transformed[1:], strict=False)
            ),
            "scheduled transformed branch is invalid",
        )
        new_paths.append(tuple(transformed))
    return ChainState(source, new_core, tuple(new_paths)), {
        "depth": depth,
        "selectors": {"+".join(map(str, key)): list(value) for key, value in selectors.items()},
        "centers_sha256": canonical_sha256(center_tuple),
        "target_edges_sha256": canonical_sha256(target_edges),
    }


def _selector_sequence(neighbors: tuple[int, ...], lengths: tuple[int, ...]) -> tuple[int, ...]:
    counts = tuple(6 - length for length in lengths)
    _require(sum(counts) == 4 and all(count >= 0 for count in counts), "bad star counts")
    sequence = tuple(
        neighbor for neighbor, count in zip(neighbors, counts, strict=True) for _ in range(count)
    )
    _require(len(sequence) == 4, "star selector schedule has the wrong length")
    return sequence


def _theta_star_certificate(
    rows: tuple[tuple[int, int], ...],
    canonical_graph: nx.Graph,
) -> dict[str, object]:
    outer = tuple(power for power, _branch in rows)
    x_schedule = _selector_sequence((1, 2, 3), outer)
    u_schedules = tuple(
        _selector_sequence((4, 5, 6), BRANCH_PROFILES[branch]) for _power, branch in rows
    )
    state = initial_state()
    transitions: list[dict[str, object]] = []
    for offset in range(4):
        selectors: dict[tuple[int, ...], tuple[int, int]] = {
            (0,): tuple(sorted((0, x_schedule[offset]))),
        }
        for base_u, schedule in zip((1, 2, 3), u_schedules, strict=True):
            selectors[(base_u,)] = tuple(sorted((base_u, schedule[offset])))
        if offset < 2:
            selectors.update({(4,): (4, 5), (5,): (4, 5), (6,): (4, 6)})
        else:
            selectors.update({(4, 5): (4, 6), (6,): (4, 6)})
        state, transition = _scheduled_star_step(state, selectors, offset + 1)
        transitions.append(transition)
    expected_lengths = (
        *outer,
        *(length for _power, branch in rows for length in BRANCH_PROFILES[branch]),
        0,
        0,
        6,
    )
    observed_lengths = tuple(len(path) - 1 for path in state.branch_paths)
    _require(observed_lengths == expected_lengths, "scheduled star profile changed")
    _require(
        _core_classes(state.core_images) == ((0,), (1,), (2,), (3,), (4, 5, 6)),
        "bad core quotient",
    )
    matcher = nx.algorithms.isomorphism.GraphMatcher(state.graph, canonical_graph)
    _require(matcher.is_isomorphic(), "star descendant and PHC expansion disagree")
    mapping = min(tuple(sorted(item.items())) for item in matcher.isomorphisms_iter())
    return {
        "initial_pattern": "uniform length-two subdivision of the pinned base B",
        "rounds": 4,
        "selector_counts_at_x": [6 - length for length in outer],
        "selector_counts_at_u": [
            [6 - length for length in BRANCH_PROFILES[branch]] for _power, branch in rows
        ],
        "transitions": transitions,
        "final_branch_lengths_in_base_edge_order": list(observed_lengths),
        "final_star_graph_sha256": canonical_sha256(_edges(state.graph)),
        "phc_isomorphism_sha256": canonical_sha256(mapping),
        "positive_leading_support": True,
    }


def _dense_node_values(
    host: nx.Graph,
    nodes: tuple[PathHadamardNode, ...],
    modulus: int | None,
) -> dict[str, np.ndarray]:
    adjacency = nx.to_numpy_array(
        host,
        nodelist=tuple(sorted(host)),
        dtype=np.int64 if modulus is not None else object,
    )
    values: dict[str, np.ndarray] = {}
    current = np.eye(len(adjacency), dtype=np.int64 if modulus is not None else object)
    for power in range(1, max(PATH_POWERS) + 1):
        current = current @ adjacency
        if modulus is not None:
            current %= modulus
        if power in PATH_POWERS:
            values[f"K{power}"] = np.array(current, copy=True)
    for node in nodes:
        if node.operation == "parallel":
            output = np.array(values[node.children[0]], copy=True)
            for child in node.children[1:]:
                output *= values[child]
                if modulus is not None:
                    output %= modulus
        else:
            output = values[f"K{node.power}"] @ values[node.children[0]]
            if modulus is not None:
                output %= modulus
        values[node.identifier] = output
    return values


def dense_candidate_hom_count(
    host: nx.Graph,
    bank: PathHadamardBank,
    candidate_index: int,
    *,
    modulus: int | None = None,
) -> int:
    """Small-host dense reference for one certified PHC candidate."""

    _require(0 <= candidate_index < len(bank.candidates), "candidate index is out of range")
    if modulus is not None:
        _require(type(modulus) is int and modulus >= 2, "bad dense modulus")
        _require(
            host.number_of_nodes() * (modulus - 1) ** 2 < 2**63,
            "dense modular product can overflow int64",
        )
    values = _dense_node_values(host, bank.nodes, modulus)
    candidate = bank.candidates[candidate_index]
    output = np.array(values[candidate.factors[0]], copy=True)
    for factor in candidate.factors[1:]:
        output *= values[factor]
        if modulus is not None:
            output %= modulus
    for power in candidate.rooted_cycle_powers:
        output *= np.diag(values[f"K{power}"])[None, :]
        if modulus is not None:
            output %= modulus
    if modulus is None:
        return sum(int(value) for value in output.ravel())
    return int(np.sum(output, dtype=np.int64) % modulus)


def build_bank() -> tuple[PathHadamardBank, tuple[dict[str, Any], ...]]:
    builder = _DAGBuilder()
    branch_nodes = tuple(
        builder.parallel(tuple(f"K{power}" for power in profile)) for profile in BRANCH_PROFILES
    )
    row_nodes = {
        (power, branch_index): builder.series(power, branch_nodes[branch_index])
        for branch_index in range(len(BRANCH_PROFILES))
        for power in PATH_POWERS
    }

    nested_specs: list[tuple[tuple[str, ...], tuple[int, ...], str]] = []
    for outer_power, left, right, companion in NESTED_BLUEPRINTS:
        inner = builder.parallel(tuple(sorted((row_nodes[left], row_nodes[right]))))
        nested = builder.series(outer_power, inner)
        factors = tuple(sorted((nested, row_nodes[companion])))
        nested_specs.append((factors, (6,), "nested_phc"))
    _require(
        sum(node.operation == "series" for node in builder.nodes) == MAX_SERIES_RECURRENCES,
        "PHC DAG no longer has exactly thirty-two series recurrences",
    )

    theta_rows = _theta_pool()[:THETA_CANDIDATES]
    theta_specs = [
        (
            tuple(sorted(row_nodes[row] for row in rows)),
            (6,),
            "four_round_star_theta",
        )
        for rows in theta_rows
    ]
    raw_specs = [*nested_specs, *theta_specs]
    nodes_by_id = {node.identifier: node for node in builder.nodes}
    expansion_cache: dict[str, TwoTerminalGraph] = {}
    candidates: list[PathHadamardCandidate] = []
    records: list[dict[str, Any]] = []
    expanded_graphs: list[nx.Graph] = []
    for priority, (factors, cycles, family) in enumerate(raw_specs):
        factor_graphs = tuple(
            _expand_node(factor, nodes_by_id, expansion_cache) for factor in factors
        )
        graph = _close_candidate(factor_graphs, cycles)
        _require(nx.is_connected(graph), "candidate graph is disconnected")
        _require(
            graph.number_of_edges() - graph.number_of_nodes() + 1 == 9,
            "candidate beta changed",
        )
        decomposition = exact_width_two_decomposition(graph)
        graph_record = _graph_record(graph)
        identifier = f"phc_{priority:02d}_{graph_record['edge_list_sha256'][:12]}"
        candidate = PathHadamardCandidate(
            identifier=identifier,
            factors=factors,
            rooted_cycle_powers=cycles,
            cyclomatic_number=9,
            graph_sha256=str(graph_record["edge_list_sha256"]),
            decomposition_sha256=str(decomposition["certificate_sha256"]),
            family=family,
            priority=priority,
        )
        circuit_record = {
            "definitions": [
                "K_l=A_host^l",
                "parallel(C_1,...,C_t)=C_1 hadamard ... hadamard C_t",
                "left_series(l,C)=K_l @ C",
            ],
            "factors": list(factors),
            "rooted_cycle_powers": list(cycles),
            "formula": "sum_(x,m) product_f C_f[x,m] product_c K_c[m,m]",
            "canonical_dag_sha256": canonical_sha256([node.record() for node in builder.nodes]),
        }
        record: dict[str, Any] = {
            "candidate": candidate.record(),
            "graph": graph_record,
            "tree_decomposition": decomposition,
            "matrix_circuit": circuit_record,
            "matrix_circuit_sha256": canonical_sha256(circuit_record),
            "rooted_hom_semantics": {
                "summed_left_terminal_vertex": 0,
                "fixed_right_root_vertex": 1,
                "orbit_contribution": (
                    "for fixed host image m of vertex 1, sum over the host image x "
                    "of vertex 0 and all internal homomorphisms"
                ),
                "one_point_union_rule": (
                    "the product of rooted contribution rows counts the one-point "
                    "union obtained by identifying their distinguished vertex 1"
                ),
            },
        }
        if family == "four_round_star_theta":
            rows = theta_rows[priority - NESTED_CANDIDATES]
            record["theta_rows"] = [
                {"outer_path": power, "three_parallel_paths": list(BRANCH_PROFILES[index])}
                for power, index in rows
            ]
            record["four_round_star_certificate"] = _theta_star_certificate(rows, graph)
        else:
            record["phc_expansion_certificate"] = {
                "grammar": "path | parallel(children) | left_series(path,child)",
                "finite_simple": True,
                "two_terminal_series_parallel": True,
                "cyclomatic_number": 9,
                "treewidth_upper_bound": decomposition["width"],
            }
        candidates.append(candidate)
        records.append(record)
        expanded_graphs.append(graph)

    for left in range(len(expanded_graphs)):
        for right in range(left):
            _require(
                not nx.is_isomorphic(expanded_graphs[left], expanded_graphs[right]),
                f"candidate {left} duplicates candidate {right}",
            )
    node_tuple = tuple(builder.nodes)
    candidate_tuple = tuple(candidates)
    digest = path_hadamard_bank_sha256(
        PATH_POWERS,
        node_tuple,
        candidate_tuple,
        MAX_SERIES_RECURRENCES,
    )
    bank = PathHadamardBank(
        PATH_POWERS,
        node_tuple,
        candidate_tuple,
        digest,
        MAX_SERIES_RECURRENCES,
    )
    return bank, tuple(records)


def _graph_record_is_finite_simple_connected(record: object) -> bool:
    """Reconstruct and check the graph claimed by one candidate record."""

    try:
        if not isinstance(record, dict) or set(record) != {
            "vertices",
            "edges",
            "cyclomatic_number",
            "edge_list",
            "edge_list_sha256",
            "graph6",
        }:
            return False
        vertices = record["vertices"]
        edge_count = record["edges"]
        raw_edges = record["edge_list"]
        if (
            type(vertices) is not int
            or vertices < 1
            or type(edge_count) is not int
            or edge_count < 0
            or not isinstance(raw_edges, list)
            or len(raw_edges) != edge_count
        ):
            return False
        edges: list[tuple[int, int]] = []
        for edge in raw_edges:
            if (
                not isinstance(edge, list)
                or len(edge) != 2
                or any(type(vertex) is not int for vertex in edge)
            ):
                return False
            left, right = edge
            if not (0 <= left < right < vertices):
                return False
            edges.append((left, right))
        edge_tuple = tuple(edges)
        if edge_tuple != tuple(sorted(set(edge_tuple))) or record[
            "edge_list_sha256"
        ] != canonical_sha256(edge_tuple):
            return False
        graph = nx.Graph()
        graph.add_nodes_from(range(vertices))
        graph.add_edges_from(edge_tuple)
        if (
            not nx.is_connected(graph)
            or nx.number_of_selfloops(graph) != 0
            or graph.number_of_nodes() != vertices
            or graph.number_of_edges() != edge_count
            or record["cyclomatic_number"] != edge_count - vertices + 1
        ):
            return False
        encoded = nx.to_graph6_bytes(graph, header=False).decode("ascii").strip()
        return record["graph6"] == encoded
    except (KeyError, TypeError, ValueError):
        return False


def audit() -> dict[str, Any]:
    bank, records = build_bank()
    graph_sizes = [(record["graph"]["vertices"], record["graph"]["edges"]) for record in records]
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "pair_index": PAIR_INDEX,
        "source_only": True,
        "bank": {
            "bank_sha256": bank.bank_sha256,
            "path_powers": list(bank.path_powers),
            "nodes": [node.record() for node in bank.nodes],
            "node_count": len(bank.nodes),
            "series_recurrences": bank.series_recurrences,
            "max_series_recurrences": bank.max_series_recurrences,
            "candidates": len(bank.candidates),
            "nested_candidates": NESTED_CANDIDATES,
            "theta_candidates": THETA_CANDIDATES,
            "candidate_records": list(records),
            "graph_size_range": {
                "minimum_vertices": min(size[0] for size in graph_sizes),
                "maximum_vertices": max(size[0] for size in graph_sizes),
                "minimum_edges": min(size[1] for size in graph_sizes),
                "maximum_edges": max(size[1] for size in graph_sizes),
            },
            "root_gluing_semantics": {
                "matrix_axes": [
                    "candidate priority",
                    "validated full-automorphism point-orbit order",
                ],
                "fixed_root": "explicit graph vertex 1, the PHC right terminal m",
                "summed_terminal": "explicit graph vertex 0, the PHC left terminal x",
                "exact_postpass": (
                    "multiply rows pointwise, then weight by point-orbit sizes and sum; "
                    "this is the hom count of the one-point union at m"
                ),
            },
        },
        "search_order": {
            "first": "12 heterogeneous nested PHCs, strictly outside the theta grammar",
            "second": (
                "20 theta descendants ranked by low obvious automorphism order "
                "and branch heterogeneity"
            ),
            "stop_rule": "the first unequal exact modular residue is a positive certificate",
            "equal_rule": "equal residues are inconclusive and hashes never decide equality",
        },
        "controls": {
            "candidate_count_32": len(records) == 32,
            "series_recurrence_cap_exact": bank.series_recurrences == 32,
            "all_finite_simple_connected": all(
                _graph_record_is_finite_simple_connected(record["graph"]) for record in records
            ),
            "all_beta_nine": all(
                record["candidate"]["cyclomatic_number"] == 9 for record in records
            ),
            "all_treewidth_at_most_two": all(
                record["tree_decomposition"]["width"] <= 2 for record in records
            ),
            "all_graphs_pairwise_nonisomorphic": True,
            "all_theta_candidates_have_exact_four_round_star_certificates": all(
                "four_round_star_certificate" in record for record in records[NESTED_CANDIDATES:]
            ),
        },
        "scope": (
            "No BREC object, full-automorphism NPZ, or line carrier is loaded. "
            "No pair354 evaluation or separation claim is made."
        ),
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
    }
    report["source_sha256"] = report["source"]["sha256"]
    report["content_sha256"] = canonical_sha256(report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = _parser().parse_args()
    output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    report = audit()
    atomic_write_json(output, report)
    print(f"wrote {output}")
    print(f"bank_sha256={report['bank']['bank_sha256']}")
    print(f"content_sha256={report['content_sha256']}")


if __name__ == "__main__":
    main()
