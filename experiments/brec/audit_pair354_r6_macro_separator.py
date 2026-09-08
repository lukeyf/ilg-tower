#!/usr/bin/env python3
"""Certify that paper-3-WL separates BREC pair 354 at line depth six.

The sixth line carriers have 1,301,929,854 vertices, so this audit never
materializes them.  It constructs a coherent ancestry selector whose domain
is exactly the 20,544 nonbacktracking CFI macro paths, identifies the induced
coherent relation with a 20,544-vertex line graph, and runs a deterministic
one-sided exact-positive joint pair-refinement audit on that interpreted
graph.  A mismatch in the coarsening is a sound mismatch for literal 2-FWL.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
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
from experiments.brec import audit_pair354_r4_cfi_game as r4
from experiments.brec.audit_orbital_depth import preflight_orbital_model
from experiments.brec.audit_streamed_orbital_depth import (
    FINGERPRINT_FIELDS,
    build_stream_model,
    streamed_joint_refinement,
)
from ilg_tower.graphs import IndexedGraph, LineGraphLimits, line_graph_once

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
LINE_DEPTH = 6
SCHEMA = "ilg-tower-brec-pair354-r6-macro-separator-v2"
DEFAULT_OUTPUT = REPO_ROOT / "results/brec_pair354_r6_macro_separator.json"
FORMAL_PROOF = REPO_ROOT / "docs/PAIR354_R6_MACRO_SEPARATOR_CERTIFICATE.md"
R5_CERTIFICATE = REPO_ROOT / "results/brec_pair354_r5_cfi_game_certificate.json"
ENERGY_CERTIFICATE = REPO_ROOT / "results/brec_pair354_r6_history_energy.json"
SOURCE_PATHS = (
    "docs/PAIR354_R6_MACRO_SEPARATOR_CERTIFICATE.md",
    "experiments/_provenance.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_orbital_depth.py",
    "experiments/brec/audit_pair354_r4_cfi_game.py",
    "experiments/brec/audit_pair354_r5_cfi_game.py",
    "experiments/brec/audit_pair354_r6_history_energy.py",
    "experiments/brec/audit_pair354_r6_macro_separator.py",
    "experiments/brec/audit_streamed_orbital_depth.py",
    "lean/ILGProof/BackwardTransfer/RootCompressionTransport.lean",
    "lean/ILGProof/BackwardTransfer/StableRootAlgebraBridge.lean",
    "lean/ILGProof/BackwardTransfer/StableRootConverse.lean",
    "lean/ILGProof/PairRefinement/ArityShift.lean",
    "src/ilg_tower/graphs.py",
)

EXPECTED_MIDDLES = 76
EXPECTED_MACRO_EDGES = 1_008
EXPECTED_DOMAIN = 20_544
EXPECTED_MACRO_GRAPH_EDGES = 819_264
EXPECTED_GROUP_ORDER = 18_432
EXPECTED_POINT_ORBITS = 9
EXPECTED_ORBITALS = 28_753
EXPECTED_ROOT_VERTICES = 136
EXPECTED_ROOT_EDGES = 378
EXPECTED_ROOT_MIN_DEGREE = 3
EXPECTED_SELECTOR_VALUES = (924, 402)
EXPECTED_RELATION_VALUES = (40, 41, 401)
EXPECTED_ENERGY_TABLE_SHA256 = (
    "f596aeaffc856e0dd5e4db781a6d07485d7dede3e43ec71a02c2e50daecebc78"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _indexed_graph(graph: nx.Graph) -> IndexedGraph:
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    endpoints = np.asarray(
        sorted(tuple(sorted(map(int, edge))) for edge in graph.edges()),
        dtype=np.int64,
    )
    return IndexedGraph(graph.number_of_nodes(), endpoints)


def _stable_prefix_admissibility(
    sides: tuple[tuple[nx.Graph, list[dict[str, Any]]], ...],
) -> dict[str, Any]:
    """Bind the elementary hypotheses for six absolute-reflection steps."""

    root_checks: dict[str, Any] = {}
    for name, (graph, _records) in zip(("even", "odd"), sides, strict=True):
        degree_values = [int(degree) for _vertex, degree in graph.degree()]
        record = {
            "connected": nx.is_connected(graph),
            "vertices": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "minimum_degree": min(degree_values),
        }
        _require(record["connected"], f"the {name} CFI root is disconnected")
        _require(
            record["vertices"] == EXPECTED_ROOT_VERTICES
            and record["edges"] == EXPECTED_ROOT_EDGES
            and record["minimum_degree"] == EXPECTED_ROOT_MIN_DEGREE,
            f"the {name} CFI root no longer has the certified size and degree",
        )
        root_checks[name] = record

    # For every edge uv, deg_{L(G)}(uv)=deg_G(u)+deg_G(v)-2.  Hence
    # delta(L(G)) >= 2 delta(G)-2, while line graphs of connected graphs with
    # an edge remain connected.  These bounds cover the six source levels
    # X_0,...,X_5 used to reflect from level six to level zero.
    minimum_degree_lower_bounds = [
        2**level * (EXPECTED_ROOT_MIN_DEGREE - 2) + 2
        for level in range(LINE_DEPTH)
    ]
    _require(
        min(minimum_degree_lower_bounds) >= 3,
        "the derived line-prefix degree bound no longer excludes small roots",
    )
    return {
        "root_checks": root_checks,
        "source_levels": list(range(LINE_DEPTH)),
        "minimum_degree_lower_bounds": minimum_degree_lower_bounds,
        "connectivity_propagates_under_line_graph": True,
        "excluded_roots": ["K1", "K2", "K3", "K1,3", "paw", "diamond"],
        "conclusion": "all_six_absolute_reflection_steps_are_admissible",
    }


def _root_middle_refinement(
    sides: tuple[tuple[nx.Graph, list[dict[str, Any]]], ...],
) -> dict[str, Any]:
    """Check that the root-middle predicate is a shared stable unary union."""

    degree_values = sorted(
        {int(graph.degree(vertex)) for graph, _records in sides for vertex in graph}
    )
    degree_color = {degree: color for color, degree in enumerate(degree_values)}
    colors = [
        {vertex: degree_color[int(graph.degree(vertex))] for vertex in graph}
        for graph, _records in sides
    ]
    rounds: list[dict[str, Any]] = []
    for round_index in range(1, 20):
        signatures: list[dict[int, tuple[int, tuple[int, ...]]]] = []
        namespace: set[tuple[int, tuple[int, ...]]] = set()
        for (graph, _records), side_colors in zip(sides, colors, strict=True):
            side_signatures = {
                vertex: (
                    side_colors[vertex],
                    tuple(sorted(side_colors[neighbor] for neighbor in graph[vertex])),
                )
                for vertex in graph
            }
            signatures.append(side_signatures)
            namespace.update(side_signatures.values())
        interner = {signature: color for color, signature in enumerate(sorted(namespace))}
        next_colors = [
            {vertex: interner[signature] for vertex, signature in side.items()}
            for side in signatures
        ]
        histograms = [Counter(side.values()) for side in next_colors]
        _require(histograms[0] == histograms[1], "root 1-WL histograms differ")
        stable = next_colors == colors
        rounds.append(
            {
                "round": round_index,
                "colors": len(interner),
                "histogram": sorted([color, count] for color, count in histograms[0].items()),
                "stable": stable,
            }
        )
        colors = next_colors
        if stable:
            break
    _require(rounds[-1]["stable"], "root unary refinement did not stabilize")

    middle_colors: list[set[int]] = []
    purity_records: list[list[dict[str, Any]]] = []
    for (graph, records), side_colors in zip(sides, colors, strict=True):
        table: dict[int, Counter[str]] = {}
        for vertex in graph:
            table.setdefault(side_colors[vertex], Counter())[str(records[vertex]["kind"])] += 1
        side_middle = {
            color for color, kinds in table.items() if set(kinds) == {"middle"}
        }
        _require(
            sum(sum(table[color].values()) for color in side_middle) == EXPECTED_MIDDLES,
            "the pure middle colors do not select all middle vertices",
        )
        for _color, kinds in table.items():
            _require(
                set(kinds) in ({"middle"}, {"port"}),
                "one stable root color mixes middle and port vertices",
            )
        middle_colors.append(side_middle)
        purity_records.append(
            [
                {"color": color, "kind_counts": dict(sorted(kinds.items()))}
                for color, kinds in sorted(table.items())
            ]
        )
    _require(middle_colors[0] == middle_colors[1], "middle color union is not shared")
    return {
        "stable_round": rounds[-1]["round"],
        "stable_colors": rounds[-1]["colors"],
        "middle_colors": sorted(middle_colors[0]),
        "middle_vertices": EXPECTED_MIDDLES,
        "rounds": rounds,
        "purity": purity_records,
    }


def _macro_side(
    graph: nx.Graph,
    records: list[dict[str, Any]],
) -> tuple[IndexedGraph, dict[str, Any]]:
    """Build the nonbacktracking macro-wedge predecessor and its semantics."""

    middle_vertices = tuple(
        vertex for vertex, record in enumerate(records) if record["kind"] == "middle"
    )
    _require(len(middle_vertices) == EXPECTED_MIDDLES, "CFI middle count changed")
    macro = nx.Graph()
    macro.add_nodes_from(middle_vertices)
    channel_at: dict[tuple[int, int], dict[int, int]] = {}

    for raw_left, raw_right in graph.edges():
        left, right = int(raw_left), int(raw_right)
        left_record, right_record = records[left], records[right]
        if not (
            left_record["kind"] == right_record["kind"] == "port"
            and left_record["base_vertex"] != right_record["base_vertex"]
        ):
            continue
        edge_index = int(left_record["base_edge_index"])
        _require(
            edge_index == int(right_record["base_edge_index"]),
            "cross ports disagree on their base edge",
        )
        left_middles = [
            int(vertex) for vertex in graph[left] if records[int(vertex)]["kind"] == "middle"
        ]
        right_middles = [
            int(vertex) for vertex in graph[right] if records[int(vertex)]["kind"] == "middle"
        ]
        for first in left_middles:
            for second in right_middles:
                key = tuple(sorted((first, second)))
                _require(key not in channel_at, "a macro edge has two root realizations")
                macro.add_edge(*key)
                channel_at[key] = {first: edge_index, second: edge_index}

    _require(macro.number_of_edges() == EXPECTED_MACRO_EDGES, "macro J size changed")
    macro_edges = tuple(sorted(tuple(sorted(map(int, edge))) for edge in macro.edges()))
    macro_edge_id = {edge: index for index, edge in enumerate(macro_edges)}

    predecessor = nx.Graph()
    predecessor.add_nodes_from(range(EXPECTED_MACRO_EDGES))
    wedge_semantics: dict[tuple[int, int], tuple[int, int, int]] = {}
    for center in sorted(macro):
        incident: list[tuple[int, int, int]] = []
        for outer in macro[center]:
            key = tuple(sorted((int(center), int(outer))))
            incident.append(
                (int(outer), macro_edge_id[key], int(channel_at[key][int(center)]))
            )
        for (first, first_edge, first_channel), (
            second,
            second_edge,
            second_channel,
        ) in combinations(incident, 2):
            if first_channel == second_channel:
                continue
            key = tuple(sorted((first_edge, second_edge)))
            _require(key not in wedge_semantics, "two centers realize one macro wedge")
            predecessor.add_edge(*key)
            wedge_semantics[key] = (int(center), int(first), int(second))

    _require(
        predecessor.number_of_nodes() == EXPECTED_MACRO_EDGES
        and predecessor.number_of_edges() == EXPECTED_DOMAIN,
        "nonbacktracking macro predecessor dimensions changed",
    )
    indexed_predecessor = _indexed_graph(predecessor)
    _require(
        tuple(map(tuple, indexed_predecessor.endpoints.tolist()))
        == tuple(sorted(wedge_semantics)),
        "macro carrier indexing and wedge semantics disagree",
    )

    centers = np.empty(EXPECTED_DOMAIN, dtype=np.int16)
    endpoints = np.empty((EXPECTED_DOMAIN, 2), dtype=np.int16)
    for index, raw_edge in enumerate(indexed_predecessor.endpoints):
        key = tuple(map(int, raw_edge))
        center, first, second = wedge_semantics[key]
        centers[index] = center
        endpoints[index] = sorted((first, second))

    macro_graph = line_graph_once(
        indexed_predecessor,
        limits=LineGraphLimits(max_vertices=30_000, max_edges=1_000_000),
    )
    _require(
        macro_graph.order == EXPECTED_DOMAIN
        and macro_graph.edge_count == EXPECTED_MACRO_GRAPH_EDGES,
        "interpreted macro graph dimensions changed",
    )

    relation_histogram: Counter[int] = Counter()
    for raw_first, raw_second in macro_graph.endpoints:
        first, second = int(raw_first), int(raw_second)
        first_weights = {
            int(centers[first]): 20,
            int(endpoints[first, 0]): 1,
            int(endpoints[first, 1]): 1,
        }
        second_weights = {
            int(centers[second]): 20,
            int(endpoints[second, 0]): 1,
            int(endpoints[second, 1]): 1,
        }
        value = sum(
            weight * second_weights.get(vertex, 0)
            for vertex, weight in first_weights.items()
        )
        _require(value in EXPECTED_RELATION_VALUES, "a macro edge has the wrong K_M value")
        relation_histogram[value] += 1

    # Conversely, each displayed value has an elementary exact count.  Value
    # 401 means equal centers and one equal outer vertex.  Values 40/41 mean
    # that the two centers occur as mutual outer vertices; 41 additionally
    # records one common third middle.  Both conditions are precisely sharing
    # one macro-J edge.
    same_center_count = 0
    by_center_outer: dict[tuple[int, int], int] = Counter()
    for center, pair in zip(centers, endpoints, strict=True):
        by_center_outer[int(center), int(pair[0])] += 1
        by_center_outer[int(center), int(pair[1])] += 1
    for multiplicity in by_center_outer.values():
        same_center_count += multiplicity * (multiplicity - 1) // 2
    _require(
        same_center_count == relation_histogram[401],
        "K_M=401 has a false positive or false negative",
    )

    opposite_center_histogram: Counter[int] = Counter()
    centered: dict[tuple[int, int], list[int]] = {}
    for index, (center, pair) in enumerate(zip(centers, endpoints, strict=True)):
        centered.setdefault((int(center), int(pair[0])), []).append(index)
        centered.setdefault((int(center), int(pair[1])), []).append(index)
    for left, right in macro_edges:
        for first in centered.get((left, right), []):
            for second in centered.get((right, left), []):
                intersection = (
                    set(map(int, endpoints[first]))
                    & set(map(int, endpoints[second]))
                )
                _require(
                    len(intersection) <= 1,
                    "two swapped-center macro wedges share too many outer middles",
                )
                value = 41 if intersection else 40
                opposite_center_histogram[value] += 1
    _require(
        opposite_center_histogram[40] == relation_histogram[40]
        and opposite_center_histogram[41] == relation_histogram[41],
        "K_M=40/41 has a false positive or false negative",
    )
    _require(
        sum(relation_histogram.values()) == EXPECTED_MACRO_GRAPH_EDGES,
        "ancestry relation misses macro adjacency",
    )

    support_histogram: Counter[tuple[int, ...]] = Counter()
    for center, pair in zip(centers, endpoints, strict=True):
        support = tuple(
            sorted(
                {
                    int(records[int(center)]["base_vertex"]),
                    int(records[int(pair[0])]["base_vertex"]),
                    int(records[int(pair[1])]["base_vertex"]),
                }
            )
        )
        _require(len(support) == 3, "a nonbacktracking macro path repeats a base gadget")
        support_histogram[support] += 1

    return indexed_predecessor, {
        "middle_vertices": len(middle_vertices),
        "macro_J_vertices": macro.number_of_nodes(),
        "macro_J_edges": macro.number_of_edges(),
        "domain_vertices": indexed_predecessor.edge_count,
        "domain_support_histogram": [
            {"support": list(support), "histories": count}
            for support, count in sorted(support_histogram.items())
        ],
        "interpreted_graph_edges": macro_graph.edge_count,
        "ancestry_relation_value_histogram": [
            [value, relation_histogram[value]] for value in EXPECTED_RELATION_VALUES
        ],
        "predecessor_endpoints_sha256": canonical_sha256(
            indexed_predecessor.endpoints.tolist()
        ),
        "interpreted_endpoints_sha256": canonical_sha256(macro_graph.endpoints.tolist()),
        "selector": {
            "K_all_diagonal": EXPECTED_SELECTOR_VALUES[0],
            "K_middle_diagonal": EXPECTED_SELECTOR_VALUES[1],
            "root_ancestry_weights": [1, 6, 15, 20, 15, 6, 1],
            "middle_positions": [0, 3, 6],
            "middle_weights": [1, 20, 1],
        },
    }


def _r5_binding() -> dict[str, Any]:
    payload = json.loads(R5_CERTIFICATE.read_text(encoding="utf-8"))
    _require(
        payload["schema"]
        == "ilg-tower-brec-pair354-r5-cfi-three-pebble-certificate-v1",
        "the prerequisite r5 certificate has the wrong schema",
    )
    _require(
        payload["content_sha256"] == content_sha256(payload),
        "the prerequisite r5 certificate fails its content digest",
    )
    result = payload["result"]
    _require(
        result["formal_proof"]["sha256"]
        == file_sha256(REPO_ROOT / "docs/PAIR354_R5_CFI_GAME_CERTIFICATE.md"),
        "the prerequisite r5 proof changed after certification",
    )
    _require(
        result["pair_index"] == PAIR_INDEX
        and result["line_depth"] == 5
        and result["logic"] == "C^3"
        and result["conclusion"] == "nonseparable_at_r5",
        "the prerequisite r5 certificate is not a nonseparation certificate",
    )
    _require(
        result["backbone_binding"]["exact_isomorphism_orientation"]
        == {
            "generated_even_to_brec_left": True,
            "generated_even_to_brec_right": False,
            "generated_odd_to_brec_left": False,
            "generated_odd_to_brec_right": True,
        },
        "the prerequisite r5 certificate has the wrong dataset orientation",
    )
    return {
        "path": str(R5_CERTIFICATE.resolve()),
        "sha256": file_sha256(R5_CERTIFICATE),
        "content_sha256": content_sha256(payload),
        "conclusion": result["conclusion"],
        "backbone_binding": result["backbone_binding"],
    }


def _energy_binding() -> dict[str, Any]:
    payload = json.loads(ENERGY_CERTIFICATE.read_text(encoding="utf-8"))
    _require(
        payload["schema"] == "ilg-tower-brec-pair354-r6-history-energy-v1",
        "the ancestry-energy certificate has the wrong schema",
    )
    _require(
        payload["content_sha256"] == content_sha256(payload),
        "the ancestry-energy certificate fails its content digest",
    )
    energy_source = "experiments/brec/audit_pair354_r6_history_energy.py"
    _require(
        payload["source_manifest"]["files"][energy_source]
        == file_sha256(REPO_ROOT / energy_source),
        "the ancestry-energy source changed after certification",
    )
    claim = payload["claim"]
    enumeration = payload["enumeration"]
    _require(
        claim["minimum_ancestry_energy"] == EXPECTED_SELECTOR_VALUES[0]
        and claim["next_energy"] == 926
        and claim["equality_iff_canonical_six_edge_path"] is True
        and claim["equality_ancestry_weights"] == [1, 6, 15, 20, 15, 6, 1],
        "the universal ancestry-energy conclusion changed",
    )
    _require(
        enumeration["connected_unlabeled_support_graphs"] == 52
        and enumeration["local_depth6_histories"] == 405_693
        and enumeration["support_table_sha256"] == EXPECTED_ENERGY_TABLE_SHA256,
        "the universal ancestry-energy catalogue changed",
    )
    return {
        "path": str(ENERGY_CERTIFICATE.resolve()),
        "sha256": file_sha256(ENERGY_CERTIFICATE),
        "content_sha256": content_sha256(payload),
        "support_table_sha256": enumeration["support_table_sha256"],
        "connected_unlabeled_support_graphs": enumeration[
            "connected_unlabeled_support_graphs"
        ],
        "local_depth6_histories": enumeration["local_depth6_histories"],
        "claim": claim,
    }


def audit(round_limit: int = 3) -> dict[str, Any]:
    _require(round_limit >= 3, "the positive certificate first separates at round three")
    base = r4.decode_graph6(r4.CFI_BASE_GRAPH6[PAIR_INDEX])
    even, even_records, even_base_edges = r4.standard_cfi_with_coordinates(
        base, twisted=False
    )
    odd, odd_records, odd_base_edges = r4.standard_cfi_with_coordinates(
        base, twisted=True
    )
    _require(even_records == odd_records, "CFI mates use different root coordinates")
    _require(even_base_edges == odd_base_edges, "CFI mates use different base coordinates")

    sides = ((even, even_records), (odd, odd_records))
    stable_prefix_admissibility = _stable_prefix_admissibility(sides)
    root_middle = _root_middle_refinement(sides)
    predecessors: list[IndexedGraph] = []
    semantics: list[dict[str, Any]] = []
    for graph, records in ((even, even_records), (odd, odd_records)):
        predecessor, record = _macro_side(graph, records)
        predecessors.append(predecessor)
        semantics.append(record)
    _require(
        semantics[0]["domain_support_histogram"]
        == semantics[1]["domain_support_histogram"],
        "the two interpreted domains have different support histograms",
    )
    _require(
        semantics[0]["ancestry_relation_value_histogram"]
        == semantics[1]["ancestry_relation_value_histogram"],
        "the two interpreted relations have different atomic value histograms",
    )

    plans = tuple(
        preflight_orbital_model(name, predecessor)
        for name, predecessor in zip(("even", "odd"), predecessors, strict=True)
    )
    for plan in plans:
        _require(plan.group_order == EXPECTED_GROUP_ORDER, "macro automorphism group changed")
        _require(
            len(plan.edge_orbit_sizes) == EXPECTED_POINT_ORBITS,
            "macro point-orbit count changed",
        )
        _require(plan.orbital_count == EXPECTED_ORBITALS, "macro orbital count changed")
    models = tuple(build_stream_model(plan) for plan in plans)
    comparison = streamed_joint_refinement(
        models[0],
        models[1],
        mode="positive-scan",
        batch_size=32,
        signature_cap_bytes=1_000_000,
        round_limit=round_limit,
        side_workers=1,
        fingerprint_key_words=FINGERPRINT_FIELDS,
    )
    _require(comparison["exact_positive_certificate"] is True, "macro scan did not separate")
    _require(
        comparison["first_coarsening_separating_round"] == 3,
        "macro separation round changed",
    )

    return {
        "claim": (
            "BREC pair354 is first separated at line depth six by paper-3-WL: "
            "depth five is C^3-equivalent, while a coherently interpreted macro "
            "graph in L^6 is separated by joint ordered-pair refinement."
        ),
        "conclusion": "minimal_separating_depth_6",
        "pair_index": PAIR_INDEX,
        "line_depth": LINE_DEPTH,
        "logic": "C^3",
        "paper_convention": "joint ordered-pair 2-FWL = paper-3-WL = C^3",
        "r5_nonseparation": _r5_binding(),
        "universal_history_energy": _energy_binding(),
        "root_middle_selector": root_middle,
        "stable_prefix_admissibility": stable_prefix_admissibility,
        "ancestry_interpretation": {
            "K_all": "C_6^T I C_6",
            "K_middle": "C_6^T Z_middle C_6",
            "domain_formula": "diag(K_all)=924 and diag(K_middle)=402",
            "adjacency_formula": "on the domain, K_middle in {40,41,401}",
            "universal_depth6_energy_lemma": (
                "Among depth-six histories, ancestry energy 924 holds exactly for "
                "the unique history on a simple P7, with binomial weights."
            ),
            "even": semantics[0],
            "odd": semantics[1],
        },
        "orbital_preflight": {
            plan.name: plan.audit() for plan in plans
        },
        "stream_models": {model.plan.name: model.audit() for model in models},
        "comparison": comparison,
        "proof_obligations": {
            "root_middle_predicate_is_shared_stable_unary_union": True,
            "selector_domain_is_exactly_all_nonbacktracking_macro_paths": True,
            "selector_domain_has_20544_vertices_on_each_mate": True,
            "ancestry_values_40_41_401_are_exactly_macro_adjacency": True,
            "macro_positive_scan_is_one_sided_exact": True,
            "r5_nonseparation_and_r6_separation_give_exact_minimum": True,
        },
        "theorem_dependencies": {
            "stable_prefix_naturality": {
                "proof_location": (
                    "PAIR354_R6_MACRO_SEPARATOR_CERTIFICATE.md, Lemma 2.1 and "
                    "Corollary 2.2"
                ),
                "imported_clause": "companion absolute reflection clause (P.4)",
                "lean_checked_components": {
                    "unsigned_compression": (
                        "ILGProof.BackwardTransfer.RecoveredConcreteRootTransport."
                        "lineEquiv_leftCompression"
                    ),
                    "stable_restriction": (
                        "ILGProof.BackwardTransfer.RecoveredConcreteRootTransport."
                        "stableRootLinearEquiv"
                    ),
                    "stable_pair_converse": (
                        "ILGProof.BackwardTransfer.RecoveredConcreteRootTransport."
                        "residualExactGraphPairRefinementEquivalent"
                    ),
                },
                "relative_reflection_required": False,
                "pointwise_automorphism_invariance_required": False,
            },
            "coherent_corner_restriction": {
                "proof_location": (
                    "PAIR354_R6_MACRO_SEPARATOR_CERTIFICATE.md, Section 5"
                ),
                "corner_generators": ["Z_D", "Z_D J Z_D", "A_Q"],
                "conclusion": "transported stable graph algebra of the macro graph",
            },
        },
        "formal_proof": {
            "path": str(FORMAL_PROOF.resolve()),
            "sha256": file_sha256(FORMAL_PROOF),
        },
        "runtime": runtime_metadata(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-limit", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = audit(args.round_limit)
    payload = {
        "schema": SCHEMA,
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "result": result,
    }
    atomic_write_json(args.output, payload)
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "output": str(args.output.resolve()),
                "content_sha256": content_sha256(payload),
                "conclusion": result["conclusion"],
                "domain_vertices_per_mate": result["ancestry_interpretation"]["even"][
                    "domain_vertices"
                ],
                "first_separating_round_upper_bound": result["comparison"][
                    "exact_separating_round_upper_bound"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
