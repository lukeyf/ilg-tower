"""Reconstruct and audit the 40 hardest BREC CFI pairs from tiny bases.

The recovered bases have at most seven vertices.  For every pair this audit
checks the closed-form order and size of the standard CFI construction against
the pinned BREC artifact, regenerates both parity mates, and checks their exact
isomorphism orientation:

``dataset[:, 0]`` is the untwisted/even mate and ``dataset[:, 1]`` is the
one-edge-twisted/odd mate.

The output also records explicit, adjacency-verified bijections from standard
CFI coordinates to the pinned dataset vertices.  These maps let later symbolic
experiments work in base/fibre coordinates without rediscovering an
isomorphism or constructing a line graph.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx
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
    load_brec_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-cfi-backbone-manifest-v2"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_cfi_backbones.py",
)

# Graph6 is ASCII.  The three strings containing ``\\`` deliberately use a
# Python escape so the decoded graph6 value contains one backslash byte.
CFI_BASE_GRAPH6 = {
    320: "FKL\\W",
    321: "FF|b?",
    322: "Fl]Z?",
    323: "Fxqgg",
    324: "F}ys_",
    325: "FxT`o",
    326: "FxeKo",
    327: "EjtW",
    328: "FhxxG",
    329: "FGM]w",
    330: "FBh|w",
    331: "FFh}o",
    332: "FEynw",
    333: "D]w",
    334: "FwVy_",
    335: "Flu]?",
    336: "EhdW",
    337: "F}qtO",
    338: "FB`~W",
    339: "FleL_",
    340: "FIm~g",
    341: "Fsn]w",
    342: "FEyvw",
    343: "D~{",
    344: "FD\\~W",
    345: "F~~z?",
    346: "FBY|w",
    347: "FlnyG",
    348: "FLUmW",
    349: "Fbh|w",
    350: "FJfno",
    351: "FbY|w",
    352: "FeN~w",
    353: "F{e}o",
    354: "Fs\\zw",
    355: "FpLYw",
    356: "E~~w",
    357: "FBY~o",
    358: "Fb]lg",
    359: "Ez~w",
}
EXACT_ISOMORPHISM_INDICES = tuple(range(320, 360))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def decode_graph6(encoded: str) -> nx.Graph:
    """Decode one headerless graph6 string with deterministic integer labels."""

    graph = nx.from_graph6_bytes(encoded.encode("ascii"))
    return nx.convert_node_labels_to_integers(graph, ordering="sorted")


def cfi_order_and_size(base: nx.Graph) -> tuple[int, int]:
    """Return standard-CFI ``(|V|, |E|)`` directly from base degrees."""

    degrees = tuple(degree for _, degree in base.degree())
    _require(all(degree >= 1 for degree in degrees), "CFI base has an isolated vertex")
    base_size = base.number_of_edges()
    order = 4 * base_size + sum(2 ** (degree - 1) for degree in degrees)
    size = 2 * base_size + sum(degree * 2 ** (degree - 1) for degree in degrees)
    return order, size


def _coordinate_sort_key(coordinate: tuple[Any, ...]) -> tuple[Any, ...]:
    """Return the stable generated-vertex order used in the manifest."""

    kind = coordinate[0]
    if kind == "port":
        _, vertex, edge_index, bit = coordinate
        return (0, vertex, edge_index, bit, ())
    _require(kind == "middle", "unknown standard-CFI coordinate kind")
    _, vertex, subset = coordinate
    return (1, vertex, -1, -1, subset)


def _coordinate_record(
    coordinate: tuple[Any, ...],
    base_edges: tuple[tuple[int, int], ...],
) -> dict[str, Any]:
    """Encode one standard-CFI coordinate as stable JSON data."""

    kind = coordinate[0]
    if kind == "port":
        _, vertex, edge_index, bit = coordinate
        return {
            "kind": "port",
            "base_vertex": int(vertex),
            "base_edge_index": int(edge_index),
            "base_edge": list(base_edges[edge_index]),
            "bit": int(bit),
        }
    _require(kind == "middle", "unknown standard-CFI coordinate kind")
    _, vertex, subset = coordinate
    return {
        "kind": "middle",
        "base_vertex": int(vertex),
        "even_subset_edge_indices": list(subset),
    }


def standard_cfi_with_coordinates(
    base: nx.Graph,
    *,
    twisted: bool,
) -> tuple[nx.Graph, list[dict[str, Any]], tuple[tuple[int, int], ...]]:
    """Construct one standard CFI mate and its stable fibre coordinates."""

    base = nx.convert_node_labels_to_integers(base, ordering="sorted")
    _require(nx.is_connected(base), "CFI base must be connected")
    base_edges = tuple(sorted(tuple(sorted(edge)) for edge in base.edges()))
    incidences = {
        vertex: tuple(edge_index for edge_index, edge in enumerate(base_edges) if vertex in edge)
        for vertex in base
    }

    labelled = nx.Graph()
    for vertex in base:
        incident_edges = incidences[vertex]
        for edge_index in incident_edges:
            labelled.add_node(("port", vertex, edge_index, 0))
            labelled.add_node(("port", vertex, edge_index, 1))
        for subset_size in range(0, len(incident_edges) + 1, 2):
            for raw_subset in combinations(incident_edges, subset_size):
                subset = frozenset(raw_subset)
                middle = ("middle", vertex, raw_subset)
                labelled.add_node(middle)
                for edge_index in incident_edges:
                    labelled.add_edge(
                        middle,
                        ("port", vertex, edge_index, int(edge_index in subset)),
                    )

    twist_index = len(base_edges) - 1
    for edge_index, (left, right) in enumerate(base_edges):
        parity = int(twisted and edge_index == twist_index)
        for bit in (0, 1):
            labelled.add_edge(
                ("port", left, edge_index, bit),
                ("port", right, edge_index, bit ^ parity),
            )

    ordered_coordinates = tuple(sorted(labelled, key=_coordinate_sort_key))
    coordinate_to_vertex = {
        coordinate: vertex for vertex, coordinate in enumerate(ordered_coordinates)
    }
    output = nx.relabel_nodes(labelled, coordinate_to_vertex, copy=True)
    _require(
        set(output) == set(range(output.number_of_nodes())),
        "generated CFI graph does not use the declared coordinate indices",
    )
    records = [_coordinate_record(coordinate, base_edges) for coordinate in ordered_coordinates]
    return output, records, base_edges


def standard_cfi(base: nx.Graph, *, twisted: bool) -> nx.Graph:
    """Construct the standard even CFI graph or its one-edge odd mate."""

    graph, _, _ = standard_cfi_with_coordinates(base, twisted=twisted)
    return graph


def _sorted_nodes(graph: Any) -> tuple[Any, ...]:
    """Return a deterministic node order, including for heterogeneous labels."""

    try:
        return tuple(sorted(graph.nodes()))
    except TypeError:
        return tuple(sorted(graph.nodes(), key=lambda node: (type(node).__name__, repr(node))))


def _pynauty_graph_and_nodes(graph: Any) -> tuple[pynauty.Graph, tuple[Any, ...]]:
    """Convert a NetworkX-like graph and retain its normalization map."""

    nodes = _sorted_nodes(graph)
    node_to_index = {node: index for index, node in enumerate(nodes)}
    normalized_adjacency = {
        node_to_index[node]: [node_to_index[neighbor] for neighbor in graph[node]] for node in nodes
    }
    return pynauty.Graph(len(nodes), adjacency_dict=normalized_adjacency), nodes


def _pynauty_graph(graph: Any) -> pynauty.Graph:
    """Convert a NetworkX-like graph for exact canonical isomorphism."""

    normalized, _ = _pynauty_graph_and_nodes(graph)
    return normalized


def exact_isomorphic(left: Any, right: Any) -> bool:
    """Return exact graph isomorphism using nauty canonical refinement."""

    return bool(pynauty.isomorphic(_pynauty_graph(left), _pynauty_graph(right)))


def _canonical_certificate_sha256(graph: Any) -> str:
    """Hash nauty's exact canonical certificate for compact provenance."""

    return sha256(pynauty.certificate(_pynauty_graph(graph))).hexdigest()


def _verify_isomorphism_bijection(
    left: Any,
    right: Any,
    mapping: dict[Any, Any],
) -> None:
    """Verify a proposed bijection by exact node and edge-set equality."""

    _require(set(mapping) == set(left.nodes()), "bijection omits a source vertex")
    _require(
        set(mapping.values()) == set(right.nodes()),
        "bijection does not cover each target vertex exactly once",
    )
    mapped_edges = {
        frozenset((mapping[left_vertex], mapping[right_vertex]))
        for left_vertex, right_vertex in left.edges()
    }
    target_edges = {
        frozenset((left_vertex, right_vertex)) for left_vertex, right_vertex in right.edges()
    }
    _require(mapped_edges == target_edges, "canonical bijection does not preserve adjacency")


def exact_isomorphism_bijection(left: Any, right: Any) -> dict[Any, Any] | None:
    """Recover and verify an exact isomorphism through canonical labellings."""

    left_nauty, left_nodes = _pynauty_graph_and_nodes(left)
    right_nauty, right_nodes = _pynauty_graph_and_nodes(right)
    if not pynauty.isomorphic(left_nauty, right_nauty):
        return None
    left_canonical_order = pynauty.canon_label(left_nauty)
    right_canonical_order = pynauty.canon_label(right_nauty)
    _require(
        len(left_canonical_order) == len(right_canonical_order),
        "canonical orders have unequal lengths",
    )
    mapping = {
        left_nodes[left_canonical_order[position]]: right_nodes[right_canonical_order[position]]
        for position in range(len(left_canonical_order))
    }
    _verify_isomorphism_bijection(left, right, mapping)
    return mapping


def _indexed_bijection_record(
    mapping: dict[Any, Any],
    *,
    order: int,
) -> dict[str, Any]:
    """Encode both directions of an integer-indexed coordinate bijection."""

    _require(set(mapping) == set(range(order)), "generated vertices are not indexed")
    _require(
        set(mapping.values()) == set(range(order)),
        "BREC vertices are not consecutively integer indexed",
    )
    generated_to_dataset = [int(mapping[vertex]) for vertex in range(order)]
    inverse = {dataset: generated for generated, dataset in mapping.items()}
    dataset_to_generated = [int(inverse[vertex]) for vertex in range(order)]
    _require(
        all(
            dataset_to_generated[dataset] == generated
            for generated, dataset in enumerate(generated_to_dataset)
        ),
        "serialized coordinate maps are not mutual inverses",
    )
    serialized = json.dumps(
        {
            "dataset_to_generated": dataset_to_generated,
            "generated_to_dataset": generated_to_dataset,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {
        "generated_to_dataset": generated_to_dataset,
        "dataset_to_generated": dataset_to_generated,
        "mapping_sha256": sha256(serialized).hexdigest(),
        "adjacency_verified": True,
    }


def _root_record(graph: Any) -> dict[str, int]:
    _require(hasattr(graph, "nodes") and hasattr(graph, "edges"), "invalid BREC graph")
    return {
        "vertices": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
    }


def backbone_entry(dataset: Any, index: int) -> dict[str, Any]:
    """Verify one CFI pair against its base graph and record the coordinate maps."""

    encoded = CFI_BASE_GRAPH6[index]
    base = decode_graph6(encoded)
    _require(nx.is_connected(base), f"base {index} is disconnected")
    predicted_order, predicted_size = cfi_order_and_size(base)
    observed = [_root_record(dataset[index, side]) for side in (0, 1)]
    expected = {"vertices": predicted_order, "edges": predicted_size}
    _require(
        observed == [expected, expected],
        f"closed-form CFI size mismatch at BREC index {index}",
    )
    entry: dict[str, Any] = {
        "index": index,
        "base_graph6": encoded,
        "base_vertices": base.number_of_nodes(),
        "base_edges": base.number_of_edges(),
        "base_degree_sequence": sorted(degree for _, degree in base.degree()),
        "predicted_cfi_root": expected,
        "observed_brec_roots": {"left": observed[0], "right": observed[1]},
        "closed_form_size_matches_both_sides": True,
        "exact_isomorphism_checked": True,
    }
    even, even_coordinates, base_edges = standard_cfi_with_coordinates(
        base,
        twisted=False,
    )
    odd, odd_coordinates, odd_base_edges = standard_cfi_with_coordinates(
        base,
        twisted=True,
    )
    _require(
        even_coordinates == odd_coordinates and base_edges == odd_base_edges,
        f"CFI mates use inconsistent coordinate systems at {index}",
    )
    matrix = {
        "generated_even_to_brec_left": exact_isomorphic(even, dataset[index, 0]),
        "generated_even_to_brec_right": exact_isomorphic(even, dataset[index, 1]),
        "generated_odd_to_brec_left": exact_isomorphic(odd, dataset[index, 0]),
        "generated_odd_to_brec_right": exact_isomorphic(odd, dataset[index, 1]),
    }
    expected_matrix = {
        "generated_even_to_brec_left": True,
        "generated_even_to_brec_right": False,
        "generated_odd_to_brec_left": False,
        "generated_odd_to_brec_right": True,
    }
    _require(matrix == expected_matrix, f"CFI parity orientation mismatch at {index}")

    even_to_left = exact_isomorphism_bijection(even, dataset[index, 0])
    odd_to_right = exact_isomorphism_bijection(odd, dataset[index, 1])
    _require(even_to_left is not None, f"missing even-to-left map at {index}")
    _require(odd_to_right is not None, f"missing odd-to-right map at {index}")
    order = even.number_of_nodes()
    entry["exact_isomorphism_matrix"] = matrix
    entry["dataset_orientation"] = "left=even, right=one-edge-twisted-odd"
    entry["coordinate_system"] = {
        "base_edges_by_index": [list(edge) for edge in base_edges],
        "odd_twist_base_edge_index": len(base_edges) - 1,
        "odd_twist_base_edge": list(base_edges[-1]),
        "generated_vertex_coordinates": even_coordinates,
    }
    entry["coordinate_bijections"] = {
        "generated_even_to_brec_left": _indexed_bijection_record(
            even_to_left,
            order=order,
        ),
        "generated_odd_to_brec_right": _indexed_bijection_record(
            odd_to_right,
            order=order,
        ),
    }
    entry["canonical_certificate_sha256"] = {
        "generated_even": _canonical_certificate_sha256(even),
        "brec_left": _canonical_certificate_sha256(dataset[index, 0]),
        "generated_odd": _canonical_certificate_sha256(odd),
        "brec_right": _canonical_certificate_sha256(dataset[index, 1]),
    }
    certificates = entry["canonical_certificate_sha256"]
    _require(
        certificates["generated_even"] == certificates["brec_left"]
        and certificates["generated_odd"] == certificates["brec_right"]
        and certificates["generated_even"] != certificates["generated_odd"],
        f"canonical certificate parity mismatch at {index}",
    )
    return entry


def audit(brec_path: Path) -> dict[str, Any]:
    dataset = load_brec_artifact(brec_path)
    _require(
        tuple(CFI_BASE_GRAPH6) == tuple(range(320, 360)),
        "backbone manifest must cover exactly BREC indices 320..359",
    )

    entries: list[dict[str, Any]] = []
    for index in CFI_BASE_GRAPH6:
        entries.append(backbone_entry(dataset, index))

    return {
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "index_range": [320, 360],
        "entries": entries,
        "summary": {
            "pairs": len(entries),
            "closed_form_size_matches": len(entries),
            "exact_isomorphism_indices": list(EXACT_ISOMORPHISM_INDICES),
            "exact_isomorphism_orientation_matches": len(EXACT_ISOMORPHISM_INDICES),
            "explicit_coordinate_bijections": 2 * len(entries),
            "adjacency_verified_coordinate_bijections": 2 * len(entries),
        },
        "method": {
            "construction": (
                "standard CFI with one port pair per base incidence, one middle vertex "
                "per even local incidence subset, and one crossed base edge for odd parity"
            ),
            "vertex_formula": "4*|E(B)| + sum_v 2^(degree(v)-1)",
            "edge_formula": "2*|E(B)| + sum_v degree(v)*2^(degree(v)-1)",
            "isomorphism": (
                "exact pynauty graph isomorphism and canonical-labelling bijection, "
                "followed by exact mapped-edge-set equality"
            ),
            "coordinate_order": (
                "all port coordinates lexicographically by base vertex, base-edge "
                "index, and bit; then middle coordinates by base vertex and even subset"
            ),
            "line_graphs_constructed": False,
        },
        "scope": (
            "All 40 recovered bases receive a pinned-artifact closed-form size check, "
            "fresh generated-graph parity-orientation checks, and explicit verified "
            "coordinate bijections for both mates."
        ),
        "runtime": runtime_metadata(),
    }


def manifest_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Wrap audit entries with the schema, dataset and source bindings."""

    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    return {
        "schema": SCHEMA,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "source": source,
        "source_sha256": source["sha256"],
        "result": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brec-path", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/certificates/brec_cfi_backbone_manifest.json"),
    )
    args = parser.parse_args()

    atomic_write_json(args.output, manifest_payload(audit(args.brec_path)))
    written = json.loads(args.output.read_text(encoding="utf-8"))
    _require(written["content_sha256"] == content_sha256(written), "content digest mismatch")
    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(args.output),
                "content_sha256": written["content_sha256"],
                **written["result"]["summary"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
