"""CFI graph construction and coordinate conventions used by the BREC examples."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import networkx as nx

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


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def decode_graph6(encoded: str) -> nx.Graph:
    """Decode one headerless graph6 string with deterministic integer labels."""

    graph = nx.from_graph6_bytes(encoded.encode("ascii"))
    return nx.convert_node_labels_to_integers(graph, ordering="sorted")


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
