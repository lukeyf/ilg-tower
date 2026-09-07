#!/usr/bin/env python3
"""Exact census for endpoint-only iterated-line-graph signatures.

For a graph ``G``, write ``T_d(G)`` for its stable paper-3-WL signature at
line depth ``d``.  This audit tests the two endpoint reductions suggested by
the tower proof:

* ``(T_0, T_r)`` versus the full prefix ``T_0, ..., T_r``; and
* ``(T_1, T_r)`` versus the positive prefix ``T_1, ..., T_r``.

The complete census is stronger than checking a chosen finite ``r``.  If
every stable ``T_0`` class is graph-isomorphism-pure, then ``T_0`` alone fixes
all later levels.  If every stable ``T_1`` class is line-graph-isomorphism-
pure, then ``T_1`` alone fixes all positive levels.  We verify precisely
those two properties for every unlabeled simple graph through order eight.

Stable pair refinement is synchronized within each carrier-order bucket.
Every refinement key contains the old color and the complete sorted
replacement multiset.  No digest, finite-field projection, or randomized
comparison enters the equivalence decision.  NetworkX's exact VF2 decision
then checks isomorphism purity inside each non-singleton WL class.

The order-eight connected catalogue is the repository's pinned graph6 file.
The 1,229 disconnected order-eight types are generated uniquely as multisets
of connected Graph Atlas components.  The executable checks the standard
unlabeled-graph counts before starting the refinement census.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRAPH8 = ROOT.parent / "backward_transfer" / "computations" / "data" / "graph8c.g6"
KNOWN_UNLABELED_COUNTS = (1, 1, 2, 4, 11, 34, 156, 1_044, 12_346)


@dataclass(frozen=True, slots=True)
class GraphRecord:
    """One isomorphism-class representative in the census."""

    label: str
    graph: nx.Graph


Histogram = tuple[tuple[int, int], ...]


def _atomic_matrix(graph: nx.Graph) -> np.ndarray:
    """Return the common atomic pair coloring 0/=, 1/edge, 2/nonedge."""

    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    order = graph.number_of_nodes()
    colors = np.full((order, order), 2, dtype=np.uint32)
    np.fill_diagonal(colors, 0)
    if graph.number_of_edges():
        endpoints = np.asarray(tuple(graph.edges()), dtype=np.intp)
        colors[endpoints[:, 0], endpoints[:, 1]] = 1
        colors[endpoints[:, 1], endpoints[:, 0]] = 1
    return colors


def _histogram(colors: np.ndarray) -> Histogram:
    counts = Counter(int(value) for value in colors.ravel())
    return tuple(sorted(counts.items()))


def _one_exact_round(
    matrices: Sequence[np.ndarray],
    *,
    chunk_rows: int,
) -> tuple[list[np.ndarray], int]:
    """One jointly interned, collision-free folklore pair-WL round."""

    max_color = max(
        (int(matrix.max()) for matrix in matrices if matrix.size),
        default=-1,
    )
    color_base_int = max_color + 1
    if color_base_int <= 0:
        return [matrix.copy() for matrix in matrices], 0
    if color_base_int > 2**32 - 1:
        raise OverflowError("too many colors for the exact packed pair code")
    code_dtype = (
        np.uint32 if color_base_int * color_base_int <= np.iinfo(np.uint32).max else np.uint64
    )
    color_base = code_dtype(color_base_int)
    signature_to_color: dict[tuple[int, bytes], int] = {}
    outputs: list[np.ndarray] = []

    for colors in matrices:
        order = colors.shape[0]
        next_colors = np.empty_like(colors, dtype=np.uint32)
        if order == 0:
            outputs.append(next_colors)
            continue
        encoded = colors.astype(code_dtype, copy=False)
        transposed = encoded.T
        for start in range(0, order, chunk_rows):
            stop = min(start + chunk_rows, order)
            rows = encoded[start:stop]
            messages = transposed[None, :, :] * color_base + rows[:, None, :]
            messages.sort(axis=2)
            for local_row, row in enumerate(range(start, stop)):
                for column in range(order):
                    key = (
                        int(colors[row, column]),
                        messages[local_row, column].tobytes(),
                    )
                    color = signature_to_color.get(key)
                    if color is None:
                        color = len(signature_to_color)
                        signature_to_color[key] = color
                    next_colors[row, column] = color
        outputs.append(next_colors)
    return outputs, len(signature_to_color)


def exact_stable_pair_histograms(
    graphs: Sequence[nx.Graph],
    *,
    chunk_rows: int = 8,
) -> tuple[Histogram, ...]:
    """Return exactly comparable stable paper-3-WL histograms.

    All supplied graphs must have the same order.  Refinement stops only when
    no color class splits anywhere in the synchronized batch.
    """

    if not graphs:
        return ()
    order = graphs[0].number_of_nodes()
    if any(graph.number_of_nodes() != order for graph in graphs):
        raise ValueError("exact synchronized refinement requires one graph order")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")

    matrices = [_atomic_matrix(graph) for graph in graphs]
    color_count = len({int(value) for matrix in matrices for value in matrix.ravel()})
    while True:
        matrices, next_color_count = _one_exact_round(
            matrices,
            chunk_rows=chunk_rows,
        )
        if next_color_count == color_count:
            return tuple(_histogram(matrix) for matrix in matrices)
        color_count = next_color_count


def _disjoint_union(parts: Sequence[nx.Graph]) -> nx.Graph:
    if not parts:
        return nx.empty_graph(0)
    return nx.convert_node_labels_to_integers(nx.disjoint_union_all(parts))


def _connected_atlas_components() -> list[tuple[int, int, nx.Graph]]:
    components = []
    for atlas_index, graph in enumerate(nx.graph_atlas_g()):
        if graph.number_of_nodes() and nx.is_connected(graph):
            components.append(
                (
                    graph.number_of_nodes(),
                    atlas_index,
                    nx.convert_node_labels_to_integers(graph),
                )
            )
    return sorted(components, key=lambda item: (item[0], item[1]))


def disconnected_order_eight() -> list[GraphRecord]:
    """Generate the 1,229 disconnected unlabeled order-eight graphs."""

    components = _connected_atlas_components()
    records: list[GraphRecord] = []

    def visit(
        remaining: int,
        start: int,
        parts: list[nx.Graph],
        labels: list[int],
    ) -> None:
        if remaining == 0:
            records.append(
                GraphRecord(
                    "components:" + ",".join(map(str, labels)),
                    _disjoint_union(parts),
                )
            )
            return
        for index in range(start, len(components)):
            order, atlas_index, graph = components[index]
            if order > remaining:
                break
            visit(
                remaining - order,
                index,
                [*parts, graph],
                [*labels, atlas_index],
            )

    visit(8, 0, [], [])
    if len(records) != 1_229:
        raise AssertionError(f"expected 1,229 disconnected order-eight types, found {len(records)}")
    return records


def load_census(graph8: Path = DEFAULT_GRAPH8) -> list[GraphRecord]:
    """Load every unlabeled simple graph through order eight."""

    atlas = [
        GraphRecord(
            f"atlas:{index}",
            nx.convert_node_labels_to_integers(graph),
        )
        for index, graph in enumerate(nx.graph_atlas_g())
    ]
    connected_eight = [
        GraphRecord(f"graph8:{index}", nx.convert_node_labels_to_integers(graph))
        for index, graph in enumerate(nx.read_graph6(graph8))
    ]
    if len(connected_eight) != 11_117:
        raise AssertionError("the graph8 catalogue must contain 11,117 connected graphs")
    records = [*atlas, *disconnected_order_eight(), *connected_eight]
    counts = Counter(record.graph.number_of_nodes() for record in records)
    observed = tuple(counts[order] for order in range(9))
    if observed != KNOWN_UNLABELED_COUNTS:
        raise AssertionError(
            f"unlabeled census count mismatch: {observed} != {KNOWN_UNLABELED_COUNTS}"
        )
    return records


def _wl_classes(
    records: Sequence[GraphRecord],
    *,
    chunk_rows: int,
) -> list[list[GraphRecord]]:
    """Compute exact stable classes, allowing different carrier orders."""

    by_order: dict[int, list[GraphRecord]] = defaultdict(list)
    for record in records:
        by_order[record.graph.number_of_nodes()].append(record)
    classes: list[list[GraphRecord]] = []
    for order in sorted(by_order):
        batch = by_order[order]
        signatures = exact_stable_pair_histograms(
            [record.graph for record in batch],
            chunk_rows=chunk_rows,
        )
        local: dict[Histogram, list[GraphRecord]] = defaultdict(list)
        for record, signature in zip(batch, signatures, strict=True):
            local[signature].append(record)
        classes.extend(local.values())
    return classes


def _isomorphism_impurities(
    classes: Iterable[Sequence[GraphRecord]],
) -> list[tuple[GraphRecord, GraphRecord]]:
    failures: list[tuple[GraphRecord, GraphRecord]] = []
    for members in classes:
        representative = members[0]
        for record in members[1:]:
            if not nx.is_isomorphic(representative.graph, record.graph):
                failures.append((representative, record))
                break
    return failures


def _class_summary(classes: Sequence[Sequence[GraphRecord]]) -> dict[str, int]:
    nontrivial = [members for members in classes if len(members) > 1]
    return {
        "classes": len(classes),
        "nontrivial_classes": len(nontrivial),
        "members_of_nontrivial_classes": sum(map(len, nontrivial)),
        "pairs_in_nontrivial_classes": sum(
            len(members) * (len(members) - 1) // 2 for members in nontrivial
        ),
        "largest_class": max(map(len, classes), default=0),
    }


def _line_record(record: GraphRecord) -> GraphRecord:
    return GraphRecord(
        record.label,
        nx.convert_node_labels_to_integers(nx.line_graph(record.graph)),
    )


def path_component_multiplicity(graph: nx.Graph, order: int) -> int:
    """Count connected components isomorphic to the path on ``order`` vertices."""

    if order < 1:
        raise ValueError("path order must be positive")
    multiplicity = 0
    for vertices in nx.connected_components(graph):
        if len(vertices) != order:
            continue
        component = graph.subgraph(vertices)
        if order == 1:
            multiplicity += int(component.number_of_edges() == 0)
        elif (
            component.number_of_edges() == order - 1 and max(dict(component.degree()).values()) <= 2
        ):
            multiplicity += 1
    return multiplicity


def path_loss_ledger(graph: nx.Graph) -> tuple[int, ...]:
    """Return every potentially disappearing path-component multiplicity."""

    return tuple(
        path_component_multiplicity(graph, order) for order in range(1, graph.number_of_nodes() + 1)
    )


def audit_path_loss_ledger(
    records: Sequence[GraphRecord],
    *,
    max_depth: int = 2,
) -> dict[str, int | str]:
    """Check ``isolates(L^d G) = # P_(d+1)-components(G)`` exactly."""

    if max_depth < 0:
        raise ValueError("max_depth must be nonnegative")
    failures = 0
    checks = 0
    for record in records:
        current = record.graph
        for depth in range(max_depth + 1):
            isolated = sum(degree == 0 for _, degree in current.degree())
            expected = path_component_multiplicity(record.graph, depth + 1)
            checks += 1
            failures += int(isolated != expected)
            if depth < max_depth:
                current = nx.convert_node_labels_to_integers(nx.line_graph(current))
    return {
        "identity": "isolates(L^d(G)) = path_component_multiplicity(G, d+1)",
        "max_depth": max_depth,
        "graph_depth_checks": checks,
        "failures": failures,
    }


def _ledger_impurities(
    classes: Iterable[Sequence[GraphRecord]],
) -> int:
    failures = 0
    for members in classes:
        reference = path_loss_ledger(members[0].graph)
        failures += any(path_loss_ledger(record.graph) != reference for record in members[1:])
    return failures


def run_census(
    *,
    graph8: Path = DEFAULT_GRAPH8,
    chunk_rows: int = 8,
) -> dict[str, object]:
    """Run the all-depth endpoint certificate through root order eight."""

    started = monotonic()
    records = load_census(graph8)
    root_classes = _wl_classes(records, chunk_rows=chunk_rows)
    root_impurities = _isomorphism_impurities(root_classes)

    line_records = [_line_record(record) for record in records]
    line_classes = _wl_classes(line_records, chunk_rows=chunk_rows)
    line_impurities = _isomorphism_impurities(line_classes)
    path_loss = audit_path_loss_ledger(records, max_depth=2)
    root_ledger_impurities = _ledger_impurities(root_classes)
    line_ledger_impurities = _ledger_impurities(line_classes)

    return {
        "scope": {
            "root_orders": [0, 8],
            "unlabeled_graphs": len(records),
            "counts_by_order": list(KNOWN_UNLABELED_COUNTS),
            "all_top_depths": True,
        },
        "graph8": {
            "path": str(graph8),
            "sha256": sha256(graph8.read_bytes()).hexdigest(),
            "connected_records": 11_117,
            "generated_disconnected_records": 1_229,
        },
        "exactness": (
            "joint exact old-color plus complete sorted replacement-multiset "
            "keys; no digest or probabilistic equality decision"
        ),
        "root_signature": {
            **_class_summary(root_classes),
            "nonisomorphic_pairs_inside_classes": len(root_impurities),
        },
        "first_line_signature": {
            **_class_summary(line_classes),
            "nonisomorphic_pairs_inside_classes": len(line_impurities),
        },
        "path_loss_ledger": {
            **path_loss,
            "root_signature_classes_with_mixed_ledgers": root_ledger_impurities,
            "first_line_signature_classes_with_mixed_ledgers": line_ledger_impurities,
        },
        "conclusions": {
            "root_plus_top_recovers_full_prefix": not root_impurities,
            "first_line_plus_top_recovers_positive_prefix": not line_impurities,
            "reason": (
                "each root T0 class and each line T1 class is isomorphism-pure, "
                "so every later iterated line graph is fixed up to isomorphism"
            ),
        },
        "elapsed_seconds": monotonic() - started,
    }


def _graph6(graph: nx.Graph) -> str:
    if not graph.number_of_nodes():
        return "empty-order-0"
    return (
        nx.to_graph6_bytes(
            nx.convert_node_labels_to_integers(graph),
            header=False,
        )
        .decode("ascii")
        .strip()
    )


def targeted_controls() -> dict[str, object]:
    """Return exact structural controls for the limitations of endpoints."""

    triangle = nx.complete_graph(3)
    claw = nx.star_graph(3)
    triangle_plus_isolate = nx.disjoint_union(triangle, nx.empty_graph(1))
    path_three = nx.path_graph(3)
    path_four = nx.path_graph(4)

    triangle_line = nx.line_graph(triangle)
    claw_line = nx.line_graph(claw)
    if not nx.is_isomorphic(triangle_line, claw_line):
        raise AssertionError("Whitney control failed")
    if not nx.is_isomorphic(nx.line_graph(triangle_plus_isolate), claw_line):
        raise AssertionError("same-order Whitney/isolate control failed")

    path_three_tail = path_three
    path_four_tail = path_four
    path_levels = []
    for _depth in range(5):
        path_levels.append((path_three_tail.number_of_nodes(), path_four_tail.number_of_nodes()))
        path_three_tail = nx.line_graph(path_three_tail)
        path_four_tail = nx.line_graph(path_four_tail)
    if path_levels[-1] != (0, 0):
        raise AssertionError("path-extinction control failed")

    return {
        "positive_tower_does_not_recover_root": {
            "connected_whitney_pair": [_graph6(triangle), _graph6(claw)],
            "same_root_order_pair": [
                _graph6(triangle_plus_isolate),
                _graph6(claw),
            ],
            "explanation": (
                "the line graphs are isomorphic triangles, hence every "
                "positive-depth signature agrees while T0 differs"
            ),
        },
        "top_alone_does_not_recover_prefix": {
            "graphs": [_graph6(path_three), _graph6(path_four)],
            "tower_orders_depth_0_through_4": path_levels,
            "explanation": (
                "both paths are extinct by depth four, but their earlier "
                "levels differ; an anchor is necessary"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph8", type=Path, default=DEFAULT_GRAPH8)
    parser.add_argument("--chunk-rows", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = {
        "census": run_census(
            graph8=args.graph8,
            chunk_rows=args.chunk_rows,
        ),
        "controls": targeted_controls(),
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.write_text(rendered, encoding="utf-8")
        print(args.output)


if __name__ == "__main__":
    main()
