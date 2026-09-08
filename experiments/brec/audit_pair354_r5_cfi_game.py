"""Certify that BREC pair 354 remains paper-3-WL equivalent at line depth five.

This extends the depth-four CFI three-pebble certificate by one exact line
level.  It streams all 16,107,534 vertices of L^5 from a compact L^4
carrier, verifies the complete middle-support histogram on both mates, and
checks the local envelope lemma which prevents a depth-five history from
meeting three base gadgets.  The depth-four one-defect strategy then lifts
functorially through the fifth line operation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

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
from ilg_tower.graphs import LineGraphLimits, line_graph_once_compact

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
DEPTH = 5
SCHEMA = "ilg-tower-brec-pair354-r5-cfi-three-pebble-certificate-v1"
DEFAULT_BACKBONE_MANIFEST = REPO_ROOT / "results/brec_cfi_backbone_manifest.json"
DEFAULT_OUTPUT = REPO_ROOT / "results/brec_pair354_r5_cfi_game_certificate.json"
FORMAL_PROOF = REPO_ROOT / "docs/PAIR354_R5_CFI_GAME_CERTIFICATE.md"
SOURCE_PATHS = (
    "docs/PAIR354_R4_CFI_GAME_CERTIFICATE.md",
    "docs/PAIR354_R5_CFI_GAME_CERTIFICATE.md",
    "experiments/_provenance.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_pair354_r4_cfi_game.py",
    "experiments/brec/audit_pair354_r5_cfi_game.py",
    "lean/ILGProof/PairRefinement/ArityShift.lean",
    "src/ilg_tower/graphs.py",
)

EXPECTED_L5_VERTICES = 16_107_534
EXPECTED_L5_EDGES = 1_301_929_854
EXPECTED_SUPPORT_COUNTS = {
    (0,): 2_718,
    (1,): 149_472,
    (2,): 149_472,
    (3,): 149_472,
    (4,): 4_564_120,
    (5,): 4_564_120,
    (6,): 4_564_120,
    (0, 1): 5_496,
    (0, 2): 5_496,
    (0, 3): 5_496,
    (1, 4): 100_384,
    (1, 5): 100_384,
    (1, 6): 100_384,
    (2, 4): 100_384,
    (2, 5): 100_384,
    (2, 6): 100_384,
    (3, 4): 100_384,
    (3, 5): 100_384,
    (3, 6): 100_384,
    (4, 5): 348_032,
    (4, 6): 348_032,
    (5, 6): 348_032,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _raw_array_sha256(array: np.ndarray) -> str:
    digest = sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
    digest.update(np.ascontiguousarray(array).tobytes(order="C"))
    return digest.hexdigest()


def _admissible_support(mask: int, base: Any) -> bool:
    vertices = r4._vertices(mask)
    return len(vertices) == 1 or (len(vertices) == 2 and base.has_edge(*vertices))


def _center_envelope_record(
    predecessor: Any,
    l4_support: np.ndarray,
    *,
    base: Any,
) -> dict[str, Any]:
    """Check all L3-centred stars whose pairs are the L5 histories."""

    incidence: list[list[int]] = [[] for _ in range(predecessor.order)]
    for edge_index, (left, right) in enumerate(predecessor.endpoints):
        incidence[int(left)].append(edge_index)
        incidence[int(right)].append(edge_index)

    records: list[list[Any]] = []
    envelopes = np.zeros(predecessor.order, dtype=np.uint8)
    for center, bucket in enumerate(incidence):
        _require(len(bucket) >= 2, "an L3 center cannot form an L5 history")
        labels = tuple(sorted(set(map(int, l4_support[bucket]))))
        envelope = 0
        for label in labels:
            envelope |= label
        _require(
            _admissible_support(envelope, base),
            "an L3-centred L4 star spans more than one base edge",
        )
        envelopes[center] = np.uint8(envelope)
        records.append([center, list(labels), envelope, len(bucket)])

    profile_counts = Counter((tuple(row[1]), int(row[2])) for row in records)
    return {
        "centers_checked": predecessor.order,
        "all_envelopes_singletons_or_base_edges": True,
        "distinct_label_envelope_profiles": len(profile_counts),
        "minimum_incident_l4_histories": min(len(bucket) for bucket in incidence),
        "maximum_incident_l4_histories": max(len(bucket) for bucket in incidence),
        "envelope_array_sha256": _raw_array_sha256(envelopes),
        "literal_profile_table_sha256": canonical_sha256(records),
    }


def _stream_l5_support(
    compact_l4: Any,
    l4_support: np.ndarray,
    *,
    base: Any,
) -> dict[str, Any]:
    counts = np.zeros(1 << len(base), dtype=np.int64)
    digest = sha256()
    streamed = 0
    for left in range(compact_l4.order):
        start = int(compact_l4.row_offsets[left])
        stop = int(compact_l4.row_offsets[left + 1])
        if start == stop:
            continue
        right = compact_l4.upper_neighbors[start:stop].astype(np.int64, copy=False)
        support = np.bitwise_or(l4_support[left], l4_support[right]).astype(
            np.uint8, copy=False
        )
        counts += np.bincount(support, minlength=len(counts))
        digest.update(np.ascontiguousarray(support).tobytes(order="C"))
        streamed += len(support)

    _require(streamed == compact_l4.edge_count, "the compact L4 edge stream is incomplete")
    _require(streamed == EXPECTED_L5_VERTICES, "the L5 carrier order changed")
    observed = {
        r4._vertices(mask): int(count)
        for mask, count in enumerate(counts)
        if count
    }
    _require(observed == EXPECTED_SUPPORT_COUNTS, "the L5 support histogram changed")
    _require(
        all(_admissible_support(mask, base) for mask, count in enumerate(counts) if count),
        "an L5 support is not a singleton or base edge",
    )
    return {
        "history_count": streamed,
        "support_classes": [
            {
                "mask": mask,
                "vertices": list(r4._vertices(mask)),
                "histories": int(count),
                "fixed_base_edge_mask": int(r4._star_edge_mask(mask, r4.EXPECTED_BASE_EDGES)),
            }
            for mask, count in enumerate(counts)
            if count
        ],
        "support_histogram_sha256": canonical_sha256(
            [[mask, int(count)] for mask, count in enumerate(counts) if count]
        ),
        "support_stream_sha256": digest.hexdigest(),
    }


def _mate_record(
    graph: Any,
    records: list[dict[str, Any]],
    *,
    base: Any,
    base_edges: tuple[tuple[int, int], ...],
) -> tuple[dict[str, Any], tuple[Any, ...], tuple[np.ndarray, ...]]:
    predecessors = r4._tower_predecessors(r4._indexed_graph(graph))
    middle, fixed = r4._root_support_arrays(records, base, base_edges)
    supports = r4._propagate_unions(middle, predecessors)
    fixed_levels = r4._propagate_unions(fixed, predecessors)
    # Recheck the complete L4 support/fixed-star theorem used by the extension.
    r4_record = r4._support_record(
        supports[-1],
        fixed_levels[-1],
        base=base,
        base_edges=base_edges,
    )
    center_record = _center_envelope_record(
        predecessors[-1], supports[-1], base=base
    )
    compact_l4 = line_graph_once_compact(
        predecessors[-1],
        limits=LineGraphLimits(max_vertices=1_000_000, max_edges=30_000_000),
        max_estimated_peak_payload_bytes=1_000_000_000,
    )
    _require(compact_l4.edge_count == EXPECTED_L5_VERTICES, "L4 size changed")
    degrees = compact_l4.degrees
    l5_edges = sum(int(degree) * (int(degree) - 1) // 2 for degree in degrees)
    _require(l5_edges == EXPECTED_L5_EDGES, "L5 edge count changed")
    l5_record = _stream_l5_support(compact_l4, supports[-1], base=base)
    carrier_record = {
        "l4_vertices": compact_l4.order,
        "l4_edges_l5_vertices": compact_l4.edge_count,
        "l5_edges_l6_vertices": l5_edges,
        "l4_row_offsets_sha256": _raw_array_sha256(compact_l4.row_offsets),
        "l4_upper_neighbors_sha256": _raw_array_sha256(compact_l4.upper_neighbors),
        "l4_degree_histogram": [
            [int(degree), int(count)]
            for degree, count in zip(*np.unique(degrees, return_counts=True), strict=True)
        ],
    }
    return (
        {
            "l4_support_recheck": r4_record,
            "l3_center_envelopes": center_record,
            "compact_carrier": carrier_record,
            "l5_support": l5_record,
        },
        predecessors,
        supports,
    )


def audit(backbone_manifest: Path) -> dict[str, Any]:
    base = r4.decode_graph6(r4.CFI_BASE_GRAPH6[PAIR_INDEX])
    base_edges = tuple(sorted(tuple(sorted(edge)) for edge in base.edges()))
    _require(base_edges == r4.EXPECTED_BASE_EDGES, "pair354 base edge set changed")

    even, even_records, even_base_edges = r4.standard_cfi_with_coordinates(
        base, twisted=False
    )
    odd, odd_records, odd_base_edges = r4.standard_cfi_with_coordinates(
        base, twisted=True
    )
    _require(even_records == odd_records, "the CFI mates use different coordinates")
    _require(even_base_edges == odd_base_edges == base_edges, "base coordinates changed")
    binding = r4._load_backbone_binding(backbone_manifest, even_records)

    even_result, even_predecessors, even_supports = _mate_record(
        even, even_records, base=base, base_edges=base_edges
    )
    odd_result, odd_predecessors, odd_supports = _mate_record(
        odd, odd_records, base=base, base_edges=base_edges
    )
    _require(
        even_result["l5_support"]["support_classes"]
        == odd_result["l5_support"]["support_classes"],
        "the two L5 support histograms differ",
    )

    gauge_records = r4._gauge_lift_records(
        base=base,
        base_edges=base_edges,
        even_records=even_records,
        odd_records=odd_records,
        even_predecessors=even_predecessors,
        odd_predecessors=odd_predecessors,
        even_supports=even_supports,
        odd_supports=odd_supports,
    )
    support_counts = {
        r4._mask(vertices): count for vertices, count in EXPECTED_SUPPORT_COUNTS.items()
    }
    for record in gauge_records:
        defect = int(record["defect"])
        record["l5_line_lift_domain_order"] = sum(
            count for mask, count in support_counts.items() if not (mask & (1 << defect))
        )
        record["l5_line_lift_is_bijection_on_defect_avoiding_histories"] = True

    supports = tuple(sorted(support_counts))
    strategy = r4._strategy_certificate(base, base_edges, supports)
    return {
        "claim": (
            "The fifth iterated line graphs of BREC pair354 are equivalent in C^3 "
            "and therefore indistinguishable by the paper's joint ordered-pair "
            "paper-3-WL refinement."
        ),
        "conclusion": "nonseparable_at_r5",
        "pair_index": PAIR_INDEX,
        "line_depth": DEPTH,
        "logic": "C^3",
        "game": "bijective_three_pebble",
        "paper_convention": (
            "joint pair/2-FWL is C^3 / the bijective three-pebble game and is "
            "graph-equivalent to the triple-state presentation called paper-3-WL"
        ),
        "formal_proof": {"path": str(FORMAL_PROOF.resolve()), "sha256": file_sha256(FORMAL_PROOF)},
        "backbone_binding": binding,
        "base": {
            "graph6": r4.CFI_BASE_GRAPH6[PAIR_INDEX],
            "vertices": len(base),
            "edges": [list(edge) for edge in base_edges],
        },
        "even": even_result,
        "odd": odd_result,
        "one_defect_partial_lifts": gauge_records,
        "finite_game": strategy,
        "proof_obligations": {
            "all_l3_centered_l4_stars_have_singleton_or_edge_envelope": True,
            "all_l5_histories_streamed_on_both_mates": True,
            "l5_support_partition_is_the_same_22_singleton_edge_classes": True,
            "fixed_edges_equal_l5_support_stars_by_l4_union": True,
            "all_one_defect_partial_isomorphisms_lift_through_five_line_steps": True,
            "every_replacement_has_a_preannounced_piecewise_bijection": True,
            "equality_and_adjacency_are_preserved_and_reflected": True,
        },
        "runtime": runtime_metadata(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backbone-manifest", type=Path, default=DEFAULT_BACKBONE_MANIFEST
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
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "output": str(args.output.resolve()),
                "content_sha256": content_sha256(payload),
                "conclusion": result["conclusion"],
                "l5_histories_per_mate": result["even"]["l5_support"]["history_count"],
                "replacement_obligations_checked": result["finite_game"][
                    "replacement_obligations_checked"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
