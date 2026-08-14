#!/usr/bin/env python3
"""Source-only audit of the exact pair-354 right-root tag bank.

The audit constructs every tag and width-two decomposition from source,
checks the shared ``B.T B - 2I`` evaluator against literal rooted
homomorphism enumeration on a small line graph, and records the exact
production work/memory projection.  It never opens BREC, an orbit NPZ, or a
PHC contribution receipt and never evaluates pair 354.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from experiments._provenance import atomic_write_json, content_sha256, source_manifest
from ilg_tower.right_root_tags import (
    CANONICAL_BASE_CANDIDATES,
    CANONICAL_POINT_ORBITS,
    CANONICAL_ROOT_VERTICES,
    CANONICAL_TARGET_VERTICES,
    CYCLE_LENGTHS,
    build_right_root_tag_bank,
    combine_tagged_contributions,
    evaluate_right_root_tag_orbits,
    preflight_right_root_tags,
    right_root_tag_bank_record,
    rooted_tree_shapes,
)
from ilg_tower.rooted_gluing import validate_rooted_graph

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("results/brec_pair354_right_root_tag_bank.json")
SCHEMA = "ilg-tower-brec-pair354-right-root-tag-bank-audit-v1"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/audit_pair354_right_root_tag_bank.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/right_root_tags.py",
    "src/ilg_tower/rooted_gluing.py",
)


class Pair354RightRootTagAuditError(RuntimeError):
    """A structural, control, or production-plan assertion failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354RightRootTagAuditError(message)


def _line_adjacency(endpoints: np.ndarray) -> np.ndarray:
    edges = np.asarray(endpoints, dtype=np.int64)
    output = np.zeros((len(edges), len(edges)), dtype=np.uint8)
    for left in range(len(edges)):
        for right in range(left + 1, len(edges)):
            if len(set(map(int, (*edges[left], *edges[right])))) < 4:
                output[left, right] = output[right, left] = 1
    return output


def _literal_rooted_hom(graph: Any, adjacency: np.ndarray, root_image: int) -> int:
    order = len(adjacency)
    free = tuple(vertex for vertex in range(graph.vertices) if vertex != graph.root)
    total = 0
    for images in product(range(order), repeat=len(free)):
        mapping = {graph.root: root_image, **dict(zip(free, images, strict=True))}
        if all(adjacency[mapping[left], mapping[right]] for left, right in graph.edges):
            total += 1
    return total


def _small_graph_control() -> dict[str, Any]:
    # H=K3 and therefore L(H)=K3.  Singleton point orbits let the production
    # orbit evaluator expose every rooted value separately.
    endpoints = np.asarray(((0, 1), (0, 2), (1, 2)), dtype=np.int64)
    labels = np.arange(3, dtype=np.int64)
    representatives = np.arange(3, dtype=np.int64)
    modulus = 524_287
    bank = build_right_root_tag_bank()
    observed = evaluate_right_root_tag_orbits(
        endpoints,
        labels,
        representatives,
        modulus=modulus,
        invariant_batch_size=3,
        cycle_batch_size=2,
    )
    adjacency = _line_adjacency(endpoints)
    expected = np.asarray(
        [
            [_literal_rooted_hom(tag.graph, adjacency, root) % modulus for root in range(3)]
            for tag in bank
        ],
        dtype=np.uint64,
    )
    _require(np.array_equal(observed, expected), "tag messages disagree with literal hom counts")

    # A rooted edge contributes deg(v).  Attaching it to a tag multiplies the
    # two rooted values before the final sum over root images.
    base = np.asarray([[2, 2, 2]], dtype=np.uint64)
    weights = np.ones(3, dtype=np.uint64)
    combined = combine_tagged_contributions(base, observed, weights, modulus)
    literal = np.asarray([2 * int(row.sum()) % modulus for row in expected], dtype=np.uint64)
    _require(np.array_equal(combined, literal), "right-root product identity failed")
    return {
        "root_graph": "K3",
        "line_graph": "K3",
        "point_orbits": 3,
        "tags_checked": len(bank),
        "root_images_per_tag": 3,
        "literal_rooted_hom_counts_checked": len(bank) * 3,
        "right_root_product_identity_checked": True,
        "all_equal": True,
    }


def audit() -> dict[str, Any]:
    bank = build_right_root_tag_bank()
    bank_record = right_root_tag_bank_record()
    for tag in bank:
        validate_rooted_graph(tag.graph)
    shape_counts = [len(rooted_tree_shapes(order)) for order in range(1, 8)]
    _require(shape_counts == [1, 1, 2, 4, 9, 20, 48], "rooted-tree census changed")
    _require(
        bank_record["counts"] == {"tree": 84, "unicyclic": 24, "total": 108},
        "tag-family census changed",
    )
    _require(
        set(tag.cyclomatic_number for tag in bank) == {0, 1}
        and max(tag.graph.vertices for tag in bank) == 8,
        "tag graph-size envelope changed",
    )
    preflight = preflight_right_root_tags(
        CANONICAL_ROOT_VERTICES,
        CANONICAL_TARGET_VERTICES,
        CANONICAL_POINT_ORBITS,
        base_candidates=CANONICAL_BASE_CANDIDATES,
    )
    _require(preflight.admitted, "canonical production plan was not admitted")
    _require(
        preflight.tags == 108
        and preflight.combined_candidates == 3_456
        and preflight.q_scalar_matvecs == 3_220
        and preflight.q_block_matvecs == 408,
        "canonical production work census changed",
    )
    _require(
        preflight.incidence_phase_bytes == 56_683_648
        and preflight.cycle_dot_phase_bytes == 76_821_120
        and preflight.other_retained_bytes == 10_835_584
        and preflight.active_numeric_bytes == 87_656_704,
        "canonical production simultaneous-live payload census changed",
    )
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "source_only": True,
        "scope": {
            "pair_index": 354,
            "depth": 4,
            "opens_brec_object_array": False,
            "opens_orbit_npz": False,
            "opens_phc_contribution_receipt": False,
            "evaluates_pair354": False,
        },
        "source": source,
        "source_sha256": source["sha256"],
        "bank": bank_record,
        "structural_controls": {
            "rooted_tree_counts_order_1_through_7": shape_counts,
            "finite_simple_connected": True,
            "treewidth_upper_bound": 2,
            "cycle_lengths": list(CYCLE_LENGTHS),
            "maximum_tag_vertices": max(tag.graph.vertices for tag in bank),
            "maximum_tag_edges": max(len(tag.graph.edges) for tag in bank),
            "every_tag_has_explicit_graph": True,
            "every_tag_has_checked_decomposition": True,
        },
        "small_graph_control": _small_graph_control(),
        "production_preflight": preflight.to_dict(),
        "mathematical_semantics": {
            "tag_vector": "hom((T,root),(L4,orbit representative)) modulo p",
            "attachment": (
                "pointwise product with one frozen PHC rooted-contribution row, "
                "followed by exact orbit-size weighting"
            ),
            "positive": (
                "an unequal residue reconstructs an explicit simple width-at-most-two "
                "one-point-union witness"
            ),
            "equal": "equal residues are inconclusive",
            "hashes": "provenance only; never a mathematical equality decision",
        },
    }
    report["content_sha256"] = content_sha256(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = audit()
    atomic_write_json(args.output, report)
    print(
        f"audited {report['bank']['counts']['total']} right-root tags; "
        f"bank={report['bank']['bank_sha256']}; output={args.output}"
    )


if __name__ == "__main__":
    main()
