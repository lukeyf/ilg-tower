"""Diagnostic cycle-subgroup preflight for the Q4 column evaluator on BREC 354.

The default action is a preflight only.  It constructs the pinned mate's
depth-three predecessor ``H``, validates the lifted cycle-subgroup point
orbits on ``E(H)``, and records the exact block-matvec, endpoint-scan,
edge-column-update, payload, and RSS gates.  It never evaluates the 54-node
source circuit.

This runner is deliberately non-production: it loads the BREC object array
and uses the 25,470-orbit cycle subgroup rather than the audited full-
automorphism NPZ.  The production runner must consume that source-bound NPZ,
rebuild each side in a fresh child, enforce external RSS/timeout watchdogs,
and compare exact left/right residues.  Until then this file refuses
``--evaluate`` and requires an explicit diagnostic-preflight acknowledgement.

``--synthetic-benchmark`` is independent of BREC and compares exact batch
sizes 1/4/8/16 on a deterministic random-regular predecessor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import networkx as nx

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.audit_cfi_backbones import CFI_BASE_GRAPH6, decode_graph6
from experiments.brec.audit_cfi_cycle_wht import (
    _entry_by_index,
    _indexed_dataset_graph,
    cycle_basis_masks,
    lift_generators,
    root_cycle_permutation,
    transport_root_permutation,
)
from experiments.brec.audit_pair354_beta9_candidate import (
    DEFAULT_OUTPUT as CANDIDATE_OUTPUT,
)
from experiments.brec.audit_pair354_beta9_candidate import (
    audit as audit_q4_candidate,
)
from experiments.brec.common import BREC_DEFAULT_PATH, load_brec_artifact
from ilg_tower.graphs import LineGraphLimits, index_graph, line_graph_once
from ilg_tower.line_hom_column import (
    Q4_CIRCUIT_SHA256,
    LineHomColumnLimits,
    evaluate_line_hom_columns,
    preflight_line_hom_columns,
)
from ilg_tower.line_pair_round import line_point_orbits_from_automorphisms

PAIR_INDEX = 354
REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-pair354-q4-column-stream-v1"
SYNTHETIC_SCHEMA = "ilg-tower-q4-column-stream-synthetic-batches-v1"
DEFAULT_MANIFEST = Path("results/brec_cfi_backbone_manifest.json")
DEFAULT_OUTPUT = Path("results/brec_pair354_q4_column_stream.json")
DEFAULT_MODULUS = 524_287
SOURCE_PATHS = (
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_pair_round.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_hom_local.py",
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_cfi_cycle_wht.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_column_stream.py",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def q4_candidate_certificate() -> dict[str, object]:
    """Recompute and bind the exact candidate graph, decomposition, and circuit."""

    candidate_audit = audit_q4_candidate()
    candidate = candidate_audit["candidate"]
    final_state = candidate["states"][-1]
    decomposition = candidate["final_tree_decomposition"]
    circuit = candidate["final_matrix_circuit"]
    audit_sha256 = canonical_sha256(candidate_audit)
    candidate_artifact = REPO_ROOT / CANDIDATE_OUTPUT
    persisted = json.loads(candidate_artifact.read_text(encoding="utf-8"))
    _require(
        persisted.get("content_sha256") == content_sha256(persisted) == audit_sha256,
        "persisted beta9 candidate does not match its live exact audit",
    )
    _require(decomposition.get("width") == 2, "candidate decomposition is not width two")
    return {
        "candidate_schema": candidate_audit["schema"],
        "candidate_audit_content_sha256": audit_sha256,
        "candidate_artifact": str(CANDIDATE_OUTPUT),
        "q4_edge_list_sha256": final_state["edge_list_sha256"],
        "q4_vertices": final_state["vertices"],
        "q4_edges": final_state["edges"],
        "treewidth_upper_bound": decomposition["width"],
        "tree_decomposition_certificate_sha256": decomposition["certificate_sha256"],
        "candidate_circuit_record_sha256": canonical_sha256(circuit),
        "core_circuit_sha256": Q4_CIRCUIT_SHA256,
    }


def exact_residue_comparison(
    *,
    left_residue: int,
    right_residue: int,
    modulus: int,
    candidate_certificate: dict[str, object],
) -> dict[str, object]:
    """Build an explicit positive-r4 witness record from two exact residues."""

    _require(type(modulus) is int and modulus >= 2, "bad comparison modulus")
    for side, residue in (("left", left_residue), ("right", right_residue)):
        _require(
            type(residue) is int and 0 <= residue < modulus,
            f"{side} residue is not reduced modulo the declared prime",
        )
    separated = left_residue != right_residue
    return {
        "separated": separated,
        "claim": "positive-r4-witness" if separated else "no-positive-witness-at-this-prime",
        "witness_graph_edge_list_sha256": candidate_certificate["q4_edge_list_sha256"],
        "witness_graph_vertices": candidate_certificate["q4_vertices"],
        "witness_graph_edges": candidate_certificate["q4_edges"],
        "candidate_audit_content_sha256": candidate_certificate["candidate_audit_content_sha256"],
        "tree_decomposition_certificate_sha256": candidate_certificate[
            "tree_decomposition_certificate_sha256"
        ],
        "core_circuit_sha256": candidate_certificate["core_circuit_sha256"],
        "modulus": modulus,
        "left_residue": left_residue,
        "right_residue": right_residue,
        "minimum_depth_claim": False,
        "r3_lower_bound_record": None,
    }


def _load_manifest_entry(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    entries = _entry_by_index(document)
    _require(PAIR_INDEX in entries, "the backbone manifest does not contain pair 354")
    return entries[PAIR_INDEX]


def _build_side_problem(
    graph: Any,
    entry: dict[str, Any],
    *,
    side: str,
) -> tuple[Any, Any, dict[str, object]]:
    started = perf_counter()
    base_edges = tuple(
        tuple(int(vertex) for vertex in edge)
        for edge in entry["coordinate_system"]["base_edges_by_index"]
    )
    base = decode_graph6(CFI_BASE_GRAPH6[PAIR_INDEX])
    _require(
        tuple(sorted(tuple(sorted(edge)) for edge in base.edges())) == base_edges,
        "pair354 base-edge coordinates changed",
    )
    basis_masks = cycle_basis_masks(base.number_of_nodes(), base_edges)
    _require(len(basis_masks) == 9, "pair354 must have cycle dimension nine")
    coordinates = entry["coordinate_system"]["generated_vertex_coordinates"]
    map_name = "generated_even_to_brec_left" if side == "left" else "generated_odd_to_brec_right"
    mapping = entry["coordinate_bijections"][map_name]
    generated = tuple(
        root_cycle_permutation(coordinates, base_edges, edge_mask) for edge_mask in basis_masks
    )
    root_generators = tuple(
        transport_root_permutation(permutation, mapping) for permutation in generated
    )

    current = _indexed_dataset_graph(graph)
    root_stats = (current.order, current.edge_count)
    history: list[Any] = []
    carrier_stats: list[tuple[int, int]] = []
    limits = LineGraphLimits(max_vertices=500_000, max_edges=20_000_000)
    for _depth in range(3):
        history.append(current.endpoints)
        current = line_graph_once(current, limits=limits)
        carrier_stats.append((current.order, current.edge_count))
    predecessor = current
    predecessor_generators = lift_generators(root_generators, tuple(history))
    point_orbits = line_point_orbits_from_automorphisms(
        predecessor,
        predecessor_generators,
    )
    _require(
        (predecessor.order, predecessor.edge_count) == (19_926, 400_110),
        "pair354 L3 predecessor dimensions changed",
    )
    _require(point_orbits.orbit_count == 25_470, "pair354 L4 cycle point-orbit count changed")
    return (
        predecessor,
        point_orbits,
        {
            "side": side,
            "root": list(root_stats),
            "line_carriers": [list(item) for item in carrier_stats],
            "cycle_dimension": len(basis_masks),
            "line_point_orbits": point_orbits.orbit_count,
            "line_point_orbit_size_min": int(point_orbits.sizes.min()),
            "line_point_orbit_size_max": int(point_orbits.sizes.max()),
            "build_seconds": perf_counter() - started,
        },
    )


def audit_side(
    graph: Any,
    entry: dict[str, Any],
    *,
    side: str,
    modulus: int,
    backend: str,
    workers: int,
    batch_size: int,
    limits: LineHomColumnLimits,
    evaluate: bool,
) -> dict[str, object]:
    predecessor, point_orbits, construction = _build_side_problem(graph, entry, side=side)
    plan = preflight_line_hom_columns(
        predecessor,
        point_orbits,
        modulus=modulus,
        backend=backend,  # type: ignore[arg-type]
        workers=workers,
        batch_size=batch_size,
        limits=limits,
    )
    record: dict[str, object] = {
        "construction": construction,
        "preflight": plan.to_dict(),
        "evaluated": False,
    }
    if evaluate:
        result = evaluate_line_hom_columns(
            predecessor,
            point_orbits,
            modulus=modulus,
            backend=backend,  # type: ignore[arg-type]
            workers=workers,
            batch_size=batch_size,
            limits=limits,
        )
        record["evaluated"] = True
        record["result"] = result.to_dict()
    return record


def synthetic_batch_benchmark(
    *,
    order: int = 96,
    degree: int = 4,
    modulus: int = DEFAULT_MODULUS,
    backend: str = "scipy",
) -> dict[str, object]:
    """Benchmark exact batch 1/4/8/16 parity on a bounded synthetic host."""

    graph = nx.random_regular_graph(degree, order, seed=354)
    predecessor = index_graph(graph.edges(), nodes=range(order))
    point_orbits = line_point_orbits_from_automorphisms(predecessor, ())
    limits = LineHomColumnLimits(
        max_q_matvecs=10_000_000,
        max_scanned_edge_records=10_000_000_000,
        max_edge_column_updates=10_000_000_000,
        max_estimated_peak_payload_bytes=2 * 1024**3,
        max_rss_bytes=4 * 1024**3,
    )
    rows: list[dict[str, object]] = []
    reference: tuple[int, str] | None = None
    for batch_size in (1, 4, 8, 16):
        result = evaluate_line_hom_columns(
            predecessor,
            point_orbits,
            modulus=modulus,
            backend=backend,  # type: ignore[arg-type]
            workers=1,
            batch_size=batch_size,
            limits=limits,
        )
        identity = (result.value, result.contribution_sha256)
        reference = identity if reference is None else reference
        _require(identity == reference, "synthetic batch sizes changed the exact result")
        rows.append(
            {
                "batch_size": batch_size,
                "value": result.value,
                "contribution_sha256": result.contribution_sha256,
                "q_block_matvecs": result.q_block_matvecs,
                "elapsed_seconds": result.elapsed_seconds,
                "peak_rss_bytes": result.peak_rss_bytes,
            }
        )
    report: dict[str, object] = {
        "schema": SYNTHETIC_SCHEMA,
        "predecessor": {"vertices": predecessor.order, "edges": predecessor.edge_count},
        "point_orbits": point_orbits.orbit_count,
        "modulus": modulus,
        "backend": backend,
        "rows": rows,
        "exact_batch_parity": True,
        "q4_candidate_certificate": q4_candidate_certificate(),
        "claim_scope": {
            "positive_r4_witness_supported": True,
            "minimum_depth_claim": False,
            "r3_lower_bound_record": None,
        },
        "runtime": runtime_metadata(),
    }
    report["content_sha256"] = content_sha256(report)
    return report


def audit(args: argparse.Namespace) -> dict[str, object]:
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    if args.synthetic_benchmark:
        report = synthetic_batch_benchmark(
            order=args.synthetic_order,
            degree=args.synthetic_degree,
            modulus=args.modulus,
            backend=args.backend,
        )
        report["source"] = source
        report["source_sha256"] = source["sha256"]
        report["content_sha256"] = content_sha256(report)
        return report

    if not args.diagnostic_cycle_preflight:
        raise RuntimeError(
            "the pair354 runner is diagnostic only; pass --diagnostic-cycle-preflight "
            "to acknowledge the cycle-subgroup/BREC-parent limitations"
        )
    if args.evaluate:
        raise RuntimeError(
            "pair354 evaluation is disabled until the runner consumes the audited "
            "full-automorphism NPZ in fresh watchdog-controlled side children"
        )

    entry = _load_manifest_entry(args.manifest)
    dataset = load_brec_artifact(args.brec_path)
    limits = LineHomColumnLimits(
        max_workers=args.workers,
        edge_chunk_size=args.edge_chunk_size,
        blocks_per_worker_wave=args.blocks_per_worker_wave,
        max_q_matvecs=args.max_q_matvecs,
        max_scanned_edge_records=args.max_scanned_edge_records,
        max_edge_column_updates=args.max_edge_column_updates,
        max_estimated_peak_payload_bytes=args.max_payload_bytes,
        max_rss_bytes=args.max_rss_bytes,
        rss_headroom_bytes=args.rss_headroom_bytes,
    )
    sides = (args.side,) if args.side != "both" else ("left", "right")
    records = []
    for side in sides:
        side_index = 0 if side == "left" else 1
        records.append(
            audit_side(
                dataset[PAIR_INDEX, side_index],
                entry,
                side=side,
                modulus=args.modulus,
                backend=args.backend,
                workers=args.workers,
                batch_size=args.batch_size,
                limits=limits,
                evaluate=args.evaluate,
            )
        )
    report = {
        "schema": SCHEMA,
        "pair_index": PAIR_INDEX,
        "mode": "evaluate" if args.evaluate else "preflight-only",
        "production_status": "diagnostic-cycle-subgroup-preflight-only",
        "modulus": args.modulus,
        "backend": args.backend,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "q4_candidate_certificate": q4_candidate_certificate(),
        "claim_scope": {
            "positive_r4_witness_supported": True,
            "minimum_depth_claim": False,
            "r3_lower_bound_record": None,
        },
        "sides": records,
        "source": source,
        "source_sha256": source["sha256"],
        "runtime": runtime_metadata(),
    }
    report["content_sha256"] = content_sha256(report)
    return report


def load_audit(path: Path, *, verify_live_sources: bool = True) -> dict[str, Any]:
    """Load and content-validate a source-bound preflight/result artifact."""

    document = json.loads(path.read_text(encoding="utf-8"))
    _require(document.get("schema") in {SCHEMA, SYNTHETIC_SCHEMA}, "unknown column artifact schema")
    _require(document.get("content_sha256") == content_sha256(document), "bad content digest")
    source = document.get("source")
    _require(isinstance(source, dict), "column artifact lacks a source manifest")
    _require(document.get("source_sha256") == source.get("sha256"), "source digest mismatch")
    candidate = document.get("q4_candidate_certificate")
    _require(isinstance(candidate, dict), "column artifact lacks its Q4 candidate certificate")
    if verify_live_sources:
        files = source.get("files")
        _require(isinstance(files, dict), "source manifest lacks its file map")
        live = source_manifest(tuple(files), root=REPO_ROOT)
        _require(live == source, "live source files do not match the artifact")
        _require(
            candidate == q4_candidate_certificate(),
            "live Q4 graph/decomposition/circuit certificate does not match the artifact",
        )
    return document


def write_audit(path: Path, document: dict[str, object]) -> dict[str, Any]:
    """Atomically persist and immediately revalidate a source-bound artifact."""

    atomic_write_json(path, document)
    return load_audit(path, verify_live_sources=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brec-path", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--side", choices=("left", "right", "both"), default="left")
    parser.add_argument("--modulus", type=int, default=DEFAULT_MODULUS)
    parser.add_argument("--backend", choices=("numpy", "scipy"), default="scipy")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--batch-size", type=int, choices=(1, 4, 8, 16), default=16)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--diagnostic-cycle-preflight", action="store_true")
    parser.add_argument("--edge-chunk-size", type=int, default=262_144)
    parser.add_argument("--blocks-per-worker-wave", type=int, default=1)
    parser.add_argument("--max-q-matvecs", type=int, default=1_000_000)
    parser.add_argument("--max-scanned-edge-records", type=int, default=10_000_000_000)
    parser.add_argument("--max-edge-column-updates", type=int, default=10_000_000_000)
    parser.add_argument("--max-payload-bytes", type=int, default=512 * 1024**2)
    parser.add_argument("--max-rss-bytes", type=int, default=768 * 1024**2)
    parser.add_argument("--rss-headroom-bytes", type=int, default=128 * 1024**2)
    parser.add_argument("--synthetic-benchmark", action="store_true")
    parser.add_argument("--synthetic-order", type=int, default=96)
    parser.add_argument("--synthetic-degree", type=int, default=4)
    return parser


def main() -> None:
    args = _parser().parse_args()
    report = audit(args)
    persisted = write_audit(args.output, report)
    print(json.dumps(persisted, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
