from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest

from experiments._provenance import content_sha256, source_manifest
from experiments.brec.audit_pair354_column_stream import (
    REPO_ROOT,
    SOURCE_PATHS,
    audit,
    exact_residue_comparison,
    load_audit,
    synthetic_batch_benchmark,
    write_audit,
)


def test_synthetic_batch_artifact_is_exact_and_source_bound(tmp_path: Path) -> None:
    report = synthetic_batch_benchmark(order=8, degree=2, modulus=101, backend="numpy")
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    report["source"] = source
    report["source_sha256"] = source["sha256"]
    report["content_sha256"] = content_sha256(report)
    path = tmp_path / "column-stream.json"
    persisted = write_audit(path, report)
    assert persisted["exact_batch_parity"] is True
    assert [row["batch_size"] for row in persisted["rows"]] == [1, 4, 8, 16]
    assert len({row["contribution_sha256"] for row in persisted["rows"]}) == 1
    assert load_audit(path) == persisted
    certificate = persisted["q4_candidate_certificate"]
    witness = exact_residue_comparison(
        left_residue=7,
        right_residue=11,
        modulus=101,
        candidate_certificate=certificate,
    )
    assert witness == {
        "separated": True,
        "claim": "positive-r4-witness",
        "witness_graph_edge_list_sha256": (
            "fef82206b1f09f41d5d6290235eb4f3b8ecca105c440b627542287f68bfbd034"
        ),
        "witness_graph_vertices": 54,
        "witness_graph_edges": 62,
        "candidate_audit_content_sha256": certificate["candidate_audit_content_sha256"],
        "tree_decomposition_certificate_sha256": (
            "bf5233af2178b209f384f528067d73edfa57f98c711db41304b7ef62df8d9609"
        ),
        "core_circuit_sha256": certificate["core_circuit_sha256"],
        "modulus": 101,
        "left_residue": 7,
        "right_residue": 11,
        "minimum_depth_claim": False,
        "r3_lower_bound_record": None,
    }

    corrupted = json.loads(path.read_text(encoding="utf-8"))
    corrupted["rows"][0]["value"] += 1
    path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(AssertionError, match="content digest"):
        load_audit(path, verify_live_sources=False)


def test_nonproduction_pair_runner_refuses_launch_before_loading_brec() -> None:
    with pytest.raises(RuntimeError, match="diagnostic only"):
        audit(Namespace(synthetic_benchmark=False, diagnostic_cycle_preflight=False))
    with pytest.raises(RuntimeError, match="evaluation is disabled"):
        audit(
            Namespace(
                synthetic_benchmark=False,
                diagnostic_cycle_preflight=True,
                evaluate=True,
            )
        )
