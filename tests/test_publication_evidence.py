from __future__ import annotations

import json
from pathlib import Path

from experiments._provenance import canonical_sha256, content_sha256, file_sha256
from experiments.brec.common import BREC_ARTIFACT_SHA256

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = REPO_ROOT / "publication" / "evidence"


def _record(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def _assert_live_source_manifest(record: dict) -> None:
    source = record["source"]
    assert source["sha256"] == canonical_sha256(source["files"])
    for relative, expected in source["files"].items():
        assert file_sha256(REPO_ROOT / relative) == expected, relative


def test_retained_brec_growth_evidence_is_current_and_complete() -> None:
    record = _record("brec_growth_v1.json")
    assert record["content_sha256"] == content_sha256(record)
    assert record["dataset"]["sha256"] == BREC_ARTIFACT_SHA256
    assert record["summary"]["pairs"] == 400
    assert record["summary"]["graphs"] == 800
    assert record["summary"]["truncated_graphs"] == 0
    assert [row["graphs_reached"] for row in record["summary"]["by_depth"]] == [
        800,
        800,
        800,
        800,
    ]
    _assert_live_source_manifest(record)


def test_retained_kernel_parity_evidence_is_current_and_passes() -> None:
    record = _record("brec_kernel_parity_v1.json")
    assert record["content_sha256"] == content_sha256(record)
    assert record["artifact"]["expected_sha256"] == BREC_ARTIFACT_SHA256
    assert record["artifact"]["observed_sha256"] == BREC_ARTIFACT_SHA256
    assert record["summary"] == {
        "depth_status_counts": {"passed": 72},
        "failed_pairs": 0,
        "fully_passed_pairs": 24,
        "minimum_attained": True,
        "minimum_fully_passed_pairs": 20,
        "parity_passed": True,
        "partial_pairs": 0,
        "requested_depth_records": 72,
        "selected_pairs": 24,
    }
    _assert_live_source_manifest(record)


def test_retained_coherent_scaling_evidence_is_current_and_exact() -> None:
    record = _record("coherent_scaling_v1.json")
    assert record["content_sha256"] == content_sha256(record)
    assert len(record["records"]) == 12
    assert all(row["joint_partition_equal"] for row in record["records"])
    assert record["calibration"]["scope"] == (
        "hardware-specific observed grid; not a complexity theorem"
    )
    _assert_live_source_manifest(record)
