from __future__ import annotations

import json
from pathlib import Path

from experiments._provenance import canonical_sha256, content_sha256, file_sha256
from experiments.brec.build_min_depth_ledger import (
    promote_retained_exact_minimum_into_ledger,
    validate_retained_exact_minimum,
)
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


def test_retained_pair354_evidence_certifies_exact_minimum_six() -> None:
    path = EVIDENCE / "brec_pair354_exact_minimum_v1.json"
    record = _record(path.name)
    assert record["content_sha256"] == content_sha256(record)
    assert record["dataset"]["expected_sha256"] == BREC_ARTIFACT_SHA256
    assert record["dataset"]["observed_sha256"] == BREC_ARTIFACT_SHA256
    assert record["result"] == {
        "category": "CFI",
        "index": 354,
        "logic": "C^3",
        "minimum_depth": 6,
        "paper_k": 3,
        "status": "exact_minimum",
        "subcategory": "CFI_4WL",
    }
    _assert_live_source_manifest(record)

    event = validate_retained_exact_minimum(
        path,
        repo_root=REPO_ROOT,
        require_live_sources=True,
    )
    assert (event.index, event.kind, event.depth, event.bound) == (
        354,
        "exact_minimum",
        6,
        6,
    )


def test_pair354_ledger_promotion_preserves_every_other_row() -> None:
    ledger_path = REPO_ROOT / "results/brec_min_depth_ledger.json"
    base = json.loads(ledger_path.read_text(encoding="utf-8"))
    promoted = promote_retained_exact_minimum_into_ledger(
        ledger_path,
        retained_exact_minimum_path=EVIDENCE / "brec_pair354_exact_minimum_v1.json",
        repo_root=REPO_ROOT,
        require_live_sources=True,
    )
    assert promoted["summary"]["status_counts"] == {"exact_minimum": 400}
    assert promoted["summary"]["exact_minimum_by_depth"]["6"] == 1
    for index, (before, after) in enumerate(zip(base["pairs"], promoted["pairs"], strict=True)):
        if index != 354:
            assert before == after


def test_publication_json_contains_no_local_identity_or_absolute_home_path() -> None:
    forbidden = ("/users/", "/home/", "lukes", "mac.mynet")

    def check_runtime_fields(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"hostname", "pid"}:
                    assert item is None
                check_runtime_fields(item)
        elif isinstance(value, list):
            for item in value:
                check_runtime_fields(item)

    for path in (candidate for candidate in EVIDENCE.iterdir() if candidate.is_file()):
        raw_text = path.read_text(encoding="utf-8")
        text = raw_text.lower()
        assert all(token not in text for token in forbidden), path.name
        if path.suffix == ".json":
            check_runtime_fields(json.loads(raw_text))
