from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments._provenance import canonical_sha256, content_sha256, file_sha256
from experiments.brec.build_min_depth_ledger import (
    EXACT_PAIR_SCHEMA,
    Evidence,
    RecordRejected,
    _combine,
    extract_evidence,
    validate_record,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256, BREC_MAIN_PAIR_COUNT


def _source_manifest(repo_root: Path) -> dict:
    source_path = repo_root / "runner.py"
    source_path.write_text("# frozen test runner\n", encoding="utf-8")
    files = {"runner.py": file_sha256(source_path)}
    return {"files": files, "sha256": canonical_sha256(files)}


def _exact_pair_payload(
    repo_root: Path,
    *,
    index: int = 0,
    depth: int = 1,
    stable: bool = True,
    distinguished: bool = False,
    first_separating_depth: int | None = None,
    status: str = "ok",
) -> dict:
    source = _source_manifest(repo_root)
    levels = []
    terminal_depth = (
        first_separating_depth if distinguished and first_separating_depth is not None else depth
    )
    for level in range(terminal_depth + 1):
        separates_here = distinguished and level == first_separating_depth
        levels.append(
            {
                "depth": level,
                "comparison": {
                    "distinguished": separates_here,
                    "exact": True,
                    "recorded_signatures_complete": True,
                    "stable": stable and not separates_here,
                    "stop_reason": (
                        "distinguished" if separates_here else "stable" if stable else "round_limit"
                    ),
                },
            }
        )
    settings = {"line_depth": depth, "paper_k": 3, "signature": "cumulative"}
    payload = {
        "content_sha256": "",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "result": {
            "category": "Basic",
            "distinguished": distinguished if status == "ok" else None,
            "index": index,
            "oracle": {
                "completed_depth": terminal_depth,
                "distinguished": distinguished,
                "exact": True,
                "first_separating_depth": first_separating_depth,
                "levels": levels,
            },
            "status": status,
            "subcategory": "Basic",
        },
        "schema": EXACT_PAIR_SCHEMA,
        "settings": settings,
        "settings_sha256": canonical_sha256(settings),
        "source": source,
        "source_sha256": source["sha256"],
    }
    payload["content_sha256"] = content_sha256(payload)
    return payload


def _write_payload(repo_root: Path, payload: dict, *, index: int = 0) -> Path:
    path = repo_root / "results" / "pairs" / f"pair_{index:06d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _validated(repo_root: Path, payload: dict, *, index: int = 0):
    return validate_record(_write_payload(repo_root, payload, index=index), repo_root=repo_root)


def test_provenance_validation_rejects_content_dataset_and_source_tampering(
    tmp_path: Path,
) -> None:
    payload = _exact_pair_payload(tmp_path)
    payload["result"]["index"] = 1
    with pytest.raises(RecordRejected, match="content digest mismatch"):
        _validated(tmp_path, payload)

    payload = _exact_pair_payload(tmp_path)
    payload["dataset_sha256"] = "0" * 64
    payload["content_sha256"] = content_sha256(payload)
    with pytest.raises(RecordRejected, match="dataset binding mismatch"):
        _validated(tmp_path, payload)

    payload = _exact_pair_payload(tmp_path)
    payload["source"]["files"]["runner.py"] = "0" * 64
    payload["content_sha256"] = content_sha256(payload)
    with pytest.raises(RecordRejected, match="source manifest digest mismatch"):
        _validated(tmp_path, payload)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("source_sha256", "top-level source binding missing"),
        ("settings_sha256", "invalid settings_sha256"),
    ],
)
def test_provenance_validation_requires_top_level_bindings(
    tmp_path: Path,
    field: str,
    message: str,
) -> None:
    payload = _exact_pair_payload(tmp_path)
    del payload[field]
    payload["content_sha256"] = content_sha256(payload)
    with pytest.raises(RecordRejected, match=message):
        _validated(tmp_path, payload)


def test_cycle_config_digest_is_mandatory(tmp_path: Path) -> None:
    source = _source_manifest(tmp_path)
    config = {
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "depth": 3,
        "source_sha256": source["sha256"],
    }
    payload = {
        "config": config,
        "content_sha256": "",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "index": 0,
        "schema": "ilg-tower-brec-cfi-cycle-wht-pair-v1",
        "source": source,
        "source_sha256": source["sha256"],
    }
    payload["content_sha256"] = content_sha256(payload)
    with pytest.raises(RecordRejected, match="invalid config_sha256"):
        _validated(tmp_path, payload)


def test_finite_round_equality_is_not_lower_bound_evidence(tmp_path: Path) -> None:
    payload = _exact_pair_payload(tmp_path, stable=False, status="round_limit")
    record = _validated(tmp_path, payload)
    event, reason = extract_evidence(record, backbone_content_sha256="0" * 64)
    assert event is None
    assert reason == "finite_round_equality_inconclusive"


def test_positive_scan_equality_is_not_lower_bound_evidence(tmp_path: Path) -> None:
    source = _source_manifest(tmp_path)
    payload = {
        "content_sha256": "",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "exactness": {
            "claim": "deterministic one-sided exact-positive certificate",
            "positive_scan": "equality is inconclusive",
        },
        "result": {
            "category": "Basic",
            "comparison": {
                "distinguished": False,
                "exact_positive_certificate": False,
                "stable": False,
                "stop_reason": "coarsening_stable_inconclusive",
            },
            "depth": 3,
            "distinguished": None,
            "index": 0,
            "mode": "positive-scan",
            "status": "inconclusive",
            "subcategory": "Basic",
        },
        "schema": "ilg-tower-brec-streamed-orbital-depth-v2",
        "settings": {"depth": 3, "mode": "positive-scan"},
        "source": source,
        "source_sha256": source["sha256"],
    }
    payload["content_sha256"] = content_sha256(payload)
    record = _validated(tmp_path, payload)
    event, reason = extract_evidence(record, backbone_content_sha256="0" * 64)
    assert event is None
    assert reason == "positive_scan_equality_inconclusive"


def test_stabilized_exact_equality_and_cumulative_positive_have_correct_implications(
    tmp_path: Path,
) -> None:
    payload = _exact_pair_payload(tmp_path, depth=2)
    event, reason = extract_evidence(
        _validated(tmp_path, payload),
        backbone_content_sha256="0" * 64,
    )
    assert reason == "accepted"
    assert event is not None
    assert (event.kind, event.depth, event.bound) == ("lower_bound", 2, 3)

    payload = _exact_pair_payload(
        tmp_path,
        depth=2,
        distinguished=True,
        first_separating_depth=1,
    )
    event, reason = extract_evidence(
        _validated(tmp_path, payload),
        backbone_content_sha256="0" * 64,
    )
    assert reason == "accepted"
    assert event is not None
    assert (event.kind, event.depth, event.bound) == ("exact_minimum", 1, 1)

    payload["result"]["oracle"]["levels"][0]["comparison"].update(
        {"stable": False, "stop_reason": "round_limit"}
    )
    payload["content_sha256"] = content_sha256(payload)
    event, reason = extract_evidence(
        _validated(tmp_path, payload),
        backbone_content_sha256="0" * 64,
    )
    assert reason == "accepted"
    assert event is not None
    assert (event.kind, event.depth, event.bound) == ("upper_bound", 1, 1)

    payload = _exact_pair_payload(
        tmp_path,
        depth=2,
        distinguished=True,
        first_separating_depth=1,
    )
    payload["result"]["oracle"]["levels"][1]["comparison"]["distinguished"] = False
    payload["content_sha256"] = content_sha256(payload)
    with pytest.raises(RecordRejected, match="separating comparison verdict mismatch"):
        extract_evidence(
            _validated(tmp_path, payload),
            backbone_content_sha256="0" * 64,
        )


def _event(index: int, kind: str, bound: int, suffix: str) -> Evidence:
    return Evidence(
        index=index,
        kind=kind,  # type: ignore[arg-type]
        bound=bound,
        depth=bound if kind != "lower_bound" else bound - 1,
        path=f"results/{suffix}.json",
        content_sha256=(suffix[0] if suffix else "a") * 64,
        schema=EXACT_PAIR_SCHEMA,
        source_sha256="f" * 64,
        source_live_status="all_match",
    )


def test_bound_combination_preserves_exact_interval_and_lower_bound_states() -> None:
    rows, evidence = _combine(
        [
            _event(0, "exact_minimum", 0, "a"),
            _event(1, "lower_bound", 2, "b"),
            _event(1, "upper_bound", 3, "c"),
            _event(2, "lower_bound", 4, "d"),
            _event(3, "lower_bound", 3, "e"),
            _event(3, "upper_bound", 3, "f"),
        ]
    )
    assert (rows[0]["status"], rows[0]["minimum_depth"]) == ("exact_minimum", 0)
    assert (rows[1]["status"], rows[1]["lower_bound"], rows[1]["upper_bound"]) == (
        "interval",
        2,
        3,
    )
    assert (rows[2]["status"], rows[2]["lower_bound"], rows[2]["upper_bound"]) == (
        "lower_bound",
        4,
        None,
    )
    assert (rows[3]["status"], rows[3]["minimum_depth"]) == ("exact_minimum", 3)
    assert len(rows) == BREC_MAIN_PAIR_COUNT
    assert [row["index"] for row in rows] == list(range(BREC_MAIN_PAIR_COUNT))
    assert len(evidence) == 6


def test_contradictory_evidence_is_rejected() -> None:
    with pytest.raises(ValueError, match="contradictory depth evidence"):
        _combine(
            [
                _event(0, "lower_bound", 4, "a"),
                _event(0, "upper_bound", 3, "b"),
            ]
        )
