"""The historical audit retains coverage without treating missing runs as failures."""

import json
import math
from pathlib import Path

import pytest

from experiments._provenance import canonical_sha256, content_sha256
from experiments.neural.audit_previous_ilg359 import recompute_stage


def test_cluster_margin_recomputed_from_embeddings_and_rejects_altered_metric():
    tau = math.sqrt(1e-7 * 72.34)
    stage = {
        "K": 4,
        "left_embeddings": [[1.0] + [0.0] * 15] * 4,
        "right_embeddings": [[0.0, 1.0] + [0.0] * 14] * 4,
        "B": math.sqrt(2),
        "W_left": 0.0,
        "W_right": 0.0,
        "tau": tau,
        "M": math.sqrt(2) - tau,
        "strict_pass": True,
    }
    assert recompute_stage(stage)["strict_pass"]
    stage["M"] += 0.01
    with pytest.raises(ValueError, match="recomputed cluster margin"):
        recompute_stage(stage)


def test_retained_audit_verifies359_exact_but_only315_neural_certifications():
    path = Path(__file__).resolve().parents[1] / (
        "publication/evidence/previous_ilg359_provenance_audit_v1.json"
    )
    record = json.loads(path.read_text())
    assert record["content_sha256"] == content_sha256(record)
    exact, neural = record["deterministic"], record["old_neural_v3"]
    assert exact["positive_count"] == 359 and len(exact["decisions"]) == 400
    assert exact["negative_indices"] == [*range(320, 360), 380]
    assert exact["semantic_oracle_sha256"] == (
        "eedf63c52a4bf35d512426ee7650fcbf15b0d8289ec4dab4a4ed710f0f5cc375"
    )
    assert neural["completed"] == 337 and neural["certified_count"] == 315
    assert len(neural["missing_positive_indices"]) == 44
    assert len(neural["missing_negative_indices"]) == 19
    assert not neural["full_359_neural_claim_verified"]
    for section in (exact, neural):
        assert canonical_sha256(section["receipts"]) == section["receipt_manifest_sha256"]
