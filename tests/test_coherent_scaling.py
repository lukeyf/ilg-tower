from __future__ import annotations

import json
from pathlib import Path

from experiments._provenance import content_sha256
from experiments.scaling.run_coherent import SCHEMA, main


def test_coherent_scaling_runner_writes_verified_atomic_report(tmp_path: Path) -> None:
    config = tmp_path / "coherent.toml"
    config.write_text(
        """\
schema_version = 1
experiment_id = "coherent-test"
orders = [2]
color_counts = [1, 2]
row_chunk_size = 1
accumulator = "auto"
adaptive_count_color_limit = 1
max_signature_bytes = 1048576
warmup = 0
repeats = 1
seed = 17
output = "ignored.json"
""",
        encoding="utf-8",
    )
    output = tmp_path / "nested" / "report.json"

    assert main(["--config", str(config), "--output", str(output)]) == 0

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema"] == SCHEMA
    assert payload["content_sha256"] == content_sha256(payload)
    assert payload["config_sha256"]
    assert payload["source_sha256"] == payload["source"]["sha256"]
    assert set(payload["source"]["files"]) == {
        "experiments/_provenance.py",
        "experiments/scaling/run_coherent.py",
        "src/ilg_tower/coherent.py",
    }
    assert len(payload["records"]) == 2
    for record in payload["records"]:
        assert record["observed_input_color_count"] == record["incoming_color_count"]
        assert record["joint_partition_equal"] is True
        assert record["joint_partition_sha256"]
        assert record["routes"]["count"]["selected_backend"] == "count"
        assert record["routes"]["multiset"]["selected_backend"] == "multiset"
        assert record["routes"]["count"]["accumulator"] == "float64"
        for route in record["routes"].values():
            assert route["timing"]["measured_iterations"] == 1
            assert len(route["timing"]["samples_seconds"]) == 1
            assert route["timing"]["median_seconds"] >= 0.0
            assert route["timing"]["minimum_seconds"] >= 0.0
            assert route["unique_signature_bytes"] > 0
            assert route["workspace"]["numeric_payload_proxy_bytes"] > 0
            assert route["library_estimated_workspace_bytes"] > 0
            assert route["route_reason"] == "forced"

    routes = {
        record["incoming_color_count"]: record["calibration"]["adaptive_selected_backend"]
        for record in payload["records"]
    }
    assert routes == {1: "count", 2: "multiset"}
    assert not tuple(output.parent.glob(".report.json.*.tmp"))
