from __future__ import annotations

import json

from ilg_tower.cli import main


def test_growth_cli(tmp_path, capsys) -> None:
    graph_path = tmp_path / "path.json"
    graph_path.write_text(
        json.dumps({"nodes": [0, 1, 2, 3], "edges": [[0, 1], [1, 2], [2, 3]]}),
        encoding="utf-8",
    )
    assert main(["growth", str(graph_path), "--depth", "2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [level["vertices"] for level in payload["levels"]] == [4, 3, 2]


def test_cumulative_compare_cli_keeps_root_distinction(tmp_path, capsys) -> None:
    triangle_isolate = tmp_path / "triangle-isolate.json"
    claw = tmp_path / "claw.json"
    triangle_isolate.write_text(
        json.dumps(
            {
                "nodes": [0, 1, 2, 3],
                "edges": [[0, 1], [1, 2], [0, 2]],
            }
        ),
        encoding="utf-8",
    )
    claw.write_text(
        json.dumps(
            {
                "nodes": [0, 1, 2, 3],
                "edges": [[0, 1], [0, 2], [0, 3]],
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "compare",
                str(triangle_isolate),
                str(claw),
                "--depth",
                "1",
                "--signature",
                "cumulative",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["distinguished"] is True
    assert payload["first_separating_depth"] == 0


def test_compare_cli_exposes_exact_pair_kernel_telemetry(tmp_path, capsys) -> None:
    graph = tmp_path / "path.json"
    graph.write_text(
        json.dumps({"nodes": [0, 1, 2], "edges": [[0, 1], [1, 2]]}),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "compare",
                str(graph),
                str(graph),
                "--rounds",
                "1",
                "--signature",
                "root",
                "--pair-kernel",
                "multiset",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "joint-exact-adaptive-fwl"
    assert payload["round_trace"][1]["pair_kernel"] == "multiset"
    assert payload["round_trace"][1]["incoming_colors"] == 3
    assert payload["round_trace"][1]["estimated_pair_workspace_bytes"] > 0
    assert payload["round_trace"][1]["pair_route_reason"] == "forced"


def test_compare_cli_exposes_critical_exact_resource_controls(tmp_path, capsys) -> None:
    graph = tmp_path / "edge.json"
    graph.write_text('{"nodes":[0,1],"edges":[[0,1]]}', encoding="utf-8")

    assert (
        main(
            [
                "compare",
                str(graph),
                str(graph),
                "--rounds",
                "1",
                "--signature",
                "root",
                "--pair-kernel",
                "count",
                "--count-accumulator",
                "uint64",
                "--max-color-lookups-per-round",
                "1",
                "--max-atomic-checks",
                "100",
                "--max-signature-bytes",
                "1048576",
                "--max-recorded-histogram-entries",
                "16",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    record = payload["round_trace"][1]
    assert record["pair_kernel"] == "count"
    assert record["count_accumulator"] == "uint64"
