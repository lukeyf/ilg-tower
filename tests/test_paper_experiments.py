"""Publication runners preserve cohort scope and distinguish partial reports."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.neural.report_results import main, summarize
from experiments.neural.run_paper import commands


def _cell(**changes):
    row = dict(
        status="complete",
        model="ppgnpp",
        depth=3,
        pair=333,
        seed=100,
        t2_main=100.0,
        t2_reliability=1.0,
        reliable=True,
        passed=True,
        gpu="NVIDIA A800",
        evaluation_seconds=3600.0,
        cuda_peak_reserved_bytes=1_000_000_000,
    )
    return row | changes


def test_partial_report_does_not_impute_missing_baseline_or_pairs():
    report = summarize([_cell()])
    group = report["groups"][0]
    assert report["cells"] == group["evaluated"] == 1
    assert not group["complete"]
    assert len(group["missing_pairs"]) == 38
    assert group["cumulative"] is None
    assert report["depth_three_resources"][0]["evaluation_gpu_hours"] == 1.0
    assert report["depth_three_resources"][0]["peak_reserved_gb"] == 1.0


def test_report_retains_valid_negative():
    group = summarize([_cell(t2_main=1.0, passed=False)])["groups"][0]
    assert group["evaluated"] == group["reliable"] == 1
    assert group["separated"] == 0


def test_report_requires_own_control_and_consistent_decisions():
    with pytest.raises(ValueError, match="decision"):
        summarize([_cell(passed=False)])
    group = summarize([_cell(t2_reliability=80.0, passed=False, reliable=False)])["groups"][0]
    assert group["separated"] == 0
    assert not group["valid_controls"]


def test_report_rejects_duplicate_cells():
    with pytest.raises(ValueError, match="duplicate"):
        summarize([_cell(), _cell()])


def test_report_refuses_mixed_configurations_and_counts_source_versions():
    def bound(pair, width, source):
        binding = dict(config=dict(model="ppgnpp", hidden_dim=width), source_manifest=source)
        return _cell(pair=pair, binding=binding)

    with pytest.raises(ValueError, match="configurations"):
        summarize([bound(333, 16, "a"), bound(334, 32, "a")])
    group = summarize([bound(333, 16, "a"), bound(334, 16, "b")])["groups"][0]
    assert group["source_versions"] == 2


def test_cli_exposes_mixed_source_versions(tmp_path, capsys):
    for pair, version in ((333, "original"), (334, "edited")):
        directory = tmp_path / f"pair{pair}"
        directory.mkdir()
        record = _cell(pair=pair, binding=dict(
            config=dict(model="ppgnpp", hidden_dim=16), source_manifest=version,
        ))
        (directory / "result.json").write_text(json.dumps(record))
    output = tmp_path / "summary.json"
    main(["--results", str(tmp_path), "--output", str(output)])
    assert json.loads(output.read_text())["groups"][0]["source_versions"] == 2
    lines = capsys.readouterr().out.splitlines()
    column = lines[0].split("|").index(" Source versions ")
    assert lines[2].split("|")[column].strip() == "2"


def _arguments(**changes):
    return SimpleNamespace(
        **(
            dict(
                stage="lower",
                models=["jointilg3"],
                seeds=[100],
                pairs=[380],
                out=Path("out"),
                data=Path("data"),
                artifact=Path("artifact"),
                cache=Path("cache"),
                device="cuda",
                hard_device_gb=None,
                cpu_plan_gb=None,
            )
            | changes
        )
    )


def test_native_lower_scope_runs_only_depth_one_and_the_assigned_depth_two():
    launches = list(commands(_arguments()))
    assert [argv[argv.index("--depth") + 1] for argv in launches] == ["1", "2"]
    assert all(argv[argv.index("--pairs") + 1 :] == ["380"] for argv in launches)
    assert list(commands(_arguments(pairs=[333])))[0][4:6] == ["1", "--model"]
    assert len(list(commands(_arguments(pairs=[333])))) == 1


def test_r3_defaults_to_single_seed_and_final_inference_options():
    launches = list(commands(_arguments(stage="r3", models=["ppgnpp"], seeds=None, pairs=[333])))
    assert len(launches) == 1
    argv = launches[0]
    assert "--untrained" in argv
    assert argv[argv.index("--seed") + 1] == "100"
    assert argv[argv.index("--evaluation-channel-chunk-size") + 1] == "4"
    assert argv[argv.index("--hard-device-gb") + 1] == "80"


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:0"])
def test_r3_allocator_override_is_cuda_only(device):
    argv = list(commands(_arguments(stage="r3", models=["ppgnpp"], pairs=[333], device=device)))[0]
    assert ("--allow-estimate-over-budget" in argv) == device.startswith("cuda")
    assert argv[argv.index("--device") + 1] == device
    assert argv[argv.index("--hard-device-gb") + 1] == "80"


@pytest.mark.parametrize("status", ["failed", "resource_limited", "running"])
def test_all_failed_group_remains_explicit(status):
    report = summarize([dict(model="ppgnpp", depth=3, seed=100, pair=333, status=status)])
    group = report["groups"][0]
    assert report["observed_cells"] == group["attempted"] == 1
    assert report["cells"] == group["evaluated"] == 0
    assert not group["complete"] and not group["valid_controls"]
    assert group["cumulative"] is None
    assert group["status_counts"] == {status: 1}
    assert group["unfinished_pairs"] == {333: status}
    assert len(group["missing_pairs"]) == 39


def test_invalid_control_blocks_cumulative_even_with_full_coverage():
    rows = [_cell(depth=0, pair=pair) for pair in range(400)]
    rows[0] = _cell(depth=0, pair=0, t2_reliability=80.0, reliable=False, passed=False)
    rows.append(_cell(depth=1, pair=110))
    report = summarize(rows)
    first, following = report["groups"]
    assert first["complete"] and not first["valid_controls"]
    assert first["cumulative"] is following["cumulative"] is None


def test_cpu_cost_is_not_counted_as_gpu_hours_or_sorted_against_gpu_names():
    rows = [_cell(pair=333, gpu=None), _cell(pair=336, gpu="CPU"), _cell(pair=320)]
    resource = summarize(rows)["depth_three_resources"]
    assert len(resource) == 1
    assert resource[0]["gpu"] == "NVIDIA A800"
    assert resource[0]["pairs"] == resource[0]["evaluation_gpu_hours"] == 1
