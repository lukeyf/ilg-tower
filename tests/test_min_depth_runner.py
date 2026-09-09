"""Assigned-depth routing, real training, interruption, and resume contracts."""

import json
from dataclasses import asdict, replace

import networkx as nx
import numpy as np
import pytest
import torch

from experiments._provenance import canonical_sha256, content_sha256
from experiments.neural import run_min_depth_brec as runner
from experiments.neural.train_brec import BrecTrainingConfig, train_cell
from ilg_tower.graphs import IndexedGraph


def roots():
    cycle = IndexedGraph(4, np.array([(0, 1), (1, 2), (2, 3), (0, 3)]))
    complete = IndexedGraph(4, np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]))
    return cycle, complete


def config(backbone, **kwargs):
    return BrecTrainingConfig(
        backbone=backbone,
        device="cpu",
        dtype="float64",
        loss_dtype="float64",
        execution="streaming",
        activation_name="sine",
        activation_frequency=5,
        hidden_dim=3,
        layers=2,
        relabelings=4,
        batch_graphs=4,
        epochs=2,
        early_stop_loss=1e-20,
        reuse_relabel_plans=True,
        **kwargs,
    )


@pytest.mark.parametrize("backbone", runner.MODELS)
def test_reused_fourier_plans_train_like_independent_relabels(backbone, tmp_path):
    generators = [np.arange(4) ^ 1, np.arange(4) ^ 2]
    selected = config(backbone, backend="fourier", depth=2)
    common = dict(pair_index=0, root_generators=(generators, generators))
    cached = train_cell(*roots(), config=selected, cache_dir=tmp_path / "reuse", **common)
    fresh = train_cell(
        *roots(),
        config=replace(selected, reuse_relabel_plans=False),
        cache_dir=tmp_path / "fresh",
        **common,
    )
    assert cached["status"] == fresh["status"] == "completed", (cached, fresh)
    assert cached["backend_resident_hits"] > 0
    assert len(list((tmp_path / "reuse").glob("fourier-*.npz"))) <= 2
    for name in cached["embeddings"]:
        torch.testing.assert_close(
            torch.tensor(cached["embeddings"][name]),
            torch.tensor(fresh["embeddings"][name]),
            rtol=2e-6,
            atol=2e-7,
        )


@pytest.mark.parametrize("backbone", runner.MODELS)
@pytest.mark.parametrize("adapter,depth", [("general", 1), ("root", 0)])
def test_real_training_resumes_after_an_optimizer_batch(backbone, adapter, depth, tmp_path):
    selected = config(backbone, backend="dense", depth=depth, adapter=adapter)
    common = dict(pair_index=0, config=selected, cache_dir=tmp_path / "plans")
    full = train_cell(*roots(), checkpoint_path=tmp_path / "full.pt", **common)
    assert full["status"] == "completed", full

    def interrupt(state):
        if state["optimizer_steps"] == 1:
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        train_cell(
            *roots(),
            progress_path=tmp_path / "progress.pt",
            progress_callback=interrupt,
            **common,
        )
    resumed = train_cell(
        *roots(),
        progress_path=tmp_path / "progress.pt",
        resume_progress=True,
        checkpoint_path=tmp_path / "resumed.pt",
        **common,
    )
    assert resumed["status"] == "completed", resumed
    assert resumed["resumed_optimizer_steps"] == 1
    assert resumed["optimizer_steps"] == full["optimizer_steps"]
    assert resumed["epoch_losses"] == full["epoch_losses"]
    assert resumed["embeddings"] == full["embeddings"]
    first = torch.load(tmp_path / "full.pt", weights_only=True)["state_dict"]
    second = torch.load(tmp_path / "resumed.pt", weights_only=True)["state_dict"]
    for name in first:
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)


@pytest.fixture
def fake_dataset(monkeypatch):
    data = [(nx.path_graph(4), nx.star_graph(3)) for _ in range(400)]
    monkeypatch.setattr(runner, "load_brec_artifact", lambda path: data)
    files = {"fixture.py": "a" * 64}
    monkeypatch.setattr(
        runner,
        "runner_sources",
        lambda: {
            "files": files,
            "sha256": canonical_sha256(files),
        },
    )
    return data


def test_full_plan_assigns_each_pair_once_per_model_seed(fake_dataset, tmp_path):
    assert (
        runner.main(
            [
                "--output-dir",
                str(tmp_path),
                "--plan-only",
                "--device",
                "cpu",
                "--seeds",
                "100",
            ]
        )
        == 0
    )
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert len(plan["cells"]) == 399 * 3
    assert [row["index"] for row in plan["excluded_pairs"]] == [354]
    for model in runner.MODELS:
        cells = [c for c in plan["cells"] if c["backbone"] == model]
        assert {d: sum(c["depth"] == d for c in cells) for d in range(4)} == {
            0: 270,
            1: 89,
            2: 1,
            3: 39,
        }
        assert all(c["config"]["layers"] == 5 for c in cells)
        assert all(
            c["config"]["backend"] == ("fourier" if c["depth"] == 3 else "dense") for c in cells
        )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["total"]["raw_passed_count"] == 0
    assert summary["total"]["missing_cells"] == 1197


def test_five_round_root_obstructions_are_not_scheduled_with_four_layers(fake_dataset, tmp_path):
    with pytest.raises(ValueError, match="require 5 layers"):
        runner.main(
            [
                "--output-dir",
                str(tmp_path),
                "--plan-only",
                "--device",
                "cpu",
                "--pair-indices",
                "263",
                "275",
                "280",
                "282",
                "290",
                "298",
                "--layers",
                "4",
            ]
        )


def test_cli_real_cell_resume_and_corrupt_checkpoint_refusal(fake_dataset, tmp_path):
    args = [
        "--output-dir",
        str(tmp_path / "out"),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--device",
        "cpu",
        "--pair-indices",
        "0",
        "--seeds",
        "100",
        "--backbones",
        "ppgnpp",
        "--hidden-dim",
        "3",
        "--epochs",
        "1",
        "--relabelings",
        "2",
        "--batch-graphs",
        "4",
    ]
    assert runner.main(args) == 0
    assert runner.main([*args, "--resume"]) == 0
    summary_path = tmp_path / "out/summary.json"
    before = json.loads(summary_path.read_text())
    assert runner.main([*args, "--resume", "--plan-only"]) == 0
    assert json.loads(summary_path.read_text()) == before
    result_path = next((tmp_path / "out/cells").glob("*/attempt-0001/result.json"))
    result = json.loads(result_path.read_text())
    assert result["assigned_minimum_depth"] == 0
    assert result["content_sha256"] == content_sha256(result)
    (result_path.parent / "model.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        runner.main([*args, "--resume"])


def small_cli(tmp_path):
    return [
        "--output-dir",
        str(tmp_path / "out"),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--device",
        "cpu",
        "--pair-indices",
        "0",
        "--seeds",
        "100",
        "--backbones",
        "ppgnpp",
        "--hidden-dim",
        "3",
        "--epochs",
        "1",
        "--relabelings",
        "2",
        "--batch-graphs",
        "4",
    ]


def test_resource_failure_requires_explicit_retry_and_never_changes_depth(
    fake_dataset,
    tmp_path,
    monkeypatch,
):
    real_train = runner.train_cell
    calls = []

    def limited(left, right, *, config, pair_index, limits, **kwargs):
        calls.append((pair_index, config.depth))
        return {
            "status": "resource_limited",
            "error": "fixture resource limit",
            "pair_index": pair_index,
            "config": asdict(config),
            "limits": asdict(limits),
            "root_digests": [runner.root_graph_digest(graph) for graph in (left, right)],
            "torch_version": str(torch.__version__),
        }

    args = small_cli(tmp_path)
    monkeypatch.setattr(runner, "train_cell", limited)
    assert runner.main(args) == 1
    first = next((tmp_path / "out/cells").glob("*/attempt-0001/result.json"))
    original_receipt = first.read_bytes()
    assert runner.main([*args, "--resume"]) == 1
    assert calls == [(0, 0)]
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["total"]["raw_passed_count"] == 0
    assert summary["total"]["resource_limited_cells"] == 1
    monkeypatch.setattr(runner, "train_cell", real_train)
    assert runner.main([*args, "--resume", "--retry-failed"]) == 0
    assert first.read_bytes() == original_receipt
    second = json.loads((first.parent.parent / "attempt-0002/result.json").read_text())
    assert second["assigned_minimum_depth"] == second["config"]["depth"] == 0
    assert not list((tmp_path / "cache").rglob("p000"))


def test_resume_rejects_changed_configuration(fake_dataset, tmp_path):
    args = small_cli(tmp_path)
    assert runner.main([*args, "--plan-only"]) == 0
    with pytest.raises(ValueError, match="resume plan differs"):
        runner.main([*args, "--resume", "--hidden-dim", "4", "--plan-only"])


def test_empty_attempt_creation_can_resume(fake_dataset, tmp_path):
    args = small_cli(tmp_path)
    assert runner.main([*args, "--plan-only"]) == 0
    folder = tmp_path / "out/cells/ppgnpp-r0-s100-p000/attempt-0001"
    folder.mkdir(parents=True)
    assert runner.main([*args, "--resume"]) == 0
    assert (folder / "binding.json").is_file()
    assert json.loads((folder / "result.json").read_text())["status"] == "completed"


def test_baseline_plan_covers_all_pairs_without_oracle_filtering(fake_dataset, tmp_path):
    assert (
        runner.main(
            [
                "--output-dir",
                str(tmp_path),
                "--experiment",
                "baseline",
                "--plan-only",
                "--device",
                "cpu",
                "--seeds",
                "100",
                "--layers",
                "4",
            ]
        )
        == 0
    )
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["experiment"] == "baseline"
    assert plan["max_depth"] == 0
    assert plan["excluded_pairs"] == []
    assert len(plan["cells"]) == 1200
    for model in runner.MODELS:
        cells = [cell for cell in plan["cells"] if cell["backbone"] == model]
        assert {cell["pair_index"] for cell in cells} == set(range(400))
        assert all(cell["depth"] == 0 for cell in cells)
        assert all(cell["config"]["adapter"] == "root" for cell in cells)
        assert all(cell["config"]["output_dim"] == 16 for cell in cells)
        assert all(cell["config"]["backend"] == "dense" for cell in cells)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["total"]["missing_cells"] == 1200
    assert summary["total"]["raw_passed_count"] == 0


@pytest.mark.parametrize("backbone", runner.MODELS)
def test_baseline_cli_trains_and_resumes_an_oracle_excluded_pair(
    fake_dataset,
    tmp_path,
    backbone,
):
    args = [
        *small_cli(tmp_path),
        "--experiment",
        "baseline",
        "--backbones",
        backbone,
        "--pair-indices",
        "354",
    ]
    assert runner.main(args) == 0
    assert runner.main([*args, "--resume"]) == 0
    receipt = next((tmp_path / "out/cells").glob("*/attempt-0001/result.json"))
    record = json.loads(receipt.read_text())
    assert record["experiment"] == "baseline"
    assert record["evaluation_line_depth"] == record["config"]["depth"] == 0
    assert "assigned_minimum_depth" not in record
    assert record["config"]["adapter"] == "root"
    assert torch.tensor(record["embeddings"]["main_left"]).shape == (2, 16)


def test_resume_cannot_mix_baseline_and_assigned_experiments(fake_dataset, tmp_path):
    args = [*small_cli(tmp_path), "--plan-only"]
    assert runner.main(args) == 0
    with pytest.raises(ValueError, match="resume plan differs"):
        runner.main([*args, "--resume", "--experiment", "baseline"])
