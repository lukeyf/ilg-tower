from __future__ import annotations

import json
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import experiments.neural.run_brec as run_brec_module  # noqa: E402
from experiments._provenance import canonical_sha256, content_sha256  # noqa: E402
from experiments.neural.protocol import (  # noqa: E402
    build_relabelled_pairs,
    canonical_reliability_side,
    paired_hotelling_statistic,
    rpc_decision,
    stable_seed,
)
from experiments.neural.run_brec import (  # noqa: E402
    AGGREGATE_SCHEMA,
    CELL_SCHEMA,
    run_brec_experiment,
)
from ilg_tower.graphs import index_graph  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_config(tmp_path: Path, *, dataset_sha256: str) -> Path:
    source = (REPO_ROOT / "configs/brec_neural_optimized.toml").read_text(encoding="utf-8")
    replacements = {
        'experiment_id = "brec-ilgr-3wl-bilinear-exploratory-v1"': (
            'experiment_id = "tiny-brec-neural-exploratory-v1"'
        ),
        'sha256 = "f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208"': (
            f'sha256 = "{dataset_sha256}"'
        ),
        "main_pairs = 400": "main_pairs = 1",
        "depths = [0, 1, 2, 3]": "depths = [0, 1]",
        "max_vertices = 2000": "max_vertices = 64",
        "max_line_edges = 8000000": "max_line_edges = 4096",
        "max_tuple_states = 4000000": "max_tuple_states = 4096",
        "max_replacement_messages = 8000000000": "max_replacement_messages = 262144",
        "hidden_dim = 32": "hidden_dim = 4",
        "output_dim = 16": "output_dim = 2",
        "refinement_layers = 5": "refinement_layers = 1",
        "relation_dim = 8": "relation_dim = 2",
        "pair_chunk_size = 256": "pair_chunk_size = 16",
        'activation_name = "sine"': 'activation_name = "relu"',
        "activation_frequency = 5.0": "activation_frequency = 1.0",
        "seeds = [400, 500, 600]": "seeds = [7]",
        "epochs = 20": "epochs = 1",
        "batch_pairs = 8": "batch_pairs = 2",
        "num_relabels = 32": "num_relabels = 2",
    }
    for old, new in replacements.items():
        assert old in source
        source = source.replace(old, new)
    path = tmp_path / "tiny-neural.toml"
    path.write_text(source, encoding="utf-8")
    return path


def _tiny_dataset():
    # Both asymmetric-enough order-six graphs admit many distinct labelled
    # copies, which keeps the BREC distinct-relabel contract meaningful.
    left = nx.path_graph(6)
    right = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)])
    dataset = np.empty((1, 2), dtype=object)
    dataset[0, 0] = left
    dataset[0, 1] = right
    return dataset


def test_stable_seed_and_official_reliability_side_sequence() -> None:
    assert stable_seed("cell", 7, "x") == stable_seed("cell", 7, "x")
    assert stable_seed("cell", 7, "x") != stable_seed("cell", 8, "x")

    expected = []
    generator = random.Random(2022)
    for _ in range(12):
        expected.append(generator.randint(0, 1))
    assert expected == [1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    assert [
        canonical_reliability_side(index, seed=2022, pair_count=400) for index in range(12)
    ] == expected


def test_reliability_control_uses_seed_selected_main_side_only() -> None:
    left = index_graph(nx.path_graph(6).edges(), nodes=range(6))
    right = index_graph(
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)],
        nodes=range(6),
    )
    main, reliability, metadata = build_relabelled_pairs(
        left,
        right,
        index=0,
        pair_count=400,
        num_relabels=2,
        reliability_side_seed=2022,
        dataset_sha256="a" * 64,
    )
    assert len(main) == len(reliability) == 2
    assert metadata["side"] == 1
    assert metadata["side_name"] == "right"
    assert metadata["source"] == "main_pair"
    assert metadata["artifact_reliability_rows_used"] is False
    expected_edges = right.edge_count
    assert all(a.edge_count == b.edge_count == expected_edges for a, b in reliability)
    assert all(tuple(a.iter_edges()) != tuple(b.iter_edges()) for a, b in reliability)


def test_hotelling_statistic_is_unscaled_ridged_and_gate_is_exact() -> None:
    left = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64)
    right = torch.zeros_like(left)
    observed = paired_hotelling_statistic(
        left,
        right,
        epsilon_matrix=1e-7,
        statistic_dtype="float64",
    )
    # D mean is 2 and the sample variance is 1: no q multiplier is applied.
    assert observed == pytest.approx(4.0 / 1.0000001)

    identical_left = torch.ones((3, 2), dtype=torch.float64)
    identical_right = torch.zeros((3, 2), dtype=torch.float64)
    # Zero empirical covariance remains well defined because the configured
    # ridge makes the covariance matrix positive definite.
    assert paired_hotelling_statistic(
        identical_left,
        identical_right,
        epsilon_matrix=1e-7,
        statistic_dtype="float64",
    ) == pytest.approx(20_000_000.0)

    assert rpc_decision(
        100.0,
        10.0,
        threshold=72.34,
        epsilon_compare=1e-6,
        reliability_gate=True,
    ) == {
        "close_to_reliability": False,
        "candidate": True,
        "reliable": True,
        "separated": True,
    }
    unreliable = rpc_decision(
        100.0,
        90.0,
        threshold=72.34,
        epsilon_compare=1e-6,
        reliability_gate=True,
    )
    assert unreliable["candidate"] and not unreliable["reliable"]
    assert not unreliable["separated"]
    close = rpc_decision(
        100.0,
        100.0,
        threshold=72.34,
        epsilon_compare=1e-6,
        reliability_gate=False,
    )
    assert close["close_to_reliability"] and not close["candidate"]


def test_injected_tiny_brec_run_is_content_addressed_cached_and_resumable(
    tmp_path: Path,
) -> None:
    dataset = _tiny_dataset()
    dataset_sha256 = canonical_sha256(
        {
            "purpose": "injected neural BREC test",
            "pairs": [
                [
                    sorted(map(list, dataset[0, 0].edges())),
                    sorted(map(list, dataset[0, 1].edges())),
                ]
            ],
        }
    )
    config_path = _tiny_config(tmp_path, dataset_sha256=dataset_sha256)
    output = tmp_path / "aggregate.json"
    cells = tmp_path / "cells"

    first = run_brec_experiment(
        config_path,
        output,
        cell_dir=cells,
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        pair_indices=[0],
        seeds=[7],
        device_override="cpu",
    )
    assert first["schema"] == AGGREGATE_SCHEMA
    assert first["status"] == "complete"
    assert first["summary"] == {
        "completed_cells": 1,
        "failed_cells": 0,
        "recorded_cells": 1,
        "reliable_cells": int(first["records"][0]["reliable"] is True),
        "resource_excluded_cells": 0,
        "resumed_cells": 0,
        "separated_cells": int(first["records"][0]["separated"] is True),
    }
    assert first["reporting_policy"]["headline_score"] is None
    assert first["reporting_policy"]["cross_seed_aggregation"] is None
    assert first["reporting_policy"]["legacy_score_inherited"] is False
    assert first["dataset"]["artifact_reliability_rows_used"] is False
    assert first["content_sha256"] == content_sha256(first)

    cell_path = next(cells.glob("*.json"))
    cell = json.loads(cell_path.read_text(encoding="utf-8"))
    assert cell["schema"] == CELL_SCHEMA
    assert cell["status"] == "completed"
    assert cell["content_sha256"] == content_sha256(cell)
    assert cell["selected_depth"] == 1
    assert cell["result"]["selected_depth"] == 1
    assert cell["result"]["configured_max_depth"] == 1
    assert cell["config"] == first["config"]
    assert cell["config_sha256"] == first["config_sha256"]
    assert cell["result"]["reliability_control"]["side"] == 1
    assert not cell["result"]["reliability_control"]["artifact_reliability_rows_used"]
    assert cell["result"]["training"]["epochs_run"] == 1
    assert cell["executor_contract"]["covariance_ridge"] is True
    assert cell["executor_contract"]["public_brec_covariance_ridge_default"] is False
    cache = cell["result"]["level_input_cache"]
    assert cache["main"]["unique_graphs_created"] == 4
    assert cache["main"]["cache_entries_after"] == 4
    # The selected reliability graph's original labelling is already in the
    # main cache, so a shared content-keyed cache must construct fewer than
    # four additional towers.
    assert cache["reliability"]["unique_graphs_created"] < 4
    assert cache["reliability"]["cache_entries_after"] == cache["total_unique_graphs"]
    assert cache["total_unique_graphs"] == (
        cache["main"]["unique_graphs_created"] + cache["reliability"]["unique_graphs_created"]
    )
    assert set(cell["result"]["untrained_evaluation"]) >= {
        "main_statistic",
        "reliability_statistic",
        "separated",
    }
    assert set(cell["result"]["evaluation"]) >= {
        "main_statistic",
        "reliability_statistic",
        "separated",
        "reliable",
    }

    second = run_brec_experiment(
        config_path,
        output,
        cell_dir=cells,
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        pair_indices=[0],
        seeds=[7],
        device_override="cpu",
    )
    assert second["status"] == "complete"
    assert second["summary"]["resumed_cells"] == 1
    assert second["records"][0]["fingerprint"] == first["records"][0]["fingerprint"]
    assert second["records"][0]["content_sha256"] == first["records"][0]["content_sha256"]

    forced = run_brec_experiment(
        config_path,
        output,
        cell_dir=cells,
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        pair_indices=[0],
        seeds=[7],
        device_override="cpu",
        force=True,
    )
    replayed = json.loads(cell_path.read_text(encoding="utf-8"))
    assert forced["summary"]["resumed_cells"] == 0
    assert replayed["fingerprint"] == cell["fingerprint"]
    assert replayed["result"]["model_seed"] == cell["result"]["model_seed"]
    assert replayed["result"]["untrained_evaluation"] == cell["result"]["untrained_evaluation"]
    assert (
        replayed["result"]["training"]["loss_history"] == cell["result"]["training"]["loss_history"]
    )
    assert (
        replayed["result"]["evaluation"]["main_statistic"]
        == cell["result"]["evaluation"]["main_statistic"]
    )
    assert (
        replayed["result"]["evaluation"]["reliability_statistic"]
        == cell["result"]["evaluation"]["reliability_statistic"]
    )
    assert (
        replayed["result"]["evaluation"]["separated"] == cell["result"]["evaluation"]["separated"]
    )


def test_pair_specific_longest_feasible_prefix_is_used_for_every_seed(
    tmp_path: Path,
) -> None:
    dataset = _tiny_dataset()
    # The root has order six and is feasible, while this side's seven edges
    # make its depth-one line carrier exceed max_vertices=6.
    dataset[0, 0] = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 4), (0, 3)])
    digest = "b" * 64
    config_path = _tiny_config(tmp_path, dataset_sha256=digest)
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "max_vertices = 64",
            "max_vertices = 6",
        ),
        encoding="utf-8",
    )
    aggregate = run_brec_experiment(
        config_path,
        tmp_path / "resource.json",
        dataset=dataset,
        dataset_sha256=digest,
        pair_indices=[0],
        seeds=[7],
        device_override="cpu",
    )
    assert aggregate["summary"]["completed_cells"] == 1
    assert aggregate["summary"]["resource_excluded_cells"] == 0
    assert aggregate["records"][0]["selected_depth"] == 0
    cell_path = Path(aggregate["records"][0]["path"])
    if not cell_path.is_absolute():
        cell_path = (tmp_path / cell_path).resolve()
    cell = json.loads(cell_path.read_text(encoding="utf-8"))
    assert cell["result"]["selected_depth"] == 0
    assert cell["result"]["configured_max_depth"] == 1


def test_failed_cells_are_atomic_and_never_resumed(tmp_path: Path, monkeypatch) -> None:
    dataset = _tiny_dataset()
    digest = "d" * 64
    config_path = _tiny_config(tmp_path, dataset_sha256=digest)
    output = tmp_path / "failed.json"
    cells = tmp_path / "failed-cells"
    calls = 0

    def fail_cell(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("injected cell failure")

    monkeypatch.setattr(run_brec_module, "run_neural_cell", fail_cell)
    first = run_brec_experiment(
        config_path,
        output,
        cell_dir=cells,
        dataset=dataset,
        dataset_sha256=digest,
        pair_indices=[0],
        seeds=[7],
        device_override="cpu",
    )
    cell_path = next(cells.glob("*.json"))
    failed_cell = json.loads(cell_path.read_text(encoding="utf-8"))
    assert first["status"] == "complete_with_failures"
    assert first["summary"]["failed_cells"] == 1
    assert first["summary"]["resumed_cells"] == 0
    assert failed_cell["status"] == "failed"
    assert failed_cell["error"]["message"] == "injected cell failure"
    assert failed_cell["content_sha256"] == content_sha256(failed_cell)

    second = run_brec_experiment(
        config_path,
        output,
        cell_dir=cells,
        dataset=dataset,
        dataset_sha256=digest,
        pair_indices=[0],
        seeds=[7],
        device_override="cpu",
    )
    assert calls == 2
    assert second["summary"]["failed_cells"] == 1
    assert second["summary"]["resumed_cells"] == 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_mps_transfers_before_float64_loss_and_statistic_cast(tmp_path: Path) -> None:
    dataset = _tiny_dataset()
    digest = "e" * 64
    config_path = _tiny_config(tmp_path, dataset_sha256=digest)
    aggregate = run_brec_experiment(
        config_path,
        tmp_path / "mps.json",
        dataset=dataset,
        dataset_sha256=digest,
        pair_indices=[0],
        seeds=[7],
        device_override="mps",
    )
    assert aggregate["status"] == "complete"
    assert aggregate["summary"]["completed_cells"] == 1


def test_runner_rejects_unpinned_executor_choices(tmp_path: Path) -> None:
    dataset = _tiny_dataset()
    digest = "c" * 64
    config_path = _tiny_config(tmp_path, dataset_sha256=digest)
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "autocast = false",
            "autocast = true",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="underspecified"):
        run_brec_experiment(
            config_path,
            tmp_path / "bad.json",
            dataset=dataset,
            dataset_sha256=digest,
            pair_indices=[0],
            seeds=[7],
            device_override="cpu",
        )

    official_seed_path = _tiny_config(tmp_path, dataset_sha256=digest)
    official_seed_path.write_text(
        official_seed_path.read_text(encoding="utf-8").replace(
            "reliability_side_seed = 2022",
            "reliability_side_seed = 17",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires seed 2022"):
        run_brec_experiment(
            official_seed_path,
            tmp_path / "wrong-seed.json",
            dataset=dataset,
            dataset_sha256=digest,
            pair_indices=[0],
            seeds=[7],
            device_override="cpu",
        )
