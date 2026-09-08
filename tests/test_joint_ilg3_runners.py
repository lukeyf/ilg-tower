"""Tiny synthetic runner integration, not measurements on BREC identities."""

from dataclasses import replace

import networkx as nx
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments._provenance import atomic_write_json, source_manifest  # noqa: E402
from experiments.brec.common import BREC_ARTIFACT_SHA256  # noqa: E402
from experiments.neural import audit_trained_pair as audit  # noqa: E402
from experiments.neural.benchmark_backbones import benchmark_cell  # noqa: E402
from experiments.neural.train_brec import (  # noqa: E402
    BrecTrainingConfig,
    _PlanStore,
    _preflight_pair,
    make_model,
    train_cell,
)
from ilg_tower.graphs import GraphResourceError, IndexedGraph  # noqa: E402
from ilg_tower.neural.joint_ilg3 import JointDenseBackend, JointILG3Encoder  # noqa: E402
from ilg_tower.neural.matrix_backend import MatrixBackendLimits  # noqa: E402


def _graphs():
    return [
        IndexedGraph(4, np.asarray(list(graph.edges)))
        for graph in (nx.path_graph(4), nx.star_graph(3))
    ]


def _config(**kwargs):
    return BrecTrainingConfig(
        backbone="jointilg3",
        backend="dense",
        device="cpu",
        dtype="float32",
        hidden_dim=3,
        layers=1,
        output_dim=4,
        relabelings=2,
        epochs=1,
        batch_graphs=2,
        depth=1,
        **kwargs,
    )


@pytest.mark.parametrize("checkpoint", [False, True])
def test_joint_training_cost_and_saved_weight_audit(tmp_path, monkeypatch, checkpoint):
    config = _config(checkpoint_layers=checkpoint)
    assert isinstance(make_model(config).encoder, JointILG3Encoder)
    with pytest.raises(ValueError, match="requires backend='dense'"):
        replace(config, backend="orbital")
    with pytest.raises(ValueError, match="requires backend='dense'"):
        replace(config, backend="fourier")
    record = train_cell(
        *_graphs(),
        pair_index=0,
        config=config,
        cache_dir=tmp_path / "plans",
        checkpoint_path=tmp_path / "toy.pt",
    )
    assert record["status"] == "completed", record.get("error")
    assert record["optimizer_steps"] > 0
    assert record["backbone_label"] == "ILG^r-3-GNN (joint messages)"
    checkpoint_record = torch.load(tmp_path / "toy.pt", weights_only=True)
    added = ("src/ilg_tower/neural/joint_ilg3.py", "src/ilg_tower/neural/layers.py")
    assert all(path in checkpoint_record["source_manifest"]["files"] for path in added)
    record.update(
        dataset_sha256=BREC_ARTIFACT_SHA256,
        source_manifest=source_manifest(
            [
                "experiments/neural/train_brec.py",
                "src/ilg_tower/neural/gradient_replay.py",
                *audit.ARCHITECTURE_SOURCES,
                *added,
            ],
            root=audit.ROOT,
        ),
    )
    atomic_write_json(tmp_path / "toy.json", record)
    atomic_write_json(
        tmp_path / "ledger.json",
        {
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "pairs": [{"index": 0, "status": "exact_minimum", "minimum_depth": 0}],
        },
    )
    monkeypatch.setattr(
        audit, "load_brec_artifact", lambda _: [(nx.path_graph(4), nx.star_graph(3))]
    )
    replay = audit.audit_trained_pair(tmp_path / "toy.json", ledger_path=tmp_path / "ledger.json")
    assert replay["status"] == "completed", replay.get("error")
    assert replay["trained_weights_reused"] and replay["retraining_steps"] == 0
    assert all(path in replay["source_manifest"]["files"] for path in added)
    cost = benchmark_cell(
        *_graphs(), config=config, cache_dir=tmp_path / "plans", warmup=0, repeats=1
    )
    assert cost["status"] == "completed", cost.get("error")
    assert cost["backbone_label"] == record["backbone_label"]
    assert cost["samples"] and cost["cuda_peak_allocated_bytes"] is None


def test_runner_preflight_uses_joint_memory_estimate_before_execution(tmp_path, monkeypatch):
    from experiments.neural import train_brec

    config, limits = _config(), MatrixBackendLimits()
    store = _PlanStore(config, limits, tmp_path / "plans")
    backend = store.load(_graphs()[0], config.depth)
    assert isinstance(backend, JointDenseBackend)
    estimate_calls = []
    original = JointDenseBackend.memory_estimate

    def recording_estimate(self, *args, **kwargs):
        estimate_calls.append(self.order)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(JointDenseBackend, "memory_estimate", recording_estimate)
    parameter_bytes = sum(p.numel() * p.element_size() for p in make_model(config).parameters())
    estimate = _preflight_pair(store, *_graphs(), parameter_bytes)
    assert estimate_calls and estimate["estimated_device_bytes"] > 1
    hard = estimate["estimated_device_bytes"] - 1
    bounded = replace(limits, preferred_device_bytes=hard, hard_device_bytes=hard)
    with pytest.raises(GraphResourceError, match="training estimate"):
        _preflight_pair(
            _PlanStore(config, bounded, tmp_path / "plans"), *_graphs(), parameter_bytes
        )

    def should_not_execute(*args, **kwargs):
        raise AssertionError("preflight refusal must precede neural execution")

    monkeypatch.setattr(train_brec, "_forward", should_not_execute)
    refused = train_cell(
        *_graphs(), pair_index=0, config=config, limits=bounded, cache_dir=tmp_path / "plans"
    )
    assert refused["status"] == "resource_limited", refused.get("error")
