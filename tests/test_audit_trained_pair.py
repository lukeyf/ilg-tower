"""Tiny real optimization/replay tests; fixtures are not BREC measurements."""

import json
from dataclasses import asdict
from shutil import copyfile

import networkx as nx
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments._provenance import (  # noqa: E402
    atomic_write_json,
    content_sha256,
    file_sha256,
    source_manifest,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256  # noqa: E402
from experiments.neural import audit_trained_pair as audit  # noqa: E402
from experiments.neural.train_brec import BrecTrainingConfig, train_cell  # noqa: E402
from ilg_tower.graphs import IndexedGraph  # noqa: E402


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    directory = tmp_path_factory.mktemp("trained-audit")
    config = BrecTrainingConfig(
        hidden_dim=3,
        layers=1,
        depth=1,
        output_dim=4,
        relabelings=2,
        epochs=1,
        batch_graphs=2,
        device="cpu",
        backend="dense",
        dtype="float32",
        checkpoint_layers=False,
    )
    edges = [[(0, 1), (1, 2), (2, 3)], [(0, 1), (1, 2), (0, 2)]]
    graphs = [IndexedGraph(4, np.array(value)) for value in edges]
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        record = train_cell(
            *graphs,
            pair_index=0,
            config=config,
            cache_dir=directory / "cache",
            checkpoint_path=directory / "cell.pt",
        )
    finally:
        torch.set_num_threads(old_threads)
    assert record["status"] == "completed", record.get("error")
    assert record["optimizer_steps"] > 0
    record.update(
        dataset_sha256=BREC_ARTIFACT_SHA256,
        source_manifest=source_manifest(
            ["experiments/neural/train_brec.py", *audit.ARCHITECTURE_SOURCES],
            root=audit.ROOT,
        ),
    )
    atomic_write_json(directory / "cell.json", record)
    atomic_write_json(
        directory / "ledger.json",
        {
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "pairs": [{"index": 0, "status": "exact_minimum", "minimum_depth": 0}],
        },
    )
    return directory


@pytest.fixture
def inputs(trained, tmp_path, monkeypatch):
    directory = trained
    # Only the loader is replaced: production always verifies the official binary.
    dataset = []
    for edge_list in [[(0, 1), (1, 2), (2, 3)], [(0, 1), (1, 2), (0, 2)]]:
        graph = nx.Graph()
        graph.add_nodes_from(range(4))
        graph.add_edges_from(edge_list)
        dataset.append(graph)
    monkeypatch.setattr(audit, "load_brec_artifact", lambda _: [dataset])
    for name in ("cell.json", "cell.pt", "ledger.json"):
        copyfile(directory / name, tmp_path / name)
    return tmp_path


def run(directory, **kwargs):
    return audit.audit_trained_pair(
        directory / "cell.json",
        ledger_path=directory / "ledger.json",
        **kwargs,
    )


def test_real_trained_float32_weights_replayed_in_float64_without_training(inputs, monkeypatch):
    before = file_sha256(inputs / "cell.pt")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *_: pytest.fail("audit retrained"))
    saved = torch.load(inputs / "cell.pt", weights_only=True)["state_dict"]
    original_factory = audit.make_model
    checked = []

    def factory(config):
        model = original_factory(config)

        def check_weights(module, _inputs):
            for key, tensor in module.state_dict().items():
                assert tensor.dtype == torch.float64 and tensor.device.type == "cpu"
                torch.testing.assert_close(tensor, saved[key].double(), atol=0, rtol=0)
            checked.append(True)

        model.register_forward_pre_hook(check_weights)
        return model

    monkeypatch.setattr(audit, "make_model", factory)
    value = run(inputs)
    assert value["status"] == "completed"
    assert value["execution"] == {"device": "cpu", "dtype": "float64", "backend": "dense"}
    assert value["retraining_steps"] == 0 and value["trained_weights_reused"]
    assert value["permutation_stable_at_declared_tolerance"]
    assert value["relative_max_permutation_variation"] < 1e-10
    assert not value["numerical_false_positive_alarm"]
    assert value["exact_minimum_depth"] == 0
    assert len(value["embeddings"][0]) == 4
    assert file_sha256(inputs / "cell.pt") == before
    assert len(checked) == 8
    repeat = run(inputs)
    assert repeat["embeddings"] == value["embeddings"]
    assert repeat["permutations"] == value["permutations"]


@pytest.mark.parametrize("target", ["cell.pt", "cell.json"])
def test_tampered_checkpoint_or_result_rejected(inputs, target):
    path = inputs / target
    if target.endswith(".pt"):
        with path.open("ab") as handle:
            handle.write(b"tamper")
    else:
        value = json.loads(path.read_text())
        value["pair_index"] = 1
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="checkpoint SHA mismatch|content hash mismatch"):
        run(inputs)


def test_graph_binding_mismatch_rejected(inputs):
    path = inputs / "cell.json"
    value = json.loads(path.read_text())
    value["root_orders"] = [5, 4]
    atomic_write_json(path, value)
    with pytest.raises(ValueError, match="root order or graph digest mismatch"):
        run(inputs)


def test_checkpoint_config_binding_rejected_even_with_new_valid_sha(inputs):
    path = inputs / "cell.pt"
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["config"]["seed"] += 1
    torch.save(checkpoint, path)
    record = json.loads((inputs / "cell.json").read_text())
    record["model_checkpoint"]["sha256"] = file_sha256(path)
    atomic_write_json(inputs / "cell.json", record)
    with pytest.raises(ValueError, match="checkpoint config"):
        run(inputs)


def test_changed_current_model_factory_is_rejected(inputs, monkeypatch):
    original_hash = audit.file_sha256
    factory_source = audit.ROOT / "experiments/neural/train_brec.py"
    monkeypatch.setattr(
        audit,
        "file_sha256",
        lambda path: "0" * 64 if path == factory_source else original_hash(path),
    )
    with pytest.raises(ValueError, match="current architecture differs.*train_brec.py"):
        run(inputs)


def test_resource_refusal_before_dense_or_model_allocation(inputs, monkeypatch):
    monkeypatch.setattr(audit, "build_line_backend", lambda *_a, **_k: pytest.fail("allocated"))
    monkeypatch.setattr(audit, "make_model", lambda *_: pytest.fail("allocated"))
    value = run(inputs, config=audit.AuditConfig(max_memory_bytes=100))
    assert value["status"] == "resource_limited"
    assert "numerical_false_positive_alarm" not in value
    value = run(inputs, config=audit.AuditConfig(max_dense_order=2))
    assert value["status"] == "resource_limited"


def test_scale_normalization_and_below_minimum_alarm_are_separate_from_variation():
    left = torch.tensor([[1.0, 2.0]] * 4, dtype=torch.float64)
    right = torch.tensor([[2.0, 1.0]] * 4, dtype=torch.float64)
    first = audit.numerical_metrics(
        left, right, config=audit.AuditConfig(), below_exact_minimum=True
    )
    scaled = audit.numerical_metrics(
        left * 1e250, right * 1e250, config=audit.AuditConfig(), below_exact_minimum=True
    )
    assert first["relative_cross_graph_mean_gap"] == pytest.approx(
        scaled["relative_cross_graph_mean_gap"]
    )
    assert first["numerical_false_positive_alarm"]
    assert first["permutation_stable_at_declared_tolerance"]
    assert first["relative_max_permutation_variation"] == 0
    right[0, 0] += 0.01
    noisy = audit.numerical_metrics(
        left, right, config=audit.AuditConfig(), below_exact_minimum=False
    )
    assert not noisy["permutation_stable_at_declared_tolerance"]
    assert not noisy["numerical_false_positive_alarm"]


def test_cli_writes_bound_audit_receipt_and_predeclared_config(inputs):
    output = inputs / "audit.json"
    audit.main(
        [
            str(inputs / "cell.json"),
            "--ledger",
            str(inputs / "ledger.json"),
            "--output",
            str(output),
        ]
    )
    record = json.loads(output.read_text())
    assert record["content_sha256"] == content_sha256(record)
    assert record["audit_config"] == asdict(audit.AuditConfig())
    assert "neither a BREC score nor a formal proof" in record["scope"]
    assert (
        record["training_result_content_sha256"]
        == json.loads((inputs / "cell.json").read_text())["content_sha256"]
    )


def test_thresholds_cannot_be_tuned_after_observing_a_gap():
    with pytest.raises(ValueError, match="predeclared"):
        audit.AuditConfig(relative_gap_threshold=1e-3)
    with pytest.raises(ValueError, match="4096"):
        audit.AuditConfig(max_dense_order=4097)
