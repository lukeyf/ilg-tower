"""Lower-depth untrained execution, true own cohorts and resumable seed streams."""

import json
from copy import deepcopy

import networkx as nx
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.neural import run_untrained_lower as runner
from experiments.neural.common import checked_result
from experiments.neural.run_canonical_fourier import construct_encoder
from ilg_tower.neural.cell_scale import apply_cell_scale
from ilg_tower.neural.matrix_backend import DensePairBackend, MatrixBackendLimits


@pytest.fixture(autouse=True)
def small_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def official_fixture(pair):
    raw = np.empty(51200, dtype=object)
    roots = [nx.path_graph(5), nx.star_graph(4)]
    rng = np.random.default_rng(280)
    for name, begin in (("main", pair * 64), ("reliability", (pair + 400) * 64)):
        for i in range(64):
            g = roots[i % 2] if name == "main" else roots[1]
            mapped = nx.relabel_nodes(g, dict(enumerate(rng.permutation(len(g)))))
            raw[begin + i] = nx.to_graph6_bytes(mapped, nodes=range(len(g)), header=False).strip()
    return raw


def test_scope_is_fixed_without_imputed_success():
    assert runner.allowed_pairs("jointilg3", 1) == tuple(range(400))
    assert runner.allowed_pairs("jointilg3", 2) == (380,)
    for model in ("ppgnpp", "g2n2"):
        assert runner.allowed_pairs(model, 0) == tuple(range(400))
        assert runner.allowed_pairs(model, 1) == (
            *range(110, 160),
            *range(360, 380),
            *range(381, 400),
        )
        assert runner.allowed_pairs(model, 2) == (380,)
    assert (
        sum(
            len(runner.allowed_pairs(m, d))
            for m in runner.MODELS
            for d in ((1, 2) if m == "jointilg3" else (0, 1, 2))
        )
        * len(runner.SEEDS)
        == 13810
    )
    with pytest.raises(ValueError, match="starts"):
        runner.allowed_pairs("jointilg3", 0)


@pytest.mark.parametrize("model", runner.MODELS)
def test_profile_and_initial_parameters_match_r3(model):
    cfg = runner.profile(model, 1)
    assert cfg["training_mode"] == "untrained" and cfg["optimizer"] is None
    assert cfg["epochs"] == cfg["optimizer_steps"] == 0
    assert cfg["output_dim"] == cfg["hidden_dim"] == 16 and cfg["layers"] == 5
    assert cfg["relabelings"] == 32 and cfg["frequency"] == 5.0
    assert cfg["hidden_norm"] == ("none" if model == "jointilg3" else "layernorm")
    assert cfg["output_layernorm"] == (model == "jointilg3")
    assert cfg["scale_reference_order"] == (1024 if model == "jointilg3" else None)
    torch.manual_seed(100)
    construct_encoder(model)
    reference = construct_encoder(model)
    _, actual = next(runner.initialized_pairs(model, 100, [0]))
    assert all(torch.equal(v, actual.state_dict()[k]) for k, v in reference.state_dict().items())


@pytest.mark.parametrize("model", runner.MODELS)
def test_shards_and_skipping_completed_pairs_preserve_initialization(model):
    full = {
        p: deepcopy(net.state_dict()) for p, net in runner.initialized_pairs(model, 300, range(6))
    }
    shard = dict(runner.initialized_pairs(model, 300, [2, 5]))
    for p, net in shard.items():
        assert all(torch.equal(v, full[p][k]) for k, v in net.state_dict().items())
    other = next(runner.initialized_pairs(model, 400, [5]))[1]
    assert any(not torch.equal(v, full[5][k]) for k, v in other.state_dict().items())


@pytest.mark.parametrize("depth", (0, 1, 2))
def test_carrier_depth_and_all_own_indices(depth):
    pair, raw = 380, official_fixture(380)
    cohorts, receipt = runner.prepare_cohorts(raw, pair, depth, MatrixBackendLimits())
    for name, begin in (("main", pair * 64), ("reliability", (pair + 400) * 64)):
        assert [r["raw_index"] for r in receipt[name]] == list(range(begin, begin + 64))
        for i, codes in enumerate(cohorts[name]):
            g = nx.from_graph6_bytes(raw[begin + i])
            for _ in range(depth):
                g = nx.line_graph(g)
            assert len(codes) == len(g)
            assert sorted((codes == 1).sum(1).tolist()) == sorted(d for _, d in g.degree())
            assert codes.dtype == torch.int8


@pytest.mark.parametrize("model", runner.MODELS)
def test_all128_untrained_forwards_match_canonical_encoder_without_optimizer(model, monkeypatch):
    raw = official_fixture(380)
    cohorts, _ = runner.prepare_cohorts(raw, 380, 1, MatrixBackendLimits())
    torch.manual_seed(53)
    encoder = construct_encoder(model, hidden_dim=3, layers=2).double()
    cfg = runner.profile(model, 1, micro_batch=2)
    if model == "jointilg3":
        apply_cell_scale(encoder, carrier_order=6, reference_order=1024)
    reference = deepcopy(encoder)
    before = deepcopy(encoder.state_dict())
    seen = []
    if model == "jointilg3":
        original = runner.jointilg3_forward

        def counted(net, codes, **kwargs):
            assert not torch.is_grad_enabled()
            seen.extend(codes.unbind())
            return original(net, codes, **kwargs)

        monkeypatch.setattr(runner, "jointilg3_forward", counted)
    else:
        original = encoder.forward

        def counted(backend):
            assert not torch.is_grad_enabled()
            seen.append(backend.relations)
            return original(backend)

        monkeypatch.setattr(encoder, "forward", counted)
    monkeypatch.setattr(
        torch.optim, "Adam", lambda *a, **k: pytest.fail("constructed an optimizer")
    )
    embeddings, _, diagnostics = runner.evaluate_cohorts(
        encoder, cohorts, cfg, MatrixBackendLimits()
    )
    assert len(seen) == 128
    assert all(torch.equal(v, before[k]) for k, v in encoder.state_dict().items())
    assert all(p.grad is None for p in encoder.parameters())
    for name in ("main", "reliability"):
        expected = []
        with torch.no_grad():
            for codes in cohorts[name]:
                value = reference(DensePairBackend(codes.long()))
                if model == "jointilg3":
                    value = F.layer_norm(value, value.shape[-1:], eps=1e-5)
                expected.append(value)
        torch.testing.assert_close(
            torch.from_numpy(embeddings[name]), torch.stack(expected), atol=2e-8, rtol=2e-8
        )
        assert embeddings[name].shape == (64, 16)
        assert diagnostics[name]["statistic_dtype"] == "torch.float64"


def test_completed_negative_is_resumed_and_tampering_rejected(tmp_path, monkeypatch):
    # Exercise the real entrypoint/artifact writer/reader with tiny official-shaped data.
    data = tmp_path / "data.npy"
    np.save(data, official_fixture(0))
    digest = runner.file_sha256(data)
    monkeypatch.setattr(runner, "OFFICIAL_SHA256", digest)
    monkeypatch.setattr(runner, "worker_sources", lambda: {"files": {}, "sha256": "test"})
    original_construct = construct_encoder
    monkeypatch.setattr(
        runner, "construct_encoder", lambda model: original_construct(model, hidden_dim=3, layers=1)
    )
    original_evaluate = runner.evaluate_cohorts

    def constant_negative(encoder, cohorts, config, limits, progress):
        values, _, diagnostics = original_evaluate(encoder, cohorts, config, limits, progress)
        # A finite honest negative is sufficient to test resume; scores are deliberately
        # supplied by this fixture, not used to claim benchmark performance.
        return values, {k: torch.tensor([[0.0]], dtype=torch.float64) for k in values}, diagnostics

    monkeypatch.setattr(runner, "evaluate_cohorts", constant_negative)
    out = tmp_path / "out"
    argv = [
        "--model",
        "g2n2",
        "--depth",
        "0",
        "--seed",
        "100",
        "--pairs",
        "0",
        "--data",
        str(data),
        "--out",
        str(out),
        "--device",
        "cpu",
    ]
    assert runner.main(argv) == 0
    binding = json.loads((out / "binding.json").read_text())
    assert checked_result(out, 0, binding, require_pass=False)["passed"] is False
    monkeypatch.setattr(
        runner, "evaluate_cohorts", lambda *a, **k: pytest.fail("reran a completed cell")
    )
    assert runner.main(argv) == 0
    monkeypatch.setattr(runner, "worker_sources", lambda: {"files": {}, "sha256": "edited"})
    assert runner.main(argv) == 0
    np.savez(
        out / "pair000" / "embeddings.npz", main=np.zeros((1, 16)), reliability=np.zeros((64, 16))
    )
    with pytest.raises(ValueError, match="changed artifact embeddings.npz"):
        runner.main(argv)


def test_resume_rejects_changed_configuration(tmp_path, monkeypatch):
    data = tmp_path / "data.npy"
    np.save(data, official_fixture(0))
    monkeypatch.setattr(runner, "OFFICIAL_SHA256", runner.file_sha256(data))
    out = tmp_path / "out"
    out.mkdir()
    (out / "binding.json").write_text("{}")
    with pytest.raises(ValueError, match="incompatible"):
        runner.main(
            [
                "--model",
                "ppgnpp",
                "--depth",
                "0",
                "--seed",
                "100",
                "--pairs",
                "0",
                "--data",
                str(data),
                "--out",
                str(out),
                "--device",
                "cpu",
            ]
        )
