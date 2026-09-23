"""The official-cohort compressed profile: real equations, controls and resume."""

import json
from copy import deepcopy
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import torch

from experiments.neural.run_canonical_fourier import (
    construct_encoder,
    evaluate_cohorts,
    official_cohorts,
    predict,
    profile,
    recover_relabeling,
)
from ilg_tower.graphs import index_graph
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder


def test_official_cohorts_recover_exact_permutations_and_keep_own_controls():
    roots = [nx.path_graph(5), nx.star_graph(4)]
    raw = np.empty(51200, dtype=object)
    rng = np.random.default_rng(26)
    for name, first in (("main", 333 * 64), ("reliability", 733 * 64)):
        for j in range(4):
            source = roots[j % 2] if name == "main" else roots[1]
            p = rng.permutation(5)
            graph = nx.relabel_nodes(source, dict(enumerate(p)))
            raw[first + j] = nx.to_graph6_bytes(graph, nodes=range(5), header=False).strip()
    graphs, receipt = official_cohorts(raw, roots, 333, 2)
    assert [r["side"] for r in receipt["main"]] == [0, 1, 0, 1]
    assert [r["side"] for r in receipt["reliability"]] == [1] * 4
    assert [r["raw_index"] for r in receipt["reliability"]] == list(range(733 * 64, 733 * 64 + 4))
    for cohort in graphs.values():
        for graph, side, p in cohort:
            expected = {tuple(sorted((p[a], p[b]))) for a, b in roots[side].edges()}
            assert expected == {tuple(e) for e in graph.endpoints}
    raw[733 * 64] = nx.to_graph6_bytes(roots[0], header=False).strip()
    with pytest.raises(ValueError, match="own reliability"):
        official_cohorts(raw, roots, 333, 2)
    with pytest.raises(ValueError, match="specified root"):
        recover_relabeling(roots[0], roots[1])


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "jointilg3"])
def test_native_output_and_all_parameter_gradients_match_dense(kind):
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    action = [np.array([1, 0, 2, 3, 4])]
    base = build_fourier_backend(
        graph, action, depth=3, transform_chunk_entries=32, product_channel_chunk=1
    )
    family = FourierRelabelFamily(base, graph)
    p = np.array([4, 2, 0, 3, 1])
    mapped = index_graph(np.sort(p[graph.endpoints], axis=1).tolist(), nodes=range(5))
    view = family.relabel(mapped, p)
    dense = build_line_backend(mapped, depth=3)
    torch.manual_seed(873)
    encoder = construct_encoder(kind, hidden_dim=3, layers=2).double()
    reference = deepcopy(encoder)
    streamed = StreamingEncoder(encoder, row_chunk_size=7, channel_chunk_size=1)
    actual = predict(streamed, view, kind)
    expected = predict(reference, dense, kind)
    assert actual.shape == expected.shape == (16,)
    cotangent = torch.linspace(-0.2, 0.7, 16, dtype=torch.float64)
    actual.backward(cotangent)
    expected.backward(cotangent)
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)
    for (name, parameter), (other, target) in zip(
        encoder.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == other
        assert parameter.grad is not None and target.grad is not None
        torch.testing.assert_close(parameter.grad, target.grad, atol=2e-6, rtol=2e-6, msg=name)
    cfg = profile(kind)
    assert cfg["output_dim"] == 16 and cfg["adapter"] == "top-only"
    assert "weighted" in cfg["reduction"] and "not bitwise" in cfg["mathematical_equivalence"]
    assert cfg["output_layernorm"] == (kind == "jointilg3")


@pytest.mark.parametrize(
    "kind,cache", [("ppgnpp", False), ("g2n2", False), ("jointilg3", False), ("ppgnpp", True)]
)
def test_default_evaluation_matches_previous_loop_bitwise_without_new_parameters(kind, cache):
    from experiments.neural.common import score_embeddings

    graph = index_graph([(0, 1), (1, 2)], nodes=range(3))
    backend = build_line_backend(graph, depth=0)
    torch.manual_seed(642)
    model = StreamingEncoder(
        construct_encoder(kind, hidden_dim=3, layers=1).double(),
        row_chunk_size=3,
        channel_chunk_size=1,
    )
    views = dict(main=[backend] * 64, reliability=[backend] * 64)
    cfg = profile(kind, row_chunk_size=3, evaluation_cache_ppgn_producers=cache)
    assert cfg["evaluation_row_chunk_size"] == cfg["row_chunk_size"] == 3
    assert cfg["evaluation_channel_chunk_size"] == cfg["channel_chunk_size"] == 1
    model.eval()
    expected, expected_scores = {}, {}
    with torch.no_grad():
        for name, backends in views.items():
            values = torch.stack([predict(model, b, kind) for b in backends])
            expected[name], expected_scores[name] = values.numpy(), score_embeddings(values)[0]
    parameters, rng = tuple(model.parameters()), torch.get_rng_state().clone()
    actual, scores, _ = evaluate_cohorts(model, views, cfg)
    assert all(a is b for a, b in zip(parameters, model.parameters(), strict=True))
    assert torch.equal(rng, torch.get_rng_state())
    for name in views:
        np.testing.assert_array_equal(actual[name], expected[name])
        torch.testing.assert_close(scores[name], expected_scores[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "kind,rows,channels,cache,atomic,operands",
    [
        ("g2n2", None, 1, False, False, False),
        ("g2n2", 11, 4, False, False, False),
        ("ppgnpp", None, 1, True, False, False),
        ("jointilg3", 11, 4, False, True, True),
        ("jointilg3", 7, 1, False, False, True),
    ],
)
def test_evaluation_tiles_keep_all_128_independent_executions(
    kind, rows, channels, cache, atomic, operands, monkeypatch
):
    from experiments.neural import run_canonical_fourier as worker

    model = StreamingEncoder(
        construct_encoder(kind, hidden_dim=3, layers=1).double(),
        row_chunk_size=7,
        channel_chunk_size=1,
    )
    cfg = profile(
        kind,
        row_chunk_size=7,
        evaluation_row_chunk_size=rows,
        evaluation_channel_chunk_size=channels,
        evaluation_cache_ppgn_producers=cache,
        evaluation_atomic_first_layer=atomic,
        evaluation_cache_joint_operands=operands,
    )
    views = {name: [object() for _ in range(64)] for name in ("main", "reliability")}
    calls, progress = [], []

    def predicted(evaluator, graph, kind):
        assert evaluator.encoder is model.encoder
        assert not evaluator.training and not torch.is_grad_enabled()
        assert evaluator.options.row_chunk_size == (rows or 7)
        assert evaluator.options.channel_chunk_size == channels
        assert evaluator.options.cache_ppgn_producers is cache
        assert evaluator.options.atomic_first_layer is atomic
        assert evaluator.options.cache_joint_operands is operands
        calls.append(graph)
        return torch.arange(16, dtype=torch.float64) + len(calls) / 100

    monkeypatch.setattr(worker, "predict", predicted)
    embeddings, statistics, diagnostics = evaluate_cohorts(model, views, cfg, progress.append)
    assert calls == views["main"] + views["reliability"]
    assert len(progress) == 128
    assert model.options.row_chunk_size == 7 and model.options.channel_chunk_size == 1
    assert cfg["training_comparison_indices"] == []
    assert set(statistics) == set(diagnostics) == {"main", "reliability"}
    assert all(value.shape == (64, 16) for value in embeddings.values())


def test_cached_producer_profile_requires_narrow_ppgn_inference():
    with pytest.raises(ValueError, match="producer caching"):
        profile("g2n2", evaluation_cache_ppgn_producers=True)
    with pytest.raises(ValueError, match="producer caching"):
        profile("ppgnpp", evaluation_cache_ppgn_producers=True, evaluation_channel_chunk_size=4)


def test_untrained_profile_disables_training_and_requires_full_controls():
    cfg = profile("g2n2", scale_reference_order=128)
    assert cfg["training_mode"] == "untrained" and cfg["epochs"] == 0
    assert cfg["training_relabelings"] == 0 and cfg["training_comparison_indices"] == []
    assert cfg["relabelings"] == 32
    assert cfg["learning_rate"] is cfg["weight_decay"] is cfg["scheduler"] is None
    with pytest.raises(ValueError, match="all 32 relabelings"):
        profile("g2n2", relabelings=2)


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "jointilg3"])
def test_untrained_main_executes_128_views_without_optimizer_and_resumes_only_same_binding(
    tmp_path,
    monkeypatch,
    kind,
):
    from experiments.neural import run_canonical_fourier as worker

    data, artifact = tmp_path / "data.npy", tmp_path / "roots.npy"
    np.save(data, np.zeros(1))
    artifact.write_bytes(b"test roots")
    monkeypatch.setattr(worker, "OFFICIAL_SHA256", worker.file_sha256(data))
    monkeypatch.setattr(worker, "load_brec_artifact", lambda _: {333: None})
    monkeypatch.setattr(worker, "worker_sources", lambda: {"fixture": "fixed-source"})
    graph = index_graph([(0, 1), (1, 2)], nodes=range(3))
    views = {
        name: [build_line_backend(graph, depth=0) for _ in range(64)]
        for name in ("main", "reliability")
    }
    receipt = dict(
        base_carrier_orders=[3, 3],
        base_pair_states=[9, 9],
        main=[dict(raw_index=i) for i in range(333 * 64, 334 * 64)],
        reliability=[dict(raw_index=i) for i in range(733 * 64, 734 * 64)],
    )
    families = [SimpleNamespace(shared_backend=views["main"][i]) for i in (0, 1)]
    monkeypatch.setattr(worker, "prepare_views", lambda *a, **kw: (views, families, receipt))

    def small_encoder(model):
        return construct_encoder(model, hidden_dim=3, layers=1)

    monkeypatch.setattr(worker, "construct_encoder", small_encoder)
    torch.manual_seed(100)
    # Existing policy constructs one preceding model, then visits indices 0..333.
    for _ in range(335):
        expected = small_encoder(kind)
    expected = expected.double()
    expected_rng = torch.get_rng_state().clone()
    expected_state = {"encoder." + key: value for key, value in expected.state_dict().items()}

    def forbidden(*args, **kwargs):
        raise AssertionError("untrained evaluation entered training")

    for owner, name in (
        (torch.optim, "Adam"),
        (torch.optim.lr_scheduler, "ReduceLROnPlateau"),
        (torch.Tensor, "backward"),
    ):
        monkeypatch.setattr(owner, name, forbidden)
    called = []
    actual_predict = worker.predict

    def tracked(model, backend, backbone):
        assert not torch.is_grad_enabled() and not model.training
        called.append(backend)
        return actual_predict(model, backend, backbone)

    monkeypatch.setattr(worker, "predict", tracked)
    argv = [
        "--model",
        kind,
        "--pairs",
        "333",
        "--seed",
        "100",
        "--device",
        "cpu",
        "--data",
        str(data),
        "--artifact",
        str(artifact),
        "--out",
        str(tmp_path / "out"),
    ]
    assert worker.main(argv + ["--untrained"]) == 0
    assert called == views["main"] + views["reliability"]
    assert torch.equal(torch.get_rng_state(), expected_rng)
    directory = tmp_path / "out" / "pair333"
    record = json.loads((directory / "result.json").read_text())
    assert record["training_mode"] == "untrained"
    assert record["epochs"] == record["optimizer_steps"] == record["resumed_optimizer_steps"] == 0
    assert record["training_seconds"] == 0 and record["loss_history"] == []
    assert record["last_loss"] is None and not (directory / "progress.pt").exists()
    saved = torch.load(directory / "weights.pt", weights_only=True)
    assert all(torch.equal(value, saved[key]) for key, value in expected_state.items())
    embeddings = np.load(directory / "embeddings.npz")
    assert embeddings["main"].shape == embeddings["reliability"].shape == (64, 16)
    assert worker.main(argv + ["--untrained"]) == 0
    assert len(called) == 128  # Valid completed artifacts are reused without re-evaluation.
    assert worker.main(argv) == 0
    assert len(called) == 128
    embeddings.close()
    np.savez(directory / "embeddings.npz", main=np.zeros((1, 16)), reliability=np.zeros((64, 16)))
    with pytest.raises(ValueError, match="changed artifact embeddings.npz"):
        worker.main(argv + ["--untrained"])
