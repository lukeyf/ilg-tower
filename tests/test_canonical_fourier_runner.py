"""The official-cohort compressed profile: real equations, controls and resume."""

import json
from copy import deepcopy
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import torch

from experiments.neural.run_canonical_fourier import (
    canonical_protocol,
    construct_encoder,
    evaluate_cohorts,
    official_cohorts,
    predict,
    profile,
    recover_relabeling,
    train_with_checkpoint,
    training_comparisons,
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


def test_resume_at_optimizer_boundary_matches_uninterrupted(tmp_path):
    torch.manual_seed(711)
    template = torch.nn.Sequential(
        torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 16)
    ).double()
    full, partial = deepcopy(template), deepcopy(template)
    inputs = torch.arange(128, dtype=torch.float64).reshape(64, 2) / 100
    cfg = dict(epochs=2, relabelings=32, batch_graphs=32, early_stop_loss=0.0)
    binding = dict(config=cfg, test_profile="deterministic optimizer-boundary recovery")
    full_dir, partial_dir = tmp_path / "full", tmp_path / "partial"
    full_dir.mkdir()
    partial_dir.mkdir()
    cursor, _, _ = train_with_checkpoint(
        full, lambda i: full(inputs[i]), binding=binding, directory=full_dir
    )
    assert cursor["training_complete"]
    cursor, _, _ = train_with_checkpoint(
        partial,
        lambda i: partial(inputs[i]),
        binding=binding,
        directory=partial_dir,
        stop_after_steps=1,
    )
    assert cursor["step_count"] == 1 and cursor["next_offset"] == 16
    assert not cursor["training_complete"]
    restored = deepcopy(template)
    cursor, _, resumed = train_with_checkpoint(
        restored, lambda i: restored(inputs[i]), binding=binding, directory=partial_dir
    )
    assert resumed == 1 and cursor["training_complete"]
    for name, value in full.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], atol=0, rtol=0)
    changed = dict(binding, config=dict(cfg, epochs=3))
    with pytest.raises(ValueError, match="binding mismatch"):
        train_with_checkpoint(
            restored, lambda i: restored(inputs[i]), binding=changed, directory=partial_dir
        )


def test_scaling_profile_is_explicitly_noncanonical():
    cfg = profile("g2n2", scale_reference_order=1024)
    assert cfg["scale_reference_order"] == 1024
    assert not canonical_protocol(cfg, True)
    with pytest.raises(ValueError, match="positive integer"):
        profile("g2n2", scale_reference_order=0)


@pytest.mark.parametrize("training", [None, 2, 4, 8, 16, 32])
def test_training_subset_indices_keep_two_original_batches_and_full_evaluation(training):
    cfg = profile("jointilg3", training_relabelings=training)
    indices = training_comparisons(32, training)
    count = training or 32
    assert indices == tuple(range(0, 32, 32 // count))
    assert len([i for i in indices if i < 16]) == count // 2
    assert len([i for i in indices if i >= 16]) == count // 2
    assert cfg["relabelings"] == 32  # Both stored evaluation cohorts remain 64 graphs.
    assert cfg["training_relabelings"] == count
    assert cfg["training_comparison_indices"] == list(indices)
    assert canonical_protocol(cfg, True) == (count == 32)
    assert not canonical_protocol(cfg, False)
    if count == 2:
        assert indices == (0, 16)
    if count == 4:
        assert indices == (0, 8, 16, 24)


def _toy_model_and_inputs():
    torch.manual_seed(914)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 16)
    ).double()
    inputs = torch.arange(128, dtype=torch.float64).reshape(64, 2) / 100
    return model, inputs


def _direct_training(model, inputs, batches, epochs=2):
    """Independent explicit mean losses for the original two Adam updates."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    history = []
    for _ in range(epochs):
        epoch_loss = 0.0
        for comparisons in batches:
            optimizer.zero_grad()
            for comparison in comparisons:
                a, b = model(inputs[2 * comparison]), model(inputs[2 * comparison + 1])
                loss = torch.nn.functional.cosine_embedding_loss(
                    a[None], b[None], a.new_tensor([-1]), margin=0.0
                )
                (loss / len(comparisons)).backward()
                epoch_loss += float(loss.detach()) * (16 / len(comparisons))
            optimizer.step()
        history.append(epoch_loss / 32)
        scheduler.step(history[-1])
    return history


@pytest.mark.parametrize("training", [None, 2, 4])
def test_default_exact_parity_and_reduced_mean_gradients_have_two_updates(tmp_path, training):
    model, inputs = _toy_model_and_inputs()
    expected = deepcopy(model)
    cfg = dict(epochs=2, relabelings=32, batch_graphs=32, early_stop_loss=0.0)
    if training is not None:
        cfg["training_relabelings"] = training
    selected = tuple(range(32)) if training is None else tuple(range(0, 32, 32 // training))
    batches = [tuple(i for i in selected if begin <= i < begin + 16) for begin in (0, 16)]
    expected_history = _direct_training(expected, inputs, batches)
    calls = []

    def forward(index):
        calls.append(index)
        return model(inputs[index])

    cursor, _, _ = train_with_checkpoint(
        model, forward, binding=dict(config=cfg, study="training subset"), directory=tmp_path
    )
    assert cursor["step_count"] == 4  # Two Adam updates in each of two epochs.
    assert calls == [j for _ in range(2) for i in selected for j in (2 * i, 2 * i + 1)]
    assert cursor["epoch_losses"] == expected_history
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)


def test_two_training_relabelings_resume_with_full_evaluation_binding(tmp_path):
    model, inputs = _toy_model_and_inputs()
    expected = deepcopy(model)
    _direct_training(expected, inputs, [(0,), (16,)])
    cfg = dict(
        epochs=2, relabelings=32, training_relabelings=2, batch_graphs=32, early_stop_loss=0.0
    )
    binding = dict(config=cfg, study="two training, 32 evaluation")
    cursor, _, _ = train_with_checkpoint(
        model, lambda i: model(inputs[i]), binding=binding, directory=tmp_path, stop_after_steps=1
    )
    assert cursor["next_offset"] == 16 and cursor["step_count"] == 1
    restored, _ = _toy_model_and_inputs()
    cursor, _, resumed = train_with_checkpoint(
        restored, lambda i: restored(inputs[i]), binding=binding, directory=tmp_path
    )
    assert resumed == 1 and cursor["step_count"] == 4
    assert cfg["relabelings"] == 32
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    with pytest.raises(ValueError, match="binding mismatch"):
        train_with_checkpoint(
            restored,
            lambda i: restored(inputs[i]),
            binding=dict(binding, config=dict(cfg, training_relabelings=4)),
            directory=tmp_path,
        )


def test_default_small_cpu_smoke_still_uses_every_available_comparison():
    cfg = profile("ppgnpp", epochs=1, relabelings=2)
    assert cfg["training_relabelings"] == 2
    assert cfg["training_comparison_indices"] == [0, 1]
    assert not canonical_protocol(cfg, True)
    with pytest.raises(ValueError):
        training_comparisons(32, 3)
    with pytest.raises(ValueError):
        training_comparisons(2, 4)


def test_reduced_training_keeps_all_128_stored_evaluation_graphs():
    cfg = profile("jointilg3", training_relabelings=2)
    roots = [nx.path_graph(5), nx.star_graph(4)]
    raw = np.empty(51200, dtype=object)
    encoded = [nx.to_graph6_bytes(g, header=False).strip() for g in roots]
    for index in range(64):
        raw[333 * 64 + index] = encoded[index % 2]
        raw[733 * 64 + index] = encoded[1]
    cohorts, receipt = official_cohorts(raw, roots, 333, cfg["relabelings"])
    assert len(cohorts["main"]) == len(cohorts["reliability"]) == 64
    assert receipt["main"][-1]["raw_index"] == 333 * 64 + 63
    assert receipt["reliability"][-1]["raw_index"] == 733 * 64 + 63
    assert cfg["training_comparison_indices"] == [0, 16]


@pytest.mark.parametrize(
    "kind,cache", [("ppgnpp", False), ("g2n2", False), ("jointilg3", False), ("ppgnpp", True)]
)
def test_default_evaluation_matches_previous_loop_bitwise_without_new_parameters(kind, cache):
    from experiments.neural.run_canonical_ilg import score_embeddings

    graph = index_graph([(0, 1), (1, 2)], nodes=range(3))
    backend = build_line_backend(graph, depth=0)
    torch.manual_seed(642)
    model = StreamingEncoder(
        construct_encoder(kind, hidden_dim=3, layers=1).double(),
        row_chunk_size=3,
        channel_chunk_size=1,
    )
    views = dict(main=[backend] * 4, reliability=[backend] * 4)
    cfg = profile(kind, relabelings=2, row_chunk_size=3, evaluation_cache_ppgn_producers=cache)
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
        training_relabelings=2,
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
    assert cfg["training_comparison_indices"] == [0, 16]
    assert set(statistics) == set(diagnostics) == {"main", "reliability"}
    assert all(value.shape == (64, 16) for value in embeddings.values())


def test_evaluation_tiles_are_bound_to_resume_and_validate_ranges(tmp_path):
    model, inputs = _toy_model_and_inputs()
    cfg = profile("jointilg3", epochs=2, row_chunk_size=7, training_relabelings=2)
    binding = dict(config=cfg, study="fixed inference tiles")
    train_with_checkpoint(
        model, lambda i: model(inputs[i]), binding=binding, directory=tmp_path, stop_after_steps=1
    )
    for key, value in (("evaluation_row_chunk_size", 11), ("evaluation_channel_chunk_size", 2)):
        with pytest.raises(ValueError, match="binding mismatch"):
            train_with_checkpoint(
                model,
                lambda i: model(inputs[i]),
                binding=dict(binding, config=dict(cfg, **{key: value})),
                directory=tmp_path,
            )
    with pytest.raises(ValueError, match="evaluation"):
        profile("jointilg3", evaluation_row_chunk_size=0)
    with pytest.raises(ValueError, match="evaluation"):
        profile("jointilg3", evaluation_channel_chunk_size=3)


def test_cached_producer_profile_requires_narrow_ppgn_inference():
    with pytest.raises(ValueError, match="producer caching"):
        profile("g2n2", evaluation_cache_ppgn_producers=True)
    with pytest.raises(ValueError, match="producer caching"):
        profile("ppgnpp", evaluation_cache_ppgn_producers=True, evaluation_channel_chunk_size=4)


def test_untrained_profile_disables_training_and_requires_full_controls():
    trained = profile("g2n2")
    cfg = profile("g2n2", untrained=True, scale_reference_order=128)
    assert trained["training_mode"] == "trained" and trained["epochs"] == 20
    assert cfg["training_mode"] == "untrained" and cfg["epochs"] == 0
    assert cfg["training_relabelings"] == 0 and cfg["training_comparison_indices"] == []
    assert cfg["relabelings"] == 32
    assert cfg["learning_rate"] is cfg["weight_decay"] is cfg["scheduler"] is None
    assert not canonical_protocol(cfg, True)
    for kwargs in (dict(relabelings=2), dict(training_relabelings=2)):
        with pytest.raises(ValueError, match="all 32 relabelings"):
            profile("g2n2", untrained=True, **kwargs)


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
    receipt = dict(base_carrier_orders=[3, 3], base_pair_states=[9, 9])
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
        (worker, "load_training_progress"),
        (worker, "save_training_progress"),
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
    with pytest.raises(ValueError, match="incompatible worker output binding"):
        worker.main(argv)  # The same directory cannot become a trained run.
    embeddings.close()
    (directory / "weights.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        worker.main(argv + ["--untrained"])


def test_untrained_rejects_existing_training_checkpoint_before_optimizer(tmp_path, monkeypatch):
    model, _ = _toy_model_and_inputs()
    binding = dict(config=profile("g2n2", untrained=True))
    (tmp_path / "progress.pt").write_bytes(b"trained checkpoint")
    monkeypatch.setattr(torch.optim, "Adam", lambda *a, **k: pytest.fail("constructed optimizer"))
    with pytest.raises(ValueError, match="incompatible training checkpoint"):
        train_with_checkpoint(model, None, binding=binding, directory=tmp_path)
