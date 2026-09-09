"""Small real optimization and relabeling tests; no benchmark score claims."""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.neural.train_brec import (  # noqa: E402
    BrecTrainingConfig,
    _preflight_pair,
    conjugate_generators,
    make_cohorts,
    make_model,
    relabel,
    summarize,
    train_cell,
    training_loss,
)
from ilg_tower.graphs import IndexedGraph  # noqa: E402
from ilg_tower.neural.matrix_backend import MatrixBackendLimits, build_line_backend  # noqa: E402


def _graph(order=4, triangle=False):
    edges = [(0, 1), (1, 2), (0, 2)] if triangle else [(0, 1), (1, 2), (2, 3)]
    return IndexedGraph(order, np.array(edges))


def _config(**changes):
    return replace(
        BrecTrainingConfig(
            hidden_dim=3,
            layers=1,
            relabelings=2,
            epochs=1,
            device="cpu",
            backend="dense",
            dtype="float64",
            checkpoint_layers=False,
        ),
        **changes,
    )


def test_relabel_preserves_isolates_and_can_be_inverted():
    graph = _graph(6)
    permutation = np.array([3, 2, 4, 1, 5, 0])
    moved = relabel(graph, permutation)
    restored = relabel(moved, np.argsort(permutation))
    assert moved.order == 6
    np.testing.assert_array_equal(restored.endpoints, graph.endpoints)
    with pytest.raises(ValueError):
        relabel(graph, np.zeros(6, dtype=int))


def test_cohorts_are_independent_reproducible_and_use_one_reliability_graph():
    config = _config(relabelings=4)
    first = make_cohorts(_graph(8), _graph(8, True), pair_index=12, config=config)
    second = make_cohorts(_graph(8), _graph(8, True), pair_index=12, config=config)
    assert first["receipt"] == second["receipt"]
    receipts = first["receipt"]
    assert len({item["stream_seed"] for item in receipts.values()}) == 4
    assert len({item["permutations_sha256"] for item in receipts.values()}) == 4
    assert (
        receipts["reliability_left"]["source_digest"]
        == receipts["reliability_right"]["source_digest"]
    )
    changed_depth = make_cohorts(
        _graph(8), _graph(8, True), pair_index=12, config=replace(config, depth=3)
    )
    assert changed_depth["receipt"] == receipts


def test_generator_conjugation_is_an_automorphism_of_the_relabelled_graph():
    graph = _graph()
    reflection = np.array([3, 2, 1, 0])
    permutation = np.array([2, 0, 3, 1])
    (conjugated,) = conjugate_generators([reflection], permutation)
    moved = relabel(graph, permutation)
    transformed = relabel(moved, conjugated)
    np.testing.assert_array_equal(transformed.endpoints, moved.endpoints)
    for vertex in range(graph.order):
        assert conjugated[permutation[vertex]] == permutation[reflection[vertex]]
    np.testing.assert_array_equal(conjugated[conjugated], np.arange(graph.order))


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2"])
def test_fourier_training_uses_conjugated_graph_verified_generators(backbone, tmp_path):
    cycle = IndexedGraph(4, np.array([(0, 1), (1, 2), (2, 3), (0, 3)]))
    complete = IndexedGraph(4, np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]))
    generators = [np.arange(4) ^ 1, np.arange(4) ^ 2]
    result = train_cell(
        cycle,
        complete,
        pair_index=0,
        config=_config(backbone=backbone, backend="fourier", depth=1),
        cache_dir=tmp_path,
        root_generators=(generators, generators),
    )
    assert result["status"] == "completed", result.get("error")
    assert result["fourier_root_branch_backend"] == "dense"
    assert result["epochs_completed"] == 1
    assert result["raw_rpc"]["main"]["dimension"] == 16


def test_pair_gradient_accumulation_equals_graph_batch_mean():
    torch.manual_seed(31)
    accumulated = torch.nn.Linear(3, 4).double()
    batched = deepcopy(accumulated)
    left, right = torch.randn(5, 3, dtype=torch.float64), torch.randn(5, 3, dtype=torch.float64)
    for x, y in zip(left, right, strict=True):
        (training_loss(accumulated(x), accumulated(y)) / 5).backward()
    loss = torch.nn.functional.cosine_embedding_loss(
        batched(left), batched(right), -torch.ones(5), margin=0
    )
    loss.backward()
    for first, second in zip(accumulated.parameters(), batched.parameters(), strict=True):
        torch.testing.assert_close(first.grad, second.grad, atol=1e-14, rtol=1e-12)


def test_finite_embeddings_with_overflowing_cosine_denominator_are_rejected():
    first = torch.full((16,), 1e20)
    assert torch.isfinite(first).all()
    with pytest.raises(FloatingPointError, match="cosine norm product overflow"):
        training_loss(first, first)


def test_fp64_loss_avoids_fp32_norm_overflow_with_finite_fp32_gradients():
    first = (torch.arange(1, 17, dtype=torch.float32) * 1e19).requires_grad_()
    second = first.detach().flip(0).requires_grad_()
    with pytest.raises(FloatingPointError, match="cosine norm product overflow"):
        training_loss(first, second)
    loss = training_loss(first, second, dtype=torch.float64)
    assert loss.dtype == torch.float64 and torch.isfinite(loss)
    loss.backward()
    for embedding in (first, second):
        assert embedding.grad.dtype == torch.float32
        assert torch.isfinite(embedding.grad).all()
        assert embedding.grad.abs().max() > 0


@pytest.mark.parametrize("replay", [False, True])
def test_fp64_loss_preserves_moderate_fp32_parameter_gradients(replay):
    from ilg_tower.neural.gradient_replay import PairGradientReplay

    torch.manual_seed(101)
    ordinary = torch.nn.Linear(3, 4)
    promoted = deepcopy(ordinary)
    left, right = torch.randn(3), torch.randn(3)
    ordinary_loss = training_loss(ordinary(left), ordinary(right))
    ordinary_loss.backward()
    if replay:
        executor = PairGradientReplay(lambda: promoted(left), lambda: promoted(right))
        outputs = executor.forward()
        loss = training_loss(*outputs, dtype=torch.float64)
        executor.backward(loss)
    else:
        loss = training_loss(promoted(left), promoted(right), dtype=torch.float64)
        loss.backward()
    torch.testing.assert_close(loss.float(), ordinary_loss, atol=2e-7, rtol=2e-6)
    for expected, actual in zip(ordinary.parameters(), promoted.parameters(), strict=True):
        torch.testing.assert_close(expected.grad, actual.grad, atol=2e-7, rtol=2e-6)
        assert actual.dtype == actual.grad.dtype == torch.float32


def test_loss_precision_never_downcasts_fp64_inputs():
    left = torch.tensor([1e20, 2e20], dtype=torch.float64, requires_grad=True)
    right = torch.tensor([3e20, 1e20], dtype=torch.float64, requires_grad=True)
    assert training_loss(left, right, dtype=torch.float32).dtype == torch.float64
    with pytest.raises(ValueError, match="loss dtype"):
        training_loss(left, right, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="loss_dtype"):
        _config(loss_dtype="bfloat16")


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2"])
@pytest.mark.parametrize("backend", ["dense", "orbital"])
def test_real_cpu_tiny_training_cell(backbone, backend, tmp_path):
    if backend == "orbital":
        pytest.importorskip("pynauty")
    result = train_cell(
        _graph(),
        _graph(triangle=True),
        pair_index=0,
        config=_config(backbone=backbone, backend=backend, depth=1),
        cache_dir=tmp_path,
    )
    assert result["status"] == "completed", result.get("error")
    assert result["epochs_completed"] == 1
    assert result["optimizer_steps"] == 1
    assert result["parameter_count"] > 0
    assert result["raw_rpc"]["main"]["dimension"] == 16
    assert result["backend_disk_hits"] > 0
    assert len(list(tmp_path.glob("*.npz"))) > 0
    assert result["cuda_peak_allocated_bytes"] is None
    assert result["training_seconds"] > 0
    assert not result["canonical_schedule"]


def test_preflight_resource_failure_is_not_success(tmp_path):
    limits = MatrixBackendLimits(preferred_device_bytes=100, hard_device_bytes=100)
    result = train_cell(
        _graph(),
        _graph(triangle=True),
        pair_index=0,
        config=_config(),
        cache_dir=tmp_path,
        limits=limits,
    )
    assert result["status"] == "resource_limited"
    assert result["raw_rpc"] is None
    summary = summarize([result], planned_cells=2)
    assert summary["raw_rpc_passed"] == 0
    assert summary["resource_limited_cells"] == 1
    assert not summary["all_planned_cells_completed"]


def test_connected_output_keeps_order_but_loss_can_omit_it(tmp_path):
    config = _config(adapter="connected", depth=1)
    triangle = IndexedGraph(3, np.array([(0, 1), (0, 2), (1, 2)]))
    path = IndexedGraph(3, np.array([(0, 1), (1, 2)]))
    result = train_cell(path, triangle, pair_index=0, config=config, cache_dir=tmp_path)
    assert result["status"] == "completed", result.get("error")
    assert result["cosine_omits_equal_protected_order"]
    assert result["raw_rpc"]["main"]["dimension"] == 16
    assert result["raw_rpc"]["main"]["covariance_rank"] < 16
    first, second = torch.tensor([1.0, 100.0]), torch.tensor([-1.0, 100.0])
    assert training_loss(first, second, omit_root_order=True) == 0
    assert training_loss(first, second) > 0


def test_default_model_dimension_contract_and_fresh_parameters():
    general = make_model(_config())
    connected = make_model(_config(adapter="connected"))
    root = make_model(_config(adapter="root"))
    assert general.encoder.output_dim == 8
    assert connected.encoder.output_dim == 15
    assert root.encoder.output_dim == 16
    fresh = make_model(_config())
    assert all(
        first is not second
        for first, second in zip(general.parameters(), fresh.parameters(), strict=True)
    )


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2", "jointilg3"])
@pytest.mark.parametrize("execution", ["canonical", "streaming"])
def test_native_root_baseline_matches_independent_encoder_output_and_gradients(backbone, execution):
    config = _config(
        backbone=backbone,
        adapter="root",
        output_dim=16,
        execution=execution,
        activation_name="sine",
        activation_frequency=5,
        streaming_row_chunk_size=5,
    )
    torch.manual_seed(301)
    model = make_model(config)
    native = model.encoder.encoder if execution == "streaming" else model.encoder
    reference = deepcopy(native)
    assert native.output_dim == 16
    root = _graph()
    backend = build_line_backend(root, depth=0, kind="dense")
    actual, expected = model(root, backend), reference(backend)
    assert actual.shape == expected.shape == (16,)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    weights = torch.linspace(-1, 1, 16, dtype=torch.float64)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    for parameter, direct in zip(model.parameters(), reference.parameters(), strict=True):
        assert (parameter.grad is None) == (direct.grad is None)
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, direct.grad, rtol=1e-8, atol=1e-9)


def test_native_root_baseline_rejects_positive_line_depth():
    with pytest.raises(ValueError, match="root adapter requires depth zero"):
        _config(adapter="root", depth=1)


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2", "jointilg3"])
def test_native_root_baseline_completes_real_training_and_reliability(backbone, tmp_path):
    result = train_cell(
        _graph(),
        _graph(triangle=True),
        pair_index=0,
        config=_config(
            backbone=backbone,
            adapter="root",
            execution="streaming",
            reuse_relabel_plans=True,
            activation_name="sine",
            activation_frequency=5,
        ),
        cache_dir=tmp_path,
    )
    assert result["status"] == "completed", result.get("error")
    assert result["optimizer_steps"] == 1
    assert result["raw_rpc"]["main"]["dimension"] == 16
    assert result["raw_rpc"]["reliability"]["dimension"] == 16
    assert not result["cosine_omits_equal_protected_order"]


def test_corrupt_cache_is_a_failed_cell_not_silently_rebuilt(tmp_path):
    first = train_cell(
        _graph(), _graph(triangle=True), pair_index=0, config=_config(), cache_dir=tmp_path
    )
    assert first["status"] == "completed"
    cache = next(tmp_path.glob("*.npz"))
    cache.write_bytes(b"corrupted")
    result = train_cell(
        _graph(), _graph(triangle=True), pair_index=0, config=_config(), cache_dir=tmp_path
    )
    assert result["status"] == "failed"
    assert result["raw_rpc"] is None


def test_trained_checkpoint_loads_with_weights_only_and_keeps_provenance(tmp_path):
    checkpoint = tmp_path / "trained.pt"
    result = train_cell(
        _graph(),
        _graph(triangle=True),
        pair_index=0,
        config=_config(),
        cache_dir=tmp_path / "cache",
        checkpoint_path=checkpoint,
    )
    assert result["status"] == "completed", result.get("error")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert saved["root_digests"] == result["root_digests"]
    assert saved["model_seed"] == result["model_seed"]
    assert saved["source_manifest"]["sha256"]
    restored = make_model(BrecTrainingConfig(**saved["config"]))
    restored.load_state_dict(saved["state_dict"], strict=True)
    assert result["model_checkpoint"]["filename"] == "trained.pt"


def test_cli_resume_validates_result_and_checkpoint_fingerprints(tmp_path, monkeypatch):
    import networkx as nx

    from experiments.neural import train_brec

    dataset = [(nx.path_graph(4), nx.cycle_graph(4))]
    monkeypatch.setattr(train_brec, "load_brec_artifact", lambda _: dataset)
    args = [
        "--output-dir",
        str(tmp_path / "results"),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--pair-indices",
        "0",
        "--backbones",
        "ppgnpp",
        "--depths",
        "0",
        "--seeds",
        "100",
        "--relabelings",
        "2",
        "--epochs",
        "1",
        "--layers",
        "1",
        "--hidden-dim",
        "3",
        "--device",
        "cpu",
        "--backend",
        "dense",
    ]
    assert train_brec.main(args) == 0
    assert train_brec.main([*args, "--resume"]) == 0
    checkpoint = next((tmp_path / "results").glob("*.pt"))
    checkpoint.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        train_brec.main([*args, "--resume"])


@pytest.mark.parametrize("replay", [False, True])
def test_checkpoint_pair_preflight_sums_retained_inputs_and_maximizes_active_layer(replay):
    class Backend:
        cpu_plan_bytes = 7

        def memory_estimate(self, *args, **kwargs):
            assert kwargs["checkpoint_layers"]
            return {
                "checkpoint_input_estimate_bytes": 10,
                "readout_mask_estimate_bytes": 5,
                "live_layer_reserve_bytes": 30,
                "product_workspace_estimate_bytes": 7,
            }

    store = SimpleNamespace(
        config=_config(depth=1, checkpoint_layers=True, pair_gradient_replay=replay),
        limits=MatrixBackendLimits(),
        load=lambda graph, depth: Backend(),
    )
    result = _preflight_pair(store, _graph(), _graph(), parameter_bytes=2)
    assert result["estimated_device_bytes"] == (2 if replay else 4) * 15 + 37 + 4 * 2
    assert result["retained_cpu_plan_bytes"] == 4 * 7
    assert result["pair_gradient_replay"] == replay


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2", "jointilg3"])
def test_replayed_training_matches_saved_weights_and_epoch_losses(backbone, tmp_path):
    records, weights = [], []
    for replay in (False, True):
        path = tmp_path / f"weights-{replay}.pt"
        result = train_cell(
            _graph(),
            _graph(triangle=True),
            pair_index=0,
            config=_config(
                backbone=backbone,
                depth=1,
                checkpoint_layers=True,
                pair_gradient_replay=replay,
                epochs=2,
            ),
            cache_dir=tmp_path / "plans",
            checkpoint_path=path,
        )
        assert result["status"] == "completed", result.get("error")
        records.append(result)
        weights.append(torch.load(path, weights_only=True)["state_dict"])
    assert records[0]["optimizer_steps"] == records[1]["optimizer_steps"]
    assert records[0]["epoch_losses"] == pytest.approx(records[1]["epoch_losses"], abs=1e-12)
    for key, expected in weights[0].items():
        torch.testing.assert_close(expected, weights[1][key], rtol=2e-10, atol=2e-12, msg=key)


def test_pair_replay_configuration_rejects_non_boolean():
    with pytest.raises(ValueError, match="pair_gradient_replay must be Boolean"):
        _config(pair_gradient_replay=1)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_pair_replay_preflight_maximizes_whole_graph_cost(checkpoint):
    def backend(graph, depth):
        return SimpleNamespace(
            cpu_plan_bytes=7,
            memory_estimate=lambda *args, **kwargs: {
                "estimated_device_bytes": 40 if graph.order == 4 else 70,
                "checkpoint_input_estimate_bytes": 10 if graph.order == 4 else 20,
                "readout_mask_estimate_bytes": 5,
                "live_layer_reserve_bytes": 30 if graph.order == 4 else 20,
                "product_workspace_estimate_bytes": 7,
            },
        )

    store = SimpleNamespace(
        config=_config(depth=1, checkpoint_layers=checkpoint, pair_gradient_replay=True),
        limits=MatrixBackendLimits(),
        load=backend,
    )
    result = _preflight_pair(store, _graph(4), _graph(5), parameter_bytes=2)
    # Root/top still coexist. Each graph's persistent and active costs must
    # be combined before taking the peak across the two graph executions.
    assert result["estimated_device_bytes"] == (77 if checkpoint else 140) + 8
    assert result["retained_cpu_plan_bytes"] == 28


def test_nonfinite_model_output_cannot_leak_nan_into_durable_json(tmp_path, monkeypatch):
    from experiments.neural import train_brec

    class InvalidModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(16, dtype=torch.float64))

        def forward(self, *args):
            return self.weight * float("nan")

    monkeypatch.setattr(train_brec, "make_model", lambda _: InvalidModel())
    result = train_cell(_graph(), _graph(), pair_index=0, config=_config(), cache_dir=tmp_path)
    assert result["status"] == "failed"
    assert result["error"] == "nonfinite training embedding"
    json.dumps(result, allow_nan=False)


def test_cuda_allocator_cap_precedes_model_creation_and_is_restored(tmp_path, monkeypatch):
    from experiments.neural import train_brec

    events = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda _: 0.75)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device: events.append(("cap", fraction)),
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=2000)
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "mock allocator test")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 10)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: 20)

    def stop_before_model_allocation(config):
        events.append(("model", None))
        raise RuntimeError("intentional stop before allocating a model")

    monkeypatch.setattr(train_brec, "make_model", stop_before_model_allocation)
    result = train_cell(
        _graph(),
        _graph(),
        pair_index=0,
        config=_config(device="cuda"),
        cache_dir=tmp_path,
        limits=MatrixBackendLimits(preferred_device_bytes=800, hard_device_bytes=1000),
    )
    assert events == [("cap", 0.5), ("model", None), ("cap", 0.75)]
    assert result["status"] == "failed"


def test_invalid_cuda_device_does_not_query_uninitialized_allocator_statistics(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda _: 0.75)

    def invalid_device(device):
        raise RuntimeError("invalid device ordinal")

    def uninitialized_stats(device):
        raise AssertionError("statistics must not be queried after failed device setup")

    monkeypatch.setattr(torch.cuda, "get_device_properties", invalid_device)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", uninitialized_stats)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", uninitialized_stats)
    result = train_cell(
        _graph(), _graph(), pair_index=0, config=_config(device="cuda:99"), cache_dir=tmp_path
    )
    assert result["status"] == "failed"
    assert result["error"] == "invalid device ordinal"
    assert result["cuda_peak_allocated_bytes"] is None


@pytest.mark.parametrize("runner_name", ("train", "cost"))
@pytest.mark.parametrize("device, expected_index", (("cuda", 3), ("cuda:1", 1)))
def test_cuda_allocator_apis_receive_resolved_integer(
    tmp_path, monkeypatch, runner_name, device, expected_index
):
    """Exercise setup/restoration without requiring a GPU on the test host."""
    from experiments.neural import benchmark_backbones, train_brec

    module = train_brec if runner_name == "train" else benchmark_backbones
    allocator_calls = []

    def current_device():
        assert device == "cuda", "an explicit CUDA index must not query the current device"
        return 3

    def get_fraction(index):
        assert type(index) is int and index == expected_index
        return 0.75

    def set_fraction(fraction, index):
        assert type(index) is int and index == expected_index
        allocator_calls.append((fraction, index))

    def stop_before_allocation(config):
        raise RuntimeError("allocator setup succeeded")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", current_device)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", get_fraction)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", set_fraction)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=100e9)
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "mock CUDA device")
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(
        torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32
    )
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    monkeypatch.setattr(module, "make_model", stop_before_allocation)
    config = _config(device=device)
    if runner_name == "train":
        result = module.train_cell(
            _graph(), _graph(triangle=True), pair_index=0, config=config, cache_dir=tmp_path
        )
    else:
        result = module.benchmark_cell(
            _graph(), _graph(triangle=True), config=config, cache_dir=tmp_path
        )
    assert result["status"] == "failed"
    assert result["error"] == "allocator setup succeeded"
    assert result["config"]["device"] == device
    # Neither runner may loosen a stricter allocator cap already in force.
    assert allocator_calls == [(0.75, expected_index), (0.75, expected_index)]
