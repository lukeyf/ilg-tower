"""Numerically explicit RPC-style primitives for exploratory neural BREC runs.

The official BREC evaluation shape trains a fresh model on relabelled copies of
one non-isomorphic graph pair, then compares the paired Hotelling statistic to
the same statistic on independently relabelled copies of one graph.  This
module implements that shape for :class:`ilg_tower.neural.CumulativeILG3Model`.

The second half of ``brec_nonGNN.npy`` is deliberately not consumed here.  It
is not index-aligned with the main 400 pairs.  The reliability graph is chosen
from the current main pair by the official seed-2022 side-selection sequence.
"""

from __future__ import annotations

import inspect
import random
import time
from dataclasses import asdict
from hashlib import sha256
from typing import Any

import numpy as np

from experiments.neural.config import NeuralExperimentConfig
from ilg_tower.graphs import IndexedGraph

PROTOCOL_SCHEMA = "ilg-tower-neural-rpc-v1"

# Choices absent from the current TOML schema are pinned here instead of being
# inherited silently from the installed PyTorch version.  They are copied into
# every result record.  Cross-seed aggregation is intentionally *not* supplied:
# it is a reporting policy, not a per-cell numerical implementation detail.
EXECUTOR_CONTRACT: dict[str, Any] = {
    "schema": PROTOCOL_SCHEMA,
    "relabel_mode": "unique-original-first-independent-permutations",
    "main_relabel_pairing": "independent-left-right-streams-zipped",
    "reliability_relabel_pairing": "two-q-copies-paired-consecutively",
    "reliability_source": "official-seed-selected-main-side-same-graph",
    "reliability_side_sequence": "python-random-randint-seed-2022",
    "training_objective": "cosine-embedding-target-minus-one",
    "cosine_margin": 0.0,
    "cosine_reduction": "mean",
    "optimizer": "Adam",
    "adam_betas": [0.9, 0.999],
    "adam_epsilon": 1e-8,
    "adam_amsgrad": False,
    "adam_maximize": False,
    "adam_capturable": False,
    "adam_differentiable": False,
    "adam_foreach": False,
    "adam_fused": False,
    "adam_decoupled_weight_decay": False,
    "adam_weight_decay_form": "coupled-l2",
    "zero_grad_set_to_none": False,
    "training_pair_order": "fixed-relabel-order-no-shuffle",
    "scheduler": None,
    "early_stopping": None,
    "loss_device": "cpu",
    "statistic_device": "cpu",
    "hotelling_q_multiplier": False,
    "covariance_correction": 1,
    # The public BREC evaluator leaves the covariance-ridge line commented
    # out. This runner deliberately enables the configured ridge so invariant
    # models with singular/zero covariance remain evaluable.
    "covariance_ridge": True,
    "public_brec_covariance_ridge_default": False,
    "pinv_hermitian": True,
    "pinv_atol": 0.0,
    "pinv_rtol": 0.0,
    "closeness_rtol": 1e-5,
    "cross_seed_aggregation": None,
}


def stable_seed(*parts: object) -> int:
    """Return a process- and schedule-independent nonnegative Torch seed."""

    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def canonical_reliability_side(index: int, *, seed: int, pair_count: int) -> int:
    """Return the official seeded main-pair side (``0=left``, ``1=right``).

    BREC's dataset generator seeds Python's ``random`` module once, then draws
    one side for each main pair in order.  Replaying the prefix makes a cell
    independent of execution order while preserving that exact side sequence.
    """

    if type(index) is not int or not 0 <= index < pair_count:
        raise ValueError(f"index must lie in [0,{pair_count})")
    if type(seed) is not int or seed < 0:
        raise ValueError("reliability side seed must be a nonnegative integer")
    generator = random.Random(seed)
    side = 0
    for _ in range(index + 1):
        side = generator.randint(0, 1)
    return side


def _edge_fingerprint(graph: IndexedGraph) -> tuple[tuple[int, int], ...]:
    return tuple(graph.iter_edges())


def permuted_graph(graph: IndexedGraph, generator: random.Random) -> IndexedGraph:
    """Return one independently vertex-permuted copy of ``graph``."""

    permutation = list(range(graph.order))
    generator.shuffle(permutation)
    endpoints = [
        tuple(sorted((permutation[left], permutation[right]))) for left, right in graph.iter_edges()
    ]
    return IndexedGraph(graph.order, np.asarray(sorted(endpoints), dtype=np.int64))


def distinct_relabel_copies(
    graph: IndexedGraph,
    count: int,
    *,
    seed: int,
) -> tuple[IndexedGraph, ...]:
    """Generate the original followed by distinct independently sampled copies.

    Distinctness follows BREC's ``generate_relabel`` behavior.  A clear error
    replaces the release generator's unbounded loop on a graph having fewer
    than ``count`` distinct labelled realizations.
    """

    if type(count) is not int or count < 1:
        raise ValueError("relabel copy count must be a positive integer")
    copies = [graph]
    seen = {_edge_fingerprint(graph)}
    generator = random.Random(seed)
    attempts = 0
    maximum_attempts = max(10_000, count * 1_000)
    while len(copies) < count:
        attempts += 1
        if attempts > maximum_attempts:
            raise RuntimeError(
                f"could not construct {count} distinct relabelings of an order-"
                f"{graph.order} graph; found {len(copies)}"
            )
        candidate = permuted_graph(graph, generator)
        fingerprint = _edge_fingerprint(candidate)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        copies.append(candidate)
    return tuple(copies)


def build_relabelled_pairs(
    left: IndexedGraph,
    right: IndexedGraph,
    *,
    index: int,
    pair_count: int,
    num_relabels: int,
    reliability_side_seed: int,
    dataset_sha256: str,
) -> tuple[
    tuple[tuple[IndexedGraph, IndexedGraph], ...],
    tuple[tuple[IndexedGraph, IndexedGraph], ...],
    dict[str, Any],
]:
    """Build main and same-graph reliability copy pairs for one BREC row."""

    seed_root = stable_seed(
        PROTOCOL_SCHEMA,
        "relabels",
        dataset_sha256,
        reliability_side_seed,
        index,
    )
    relabel_seeds = {
        name: stable_seed(seed_root, name) for name in ("main-left", "main-right", "reliability")
    }
    left_copies = distinct_relabel_copies(
        left,
        num_relabels,
        seed=relabel_seeds["main-left"],
    )
    right_copies = distinct_relabel_copies(
        right,
        num_relabels,
        seed=relabel_seeds["main-right"],
    )
    main_pairs = tuple(zip(left_copies, right_copies, strict=True))

    reliability_side = canonical_reliability_side(
        index,
        seed=reliability_side_seed,
        pair_count=pair_count,
    )
    reliability_graph = left if reliability_side == 0 else right
    reliability_copies = distinct_relabel_copies(
        reliability_graph,
        2 * num_relabels,
        seed=relabel_seeds["reliability"],
    )
    reliability_pairs = tuple(zip(reliability_copies[0::2], reliability_copies[1::2], strict=True))
    metadata = {
        "side": reliability_side,
        "side_name": "left" if reliability_side == 0 else "right",
        "side_seed": reliability_side_seed,
        "source": "main_pair",
        "artifact_reliability_rows_used": False,
        "relabel_seed_root": seed_root,
        "relabel_seeds": relabel_seeds,
    }
    return main_pairs, reliability_pairs, metadata


def paired_hotelling_statistic(
    left_embeddings: Any,
    right_embeddings: Any,
    *,
    epsilon_matrix: float,
    statistic_dtype: str,
) -> float:
    """Return BREC's unscaled paired mean quadratic with a covariance ridge."""

    import torch

    if left_embeddings.shape != right_embeddings.shape:
        raise ValueError("left and right embedding batches must have equal shape")
    if left_embeddings.ndim != 2 or left_embeddings.shape[0] < 2:
        raise ValueError("embedding batches must have shape [q,d] with q >= 2")
    if left_embeddings.shape[1] < 1:
        raise ValueError("embedding width must be positive")
    if statistic_dtype not in {"float32", "float64"}:
        raise ValueError("statistic_dtype must be float32 or float64")
    if not np.isfinite(epsilon_matrix) or epsilon_matrix <= 0:
        raise ValueError("epsilon_matrix must be finite and positive")
    dtype = torch.float64 if statistic_dtype == "float64" else torch.float32
    # MPS cannot perform a float64 cast even when ``to`` also names CPU;
    # transfer first, then cast on the statistic device.
    left = left_embeddings.detach().to(device="cpu").to(dtype=dtype)
    right = right_embeddings.detach().to(device="cpu").to(dtype=dtype)
    if not bool(torch.isfinite(left).all()) or not bool(torch.isfinite(right).all()):
        raise ValueError("embedding batches must contain only finite values")
    differences = (left - right).transpose(0, 1)
    mean_difference = differences.mean(dim=1, keepdim=True)
    covariance = torch.cov(differences, correction=1)
    if covariance.ndim == 0:
        covariance = covariance.reshape(1, 1)
    identity = torch.eye(covariance.shape[0], dtype=dtype, device="cpu")
    covariance = covariance + epsilon_matrix * identity
    inverse = torch.linalg.pinv(
        covariance,
        hermitian=True,
        atol=0.0,
        rtol=0.0,
    )
    statistic = mean_difference.transpose(0, 1) @ inverse @ mean_difference
    value = float(statistic.reshape(()))
    if not np.isfinite(value) or value < 0:
        raise RuntimeError("paired Hotelling statistic is non-finite or negative")
    return value


def rpc_decision(
    main_statistic: float,
    reliability_statistic: float,
    *,
    threshold: float,
    epsilon_compare: float,
    reliability_gate: bool,
) -> dict[str, bool]:
    """Apply BREC's threshold, closeness check, and optional reliability gate."""

    close = abs(main_statistic - reliability_statistic) <= (
        epsilon_compare + EXECUTOR_CONTRACT["closeness_rtol"] * abs(reliability_statistic)
    )
    candidate = main_statistic > threshold and not close
    reliable = reliability_statistic < threshold
    return {
        "close_to_reliability": close,
        "candidate": candidate,
        "reliable": reliable,
        "separated": candidate and (reliable or not reliability_gate),
    }


def _torch_dtype(name: str):
    import torch

    return {
        "float32": torch.float32,
        "float64": torch.float64,
        "bfloat16": torch.bfloat16,
    }[name]


def _seed_torch(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def _level_inputs(
    graph: IndexedGraph,
    *,
    depth: int,
    config: NeuralExperimentConfig,
    device: Any,
):
    from ilg_tower.graphs import LineGraphLimits
    from ilg_tower.neural import uncolored_level_inputs

    return uncolored_level_inputs(
        graph,
        depth,
        device=device,
        dtype=_torch_dtype(config.numerics.model_dtype),
        limits=LineGraphLimits(
            max_vertices=config.tower.max_vertices,
            max_edges=config.tower.max_line_edges,
        ),
        max_pair_states=config.tower.max_tuple_states,
    )


def _cache_level_pairs(
    pairs: tuple[tuple[IndexedGraph, IndexedGraph], ...],
    *,
    depth: int,
    config: NeuralExperimentConfig,
    device: Any,
    cache: dict[tuple[str, str, int, int, tuple[tuple[int, int], ...]], Any] | None = None,
):
    started = time.perf_counter()
    cache = {} if cache is None else cache
    entries_before = len(cache)
    cache_context = (config.sha256, str(device), depth)

    def levels(graph: IndexedGraph):
        key = (*cache_context, graph.order, _edge_fingerprint(graph))
        observed = cache.get(key)
        if observed is None:
            observed = _level_inputs(
                graph,
                depth=depth,
                config=config,
                device=device,
            )
            cache[key] = observed
        return observed

    cached_pairs = tuple((levels(left), levels(right)) for left, right in pairs)
    metadata = {
        "unique_graphs_created": len(cache) - entries_before,
        "cache_entries_after": len(cache),
        "pair_count": len(pairs),
        "selected_depth": depth,
        "seconds": time.perf_counter() - started,
    }
    return cached_pairs, metadata


def _evaluate_pairs(
    model: Any,
    pairs: tuple[tuple[Any, Any], ...],
):
    import torch

    left_embeddings = []
    right_embeddings = []
    model.eval()
    with torch.no_grad():
        for left_levels, right_levels in pairs:
            left_embeddings.append(model(left_levels).detach())
            right_embeddings.append(model(right_levels).detach())
    return torch.stack(left_embeddings), torch.stack(right_embeddings)


def _train_model(
    model: Any,
    pairs: tuple[tuple[Any, Any], ...],
    *,
    config: NeuralExperimentConfig,
) -> dict[str, Any]:
    import torch
    from torch.nn import functional as functional

    loss_dtype = _torch_dtype(config.numerics.loss_dtype)
    optimizer_options = {
        "lr": config.training.learning_rate,
        "weight_decay": config.training.weight_decay,
        "betas": tuple(EXECUTOR_CONTRACT["adam_betas"]),
        "eps": EXECUTOR_CONTRACT["adam_epsilon"],
        "amsgrad": EXECUTOR_CONTRACT["adam_amsgrad"],
        "maximize": EXECUTOR_CONTRACT["adam_maximize"],
        "capturable": EXECUTOR_CONTRACT["adam_capturable"],
        "differentiable": EXECUTOR_CONTRACT["adam_differentiable"],
        "foreach": EXECUTOR_CONTRACT["adam_foreach"],
        "fused": EXECUTOR_CONTRACT["adam_fused"],
    }
    # PyTorch 2.2 expresses decoupled decay through AdamW; newer releases also
    # expose the switch on Adam itself.  Pin it whenever the installed API has
    # that switch, while preserving the declared torch>=2.2 compatibility.
    if "decoupled_weight_decay" in inspect.signature(torch.optim.Adam).parameters:
        optimizer_options["decoupled_weight_decay"] = EXECUTOR_CONTRACT[
            "adam_decoupled_weight_decay"
        ]
    optimizer = torch.optim.Adam(model.parameters(), **optimizer_options)
    history: list[float] = []
    optimizer_steps = 0
    started = time.perf_counter()
    model.train()
    for _ in range(config.training.epochs):
        epoch_loss = 0.0
        for start in range(0, len(pairs), config.training.batch_pairs):
            batch = pairs[start : start + config.training.batch_pairs]
            optimizer.zero_grad(set_to_none=EXECUTOR_CONTRACT["zero_grad_set_to_none"])
            batch_loss = 0.0
            for left_levels, right_levels in batch:
                left_output = model(left_levels).reshape(1, -1)
                right_output = model(right_levels).reshape(1, -1)
                # The configuration pins the loss dtype, while the executor
                # contract pins CPU placement so float64 works on MPS as well.
                # Preserve autograd across the device copy, then perform a
                # potentially-float64 cast only after the tensor reaches CPU.
                left_loss = left_output.to(device="cpu").to(dtype=loss_dtype)
                right_loss = right_output.to(device="cpu").to(dtype=loss_dtype)
                target = torch.tensor([-1.0], dtype=loss_dtype, device="cpu")
                loss = functional.cosine_embedding_loss(
                    left_loss,
                    right_loss,
                    target,
                    margin=EXECUTOR_CONTRACT["cosine_margin"],
                    reduction=EXECUTOR_CONTRACT["cosine_reduction"],
                )
                (loss / len(batch)).backward()
                batch_loss += float(loss.detach())
            optimizer.step()
            optimizer_steps += 1
            epoch_loss += batch_loss
        epoch_loss /= len(pairs)
        if not np.isfinite(epoch_loss):
            raise RuntimeError("neural training produced a non-finite loss")
        history.append(epoch_loss)
    model.eval()
    return {
        "epochs_run": len(history),
        "loss_history": history,
        "final_loss": history[-1] if history else None,
        "optimizer_steps": optimizer_steps,
        "seconds": time.perf_counter() - started,
    }


def run_neural_cell(
    left: IndexedGraph,
    right: IndexedGraph,
    *,
    index: int,
    seed: int,
    selected_depth: int,
    config: NeuralExperimentConfig,
    device: Any,
    dataset_sha256: str,
) -> dict[str, Any]:
    """Train and evaluate one fresh ``(pair, seed)`` exploratory BREC cell."""

    import torch

    from ilg_tower.neural import CumulativeILG3Model

    if config.model is None:
        raise ValueError("a runnable neural cell requires a model configuration")
    if config.numerics.autocast:
        raise ValueError(
            "the current config schema does not pin an autocast dtype/device policy; "
            "set numerics.autocast=false"
        )
    model_seed = stable_seed(
        PROTOCOL_SCHEMA,
        "model",
        config.sha256,
        dataset_sha256,
        index,
        seed,
    )
    _seed_torch(model_seed)
    model_config = config.model
    configured_max_depth = max(config.tower.depths)
    model = CumulativeILG3Model(
        object_dim=model_config.object_dim,
        hidden_dim=model_config.hidden_dim,
        output_dim=model_config.output_dim,
        # Keep one configured architecture across all pairs.  The model
        # zero-pads positions beyond this pair's longest feasible prefix.
        max_depth=configured_max_depth,
        refinement_layers=model_config.refinement_layers,
        backend=model_config.backend,
        relation_dim=model_config.relation_dim,
        pair_chunk_size=model_config.pair_chunk_size,
        residual=model_config.residual,
        activation_name=model_config.activation_name,
        activation_frequency=model_config.activation_frequency,
    ).to(device=device, dtype=_torch_dtype(config.numerics.model_dtype))

    main_pairs, reliability_pairs, reliability_metadata = build_relabelled_pairs(
        left,
        right,
        index=index,
        pair_count=config.dataset.main_pairs,
        num_relabels=config.training.num_relabels,
        reliability_side_seed=config.evaluation.reliability_side_seed,
        dataset_sha256=dataset_sha256,
    )
    shared_level_cache: dict[tuple[str, str, int, int, tuple[tuple[int, int], ...]], Any] = {}
    main_level_pairs, main_cache = _cache_level_pairs(
        main_pairs,
        depth=selected_depth,
        config=config,
        device=device,
        cache=shared_level_cache,
    )
    reliability_level_pairs, reliability_cache = _cache_level_pairs(
        reliability_pairs,
        depth=selected_depth,
        config=config,
        device=device,
        cache=shared_level_cache,
    )
    untrained_main_left, untrained_main_right = _evaluate_pairs(
        model,
        main_level_pairs,
    )
    untrained_reliability_left, untrained_reliability_right = _evaluate_pairs(
        model,
        reliability_level_pairs,
    )
    untrained_main_statistic = paired_hotelling_statistic(
        untrained_main_left,
        untrained_main_right,
        epsilon_matrix=config.evaluation.epsilon_matrix,
        statistic_dtype=config.numerics.statistic_dtype,
    )
    untrained_reliability_statistic = paired_hotelling_statistic(
        untrained_reliability_left,
        untrained_reliability_right,
        epsilon_matrix=config.evaluation.epsilon_matrix,
        statistic_dtype=config.numerics.statistic_dtype,
    )
    untrained_decision = rpc_decision(
        untrained_main_statistic,
        untrained_reliability_statistic,
        threshold=config.evaluation.threshold,
        epsilon_compare=config.evaluation.epsilon_compare,
        reliability_gate=config.evaluation.reliability_gate,
    )
    training = _train_model(
        model,
        main_level_pairs,
        config=config,
    )
    evaluation_started = time.perf_counter()
    main_left, main_right = _evaluate_pairs(
        model,
        main_level_pairs,
    )
    reliability_left, reliability_right = _evaluate_pairs(
        model,
        reliability_level_pairs,
    )
    main_statistic = paired_hotelling_statistic(
        main_left,
        main_right,
        epsilon_matrix=config.evaluation.epsilon_matrix,
        statistic_dtype=config.numerics.statistic_dtype,
    )
    reliability_statistic = paired_hotelling_statistic(
        reliability_left,
        reliability_right,
        epsilon_matrix=config.evaluation.epsilon_matrix,
        statistic_dtype=config.numerics.statistic_dtype,
    )
    decision = rpc_decision(
        main_statistic,
        reliability_statistic,
        threshold=config.evaluation.threshold,
        epsilon_compare=config.evaluation.epsilon_compare,
        reliability_gate=config.evaluation.reliability_gate,
    )
    result = {
        "model_seed": model_seed,
        "selected_depth": selected_depth,
        "configured_max_depth": configured_max_depth,
        "model": asdict(model_config),
        "executor_contract": EXECUTOR_CONTRACT,
        "reliability_control": reliability_metadata,
        "level_input_cache": {
            "main": main_cache,
            "reliability": reliability_cache,
            "total_unique_graphs": len(shared_level_cache),
            "total_seconds": main_cache["seconds"] + reliability_cache["seconds"],
        },
        "untrained_evaluation": {
            "main_statistic": untrained_main_statistic,
            "reliability_statistic": untrained_reliability_statistic,
            **untrained_decision,
        },
        "training": training,
        "evaluation": {
            "main_statistic": main_statistic,
            "reliability_statistic": reliability_statistic,
            **decision,
            "seconds": time.perf_counter() - evaluation_started,
        },
        "torch": {
            "version": torch.__version__,
            "device": str(device),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
    }
    del model
    return result


__all__ = [
    "EXECUTOR_CONTRACT",
    "PROTOCOL_SCHEMA",
    "build_relabelled_pairs",
    "canonical_reliability_side",
    "distinct_relabel_copies",
    "paired_hotelling_statistic",
    "permuted_graph",
    "rpc_decision",
    "run_neural_cell",
    "stable_seed",
]
