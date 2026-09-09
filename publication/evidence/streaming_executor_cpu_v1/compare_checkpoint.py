"""Same-weight canonical/streamed FP64 BREC inference, without retraining.

Run from the repository root with PYTHONPATH=src:. Uses the standard fitter's
32-permutation main and independent reliability cohorts and its exact Fourier
plans. Saved legacy checkpoints require explicit restoration of sin(5x).
"""

from __future__ import annotations

import argparse
import json
import signal
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments._provenance import atomic_write_json, content_sha256, source_manifest
from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from experiments.neural import train_brec as training
from experiments.neural.audit_trained_pair import AuditConfig, numerical_metrics
from experiments.neural.brec_rpc import evaluate_rpc
from ilg_tower.neural.fourier_backend import cfi_root_generators
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import MatrixBackendLimits
from ilg_tower.neural.streaming_executor import StreamingEncoder

ROOT = Path(__file__).resolve().parents[3]
SOURCES = (
    str(Path(__file__).relative_to(ROOT)),
    "experiments/neural/train_brec.py",
    "experiments/neural/brec_rpc.py",
    "experiments/neural/audit_trained_pair.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_cfi_cycle_wht.py",
    "experiments/brec/audit_cfi_backbones.py",
    "src/ilg_tower/neural/backbones.py",
    "src/ilg_tower/neural/layers.py",
    "src/ilg_tower/neural/fourier_backend.py",
    "src/ilg_tower/neural/matrix_backend.py",
    "src/ilg_tower/neural/universal_adapter.py",
    "src/ilg_tower/neural/streaming_executor.py",
    "src/ilg_tower/neural/streaming_ops.py",
)
LOADED_SOURCES = source_manifest(SOURCES, root=ROOT)


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def parameter_digest(state):
    """Ignore checkpoint metadata; hash exact FP64 values and original names."""
    digest = sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().double().numpy().astype("<f8").tobytes())
    return digest.hexdigest()


def compare(checkpoint, *, cache_dir, timeout_seconds):
    started = perf_counter()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    loaded_file_sha256 = file_digest(checkpoint)
    if saved.get("activation") != {"name": "sine", "frequency": 5.0, "scope": "all MLPs"}:
        raise ValueError("checkpoint must explicitly attest all-MLP sine5 activation")
    actual_config = {
        **saved["config"],
        "device": "cpu",
        "dtype": "float64",
        "backend": "fourier",
        "execution": "canonical",
        "activation_name": "sine",
        "activation_frequency": 5.0,
        "checkpoint_layers": False,
        "relabelings": 32,
    }
    config = training.BrecTrainingConfig(**actual_config)
    if saved["pair_index"] != 333 or config.hidden_dim != 16 or config.depth not in (2, 3):
        raise ValueError("this bounded verification covers pair333, h16, r2/r3")
    if any(value.dtype != torch.float64 for value in saved["state_dict"].values()):
        raise ValueError("checkpoint must already contain FP64 learned parameters")
    canonical = training.make_model(config)
    canonical.load_state_dict(saved["state_dict"], strict=True)
    streamed = deepcopy(canonical)
    streamed.encoder = StreamingEncoder(
        streamed.encoder,
        row_chunk_size=config.streaming_row_chunk_size,
        channel_chunk_size=config.streaming_channel_chunk_size,
    )
    canonical.eval()
    streamed.eval()
    state_digest = parameter_digest(saved["state_dict"])
    assert parameter_digest(canonical.state_dict()) == state_digest
    for first, second in zip(canonical.parameters(), streamed.parameters(), strict=True):
        assert torch.equal(first, second)
    sine_modules = sum(isinstance(module, Sine) for module in canonical.modules())
    assert sine_modules == 6 * config.layers + 1
    graphs = tuple(to_indexed_graph(graph) for graph in load_brec_artifact()[333])
    cohorts = training.make_cohorts(*graphs, pair_index=333, config=config)
    store = training._PlanStore(config, MatrixBackendLimits(), cache_dir)
    actions = tuple(
        cfi_root_generators(333, side, graph)
        for side, graph in zip(("left", "right"), graphs, strict=True)
    )
    for name, collection in cohorts["graphs"].items():
        side = (
            cohorts["reliability_source_side"]
            if name.startswith("reliability")
            else int(name == "main_right")
        )
        for graph, permutation in zip(collection, cohorts["permutations"][name], strict=True):
            store.register_generators(
                graph, training.conjugate_generators(actions[side], permutation)
            )
    predictions = {"canonical": {}, "streaming": {}}
    timings = {"canonical": 0.0, "streaming": 0.0}
    with torch.no_grad():
        for name, collection in cohorts["graphs"].items():
            values = {"canonical": [], "streaming": []}
            for graph in collection:
                # Reuse the same exact graph plan for the paired executions.
                top, root = store.branches(graph)
                for label, model in (("canonical", canonical), ("streaming", streamed)):
                    start = perf_counter()
                    values[label].append(model(graph, top, root).detach().cpu())
                    timings[label] += perf_counter() - start
                del top, root
            for label in values:
                predictions[label][name] = torch.stack(values[label])
            print(
                json.dumps(
                    {
                        "event": "cohort_completed",
                        "depth": config.depth,
                        "cohort": name,
                        "elapsed_seconds": perf_counter() - started,
                        "inference_seconds": timings,
                    }
                ),
                flush=True,
            )
    results = {}
    diagnostic_config = AuditConfig(permutations=32)
    for label, values in predictions.items():
        results[label] = {
            **evaluate_rpc(**values, ridge=config.diagnostic_ridge),
            "main_numerical_diagnostic": numerical_metrics(
                values["main_left"],
                values["main_right"],
                config=diagnostic_config,
                below_exact_minimum=config.depth < 3,
            ),
            "reliability_numerical_diagnostic": numerical_metrics(
                values["reliability_left"],
                values["reliability_right"],
                config=diagnostic_config,
                below_exact_minimum=True,
            ),
            "embeddings": {name: value.tolist() for name, value in values.items()},
        }
    changes = {}
    for name in cohorts["graphs"]:
        first, second = predictions["canonical"][name], predictions["streaming"][name]
        scale = max(float(first.norm(dim=1).max()), float(second.norm(dim=1).max()))
        changes[name] = {
            "max_absolute_coordinate_difference": float((first - second).abs().max()),
            "max_sample_relative_l2_difference": float((first - second).norm(dim=1).max()) / scale,
            "reference_max_sample_l2": scale,
        }
    final = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if parameter_digest(final["state_dict"]) != state_digest:
        raise ValueError("checkpoint learned values changed during inference")
    record = {
        "schema": "ilg-streaming-fixed-checkpoint-rpc-v1",
        "status": "completed",
        "scope": "same fixed weights and cohorts; no retraining and no aggregate BREC score",
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_file_sha256_at_load": loaded_file_sha256,
        "checkpoint_file_sha256_at_end": file_digest(checkpoint),
        "checkpoint_parameter_value_sha256": state_digest,
        "checkpoint_original_config": saved["config"],
        "evaluated_canonical_configuration": asdict(config),
        "activation_restoration": (
            "legacy config omits sine; explicit checkpoint activation restored"
        ),
        "sine_module_count": sine_modules,
        "pair_index": 333,
        "exact_minimum_depth": 3,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "cohorts": cohorts["receipt"],
        "reliability_source_side": cohorts["reliability_source_side"],
        "generator_sha256": [
            sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest() for a in actions
        ],
        "source_manifest_at_load": LOADED_SOURCES,
        "source_manifest_at_end": source_manifest(SOURCES, root=ROOT),
        "inference_seconds": timings,
        "plan_access_seconds": store.access_seconds,
        "plan_calls": store.calls,
        "plan_cache_hits": store.disk_hits,
        "elapsed_seconds": perf_counter() - started,
        "timeout_seconds": timeout_seconds,
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "results": results,
        "canonical_vs_streaming": changes,
    }
    record["content_sha256"] = content_sha256(record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/local-precision-grid")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.timeout_seconds <= 600:
        parser.error("checkpoint timeout must be 1..600 seconds")
    torch.set_num_threads(args.threads)

    def timeout(signum, frame):
        raise TimeoutError("fixed-checkpoint inference exceeded the declared timeout")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        for checkpoint in args.checkpoints:
            output = args.output_dir / f"{checkpoint.stem}-executor-comparison.json"
            if output.exists():
                raise FileExistsError(output)
            signal.alarm(args.timeout_seconds)
            try:
                record = compare(
                    checkpoint.resolve(),
                    cache_dir=args.cache_dir,
                    timeout_seconds=args.timeout_seconds,
                )
            except Exception as error:
                record = {
                    "schema": "ilg-streaming-fixed-checkpoint-rpc-v1",
                    "status": "failed",
                    "checkpoint": str(checkpoint),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "source_manifest_at_load": LOADED_SOURCES,
                }
                record["content_sha256"] = content_sha256(record)
            finally:
                signal.alarm(0)
            atomic_write_json(output, record)
            print(
                json.dumps(
                    {
                        "event": "checkpoint_completed",
                        "receipt": str(output),
                        "status": record["status"],
                    }
                ),
                flush=True,
            )
    finally:
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    main()
