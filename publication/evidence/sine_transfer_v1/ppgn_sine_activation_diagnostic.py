"""One-seed CPU comparison of ReLU and the previous ILG-WL sine activation.

Run with PYTHONPATH=src:. No training or production changes.
"""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments._provenance import atomic_write_json, runtime_metadata, source_manifest
from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from experiments.neural.audit_trained_pair import AuditConfig, numerical_metrics
from experiments.neural.train_brec import BrecTrainingConfig, make_model, relabel, stable_seed
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import build_line_backend, root_graph_digest


def replace_relu(module, frequency):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.ReLU):
            setattr(module, name, Sine(frequency))
            count += 1
        else:
            count += replace_relu(child, frequency)
    return count


def weight_digest(model):
    result = sha256()
    for name, tensor in model.state_dict().items():
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def prepared(graph):
    return (
        build_line_backend(graph, depth=3, kind="dense"),
        build_line_backend(graph, depth=0, kind="dense"),
    )


def main():
    root = Path(__file__).resolve().parents[2]
    old_root = root.parent / "ilg-wl"
    destination = Path(__file__).with_suffix(".json")
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(1)
    started = perf_counter()
    graphs = tuple(to_indexed_graph(graph) for graph in load_brec_artifact()[333])
    plans = [prepared(graph) for graph in graphs]
    model_seed = stable_seed("brec-model-v1", 100, 333)
    rows = []
    with torch.no_grad():
        for width in (4, 32):
            config = BrecTrainingConfig(
                backbone="ppgnpp",
                hidden_dim=width,
                layers=4,
                depth=3,
                device="cpu",
                dtype="float64",
                backend="dense",
                normalization="layernorm",
            )
            torch.manual_seed(model_seed)
            original = make_model(config).eval()
            alternatives = [("relu", None, original, 0)]
            for frequency in (1.0, 5.0):
                alternative = deepcopy(original)
                replaced = replace_relu(alternative, frequency)
                assert weight_digest(original) == weight_digest(alternative)
                alternatives.append(("sine", frequency, alternative, replaced))
            for name, frequency, model, replaced in alternatives:
                outputs = [model(graph, *plan) for graph, plan in zip(graphs, plans, strict=True)]
                metrics = numerical_metrics(
                    outputs[0].unsqueeze(0),
                    outputs[1].unsqueeze(0),
                    config=AuditConfig(),
                    below_exact_minimum=False,
                )
                row = {
                    "config": asdict(config),
                    "activation": name,
                    "activation_frequency": frequency,
                    "activation_modules_replaced": replaced if name == "sine" else 0,
                    "state_dict_sha256": weight_digest(model),
                    "initial_graph_outputs": [output.tolist() for output in outputs],
                    "initial_relative_graph_gap": metrics["relative_cross_graph_mean_gap"],
                    "fresh_permutation_audit": None,
                }
                if metrics["large_cross_graph_gap"]:
                    rng = np.random.default_rng(20260908)
                    cohorts = []
                    for graph in graphs:
                        samples = []
                        for _ in range(4):
                            moved = relabel(graph, rng.permutation(graph.order))
                            samples.append(model(moved, *prepared(moved)))
                        cohorts.append(torch.stack(samples))
                    row["fresh_permutation_audit"] = numerical_metrics(
                        *cohorts, config=AuditConfig(), below_exact_minimum=False
                    )
                    row["fresh_permutation_audit"].update(
                        permutations_per_graph=4,
                        seed=20260908,
                        scope="numerical initialization diagnostic, not BREC RPC or trained score",
                    )
                rows.append(row)
                print(
                    width,
                    name,
                    frequency,
                    row["initial_relative_graph_gap"],
                    row["fresh_permutation_audit"],
                    flush=True,
                )
    atomic_write_json(
        destination,
        {
            "schema": "ilg-ppgn-exploratory-sine-activation-diagnostic-v1",
            "status": "completed",
            "pair_index": 333,
            "line_depth": 3,
            "root_digests": [root_graph_digest(graph) for graph in graphs],
            "carrier_orders": [plan[0].order for plan in plans],
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "device": "cpu",
            "dtype": "float64",
            "torch_threads": torch.get_num_threads(),
            "model_seed": model_seed,
            "nominal_runner_seed": 100,
            "training_steps": 0,
            "parameter_control": "identical state dictionaries within each ReLU/sine width pair",
            "activation_scope": (
                "all encoder pointwise MLPs and graph-head MLP; LayerNorm unchanged"
            ),
            "activation_implementation": (
                "current Sine module evaluates the same sin(frequency*x) equation as the old "
                "SineActivation; frequency5 matches the inspected previous BREC profile"
            ),
            "initialization": (
                "runner FP32 initialization promoted to FP64; no sine-specific initialization"
            ),
            "scope": (
                "one-seed untrained PPGN++ activation diagnostic; "
                "neither previous ILG-3 reproduction "
                "nor a trained BREC score or architecture-family guarantee"
            ),
            "audit_policy": (
                "four fresh permutations per graph only when initial normalized gap exceeds1e-8; "
                "permutation-stability threshold1e-10"
            ),
            "rows": rows,
            "elapsed_seconds": perf_counter() - started,
            "runtime": runtime_metadata(),
            "torch_version": str(torch.__version__),
            "source_manifest": source_manifest(
                [
                    Path(__file__),
                    "experiments/neural/train_brec.py",
                    "experiments/brec/common.py",
                    "experiments/neural/audit_trained_pair.py",
                    "src/ilg_tower/neural/backbones.py",
                    "src/ilg_tower/neural/layers.py",
                    "src/ilg_tower/neural/matrix_backend.py",
                    "src/ilg_tower/neural/universal_adapter.py",
                    "src/ilg_tower/graphs.py",
                ],
                root=root,
            ),
            "previous_work_activation_sources": source_manifest(
                [
                    "ilg_wl/models/layers.py",
                    "ilg_wl/models/classifiers.py",
                    "experiments/neural_expressivity/brec_profiles.py",
                ],
                root=old_root,
            ),
        },
    )
    print(destination, flush=True)


if __name__ == "__main__":
    main()
