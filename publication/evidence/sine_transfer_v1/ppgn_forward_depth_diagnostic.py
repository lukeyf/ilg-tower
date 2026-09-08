"""Exploratory CPU FP64 initialization diagnostic, not training or a BREC score.

Run from the repository with PYTHONPATH=src:. No CUDA execution is performed.
The script examines top-carrier states before the encoder's graph-level head.
"""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from experiments._provenance import atomic_write_json, runtime_metadata, source_manifest
from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from experiments.neural.train_brec import BrecTrainingConfig, make_model, stable_seed
from ilg_tower.neural.backbones import _pair_summary
from ilg_tower.neural.matrix_backend import build_line_backend, root_graph_digest


def relative_gap(left, right):
    denominator = max(float(left.norm()), float(right.norm()))
    return float((left - right).norm()) / denominator if denominator else 0.0


def main():
    root = Path(__file__).resolve().parents[2]
    destination = Path(__file__).with_suffix(".json")
    if destination.exists():
        raise FileExistsError("existing exploratory receipt is never overwritten")
    torch.set_num_threads(1)
    started = perf_counter()
    graphs = tuple(to_indexed_graph(graph) for graph in load_brec_artifact()[333])
    backends = [build_line_backend(graph, depth=3, kind="dense") for graph in graphs]
    seed = stable_seed("brec-model-v1", 100, 333)
    rows = []
    for width in (4, 32):
        for normalization in ("layernorm", "none"):
            torch.manual_seed(seed)
            config = BrecTrainingConfig(
                backbone="ppgnpp",
                hidden_dim=width,
                layers=6,
                depth=3,
                device="cpu",
                dtype="float64",
                backend="dense",
                normalization=normalization,
            )
            model = make_model(config)
            states = [
                backend.atomic_features(dtype=torch.float64, device="cpu") for backend in backends
            ]
            trace = []
            with torch.no_grad():
                for layer_index, layer in enumerate(model.encoder.layers, 1):
                    states = [
                        layer(values, backend)
                        for values, backend in zip(states, backends, strict=True)
                    ]
                    summaries = [
                        _pair_summary(values, backend)
                        for values, backend in zip(states, backends, strict=True)
                    ]
                    entry = {
                        "neural_layer": layer_index,
                        "relative_diagonal_off_diagonal_pooled_gap": relative_gap(*summaries),
                        "largest_absolute_pair_state": max(
                            float(values.abs().max()) for values in states
                        ),
                    }
                    if width == 32 and normalization == "layernorm" and layer_index in (4, 6):
                        for name, function in (("square", torch.square), ("sin", torch.sin)):
                            nonlinear = [function(values).sum((0, 1)) for values in states]
                            entry[f"exploratory_{name}_pooled_relative_gap"] = relative_gap(
                                *nonlinear
                            )
                        sorted_columns = [
                            values.reshape(-1, width).sort(dim=0).values for values in states
                        ]
                        entry["sorted_coordinate_distribution_max_absolute_gap"] = float(
                            (sorted_columns[0] - sorted_columns[1]).abs().max()
                        )
                    trace.append(entry)
            rows.append({"config": asdict(config), "trace": trace})
    record = {
        "schema": "ilg-ppgn-exploratory-forward-depth-diagnostic-v1",
        "status": "completed",
        "pair_index": 333,
        "line_depth": 3,
        "carrier_orders": [backend.order for backend in backends],
        "root_digests": [root_graph_digest(graph) for graph in graphs],
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "device": "cpu",
        "dtype": "float64",
        "torch_threads": torch.get_num_threads(),
        "model_seed": seed,
        "nominal_runner_seed": 100,
        "training_steps": 0,
        "scope": (
            "exploratory single-initialization top-carrier forward diagnostic; no trained score, "
            "exact-equality proof, general LayerNorm verdict, or model-family impossibility claim"
        ),
        "initialization": "unchanged runner FP32 initialization promoted to FP64 by make_model",
        "measurement": (
            "relative gap is L2 difference divided by maximum L2 norm of the two summaries; "
            "summaries precede the graph head; no root-adapter branch is evaluated"
        ),
        "coordinate_diagnostic_limit": (
            "separately sorted feature-coordinate distributions do not characterize the full "
            "joint distribution of pair-feature vectors"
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
                "src/ilg_tower/neural/backbones.py",
                "src/ilg_tower/neural/matrix_backend.py",
                "src/ilg_tower/neural/universal_adapter.py",
                "src/ilg_tower/graphs.py",
            ],
            root=root,
        ),
    }
    atomic_write_json(destination, record)
    print(destination)


if __name__ == "__main__":
    main()
