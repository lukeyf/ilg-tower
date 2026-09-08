"""One-seed exploratory CPU diagnostic of PPGN relation states and ReLU masks.

No training or production code changes. Coarsening colors are one-sided
fingerprint metadata, not a claim of collision-free WL color identifiers.
"""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments._provenance import atomic_write_json, runtime_metadata, source_manifest
from experiments.brec.audit_cfi_cycle_wht import joint_cycle_fingerprint_round
from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from experiments.neural.train_brec import BrecTrainingConfig, make_model, stable_seed
from ilg_tower.neural.fourier_backend import build_fourier_backend, cfi_root_generators
from ilg_tower.neural.matrix_backend import build_line_backend, root_graph_digest


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[2]
    destination = Path(__file__).with_suffix(".json")
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(1)
    started = perf_counter()
    graphs = tuple(to_indexed_graph(graph) for graph in load_brec_artifact()[333])
    dense = [build_line_backend(graph, depth=3, kind="dense") for graph in graphs]
    fourier = [
        build_fourier_backend(graph, cfi_root_generators(333, side, graph), depth=3)
        for graph, side in zip(graphs, ("left", "right"), strict=True)
    ]
    config = BrecTrainingConfig(
        backbone="ppgnpp",
        hidden_dim=32,
        layers=4,
        depth=3,
        device="cpu",
        dtype="float64",
        backend="dense",
        normalization="layernorm",
    )
    seed = stable_seed("brec-model-v1", 100, 333)
    torch.manual_seed(seed)
    model = make_model(config)
    states = [backend.atomic_features(dtype=torch.float64, device="cpu") for backend in dense]
    colors = [backend.atomic.astype(np.uint32) for backend in fourier]
    traces = []
    with torch.no_grad():
        for layer_index, layer in enumerate(model.encoder.layers, 1):
            activation_samples = {}
            current = {}
            handles = []

            def hook_for(name, diagonal):
                def observe(module, args, output):
                    orbital = current["backend"].orbitals
                    source = torch.from_numpy(orbital.representative_sources.astype(np.int64))
                    target = torch.from_numpy(orbital.representative_targets.astype(np.int64))
                    values = output[source, target]
                    values = values[(source == target) == diagonal]
                    activation_samples.setdefault(name, []).append(values.cpu().numpy())

                return observe

            for role in ("left", "right", "update"):
                module = getattr(layer, role)
                for branch, diagonal in (("diagonal", True), ("off_diagonal", False)):
                    handles.append(
                        getattr(module, branch)[0].register_forward_hook(
                            hook_for(f"{role}.{branch}", diagonal)
                        )
                    )
            try:
                next_states = []
                for values, backend, compressed in zip(states, dense, fourier, strict=True):
                    current["backend"] = compressed
                    next_states.append(layer(values, backend))
                states = next_states
            finally:
                for handle in handles:
                    handle.remove()
            colors, color_count, _ = joint_cycle_fingerprint_round(
                tuple(backend.orbitals for backend in fourier),
                tuple(colors),
                carrier_orders=tuple(backend.order for backend in fourier),
                layouts=tuple(backend.layout for backend in fourier),
                plans=tuple(backend.transform_plan for backend in fourier),
            )
            representative_states = np.concatenate(
                [
                    values[
                        torch.from_numpy(backend.orbitals.representative_sources.astype(np.int64)),
                        torch.from_numpy(backend.orbitals.representative_targets.astype(np.int64)),
                    ]
                    .cpu()
                    .numpy()
                    for values, backend in zip(states, fourier, strict=True)
                ]
            )
            joint_colors = np.concatenate(colors)
            histograms = [
                np.bincount(color, weights=backend.weights, minlength=color_count).astype(np.int64)
                for color, backend in zip(colors, fourier, strict=True)
            ]
            entry = {
                "neural_layer_and_fingerprint_round": layer_index,
                "coarsening_color_count": color_count,
                "coarsening_histograms_differ": not np.array_equal(*histograms),
                "coarsening_color_sha256": [digest(color) for color in colors],
                "coarsening_histogram_sha256": [digest(histogram) for histogram in histograms],
                "activation_patterns": {},
                "approximate_state_partitions": [],
            }
            for name, pieces in activation_samples.items():
                values = np.concatenate(pieces)
                active = values > 0
                entry["activation_patterns"][name] = {
                    "distinct_relu_masks": len(np.unique(np.packbits(active, axis=1), axis=0)),
                    "always_positive_units": int(active.all(axis=0).sum()),
                    "always_nonpositive_units": int((~active).all(axis=0).sum()),
                    "switching_units": int((active.any(axis=0) & ~active.all(axis=0)).sum()),
                    "minimum_absolute_preactivation": float(np.abs(values).min()),
                }
            for tolerance in (1e-8, 1e-10, 1e-12):
                quantized = np.rint(representative_states / tolerance).astype(np.int64)
                unique, inverse = np.unique(quantized, axis=0, return_inverse=True)
                associations = np.unique(np.column_stack((inverse, joint_colors)), axis=0)
                counts = np.bincount(associations[:, 0], minlength=len(unique))
                entry["approximate_state_partitions"].append(
                    {
                        "absolute_coordinate_quantization_step": tolerance,
                        "joint_quantized_feature_vectors": len(unique),
                        "feature_bins_containing_multiple_coarsening_colors": int(
                            (counts > 1).sum()
                        ),
                        "max_coarsening_colors_per_feature_bin": int(counts.max()),
                    }
                )
            traces.append(entry)
            print(layer_index, color_count, entry["approximate_state_partitions"], flush=True)
    record = {
        "schema": "ilg-ppgn-exploratory-relation-state-diagnostic-v1",
        "status": "completed",
        "pair_index": 333,
        "config": asdict(config),
        "model_seed": seed,
        "nominal_runner_seed": 100,
        "training_steps": 0,
        "device": "cpu",
        "dtype": "float64",
        "torch_threads": torch.get_num_threads(),
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "root_digests": [root_graph_digest(graph) for graph in graphs],
        "carrier_orders": [backend.order for backend in dense],
        "trace": traces,
        "elapsed_seconds": perf_counter() - started,
        "scope": "one untrained initialization; exploratory numerical diagnosis, no score or proof",
        "color_semantics": (
            "existing legacy joint fingerprint coarsening; distinct colors certify distinct exact "
            "WL colors, while equal colors need not certify equality"
        ),
        "state_partition_limit": (
            "rounded coordinate bins diagnose near-collisions, not exact state equality; orbital "
            "representatives sample symmetry classes and inputs are unchanged atomic features"
        ),
        "relu_limit": (
            "one activation mask means that pointwise ReLU MLP is affine on these inputs only; "
            "matrix products and LayerNorm remain nonlinear"
        ),
        "runtime": runtime_metadata(),
        "torch_version": str(torch.__version__),
        "source_manifest": source_manifest(
            [
                Path(__file__),
                "experiments/neural/train_brec.py",
                "experiments/brec/common.py",
                "experiments/brec/audit_cfi_cycle_wht.py",
                "src/ilg_tower/neural/fourier_backend.py",
                "src/ilg_tower/neural/backbones.py",
                "src/ilg_tower/neural/matrix_backend.py",
                "src/ilg_tower/neural/universal_adapter.py",
                "src/ilg_tower/graphs.py",
            ],
            root=root,
        ),
    }
    atomic_write_json(destination, record)
    print(destination, flush=True)


if __name__ == "__main__":
    main()
