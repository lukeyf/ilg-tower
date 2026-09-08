"""Replay retained weights in float64 on fresh dense, relabelled graph inputs.

This is a numerical diagnostic, not a BREC score or a formal expressivity
certificate. Every requested checkpoint is audited without selecting on its
training outcome. Resource refusals remain explicit and produce no verdict.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    source_manifest,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    load_brec_artifact,
    to_indexed_graph,
)
from experiments.neural.train_brec import BrecTrainingConfig, make_model, relabel, stable_seed
from ilg_tower.graphs import GraphResourceError, LineGraphLimits, line_graph_once
from ilg_tower.neural.matrix_backend import (
    MatrixBackendLimits,
    build_line_backend,
    root_graph_digest,
)

ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURE_SOURCES = (
    "src/ilg_tower/neural/backbones.py",
    "src/ilg_tower/neural/universal_adapter.py",
)


@dataclass(frozen=True)
class AuditConfig:
    permutations: int = 4
    seed: int = 20260908
    relative_gap_threshold: float = 1e-8
    relabeling_tolerance: float = 1e-10
    max_dense_order: int = 4096
    max_memory_bytes: int = 2_000_000_000

    def __post_init__(self):
        for name in ("permutations", "max_dense_order", "max_memory_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.permutations < 2 or self.max_dense_order > 4096:
            raise ValueError("need >= 2 permutations and a dense order cap <= 4096")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.relative_gap_threshold != 1e-8 or self.relabeling_tolerance != 1e-10:
            raise ValueError("audit thresholds are predeclared: 1e-8 and 1e-10")


def _read_receipt(path):
    record = json.loads(Path(path).read_text())
    if record.get("content_sha256") != content_sha256(record):
        raise ValueError(f"content hash mismatch: {Path(path).name}")
    if record.get("dataset_sha256") != BREC_ARTIFACT_SHA256:
        raise ValueError("receipt is not bound to the pinned BREC dataset")
    return record


def _check_manifest(manifest):
    files = manifest.get("files", {})
    if not files or manifest.get("sha256") != canonical_sha256(files):
        raise ValueError("source manifest digest mismatch")
    return files


def numerical_metrics(left, right, *, config: AuditConfig, below_exact_minimum: bool):
    """Common scale is the maximum sample L2 norm of the full adapter output.

    First divide by the largest absolute coordinate to avoid overflowing a
    norm or mean. An identically zero cohort has zero gaps and variation.
    """
    samples = torch.stack([torch.as_tensor(left), torch.as_tensor(right)]).double()
    if samples.ndim != 3 or not torch.isfinite(samples).all():
        raise FloatingPointError("audit requires finite [2, permutations, channels] outputs")
    magnitude = samples.abs().max()
    scaled = samples / magnitude if magnitude > 0 else samples
    scale = torch.linalg.vector_norm(scaled, dim=-1).max()
    normalized = scaled / scale if scale > 0 else scaled
    means = normalized.mean(dim=1)
    gap = float(torch.linalg.vector_norm(means[0] - means[1]))
    variation = torch.linalg.vector_norm(normalized - means[:, None, :], dim=-1)
    within = [float(value) for value in variation.max(dim=1).values]
    large_gap = gap > config.relative_gap_threshold
    return {
        "relative_cross_graph_mean_gap": gap,
        "relative_within_graph_max_variation": within,
        "relative_max_permutation_variation": max(within),
        "normalization": "maximum L2 norm over all full adapter-output samples",
        "output_max_absolute_coordinate": float(magnitude),
        "all_outputs_zero": bool(magnitude == 0),
        "large_cross_graph_gap": large_gap,
        "permutation_stable_at_declared_tolerance": max(within) <= config.relabeling_tolerance,
        "below_exact_minimum": below_exact_minimum,
        "numerical_false_positive_alarm": below_exact_minimum and large_gap,
    }


def _carrier_orders(graph, depth, limits):
    """Bound prefix endpoint construction before allocating any dense matrix."""
    if graph.order > limits.max_vertices or graph.edge_count > limits.max_edges:
        raise GraphResourceError("root exceeds the bounded dense audit construction limits")
    current = graph
    for _ in range(1, depth):
        current = line_graph_once(current, limits=limits)
    final_order = current.edge_count if depth else current.order
    if final_order > limits.max_vertices:
        raise GraphResourceError("final carrier exceeds the dense audit order cap")
    if depth and sum(int(d) * (int(d) - 1) // 2 for d in current.degrees) > limits.max_edges:
        raise GraphResourceError("final carrier exceeds the audit edge construction limit")
    return final_order


def audit_trained_pair(
    result_path,
    *,
    checkpoint_path=None,
    artifact_path=BREC_DEFAULT_PATH,
    ledger_path=ROOT / "results/brec_min_depth_ledger.json",
    config: AuditConfig | None = None,
):
    """Validate retained identities, then replay the same weights without fitting."""
    config = config or AuditConfig()
    result_path = Path(result_path)
    training = _read_receipt(result_path)
    if training.get("schema") != "ilg-tower-brec-matrix-training-v1":
        raise ValueError("unsupported training receipt schema")
    if training.get("status") != "completed":
        raise ValueError("a retained completed cell and its trained checkpoint are required")
    saved_config = BrecTrainingConfig(**training["config"])
    architecture_sources = (
        ARCHITECTURE_SOURCES
        + (("src/ilg_tower/neural/cosparsify.py",) if saved_config.backbone == "cospppgnpp" else ())
        + (
            ("src/ilg_tower/neural/joint_ilg3.py", "src/ilg_tower/neural/layers.py")
            if saved_config.backbone == "jointilg3"
            else ()
        )
    )
    pair_index = training["pair_index"]
    if type(pair_index) is not int or pair_index not in range(400):
        raise ValueError("pair index must be a main BREC row 0..399")
    training_sources = _check_manifest(training["source_manifest"])
    bound = training["model_checkpoint"]
    checkpoint_path = Path(checkpoint_path or result_path.parent / bound["filename"])
    if file_sha256(checkpoint_path) != bound["sha256"]:
        raise ValueError("checkpoint SHA mismatch")
    ledger = _read_receipt(ledger_path)
    entries = [entry for entry in ledger["pairs"] if entry["index"] == pair_index]
    if len(entries) != 1:
        raise ValueError("exact-depth ledger must contain exactly one matching pair")
    entry = entries[0]
    minimum = entry.get("minimum_depth") if entry.get("status") == "exact_minimum" else None
    if minimum is not None and (type(minimum) is not int or minimum < 0):
        raise ValueError("invalid ledger exact minimum")
    dataset = load_brec_artifact(artifact_path)
    graphs = [to_indexed_graph(graph) for graph in dataset[pair_index]]
    if [graph.order for graph in graphs] != training["root_orders"] or [
        root_graph_digest(graph) for graph in graphs
    ] != training["root_digests"]:
        raise ValueError("root order or graph digest mismatch against pinned dataset")
    record = {
        "schema": "ilg-tower-trained-pair-numerical-audit-v1",
        "status": "running",
        "pair_index": pair_index,
        "depth": saved_config.depth,
        "training_config": training["config"],
        "audit_config": asdict(config),
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "training_result_content_sha256": training["content_sha256"],
        "checkpoint_sha256": bound["sha256"],
        "ledger_content_sha256": ledger["content_sha256"],
        "root_orders": training["root_orders"],
        "root_digests": training["root_digests"],
        "exact_minimum_depth": minimum,
        "execution": {"device": "cpu", "dtype": "float64", "backend": "dense"},
        "scope": "numerical diagnostic only; neither a BREC score nor a formal proof",
        "selection": "requested retained checkpoint; no filtering on training scores",
        "source_manifest": source_manifest(
            [
                Path(__file__),
                "experiments/neural/train_brec.py",
                *architecture_sources,
                "src/ilg_tower/neural/matrix_backend.py",
                "src/ilg_tower/neural/line_adapter.py",
                "src/ilg_tower/neural/relations.py",
                "src/ilg_tower/graphs.py",
                "experiments/brec/common.py",
                "experiments/_provenance.py",
            ],
            root=ROOT,
        ),
        "torch_version": str(torch.__version__),
    }
    try:
        # Check before loading tensors, constructing a model, or dense pair matrices.
        if 4 * checkpoint_path.stat().st_size > config.max_memory_bytes:
            raise GraphResourceError("checkpoint copies exceed the audit memory guard")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("schema") != "ilg-tower-brec-trained-state-v1":
            raise ValueError("unsupported checkpoint schema")
        for key in ("pair_index", "config", "root_digests"):
            if checkpoint.get(key) != training[key]:
                raise ValueError(f"checkpoint {key} does not match retained result")
        expected_seed = stable_seed("brec-model-v1", saved_config.seed, pair_index)
        if checkpoint.get("model_seed") != expected_seed:
            raise ValueError("checkpoint model seed mismatch")
        checkpoint_sources = _check_manifest(checkpoint["source_manifest"])
        for path, digest in checkpoint_sources.items():
            if training_sources.get(path) != digest:
                raise ValueError("checkpoint and training source manifests disagree")
        # The factory lives in the runner and can change readout/construction choices.
        for path in (*architecture_sources, "experiments/neural/train_brec.py"):
            if checkpoint_sources.get(path) != file_sha256(ROOT / path):
                raise ValueError(f"current architecture differs from checkpoint: {path}")
        state = checkpoint["state_dict"]
        if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
            raise ValueError("checkpoint must contain tensor state values")
        parameter_bytes = sum(value.numel() * 8 for value in state.values())
        limits = MatrixBackendLimits(
            preferred_device_bytes=config.max_memory_bytes,
            hard_device_bytes=config.max_memory_bytes,
            max_cpu_plan_bytes=config.max_memory_bytes,
            max_dense_order=config.max_dense_order,
            max_tower_vertices=config.max_dense_order,
            max_tower_edges=max(1, min(2_000_000, config.max_memory_bytes // 128)),
        )
        graph_limits = LineGraphLimits(limits.max_tower_vertices, limits.max_tower_edges)
        orders = [_carrier_orders(graph, saved_config.depth, graph_limits) for graph in graphs]
        branch_orders = [
            [order]
            + ([graph.order] if saved_config.adapter == "general" and saved_config.depth else [])
            for graph, order in zip(graphs, orders, strict=True)
        ]
        width = max(3, saved_config.hidden_dim, saved_config.output_dim)
        # Sequential no-grad graphs; reserve every layer's pair states anyway.
        estimates = [
            4 * parameter_bytes
            + 8 * sum(n * n for n in branches) * (32 * width * (saved_config.layers + 1) + 8)
            for branches in branch_orders
        ]
        record.update(
            carrier_orders=orders,
            guarded_memory_estimate_bytes=max(estimates),
            memory_guard_scope="conservative tensor/preparation estimate, not measured allocation",
        )
        if max(estimates) > config.max_memory_bytes:
            raise GraphResourceError("dense float64 replay exceeds the audit memory guard")
        replay_config = replace(
            saved_config, device="meta", dtype="float64", backend="dense", checkpoint_layers=False
        )
        model = make_model(replay_config)
        model.load_state_dict(
            {
                key: value.double() if value.is_floating_point() else value
                for key, value in state.items()
            },
            strict=True,
            assign=True,
        )
        model.eval()
        outputs, permutations = [], []
        with torch.no_grad():
            for side, graph in enumerate(graphs):
                seed = stable_seed("ilg-trained-audit-v1", config.seed, pair_index, side)
                rng = np.random.default_rng(seed)
                cohort, receipts = [], []
                for _ in range(config.permutations):
                    permutation = rng.permutation(graph.order)
                    moved = relabel(graph, permutation)
                    top = build_line_backend(moved, depth=saved_config.depth, limits=limits)
                    root = (
                        build_line_backend(moved, depth=0, limits=limits)
                        if saved_config.adapter == "general" and saved_config.depth
                        else None
                    )
                    cohort.append(model(moved, top, root).detach().cpu())
                    receipts.append(permutation.tolist())
                    del top, root
                outputs.append(torch.stack(cohort))
                permutations.append(
                    {"stream_seed": seed, "permutations_sha256": canonical_sha256(receipts)}
                )
        record.update(
            numerical_metrics(
                *outputs,
                config=config,
                below_exact_minimum=minimum is not None and saved_config.depth < minimum,
            )
        )
        record.update(
            status="completed",
            permutations=permutations,
            embeddings=[value.tolist() for value in outputs],
            trained_weights_reused=True,
            retraining_steps=0,
        )
    except (GraphResourceError, MemoryError) as error:
        record.update(status="resource_limited", error=str(error))
    except FloatingPointError as error:
        record.update(status="nonfinite_output", error=str(error))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--artifact", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--ledger", type=Path, default=ROOT / "results/brec_min_depth_ledger.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--max-dense-order", type=int, default=4096)
    parser.add_argument("--max-memory-bytes", type=int, default=2_000_000_000)
    args = parser.parse_args(argv)
    record = audit_trained_pair(
        args.result,
        checkpoint_path=args.checkpoint,
        artifact_path=args.artifact,
        ledger_path=args.ledger,
        config=AuditConfig(
            permutations=args.permutations,
            seed=args.seed,
            max_dense_order=args.max_dense_order,
            max_memory_bytes=args.max_memory_bytes,
        ),
    )
    atomic_write_json(args.output, record)
    print(
        json.dumps(
            {
                key: record[key]
                for key in (
                    "status",
                    "pair_index",
                    "depth",
                    "relative_cross_graph_mean_gap",
                    "relative_max_permutation_variation",
                    "numerical_false_positive_alarm",
                )
                if key in record
            },
            sort_keys=True,
        )
    )
    return record


if __name__ == "__main__":
    main()
