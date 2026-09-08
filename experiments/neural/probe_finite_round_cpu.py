"""Prepare exact regular r3 prefixes and execute only the first neural layer.

This deliberately produces no BREC score or complete-model feasibility claim.
The five-layer models retain their usual width and parameters; later layers
are not executed because their implicit transition plans are not available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    load_brec_artifact,
    to_indexed_graph,
)
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.finite_round_executor import (
    g2_class_layer,
    joint_class_layer,
    ppgn_class_layer,
)
from ilg_tower.neural.finite_round_plan import plan_from_regular_r3_prefix
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.regular_line_prefix import compile_regular_r3_prefix


def first_layers(plan, width, *, chunk=8, sine_backbones=False):
    def replace_relu(module):
        for name, child in module.named_children():
            if isinstance(child, torch.nn.ReLU):
                setattr(module, name, Sine(5))
            else:
                replace_relu(child)

    rows = []
    before, after = plan.partitions
    for kind, constructor in (
        ("ppgnpp", PPGNPlusPlusEncoder),
        ("g2n2", G2N2Encoder),
        ("jointilg3_sine5", JointILG3Encoder),
    ):
        torch.manual_seed(901)
        kwargs = (
            {"activation_name": "sine", "activation_frequency": 5}
            if kind.startswith("joint")
            else {}
        )
        encoder = constructor(
            hidden_dim=width,
            output_dim=16,
            layers=5,
            normalization="layernorm",
            **kwargs,
        ).double()
        if sine_backbones:
            replace_relu(encoder)
        operation = dict(
            layer=encoder.layers[0],
            before=before,
            after=after,
            transition=plan.transitions[0],
            chunk=chunk,
        )
        start = perf_counter()
        if kind == "jointilg3_sine5":
            initial = encoder.pair_initialization(
                torch.cat(
                    (
                        torch.ones(before.class_count, 2, dtype=torch.float64),
                        encoder.initial_relation_embedding(before.atomic),
                    ),
                    -1,
                )
            )
            states = joint_class_layer(
                initial,
                **operation,
                norm=encoder.norms[0],
                order=plan.order,
                mode="sine_products",
            )
            outputs = (states,)
        else:
            initial = F.one_hot(before.atomic, 3).double()
            if kind == "ppgnpp":
                outputs = (ppgn_class_layer(initial, **operation),)
            else:
                outputs = g2_class_layer(
                    initial[:, :2],
                    torch.ones(before.node_count, 1, dtype=torch.float64),
                    **operation,
                )
        forward = perf_counter() - start
        if not all(bool(torch.isfinite(value).all()) for value in outputs):
            raise FloatingPointError("the first-layer probe produced nonfinite states")
        start = perf_counter()
        # A deterministic first-layer cotangent exercises the VJP. It is not
        # the graph head, contrastive loss, optimizer step or BREC statistic.
        loss = sum((value * torch.linspace(0.5, 1.5, value.shape[-1])).sum() for value in outputs)
        loss.backward()
        gradients = [p.grad for p in encoder.parameters() if p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(value).all()) for value in gradients):
            raise FloatingPointError(
                "the first-layer probe did not produce finite active gradients"
            )
        rows.append(
            {
                "backbone": kind,
                "configured_model_layers": 5,
                "executed_interaction_layers": 1,
                "width": width,
                "dtype": "float64",
                "activation": "sine5" if sine_backbones or kind.startswith("joint") else "relu",
                "normalization": "layernorm",
                "output_shapes": [list(value.shape) for value in outputs],
                "first_layer_output_tensor_bytes": sum(
                    value.numel() * value.element_size() for value in outputs
                ),
                "finite_outputs": all(bool(torch.isfinite(value).all()) for value in outputs),
                "finite_active_gradients": all(
                    bool(torch.isfinite(value).all()) for value in gradients
                ),
                "parameters_receiving_first_layer_gradients": len(gradients),
                "forward_seconds": forward,
                "backward_seconds": perf_counter() - start,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="146,360,363")
    parser.add_argument("--all-regular", action="store_true")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--sine-backbones", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/finite_round_cpu/prefix.json"))
    args = parser.parse_args()
    if args.width < 1:
        parser.error("width must be positive")
    selected = (
        list(range(400)) if args.all_regular else [int(value) for value in args.pairs.split(",")]
    )
    if any(index < 0 or index >= 400 for index in selected):
        parser.error("pair index must lie in [0,400)")
    project_root = Path(__file__).resolve().parents[2]
    paths = [
        "experiments/neural/probe_finite_round_cpu.py",
        "experiments/brec/common.py",
        "src/ilg_tower/neural/regular_line_prefix.py",
        "src/ilg_tower/neural/finite_round_plan.py",
        "src/ilg_tower/neural/finite_round_executor.py",
        "src/ilg_tower/neural/finite_line_backend.py",
        "src/ilg_tower/neural/backbones.py",
        "src/ilg_tower/neural/joint_ilg3.py",
        "src/ilg_tower/neural/layers.py",
        "src/ilg_tower/graphs.py",
    ]

    def source_hashes():
        return {
            path: hashlib.sha256((project_root / path).read_bytes()).hexdigest() for path in paths
        }

    source_before = source_hashes()
    torch.set_num_threads(1)
    dataset = load_brec_artifact()
    rss_scale = 1 if platform.system() == "Darwin" else 1024
    initial_process_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale
    records = []
    for index in selected:
        for side, graph in enumerate(dataset[index]):
            root = to_indexed_graph(graph)
            if root.order and len(set(root.degrees.tolist())) != 1:
                records.append(
                    {"pair": index, "side": side, "status": "irregular_root_not_supported"}
                )
                continue
            prefix = compile_regular_r3_prefix(root)
            plan = plan_from_regular_r3_prefix(prefix)
            record = {
                "pair": index,
                "side": side,
                "status": "first_round_compiled",
                "prefix": prefix.to_dict(),
                "runtime_plan_bytes": plan.runtime_tensor_bytes,
                "neural_first_layer": (
                    first_layers(plan, args.width, sine_backbones=args.sine_backbones)
                    if plan.order
                    else []
                ),
            }
            records.append(record)
    if source_before != source_hashes():
        raise RuntimeError("source files changed during the probe; refusing an ambiguous receipt")
    result = {
        "schema": "ilg-tower-regular-r3-first-layer-cpu-v1",
        "scope": (
            "First interaction layer only; no full model, optimizer, GPU or BREC separation result"
        ),
        "brec_sha256": BREC_ARTIFACT_SHA256,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "configuration": {
            "pairs": selected,
            "width": args.width,
            "parameter_seed": 901,
            "cpu_threads": 1,
            "token_chunk_size": 8,
            "sine_backbones": args.sine_backbones,
        },
        "process_memory": {
            "peak_rss_before_census_bytes": initial_process_peak,
            "peak_rss_through_census_bytes": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale
            ),
            "scope": "Process lifetime high-water marks including Torch, dataset and all records",
        },
        "source_sha256": source_before,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    compiled = [row for row in records if row["status"] == "first_round_compiled"]
    print(
        json.dumps(
            {
                "graph_sides_examined": len(records),
                "first_round_compiled": len(compiled),
                "unsupported_irregular_sides": len(records) - len(compiled),
                "maximum_carrier_order": max(
                    (row["prefix"]["order"] for row in compiled), default=0
                ),
                "maximum_runtime_plan_bytes": max(
                    (row["runtime_plan_bytes"] for row in compiled), default=0
                ),
                "scope": result["scope"],
            }
        )
    )


if __name__ == "__main__":
    main()
