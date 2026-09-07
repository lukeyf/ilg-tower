"""Bounded CPU float64 execution pilot; no training-accuracy claim.

Run from the repository with PYTHONPATH=src, e.g.:
python -m experiments.neural.quotient_endpoint_pilot --output results/quotient_endpoint_pilot.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

import torch

from experiments.complexity_tradeoff.run_census import shared_wire_cfi_k4
from experiments.tower_endpoints.audit_cfi_endpoint_search import (
    rook_graph_4_4,
    shrikhande_graph,
)
from ilg_tower.graphs import index_graph
from ilg_tower.neural.quotient_endpoint import EndpointQuotientGNN, build_endpoint_quotient


def _training_step(model, plan, *, dense):
    model.zero_grad(set_to_none=True)
    outputs = model(plan, dense=dense)
    # A numerical execution workload, not a label-based learning experiment.
    loss = sum(value.square().mean() for value in outputs)
    loss.backward()
    return outputs, loss


def _time(model, plan, *, dense, repeats):
    _training_step(model, plan, dense=dense)
    timings = []
    for _ in range(repeats):
        started = perf_counter()
        _training_step(model, plan, dense=dense)
        timings.append(perf_counter() - started)
    return statistics.median(timings)


def run(*, hidden_dim: int = 8, layers: int = 3, repeats: int = 3) -> dict:
    torch.set_num_threads(1)
    seed = 20260907
    cases = [
        ("rook_shrikhande", (rook_graph_4_4(), shrikhande_graph()), (0, 1)),
        (
            "shared_wire_cfi_k4",
            (shared_wire_cfi_k4(twisted=False), shared_wire_cfi_k4(twisted=True)),
            (0, 1, 2),
        ),
    ]
    records = []
    for family, roots, depths in cases:
        graphs = tuple(index_graph(graph.edges, nodes=graph.nodes) for graph in roots)
        for depth in depths:
            torch.manual_seed(seed)
            plan = build_endpoint_quotient(graphs, depth=depth, layers=layers)
            model = EndpointQuotientGNN(hidden_dim, layers=layers).double()
            dense_outputs, dense_loss = _training_step(model, plan, dense=True)
            gradients = {
                name: parameter.grad.detach().clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            quotient_outputs, quotient_loss = _training_step(model, plan, dense=False)
            output_error = max(
                float((a - b).abs().max().detach())
                for a, b in zip(dense_outputs, quotient_outputs, strict=True)
            )
            gradient_error = max(
                float((parameter.grad - gradients[name]).abs().max())
                for name, parameter in model.named_parameters()
                if name in gradients
            )
            gradient_scale = max(float(value.abs().max()) for value in gradients.values())
            torch.testing.assert_close(quotient_loss, dense_loss, atol=1e-7, rtol=1e-9)
            for name, parameter in model.named_parameters():
                if name in gradients:
                    torch.testing.assert_close(
                        parameter.grad, gradients[name], atol=1e-6, rtol=1e-8
                    )
            dense_seconds = _time(model, plan, dense=True, repeats=repeats)
            quotient_seconds = _time(model, plan, dense=False, repeats=repeats)
            saved = dense_seconds - quotient_seconds
            records.append(
                {
                    "family": family,
                    "line_depth": depth,
                    "orders": list(plan.orders),
                    "dense_pair_states": sum(order**2 for order in plan.orders),
                    "joint_class_counts_by_round": list(plan.class_counts),
                    "weighted_token_counts_by_round": list(plan.token_counts),
                    "plan_retained_tensor_bytes": plan.retained_tensor_bytes,
                    "preprocessing_seconds": plan.preprocessing_seconds,
                    "dense_forward_backward_median_seconds": dense_seconds,
                    "quotient_forward_backward_median_seconds": quotient_seconds,
                    "execution_speedup": dense_seconds / quotient_seconds,
                    "preprocessing_break_even_steps": plan.preprocessing_seconds / saved
                    if saved > 0
                    else None,
                    "max_absolute_embedding_difference": output_error,
                    "max_absolute_parameter_gradient_difference": gradient_error,
                    "gradient_max_error_over_max_gradient": gradient_error
                    / max(gradient_scale, 1e-300),
                    "parity_passed": True,
                }
            )
    repo = Path(__file__).resolve().parents[2]
    files = [
        "src/ilg_tower/neural/quotient_endpoint.py",
        "src/ilg_tower/neural/layers.py",
        "src/ilg_tower/neural/relations.py",
        "src/ilg_tower/exact.py",
        "src/ilg_tower/graphs.py",
        "experiments/neural/quotient_endpoint_pilot.py",
        "experiments/complexity_tradeoff/run_census.py",
        "experiments/tower_endpoints/audit_cfi_endpoint_search.py",
    ]
    return {
        "schema_version": 1,
        "experiment": "endpoint-quotient-execution-pilot",
        "scope": (
            "Small uncolored graphs; numerical executor parity and training-step cost, "
            "not learned accuracy."
        ),
        "limitations": [
            "Plan construction retains quadratic color matrices and runs exact refinement.",
            "Retained tensor bytes exclude Python overhead and peak preprocessing memory.",
            "No peak training memory measurement; no end-to-end GPU claim.",
            "Structural class IDs are never learned model inputs.",
        ],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float64",
            "threads": 1,
            "machine": platform.machine(),
        },
        "config": {
            "hidden_dim": hidden_dim,
            "layers": layers,
            "repeats": repeats,
            "warmup": 1,
            "seed": seed,
            "max_order": 256,
        },
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        "source_sha256": {
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in files
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(arguments.output),
                "cases": len(result["records"]),
                "parity_passed": all(value["parity_passed"] for value in result["records"]),
            }
        )
    )


if __name__ == "__main__":
    main()
