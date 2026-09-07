"""Fixed-configuration compositional-size learning pilot; not a benchmark.

Train on every rook/Shrikhande mixture with one, two, or three modules;
evaluate once on all five four-module mixtures. No test-driven tuning.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn

from experiments.neural.structural_task_probe import module_graph
from ilg_tower.graphs import index_graph
from ilg_tower.neural.quotient_endpoint import (
    EndpointQuotientGNN,
    EndpointQuotientPlan,
    build_endpoint_quotient,
)

CONFIG = {
    "hidden_dim": 16,
    "layers": 2,
    "prediction_head_hidden_dim": 32,
    "steps": 1000,
    "learning_rate": 0.001,
    "seeds": [0, 1, 2],
    "line_depths": [0, 1],
    "train_module_counts": [1, 2, 3],
    "test_module_counts": [4],
    "dtype": "float64",
    "device": "cpu",
    "threads": 1,
    "readout_normalization": "Divide summed pair representation by top carrier order squared",
    "additional_feature": "Module count s = (root order - 1)/16, divided by four",
    "target": "a/s = (number of K4 subgraphs - 32*s)/(8*s)",
    "selection": "Fixed before training; final step only; no test-guided selection or tuning",
}


def records(module_counts: list[int]) -> list[dict[str, int | float]]:
    return [
        {
            "modules": count,
            "rook_modules": rooks,
            "root_order": 16 * count + 1,
            "k4_count": 32 * count + 8 * rooks,
            "target": rooks / count,
        }
        for count in module_counts
        for rooks in range(count + 1)
    ]


def prepare(data: list[dict[str, int | float]], depth: int) -> EndpointQuotientPlan:
    graphs = []
    for row in data:
        graph = module_graph(int(row["modules"]), int(row["rook_modules"]))
        graphs.append(index_graph(graph.edges(), nodes=graph.nodes()))
    return build_endpoint_quotient(
        graphs,
        depth=depth,
        layers=CONFIG["layers"],
        max_order=256,
        max_joint_pair_states=500_000,
    )


class Predictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        hidden = CONFIG["hidden_dim"]
        self.encoder = EndpointQuotientGNN(hidden_dim=hidden, layers=CONFIG["layers"])
        self.head = nn.Sequential(
            nn.Linear(hidden + 1, CONFIG["prediction_head_hidden_dim"]),
            nn.ReLU(),
            nn.Linear(CONFIG["prediction_head_hidden_dim"], 1),
        )

    def forward(
        self, plan: EndpointQuotientPlan, data: list[dict[str, int | float]]
    ) -> torch.Tensor:
        hidden = CONFIG["hidden_dim"]
        embeddings = self.encoder(plan)
        normalized = torch.stack(
            [
                embedding[:hidden] / (order * order)
                for embedding, order in zip(embeddings, plan.orders, strict=True)
            ]
        )
        size = normalized.new_tensor([row["modules"] / 4 for row in data]).unsqueeze(1)
        return self.head(torch.cat((normalized, size), dim=1)).squeeze(1)


def plan_summary(plan: EndpointQuotientPlan) -> dict[str, object]:
    return {
        "top_orders": plan.orders,
        "class_counts": plan.class_counts,
        "token_counts": plan.token_counts,
        "preprocessing_seconds": plan.preprocessing_seconds,
        "retained_tensor_bytes": plan.retained_tensor_bytes,
    }


def main() -> None:
    torch.set_num_threads(CONFIG["threads"])
    torch.use_deterministic_algorithms(True)
    train = records(CONFIG["train_module_counts"])
    test = records(CONFIG["test_module_counts"])
    train_targets = torch.tensor([row["target"] for row in train], dtype=torch.float64)
    test_targets = torch.tensor([row["target"] for row in test], dtype=torch.float64)
    runs = []
    plans = []
    started = time.perf_counter()
    for depth in CONFIG["line_depths"]:
        train_plan = prepare(train, depth)
        test_plan = prepare(test, depth)
        plans.append(
            {
                "depth": depth,
                "train": plan_summary(train_plan),
                "test": plan_summary(test_plan),
                "namespace_policy": "Train and test plans compiled separately",
            }
        )
        print(json.dumps({"prepared_depth": depth, "plans": plans[-1]}), flush=True)
        for seed in CONFIG["seeds"]:
            torch.manual_seed(seed)
            model = Predictor().double()
            optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
            training_started = time.perf_counter()
            checkpoints = []
            for step in range(CONFIG["steps"]):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                predictions = model(train_plan, train)
                loss = torch.mean((predictions - train_targets) ** 2)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at depth {depth}, seed {seed}")
                loss.backward()
                optimizer.step()
                if step == 0 or (step + 1) % 100 == 0:
                    checkpoints.append({"step": step + 1, "train_mse": float(loss.detach())})
            model.eval()
            with torch.no_grad():
                final_train = model(train_plan, train)
                final_test = model(test_plan, test)
            run = {
                "depth": depth,
                "seed": seed,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "training_seconds": time.perf_counter() - training_started,
                "training_checkpoints": checkpoints,
                "train_mse": float(torch.mean((final_train - train_targets) ** 2)),
                "test_mse": float(torch.mean((final_test - test_targets) ** 2)),
                "test_mae": float(torch.mean(torch.abs(final_test - test_targets))),
                "train_predictions": final_train.tolist(),
                "test_predictions": final_test.tolist(),
            }
            if not torch.isfinite(final_test).all():
                raise FloatingPointError(
                    f"Nonfinite test predictions at depth {depth}, seed {seed}"
                )
            runs.append(run)
            print(
                json.dumps(
                    {
                        key: run[key]
                        for key in ("depth", "seed", "train_mse", "test_mse", "training_seconds")
                    }
                ),
                flush=True,
            )
    output = {
        "schema_version": 1,
        "status": "Completed fixed-configuration feasibility pilot; not a final benchmark",
        "config": CONFIG,
        "training_graphs": train,
        "test_graphs": test,
        "baseline": {
            "root_3wl_test_mse_lower_bound": 0.125,
            "reason": "All five test graphs are root 3-WL equivalent, with targets 0,.25,.5,.75,1",
            "best_constant_prediction": 0.5,
        },
        "structural_input_policy": (
            "Atomic equality/adjacency/nonadjacency only; refinement IDs are quotient "
            "indices, never neural input features. The optional size feature is root-order derived."
        ),
        "generalization_scope": (
            "Held-out graph order and module compositions, using two known module types. "
            "No unseen-motif claim. Nine training and five test isomorphism classes."
        ),
        "plans": plans,
        "runs": runs,
        "total_seconds": time.perf_counter() - started,
        "torch_version": torch.__version__,
    }
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
