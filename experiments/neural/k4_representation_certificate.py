"""Hand-constructed K4 counter in the existing one-layer endpoint pair GNN.

This is a deterministic representability calibration, not learned performance.
For disjoint root edges e,f, (A_L**2)[e,f] counts their four possible cross
edges. It equals four exactly when their endpoints induce a K4. Each K4 has
six ordered disjoint-edge pairs. Thus the nonadjacent pair indicator
ReLU((A_L**2)[e,f] - 3), summed and divided by six, counts root K4 subgraphs.

The existing bilinear layer realizes this with width four, one layer, and the
explicit bounded-order mask ReLU(c + M*nonadjacent - (M+3)). All weights are
specified analytically. No optimizer, fitting, test-based selection, or new
architecture is involved. M=256 and the planner enforce |V(L(G))| <= 256.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import platform
import subprocess
import time
from pathlib import Path

import networkx as nx
import torch

from experiments.neural.structural_task_probe import module_graph
from ilg_tower.graphs import index_graph
from ilg_tower.neural.quotient_endpoint import EndpointQuotientGNN, build_endpoint_quotient

MAX_TOP_ORDER = 256


@torch.no_grad()
def constructed_k4_model() -> EndpointQuotientGNN:
    """Return the existing width-four model with explicit K4-counting weights."""
    model = EndpointQuotientGNN(hidden_dim=4, layers=1).double()
    for parameter in model.parameters():
        parameter.zero_()
    model.atomic_embedding.weight[1, 0] = 1  # Initial line adjacency.
    model.atomic_embedding.weight[2, 1] = 1  # Initial line nonadjacency.
    layer = model.layers[0]
    for route in (layer.left, layer.right):
        route.net[0].weight[0, 0] = 1
        route.net[2].weight[0, 0] = 1
    # update input = old four-vector, followed by four product channels.
    layer.update.net[0].weight[0, 1] = MAX_TOP_ORDER
    layer.update.net[0].weight[0, 4] = 1
    layer.update.net[0].bias[0] = -(MAX_TOP_ORDER + 3)
    layer.update.net[2].weight[2, 0] = 1
    # Residual leaves initial channels intact; channel two initially vanishes.
    model.pair_readout.net[0].weight[0, 2] = 1
    model.pair_readout.net[2].weight[0, 0] = 1
    return model.eval()


def enumerate_k4(graph: nx.Graph) -> int:
    """Independent enumeration of four-vertex subsets and their six edges."""
    return sum(
        all(graph.has_edge(left, right) for left, right in itertools.combinations(vertices, 2))
        for vertices in itertools.combinations(graph.nodes, 4)
    )


def graph_cases():
    for modules in range(1, 5):
        for rooks in range(modules + 1):
            yield (
                "modules",
                f"s{modules}_a{rooks}",
                module_graph(modules, rooks),
                (32 * modules + 8 * rooks),
            )
    for index, graph in enumerate(nx.graph_atlas_g()):
        if graph.number_of_nodes() <= 5:
            yield "atlas_le5", f"atlas_{index}", graph, None
    # Declared fixed seed grid, independent of outcomes; include sparse and dense
    # roots and several complete graphs as count-positive controls.
    for order in (8, 12, 16):
        for probability in (0.2, 0.5, 0.8):
            seed = 20260907 + order * 10 + int(probability * 10)
            graph = nx.gnp_random_graph(order, probability, seed=seed)
            yield "seeded_random", f"n{order}_p{probability}_seed{seed}", graph, None
    for order in (4, 6, 10, 16):
        yield "complete", f"K{order}", nx.complete_graph(order), None


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    model = constructed_k4_model()
    dense_names = {"s1_a0", "s1_a1", "s4_a2", "atlas_0", "atlas_1", "K4", "K16"}
    records = []
    for family, name, graph, formula in graph_cases():
        expected = enumerate_k4(graph)
        if formula is not None and expected != formula:
            raise AssertionError(f"Independent enumeration contradicts module label: {name}")
        plan = build_endpoint_quotient(
            [index_graph(graph.edges(), nodes=graph.nodes())],
            depth=1,
            layers=1,
            max_order=MAX_TOP_ORDER,
        )
        embedding = model(plan)[0]
        observed = float(embedding[0] / 6)
        if observed != expected:
            raise AssertionError(f"Constructed model failed on {name}: {observed} != {expected}")
        dense_error = None
        if name in dense_names:
            dense_embedding = model(plan, dense=True)[0]
            dense_error = float((embedding - dense_embedding).abs().max())
            torch.testing.assert_close(embedding, dense_embedding, rtol=0, atol=0)
        records.append(
            {
                "family": family,
                "name": name,
                "root_order": graph.number_of_nodes(),
                "top_order": plan.orders[0],
                "enumerated_k4": expected,
                "constructed_model_k4": observed,
                "absolute_count_error": abs(expected - observed),
                "dense_quotient_max_absolute_error": dense_error,
            }
        )
    repo = Path(__file__).resolve().parents[2]
    sources = [
        "experiments/neural/k4_representation_certificate.py",
        "experiments/neural/structural_task_probe.py",
        "experiments/tower_endpoints/audit_cfi_endpoint_search.py",
        "src/ilg_tower/neural/quotient_endpoint.py",
        "src/ilg_tower/neural/layers.py",
        "src/ilg_tower/neural/relations.py",
        "src/ilg_tower/graphs.py",
        "src/ilg_tower/exact.py",
    ]
    result = {
        "schema_version": 1,
        "status": "Deterministic hand-constructed representability certificate; no learned weights",
        "interpretation": (
            "The existing shallow bilinear/ReLU architecture can represent exact root K4 count. "
            "This does not establish successful optimization, learned generalization, "
            "or architectural novelty."
        ),
        "formula": "K4(G) = sum_{nonadjacent e,f in L(G)} ReLU((A_L^2)[e,f] - 3) / 6",
        "model": {
            "class": "EndpointQuotientGNN",
            "hidden_dim": 4,
            "layers": 1,
            "line_depth": 1,
            "maximum_top_order": MAX_TOP_ORDER,
            "initialization": "Analytically prescribed sparse weights; all other weights zero",
            "optimizer_steps": 0,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "networkx": nx.__version__,
            "dtype": "float64",
            "device": "cpu",
            "threads": 1,
        },
        "verified_graphs": len(records),
        "verified_by_family": {
            family: sum(row["family"] == family for row in records)
            for family in sorted({row["family"] for row in records})
        },
        "dense_quotient_parity_cases": sum(
            row["dense_quotient_max_absolute_error"] is not None for row in records
        ),
        "maximum_absolute_count_error": max(row["absolute_count_error"] for row in records),
        "elapsed_seconds": time.perf_counter() - started,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        "source_sha256": {
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in sources
        },
        "records": records,
    }
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(destination),
                "verified_graphs": len(records),
                "maximum_absolute_count_error": result["maximum_absolute_count_error"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
        )
    )


if __name__ == "__main__":
    main()
