"""Bounded diagonal-class lower bounds, using exact first-color matvecs.

This diagnostic neither executes a neural model nor compiles a complete pair
partition. Modular collisions may merge classes; they cannot certify a false
split. See README.md for the induction and the precise memory implication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np

PRIME = 65521
SEED = 91403


def intern(rows):
    """Full row equality resolves every fingerprint collision by merging."""
    _, inverse = np.unique(rows, axis=0, return_inverse=True)
    return inverse.astype(np.uint32, copy=False)


def refine_screen(operator, last_round=5, *, retain_labels=False, progress=None):
    if not 2 <= last_round <= 8:
        raise ValueError("last_round must lie in [2,8]")
    order = len(operator.wedges)
    if order > 2_000_000:
        raise ValueError("this bounded diagnostic supports at most two million wedges")
    labels = np.zeros(order, dtype=np.uint32)
    records = [{"joint_round": 1, "diagonal_classes_lower_bound": int(order > 0)}]
    audits = [labels.copy()] if retain_labels else None
    for joint_round in range(2, last_round + 1):
        started = perf_counter()
        class_count = int(labels.max()) + 1 if order else 0
        channels = 1 if joint_round == 2 else 2
        descriptors = np.empty((order, 1 + 8 * channels), dtype=np.uint32)
        descriptors[:, 0] = labels
        for channel in range(channels):
            if joint_round == 2:
                weights = np.ones(order, dtype=np.int64)
            else:
                rng = np.random.default_rng(np.random.SeedSequence([SEED, joint_round, channel]))
                class_weights = rng.integers(0, PRIME, size=class_count, dtype=np.int64)
                weights = class_weights[labels]
            sums = operator.apply(weights)
            if sums.shape != (8, order) or sums.dtype != np.int64 or np.any(sums < 0):
                raise ArithmeticError("operator must return nonnegative exact int64 color sums")
            if joint_round > 2:
                np.remainder(sums, PRIME, out=sums)
            elif sums.size and int(sums.max()) > np.iinfo(np.uint32).max:
                raise ArithmeticError("exact first marginals exceed descriptor integer range")
            descriptors[:, 1 + 8 * channel : 1 + 8 * (channel + 1)] = sums.T
            del weights, sums
        labels = intern(descriptors)
        descriptor_bytes = descriptors.nbytes
        del descriptors
        count = int(labels.max()) + 1 if order else 0
        if count < class_count:
            raise ArithmeticError("retaining the predecessor must make the screen monotone")
        record = {
            "joint_round": joint_round,
            "diagonal_classes_lower_bound": count,
            "diagonal_count_exact": joint_round == 2,
            "pair_classes_lower_bound_from_endpoints": count**2,
            "one_explicit_class_feature_state_width32_fp32_bytes_lower_bound": count**2 * 32 * 4,
            "one_explicit_class_feature_state_width32_fp64_bytes_lower_bound": count**2 * 32 * 8,
            "screen_descriptor_payload_bytes": descriptor_bytes,
            "seconds": perf_counter() - started,
        }
        records.append(record)
        if retain_labels:
            audits.append(labels.copy())
        if progress is not None:
            progress(record)
    return records, audits


def literal_refinements(wedges, last_round):
    """Independent literal joint refinement, with no production compiler."""
    edges = [
        {tuple(sorted((int(a), int(b)))), tuple(sorted((int(a), int(c))))} for a, b, c in wedges
    ]
    order = len(edges)
    colors = np.full((order, order), 2, dtype=np.int64)
    for i in range(order):
        for j in range(order):
            colors[i, j] = 0 if i == j else 1 if edges[i] & edges[j] else 2
    refinements = [colors]
    for _ in range(last_round):
        signatures = {}
        updated = np.empty_like(colors)
        for i in range(order):
            for j in range(order):
                pairs, counts = np.unique(
                    np.stack((colors[i, :], colors[:, j]), axis=1), axis=0, return_counts=True
                )
                key = (int(colors[i, j]), tuple(map(tuple, np.column_stack((pairs, counts)))))
                updated[i, j] = signatures.setdefault(key, len(signatures))
        colors = updated
        refinements.append(colors)
    return refinements


def audit(operator_class):
    graphs = [
        graph
        for graph in nx.graph_atlas_g()
        if len(graph) <= 6 and len(set(dict(graph.degree()).values())) <= 1
    ]
    graphs += [nx.random_regular_graph(3, 8, seed=i) for i in range(3)]
    records = []
    for graph in graphs:
        adjacency = nx.to_numpy_array(graph, dtype=np.int64)
        operator = operator_class(adjacency)
        rows, labels = refine_screen(operator, retain_labels=True)
        exact = literal_refinements(operator.wedges, 5)
        for step, screen in enumerate(labels, 1):
            diagonal = np.diag(exact[step])
            for color in np.unique(diagonal):
                if len(np.unique(screen[diagonal == color])) != 1:
                    raise ArithmeticError(f"screen falsely splits an exact round-{step} diagonal")
            if step == 2 and len(np.unique(screen)) != len(np.unique(diagonal)):
                raise ArithmeticError("first-color marginals must exactly match round-2 diagonals")
            # Same-round pair colors must determine both endpoint diagonals.
            for color in np.unique(exact[step]):
                ii, jj = np.nonzero(exact[step] == color)
                if len(np.unique(diagonal[ii])) != 1 or len(np.unique(diagonal[jj])) != 1:
                    raise ArithmeticError("same-round endpoint property failed")
        records.append(
            {
                "graph6": nx.to_graph6_bytes(graph, header=False).decode().strip(),
                "top_order": len(operator.wedges),
                "screen_counts_rounds1_to5": [r["diagonal_classes_lower_bound"] for r in rows],
                "exact_diagonal_counts_rounds1_to5": [
                    len(np.unique(np.diag(c))) for c in exact[1:]
                ],
                "exact_pair_counts_rounds1_to5": [len(np.unique(c)) for c in exact[1:]],
            }
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--pairs", default="146,360,363")
    parser.add_argument("--sides", default="0,1")
    parser.add_argument("--last-round", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Imported here so the mathematical screen can be reviewed independently.
    from publication.evidence.incidence_color_matvec_v1.incidence_color_matvec import (
        prepare_incidence_color_operator,
    )

    source = Path(__file__).resolve()
    operator_source = Path(
        sys.modules[prepare_incidence_color_operator.__module__].__file__
    ).resolve()
    sources = [source, operator_source]
    before = {
        str(p.relative_to(Path.cwd())): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
    }
    started = perf_counter()
    if args.audit:
        results = audit(prepare_incidence_color_operator)
        mode = "independent_literal_audit"
    else:
        from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact

        dataset = load_brec_artifact()
        results = []
        mode = "brec_diagonal_lower_bound_screen"
        for pair in map(int, args.pairs.split(",")):
            for side in map(int, args.sides.split(",")):
                if not 0 <= pair < 400 or side not in (0, 1):
                    raise ValueError("expected main BREC pair and side 0/1")
                root = dataset[pair, side]
                line = nx.line_graph(root)
                adjacency = nx.to_numpy_array(line, dtype=np.int64)
                prepared = perf_counter()
                operator = prepare_incidence_color_operator(adjacency)
                preparation_seconds = perf_counter() - prepared

                def progress(row, pair=pair, side=side):
                    print(json.dumps({"pair": pair, "side": side, **row}), flush=True)

                rows, _ = refine_screen(operator, args.last_round, progress=progress)
                results.append(
                    {
                        "pair": pair,
                        "side": side,
                        "root_order": len(root),
                        "root_degree": sorted(set(dict(root.degree()).values())),
                        "first_line_order": len(line),
                        "top_order": len(operator.wedges),
                        "preparation_seconds": preparation_seconds,
                        "rounds": rows,
                    }
                )
                del operator
    after = {
        str(p.relative_to(Path.cwd())): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
    }
    if before != after:
        raise RuntimeError("source changed during this run; refusing the receipt")
    receipt = {
        "mode": mode,
        "source_sha256": before,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "prime": PRIME,
        "seed": SEED,
        "elapsed_seconds": perf_counter() - started,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "results": results,
        "claims": "CPU class-count lower bounds only; no full model, GPU fit or BREC score",
    }
    if not args.audit:
        receipt["brec_artifact_sha256"] = BREC_ARTIFACT_SHA256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"receipt": str(args.output), "elapsed_seconds": receipt["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
