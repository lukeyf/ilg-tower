"""Bounded CPU tile timings; sampled targets never constitute a complete graph run.

Run from the repository root with PYTHONPATH=src:. and --neural to include
selected width-32 FP64 sine5 second-layer forward/VJP measurements.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil

from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from ilg_tower.neural.regular_second_tiles import prepare_regular_second_tiles


def _digest(*arrays):
    result = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        result.update(str((array.shape, array.dtype.str)).encode())
        result.update(array.tobytes())
    return result.hexdigest()


def _rss():
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "current_process_rss_bytes": psutil.Process().memory_info().rss,
        "cumulative_process_high_water_bytes": int(
            high if sys.platform == "darwin" else high * 1024
        ),
    }


def _targets(query, count, seed, pair, side, stress):
    rng = np.random.default_rng(np.random.SeedSequence([seed, pair, side, count, int(stress)]))
    first = query.vertex_wedges(rng.integers(query.order, size=count))
    second = query.vertex_wedges(rng.integers(query.order, size=count))
    if stress:
        # Equal mixture: diagonal; adjacent with the same center and one arm;
        # nonadjacent with the same center and two different arms. All triples
        # overlap, so every target exercises the bounded overlap fallback.
        for index, (center, left, right) in enumerate(first):
            options = query.neighbors[center]
            options = options[(options != left) & (options != right)]
            if index % 3 == 0:
                second[index] = first[index]
            elif index % 3 == 1:
                other = int(rng.choice(options))
                second[index] = center, min(left, other), max(left, other)
            else:
                a, b = sorted(rng.choice(options, 2, replace=False))
                second[index] = center, a, b
    return first, second


def _time_tile(query, first, second, repeats):
    before = _rss()
    started = perf_counter()
    warm = query.evaluate_pairs(first, second)
    warm_seconds = perf_counter() - started
    reference = _digest(warm.predecessor, warm.histogram)
    del warm
    times = []
    for _ in range(repeats):
        started = perf_counter()
        tile = query.evaluate_pairs(first, second)
        times.append(perf_counter() - started)
        if _digest(tile.predecessor, tile.histogram) != reference:
            raise ArithmeticError("repeated exact tile hashes differ")
        nonnegative = bool(np.all(tile.histogram >= 0))
        mass = bool(np.all(tile.histogram.sum(axis=(1, 2)) == query.order))
        if not nonnegative or not mass:
            raise ArithmeticError("invalid exact histogram")
        predecessor_counts = np.bincount(tile.predecessor, minlength=8).tolist()
        returned_bytes = tile.predecessor.nbytes + tile.histogram.nbytes
        del tile
    # This bounded check is outside the timed repetitions.
    reverse = query.evaluate_pairs(second[:32], first[:32])
    forward = query.evaluate_pairs(first[:32], second[:32])
    transpose_pass = bool(
        np.array_equal(reverse.predecessor, forward.predecessor)
        and np.array_equal(reverse.histogram, forward.histogram.transpose(0, 2, 1))
    )
    if not transpose_pass:
        raise ArithmeticError("symmetric first-color transpose identity failed")
    return {
        "target_count": len(first),
        "input_sha256": _digest(first, second),
        "exact_tile_sha256": reference,
        "nonnegative": nonnegative,
        "every_histogram_mass_equals_top_order": mass,
        "transpose_check_targets": min(32, len(first)),
        "transpose_check_pass": transpose_pass,
        "predecessor_canonical_slot_counts": predecessor_counts,
        "disjoint_coordinate_targets": int(
            (~np.any(first[:, :, None] == second[:, None, :], axis=(1, 2))).sum()
        ),
        "warmup_seconds": warm_seconds,
        "timed_seconds": times,
        "median_seconds": float(np.median(times)),
        "median_microseconds_per_target": float(np.median(times) * 1e6 / len(first)),
        "resident_numpy_bytes": query.resident_numpy_bytes,
        "explicit_query_payload_bound_bytes": query.query_payload_bound(len(first), 2 * len(first)),
        "caller_target_arrays_bytes_excluded_from_bound": first.nbytes + second.nbytes,
        "returned_tile_bytes_included_in_bound": returned_bytes,
        "rss_before": before,
        "rss_after": _rss(),
    }


def _neural(query, first, second, kind, repeats, seed):
    import torch
    from torch import nn
    from torch.nn import functional as functional

    from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
    from ilg_tower.neural.finite_round_executor import (
        g2_class_layer,
        joint_class_layer,
        ppgn_class_layer,
    )
    from ilg_tower.neural.finite_round_plan import PairTransition, plan_from_regular_r3_prefix
    from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
    from ilg_tower.neural.layers import Sine

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    options = dict(hidden_dim=32, output_dim=16, layers=2, normalization="layernorm")
    if kind == "ppgn":
        model = PPGNPlusPlusEncoder(**options)
    elif kind == "g2":
        model = G2N2Encoder(**options)
    else:
        model = JointILG3Encoder(**options, activation_name="sine", activation_frequency=5)

    def replace_relu(module):
        for name, child in tuple(module.named_children()):
            if type(child) is nn.ReLU:
                setattr(module, name, Sine(5))
            else:
                replace_relu(child)

    if kind != "joint":
        replace_relu(model)
    model.double()
    parameter_hash = _digest(*(p.detach().numpy() for p in model.parameters()))
    plan = plan_from_regular_r3_prefix(query.prefix)
    initial, before = plan.partitions

    def layer_call(states, nodes, index, after, transition):
        kwargs = dict(
            layer=model.layers[index],
            before=initial if index == 0 else before,
            after=after,
            transition=transition,
            chunk=4096,
        )
        if kind == "ppgn":
            return (ppgn_class_layer(states, **kwargs),)
        if kind == "g2":
            return g2_class_layer(states, nodes, **kwargs)
        return (
            joint_class_layer(
                states, **kwargs, norm=model.norms[index], order=query.order, mode="auto"
            ),
        )

    started = perf_counter()
    with torch.no_grad():
        if kind == "joint":
            states = model.pair_initialization(
                torch.cat(
                    (
                        torch.ones((initial.class_count, 2), dtype=torch.float64),
                        model.initial_relation_embedding(initial.atomic),
                    ),
                    -1,
                )
            )
        else:
            states = functional.one_hot(initial.atomic, 3).double()
            if kind == "g2":
                states = states[:, :2]
        nodes = torch.ones((initial.node_count, 1), dtype=torch.float64) if kind == "g2" else None
        prefix = layer_call(states, nodes, 0, before, plan.transitions[0])
    prefix_seconds = perf_counter() - started
    prefix = tuple(value.detach().requires_grad_(True) for value in prefix)
    started = perf_counter()
    tile = query.evaluate_pairs(first, second)
    slots = np.asarray(query.prefix_class_slots)
    mapping = np.full(8, -1, dtype=np.int64)
    mapping[slots] = np.arange(len(slots))
    histogram = tile.histogram[:, slots][:, :, slots]
    target, left, right = np.nonzero(histogram)
    transition = PairTransition(
        torch.from_numpy(mapping[tile.predecessor]),
        torch.from_numpy(target),
        torch.from_numpy(left),
        torch.from_numpy(right),
        torch.from_numpy(histogram[target, left, right]),
    )
    atomic = before.atomic[transition.predecessor]
    diagonal = torch.nonzero(atomic == 0).flatten()
    after = SimpleNamespace(atomic=atomic, diagonal=diagonal, node_count=len(diagonal))
    metadata_seconds = perf_counter() - started
    del tile, histogram
    parameters = list(model.layers[1].parameters())
    if kind == "joint":
        parameters += list(model.norms[1].parameters())
    inputs = (*prefix, *parameters)
    before_rss = _rss()
    observations = []
    for _ in range(repeats + 1):
        started = perf_counter()
        values = layer_call(prefix[0], prefix[1] if kind == "g2" else None, 1, after, transition)
        forward_seconds = perf_counter() - started
        cotangents = tuple(
            torch.linspace(-0.5, 0.75, v.numel()).double().reshape_as(v) for v in values
        )
        started = perf_counter()
        gradients = torch.autograd.grad(values, inputs, cotangents, allow_unused=False)
        vjp_seconds = perf_counter() - started
        if not all(bool(torch.isfinite(value).all()) for value in (*values, *gradients)):
            raise ArithmeticError("nonfinite neural batch output or VJP")
        digest = _digest(*(value.detach().numpy() for value in (*values, *gradients)))
        if observations and digest != observations[0]["output_and_vjp_sha256"]:
            raise ArithmeticError("repeated neural batch outputs or VJPs differ")
        observations.append(
            {
                "forward_seconds": forward_seconds,
                "vjp_seconds": vjp_seconds,
                "output_and_vjp_sha256": digest,
                "maximum_absolute_vjp": max(
                    float(g.abs().max()) if g.numel() else 0 for g in gradients
                ),
            }
        )
        del values, gradients, cotangents
    if parameter_hash != _digest(*(p.detach().numpy() for p in model.parameters())):
        raise ArithmeticError("probe changed model parameters")
    return {
        "model": kind,
        "hidden_width": 32,
        "dtype": "float64",
        "activation": "sine5",
        "normalization": "layernorm",
        "torch_version": torch.__version__,
        "cpu_threads": 1,
        "joint_execution": "sine_products" if kind == "joint" else None,
        "target_count": len(first),
        "sparse_transition_tokens": len(target),
        "prefix_pair_classes": len(prefix[0]),
        "prefix_node_classes": len(prefix[1]) if kind == "g2" else None,
        "prefix_states_sha256": _digest(*(p.detach().numpy() for p in prefix)),
        "parameters_sha256": parameter_hash,
        "parameters_unchanged": True,
        "first_layer_forward_seconds": prefix_seconds,
        "query_and_sparse_conversion_seconds": metadata_seconds,
        "warmup": observations[0],
        "timed": observations[1:],
        "median_forward_seconds": float(
            np.median([o["forward_seconds"] for o in observations[1:]])
        ),
        "median_vjp_seconds": float(np.median([o["vjp_seconds"] for o in observations[1:]])),
        "all_outputs_and_vjps_finite": True,
        "rss_before": before_rss,
        "rss_after": _rss(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--neural", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("publication/evidence/streamed_final_cpu_v1/tile_probe.json"),
    )
    args = parser.parse_args()
    if not 1 <= args.repeats <= 5 or args.seed < 0:
        parser.error("repeats must be 1..5 and seed must be nonnegative")
    if args.output.exists():
        parser.error("output already exists; choose a new receipt path")
    sources = sorted(
        {
            Path(__file__).resolve(),
            *Path("src/ilg_tower/neural").glob("*.py"),
            Path("src/ilg_tower/graphs.py"),
            Path("experiments/brec/common.py"),
        },
        key=str,
    )
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    started = perf_counter()
    data = load_brec_artifact()
    preparations, rows, neural = [], [], []
    for pair in (146, 360, 363):
        for side in (0, 1):
            graph = to_indexed_graph(data[pair, side])
            rss_before = _rss()
            t = perf_counter()
            query = prepare_regular_second_tiles(graph, max_tile_pairs=8192)
            preparations.append(
                {
                    "pair": pair,
                    "side": side,
                    "root_order": graph.order,
                    "root_edges": graph.edge_count,
                    "first_line_degree": query.prefix.first_line_degree,
                    "top_order": query.order,
                    "total_ordered_targets_not_enumerated": query.order**2,
                    "preparation_seconds": perf_counter() - t,
                    "resident_numpy_bytes": query.resident_numpy_bytes,
                    "preparation_explicit_payload_bound_bytes": (
                        32 * graph.edge_count**2 + 512 * (graph.edge_count + graph.order + 1) + 8192
                    ),
                    "rss_before": rss_before,
                    "rss_after": _rss(),
                }
            )
            for count in (1024, 8192):
                for stress in (False, True):
                    first, second = _targets(query, count, args.seed, pair, side, stress)
                    row = {
                        "pair": pair,
                        "side": side,
                        "stratum": "overlap_stress" if stress else "uniform",
                    }
                    row.update(_time_tile(query, first, second, args.repeats))
                    rows.append(row)
                    print(
                        json.dumps(
                            {
                                k: row[k]
                                for k in (
                                    "pair",
                                    "side",
                                    "stratum",
                                    "target_count",
                                    "median_microseconds_per_target",
                                )
                            }
                        ),
                        flush=True,
                    )
                    del first, second
            del query
            gc.collect()
    if args.neural:
        query = prepare_regular_second_tiles(to_indexed_graph(data[363, 0]), max_tile_pairs=8192)
        for count in (1024, 8192):
            for stress in (False, True):
                first, second = _targets(query, count, args.seed, 363, 0, stress)
                for kind in ("ppgn", "g2", "joint"):
                    row = {
                        "pair": 363,
                        "side": 0,
                        "stratum": "overlap_stress" if stress else "uniform",
                    }
                    row.update(_neural(query, first, second, kind, args.repeats, args.seed))
                    neural.append(row)
                    print(
                        json.dumps(
                            {
                                k: row[k]
                                for k in (
                                    "model",
                                    "stratum",
                                    "target_count",
                                    "median_forward_seconds",
                                    "median_vjp_seconds",
                                )
                            }
                        ),
                        flush=True,
                    )
                    gc.collect()
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != hashes[str(p)] for p in sources):
        raise RuntimeError("source changed during probe; no final receipt written")
    receipt = {
        "schema": "ilg-tower-regular-second-tiles-cpu-v1",
        "scope": (
            "Sampled exact CPU queries and optional local second-layer VJPs; no GPU, optimizer, "
            "graph score, complete graph pass, full BREC coverage, or training ETA."
        ),
        "sampling": (
            "Uniform independent ordered top-vertex pairs with replacement; separate near-equal "
            "diagonal/adjacent/same-center-nonadjacent overlap stress, with replacement. "
            "Top vertices unranked only on demand."
        ),
        "memory_scope": (
            "Payload bounds count explicit NumPy arrays, not caller inputs/Python/allocator/RSS. "
            "RSS snapshots are process-wide; OS high-water is cumulative across preceding stages, "
            "not an isolated tile peak. Neural RSS includes imported PyTorch and its allocator."
        ),
        "neural_scope": (
            "Actual unchanged first-layer class states initialize layer 2. VJPs target those "
            "retained prefix leaves and every layer-2 parameter. No first-layer parameter chain, "
            "pool/readout, fake complete source, or claim of correctness from finiteness alone."
        ),
        "timing_scope": (
            "One cold preparation per graph; one excluded warmup then three timed repeats by "
            "default. Query times exclude target generation/check hashing; neural times exclude "
            "metadata construction and cotangent creation. Single process; "
            "neural Torch CPU threads=1."
        ),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version,
        "numpy": np.__version__,
        "psutil": psutil.__version__,
        "logical_cpu_count": psutil.cpu_count(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "brec_artifact_sha256": BREC_ARTIFACT_SHA256,
        "source_sha256": hashes,
        "seed": args.seed,
        "repeats": args.repeats,
        "preparations": preparations,
        "query_rows": rows,
        "neural_rows": neural,
        "elapsed_seconds": perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
