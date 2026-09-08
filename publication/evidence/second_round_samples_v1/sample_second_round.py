"""Bounded CPU samples of exact second-round classes; never a full census.

Run from the repository root:
PYTHONPATH=src:. python publication/evidence/second_round_samples_v1/sample_second_round.py

Only K=L(root) adjacency/common matrices are built. A uniform K center and
two distinct uniform neighbors give a uniform X=L²(K) vertex because K is
regular. The adjacent stratum samples a uniform X vertex and then one of its
equally many neighbors. No X vertices, edges, or target-pair table are built.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from ilg_tower.neural.regular_line_prefix import compile_regular_r3_prefix
from ilg_tower.neural.regular_second_plan import (
    _first_color,
    _first_line_matrices,
    _second_histogram,
)


def _hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _vertex(rng, neighbors):
    center = int(rng.integers(len(neighbors)))
    left, right = map(int, rng.choice(neighbors[center], 2, replace=False))
    return center, tuple(sorted((left, right)))


def _adjacent(rng, vertex, neighbors):
    center, arms = vertex
    chosen = int(rng.integers(2))
    edge = tuple(sorted((center, arms[chosen])))
    forbidden = tuple(sorted((center, arms[1 - chosen])))
    # Each endpoint supplies d(K)-1 H-neighbors. Reject exactly the second
    # H-vertex of the original X edge, leaving 2*d(K)-3 uniform choices.
    while True:
        u, v = edge if rng.integers(2) else edge[::-1]
        w = int(rng.choice(neighbors[u]))
        if w == v:
            continue
        other = tuple(sorted((u, w)))
        if other != forbidden:
            return u, tuple(sorted((v, w)))


def _marginals(histogram):
    left, right = Counter(), Counter()
    for a, b, count in histogram:
        left[a] += count
        right[b] += count
    return tuple(sorted(left.items())), tuple(sorted(right.items()))


def _collapse_report(records, descriptors):
    groups = defaultdict(dict)
    for record, descriptor in zip(records, descriptors, strict=True):
        groups[descriptor].setdefault(record["signature_index"], record)
    ambiguous = [group for group in groups.values() if len(group) > 1]
    witness = None
    if ambiguous:
        witness = list(max(ambiguous, key=len).values())[:2]
    return {
        "descriptor_groups_in_sample": len(groups),
        "groups_merging_distinct_exact_c2_signatures": len(ambiguous),
        "maximum_exact_c2_signatures_in_one_descriptor_group": max(map(len, groups.values())),
        "observations_in_ambiguous_groups": sum(
            len(groups[descriptor]) > 1 for descriptor in descriptors
        ),
        "counterexample_targets": witness,
    }


def _sample(pair, side, graph, seed, samples, uniform_targets=None):
    if uniform_targets is not None:
        samples = uniform_targets + 256
    started = perf_counter()
    prefix = compile_regular_r3_prefix(graph)
    adjacency, common = _first_line_matrices(graph)
    neighbors = [np.flatnonzero(row) for row in adjacency]
    degree = prefix.first_line_degree
    ids = {
        (item.atomic_relation, item.common_neighbors): index
        for index, item in enumerate(prefix.classes)
    }
    preparation_seconds = perf_counter() - started
    rng = np.random.default_rng(np.random.SeedSequence([seed, pair, side]))
    signatures = {}
    records, first_descriptors, marginal_descriptors, seconds = [], [], [], []
    growth = []
    stratum_signatures = defaultdict(Counter)
    for index in range(samples):
        first = _vertex(rng, neighbors)
        slot = index % 8 if uniform_targets is None or index < 1024 else 0
        if slot == 6:
            stratum, second = "diagonal", first
        elif slot == 7:
            stratum, second = "adjacent", _adjacent(rng, first, neighbors)
        else:
            stratum, second = "uniform_ordered_pair", _vertex(rng, neighbors)
        query_started = perf_counter()
        old = _first_color(first, second, degree)
        if (stratum == "diagonal" and old[0] != 0) or (stratum == "adjacent" and old[0] != 1):
            raise ArithmeticError("sampled target does not belong to the requested stratum")
        histogram = _second_histogram(
            first, second, adjacency, common, degree, ids, prefix.order, available_entries=64
        )
        seconds.append(perf_counter() - query_started)
        signature = old, histogram
        signature_index = signatures.setdefault(signature, len(signatures))
        record = {
            "stratum": stratum,
            "first_wedge": first,
            "second_wedge": second,
            "signature_index": signature_index,
        }
        records.append(record)
        first_descriptors.append(old)
        marginal_descriptors.append((old, *_marginals(histogram)))
        stratum_signatures[stratum][signature_index] += 1
        if (
            index + 1 in (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
            or index + 1 == samples
        ):
            growth.append(
                {"sample_targets": index + 1, "distinct_exact_c2_lower_bound": len(signatures)}
            )
    trace = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {
        "pair": pair,
        "side": side,
        "seed_sequence": [seed, pair, side],
        "root_order": graph.order,
        "root_edges": graph.edge_count,
        "first_line_order": prefix.first_line_order,
        "first_line_degree": degree,
        "top_order": prefix.order,
        "total_ordered_targets_not_enumerated": prefix.order**2,
        "first_round_class_count_exact": len(prefix.classes),
        "sample_queries": samples,
        "unique_sampled_ordered_targets": len(
            {(record["first_wedge"], record["second_wedge"]) for record in records}
        ),
        "stratum_query_counts": dict(Counter(record["stratum"] for record in records)),
        "stratum_distinct_exact_c2_lower_bounds": {
            key: len(value) for key, value in stratum_signatures.items()
        },
        "stratum_signature_frequency_counts": {
            key: {
                "singleton_classes": sum(count == 1 for count in value.values()),
                "doubleton_classes": sum(count == 2 for count in value.values()),
                "classes_seen_at_least_three_times": sum(count >= 3 for count in value.values()),
                "repeated_signature_observations": sum(value.values()) - len(value),
                "unordered_observation_pairs_with_equal_signature": sum(
                    count * (count - 1) // 2 for count in value.values()
                ),
            }
            for key, value in stratum_signatures.items()
        },
        "distinct_exact_c2_lower_bound": len(signatures),
        "sample_growth": growth,
        "first_color_descriptor": _collapse_report(records, first_descriptors),
        "first_color_and_both_full_marginals_descriptor": _collapse_report(
            records, marginal_descriptors
        ),
        "preparation_seconds": preparation_seconds,
        "query_seconds_total": sum(seconds),
        "query_seconds_mean": float(np.mean(seconds)),
        "query_seconds_median": float(np.median(seconds)),
        "query_seconds_p95": float(np.quantile(seconds, 0.95)),
        "total_seconds": perf_counter() - started,
        "trace_sha256": hashlib.sha256(trace).hexdigest(),
        "first_class_index_to_atomic_and_common": list(ids),
        "exact_distinct_signatures_in_discovery_order": list(signatures),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument(
        "--uniform-targets",
        type=int,
        help="Override total samples: this many uniform targets plus 128 diagonal and 128 adjacent",
    )
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("publication/evidence/second_round_samples_v1/receipt.json"),
    )
    args = parser.parse_args()
    if args.samples < 8 or args.samples > 4096 or args.samples % 8:
        parser.error("samples must be a multiple of eight between 8 and 4096")
    if args.uniform_targets is not None and not 768 <= args.uniform_targets <= 32768:
        parser.error("uniform-targets must be between 768 and 32768")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    source_paths = (
        Path(__file__).resolve(),
        Path("src/ilg_tower/neural/regular_line_prefix.py"),
        Path("src/ilg_tower/neural/regular_second_plan.py"),
        Path("src/ilg_tower/graphs.py"),
        Path("experiments/brec/common.py"),
    )
    source_hashes = {str(path): _hash_file(path) for path in source_paths}
    data = load_brec_artifact()
    rows = []
    archive_path = args.output.with_name(args.output.stem + "-signatures.json.gz")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Release each graph's complete signature table before sampling the next.
    with archive_path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as archive:
        archive.write(b"[")
        for pair in (146, 360, 363):
            for side in (0, 1):
                row = _sample(
                    pair,
                    side,
                    to_indexed_graph(data[pair, side]),
                    args.seed,
                    args.samples,
                    args.uniform_targets,
                )
                print(
                    json.dumps(
                        {
                            key: row[key]
                            for key in (
                                "pair",
                                "side",
                                "distinct_exact_c2_lower_bound",
                                "query_seconds_total",
                                "stratum_distinct_exact_c2_lower_bounds",
                                "stratum_signature_frequency_counts",
                            )
                        }
                    ),
                    flush=True,
                )
                signatures = row.pop("exact_distinct_signatures_in_discovery_order")
                for key in (
                    "first_color_descriptor",
                    "first_color_and_both_full_marginals_descriptor",
                ):
                    witnesses = row[key]["counterexample_targets"]
                    row[key]["counterexample_exact_signatures"] = (
                        [signatures[target["signature_index"]] for target in witnesses]
                        if witnesses
                        else None
                    )
                if rows:
                    archive.write(b",")
                archive.write(
                    json.dumps(
                        {"pair": pair, "side": side, "signatures": signatures},
                        separators=(",", ":"),
                    ).encode()
                )
                del signatures
                rows.append(row)
        archive.write(b"]")
    if any(_hash_file(path) != source_hashes[str(path)] for path in source_paths):
        raise RuntimeError("a source file changed while sampling; receipt not written")
    receipt = {
        "schema": "ilg-tower-second-round-sampled-signatures-v1",
        "scope": (
            "CPU exact queries on sampled targets only. Distinct signatures give lower bounds, "
            "never full class counts or upper bounds. No top graph/pair table, GPU, training, "
            "or full-BREC feasibility claim. This does not certify separation of either graph pair."
        ),
        "sampling": (
            "Per eight targets: six independent uniform ordered pairs, one uniform diagonal, "
            "one uniform ordered adjacent pair. With uniform-targets override, this pattern "
            "covers the first 1024 targets, then only uniform pairs follow. With replacement."
        ),
        "sampling_arguments": {"samples": args.samples, "uniform_targets": args.uniform_targets},
        "descriptor_definition": (
            "First color is (atomic relation, common neighbors). The stronger descriptor adds "
            "both exact marginal histograms of first-round colors in the joint replacement table."
        ),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "brec_artifact_sha256": BREC_ARTIFACT_SHA256,
        "source_sha256": source_hashes,
        "exact_signature_archive": {
            "file": archive_path.name,
            "sha256": _hash_file(archive_path),
            "compressed_bytes": archive_path.stat().st_size,
            "scope": "Complete distinct exact signatures seen in each sample, in discovery order",
        },
        "rows": rows,
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
