"""Independent literal audit of the disjoint-target closed histogram formula."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from math import comb
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np

LABELS = ("D", "E-", "E+", "M0", "M1", "M2", "M3", "M4")


def marginal(wedge, adjacency, common, degree, order):
    a, (b, c) = wedge
    tau = int(adjacency[b, c])
    u = int(common[a, b] + common[a, c])
    v = int(common[b, c])
    result = np.zeros(8, dtype=np.int64)
    result[0] = 1
    result[1] = 2 * (degree - 1 - tau)
    result[2] = 2 * (degree - 2 + tau)
    result[7] = comb(degree - 2, 2)
    result[6] = u + 2 * tau * (degree - 3)
    result[5] = 2 * (degree - 1) * (degree - 2) - result[6] + v - 1
    result[4] = 2 * (degree - 1) ** 2 + 2 - u - 2 * v - 2 * tau * (degree - 2)
    result[3] = order - int(result.sum())
    assert np.all(result >= 0) and int(result.sum()) == order
    # The stated diagonal signature triple is recovered exactly from marginals.
    recovered_tau = (int(result[2]) - 2 * (degree - 2)) // 2
    recovered_u = int(result[6]) - 2 * tau * (degree - 3)
    recovered_v = int(result[5] + result[6]) - 2 * (degree - 1) * (degree - 2) + 1
    assert (tau, u, v) == (recovered_tau, recovered_u, recovered_v)
    return result


def compact_key(histogram):
    assert int(histogram[2, 5]) % 2 == 0
    return (
        int(histogram[2, 5]) // 2,
        int(histogram[5, 1]),
        int(histogram[1, 5]),
        int(histogram[1, 4]),
        *(int(histogram[i, j]) for i, j in ((4, 4), (4, 5), (5, 4), (5, 5), (5, 6), (6, 5))),
    )


def recover_histogram(key, mx, my, degree):
    b, r, s, t, j11, j12, j21, j22, j23, j32 = key
    tx = (int(mx[2]) - 2 * (degree - 2)) // 2
    ty = (int(my[2]) - 2 * (degree - 2)) // 2
    hx, hy = degree - 2 - b - r, degree - 2 - b - s
    result = np.zeros((8, 8), dtype=np.int64)
    result[4:, 4:] = [
        [j11, j12, ty * t, s * hy],
        [j21, j22, j23, b * hy + comb(s, 2)],
        [tx * t, j32, 0, b * s],
        [r * hx, b * hx + comb(r, 2), b * r, 0],
    ]
    result[1, 4], result[1, 5] = t, s
    result[2, 4], result[2, 5] = 2 * r, 2 * b
    result[4, 1], result[5, 1] = t, r
    result[4, 2], result[5, 2] = 2 * s, 2 * b
    total = int(result.sum())
    active = [0, 1, 2, 4, 5, 6, 7]
    for i in active:
        result[i, 3] = mx[i] - int(result[i].sum())
        result[3, i] = my[i] - int(result[:, i].sum())
    result[3, 3] = int(mx.sum()) - int(mx[active].sum()) - int(my[active].sum()) + total
    return result


def disjoint_histogram(x, y, adjacency, common, degree, mx, my):
    xs, ys = [x[0], *x[1]], [y[0], *y[1]]
    assert len(set(xs + ys)) == 6
    bmat = adjacency[np.ix_(xs, ys)]
    cmat = common[np.ix_(xs, ys)]
    b = int(bmat[0, 0])
    r, s = int(bmat[0, 1:].sum()), int(bmat[1:, 0].sum())
    t = int(bmat[1:, 1:].sum())
    px = int((bmat[1:, 0] * bmat[1:, 1:].sum(axis=1)).sum())
    py = int((bmat[0, 1:] * bmat[1:, 1:].sum(axis=0)).sum())
    qx = int(np.prod(bmat[1:, 1:], axis=1).sum())
    qy = int(np.prod(bmat[1:, 1:], axis=0).sum())
    tx, ty = int(adjacency[x[1]]), int(adjacency[y[1]])
    ax, ay = degree - 2 - tx, degree - 2 - ty
    hx, hy = degree - 2 - b - r, degree - 2 - b - s
    w00 = int(cmat[0, 0]) - r - s
    w01 = int(cmat[0, 1:].sum()) - 2 * b - t - ty * r
    w10 = int(cmat[1:, 0].sum()) - 2 * b - t - tx * s
    w11 = int(cmat[1:, 1:].sum()) - 2 * r - 2 * s - (tx + ty) * t
    assert min(w00, w01, w10, w11, hx, hy) >= 0
    mixed = np.array(
        [
            [w11, w10 + ay * t - py - 2 * qy, ty * t, s * hy],
            [
                w01 + ax * t - px - 2 * qx,
                w00 + ax * s + ay * r - px - py + qx + qy,
                px + ty * r,
                b * hy + comb(s, 2),
            ],
            [tx * t, py + tx * s, 0, b * s],
            [r * hx, b * hx + comb(r, 2), b * r, 0],
        ],
        dtype=np.int64,
    )
    result = np.zeros((8, 8), dtype=np.int64)
    result[4:, 4:] = mixed
    result[1, 4], result[1, 5] = t, s
    result[2, 4], result[2, 5] = 2 * r, 2 * b
    result[4, 1], result[5, 1] = t, r
    result[4, 2], result[5, 2] = 2 * s, 2 * b
    mixed_total = int(result.sum())
    active = [0, 1, 2, 4, 5, 6, 7]
    for i in active:
        result[i, 3] = mx[i] - int(result[i].sum())
        result[3, i] = my[i] - int(result[:, i].sum())
    result[3, 3] = int(mx.sum()) - int(mx[active].sum()) - int(my[active].sum()) + mixed_total
    assert np.all(result >= 0)
    assert np.array_equal(result.sum(axis=1), mx)
    assert np.array_equal(result.sum(axis=0), my)
    assert np.count_nonzero(result) <= 37
    raw = (
        b,
        r,
        s,
        t,
        px,
        py,
        qx,
        qy,
        int(cmat[0, 0]),
        int(cmat[0, 1:].sum()),
        int(cmat[1:, 0].sum()),
        int(cmat[1:, 1:].sum()),
    )
    return result, raw


def audit(graph, name, descriptors, collisions):
    n = len(graph)
    degree = graph.degree(0) if n else 0
    adjacency = nx.to_numpy_array(graph, nodelist=list(range(n)), dtype=np.int64)
    common = adjacency @ adjacency
    literal = nx.line_graph(nx.line_graph(graph))
    nodes = list(literal)
    wedges = []
    for left, right in nodes:
        center = next(iter(set(left) & set(right)))
        wedges.append((center, tuple(sorted((set(left) | set(right)) - {center}))))
    order = len(nodes)
    line_a = nx.to_numpy_array(literal, nodelist=nodes, dtype=np.int64)
    line_c = line_a @ line_a
    first = np.empty((order, order), dtype=np.int64)
    for i in range(order):
        for j in range(order):
            if i == j:
                color = 0
            elif line_a[i, j]:
                mu = int(line_c[i, j])
                assert mu in (2 * degree - 4, 2 * degree - 3)
                color = 1 + int(mu == 2 * degree - 3)
            else:
                mu = int(line_c[i, j])
                assert 0 <= mu <= 4
                color = 3 + mu
            first[i, j] = color
    marginals = []
    for i, value in enumerate(wedges):
        actual = marginal(value, adjacency, common, degree, order)
        expected = np.bincount(first[i], minlength=8)
        assert np.array_equal(actual, expected), (name, "marginal", i, actual, expected)
        # c1 is symmetric, so c2 on a diagonal pair is this diagonal histogram.
        literal_diagonal = np.bincount(first[i] * 8 + first[:, i], minlength=64).reshape(8, 8)
        assert np.array_equal(np.diag(actual), literal_diagonal)
        marginals.append(actual)
    queries, maximum_entries = 0, 0
    for i, x in enumerate(wedges):
        for j, y in enumerate(wedges):
            if set((x[0], *x[1])) & set((y[0], *y[1])):
                continue
            assert first[i, j] == 3  # Every disjoint target starts in M0.
            actual, raw = disjoint_histogram(
                x, y, adjacency, common, degree, marginals[i], marginals[j]
            )
            expected = np.bincount(first[i] * 8 + first[:, j], minlength=64).reshape(8, 8)
            assert np.array_equal(actual, expected), (name, i, j, actual, expected)
            key = compact_key(actual)
            assert np.array_equal(
                recover_histogram(key, marginals[i], marginals[j], degree), actual
            )
            exact_key = (n, degree, tuple(marginals[i]), tuple(marginals[j]), key)
            previous = descriptors.setdefault(exact_key, (raw, name, i, j))
            if previous[0] != raw and not collisions:
                collisions.append(
                    {
                        "first_target": [previous[1], previous[2], previous[3]],
                        "second_target": [name, i, j],
                        "first_raw_twelve_statistics": previous[0],
                        "second_raw_twelve_statistics": raw,
                        "shared_compact_cross_key": key,
                        "shared_x_marginal": marginals[i].tolist(),
                        "shared_y_marginal": marginals[j].tolist(),
                    }
                )
            queries += 1
            maximum_entries = max(maximum_entries, int(np.count_nonzero(actual)))
    return {
        "name": name,
        "graph6": nx.to_graph6_bytes(graph, header=False).decode().strip(),
        "root_order": n,
        "root_degree": degree,
        "carrier_order": order,
        "marginals_and_diagonal_queries_checked": order,
        "disjoint_target_queries_checked": queries,
        "literal_replacement_visits": queries * order + order**2,
        "maximum_nonzero_histogram_entries": maximum_entries,
        "all_checks_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("cpu_receipt.json"))
    args = parser.parse_args()
    started = perf_counter()
    graphs = [
        (graph, f"atlas_{i}")
        for i, graph in enumerate(nx.graph_atlas_g())
        if len(graph) <= 7 and (not len(graph) or len({d for _, d in graph.degree()}) == 1)
    ]
    for n, degree, seed in [(10, 3, 101), (10, 3, 102), (12, 4, 103), (12, 4, 104), (14, 5, 105)]:
        graphs.append(
            (nx.random_regular_graph(degree, n, seed=seed), f"regular_{n}_{degree}_{seed}")
        )
    descriptors, collisions = {}, []
    records = [audit(graph, name, descriptors, collisions) for graph, name in graphs]
    result = {
        "schema": "disjoint-second-round-closed-form-audit-v1",
        "scope": "All disjoint ordered targets and all marginals on the listed regular graphs",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "networkx": nx.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "graphs_checked": len(records),
        "disjoint_target_queries_checked": sum(
            r["disjoint_target_queries_checked"] for r in records
        ),
        "marginals_and_diagonal_queries_checked": sum(
            r["marginals_and_diagonal_queries_checked"] for r in records
        ),
        "literal_replacement_visits": sum(r["literal_replacement_visits"] for r in records),
        "all_checks_passed": True,
        "compact_key_reconstruction_checked": True,
        "raw_twelve_statistic_overrefinement_witnesses": collisions,
        "elapsed_seconds": perf_counter() - started,
        "records": records,
    }
    result["content_sha256"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}))


if __name__ == "__main__":
    main()
