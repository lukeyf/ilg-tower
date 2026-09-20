"""Exact (2,2)-FWL checks on two previously certified ILG/4-WL witnesses.

For a stored pair (u,v), each leaf contains
(c_uv,c_uw1,c_uw2,c_w1v,c_w2v,c_w1w2). Sort over w1 for each w2,
then sort these inner multisets over w2. All comparisons use complete
integer rows; checked mixed-radix codes encode leaves without collisions.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ilg_tower.exact import compare_ilg_wl  # noqa: E402

DEFAULT_OUTPUT = ROOT / "publication/evidence/feng22_incomparability_v1.json"
REMOVED = ((0, 1, 4), (0, 2, 7), (1, 7, 9), (2, 4, 9))
ADDED = ((0, 1, 7), (0, 2, 4), (1, 4, 9), (2, 7, 9))
PRIOR_SOURCE = {
    "research": (
        "Yang (2026), On the Expressive Power of Implicit Line-Graph Higher-Order Weisfeiler-Leman"
    ),
    "repository": "ilg-wl",
    "file": "experiments/deterministic/run_incomparability_certificate.py",
    "sha256": "ebb726a7e9c9088e7443f943a27bdaa72bfafd6d114a82af66795b177694cbb8",
}


def sts_pair() -> tuple[nx.Graph, nx.Graph]:
    blocks = {
        tuple(sorted((x + shift) % 13 for x in base))
        for base in ((0, 1, 4), (0, 2, 7))
        for shift in range(13)
    }
    assert set(REMOVED) <= blocks
    graphs = []
    for design in (blocks, (blocks - set(REMOVED)) | set(ADDED)):
        assert len(design) == 26
        covered = [pair for block in design for pair in combinations(block, 2)]
        assert len(covered) == len(set(covered)) == 78
        graph = nx.Graph()
        graph.add_nodes_from(("point", x) for x in range(13))
        graph.add_nodes_from(("block", block) for block in sorted(design))
        graph.add_edges_from(
            (("point", x), ("block", block)) for block in sorted(design) for x in block
        )
        graphs.append(graph)
    return tuple(graphs)


def parity_pair() -> tuple[nx.Graph, nx.Graph]:
    graphs = []
    incidences = {v: tuple(w for w in range(5) if w != v) for v in range(5)}
    for odd in (None, 0):
        states = {
            v: tuple(
                (v, bits) for bits in product((0, 1), repeat=4) if sum(bits) % 2 == int(v == odd)
            )
            for v in range(5)
        }
        graph = nx.Graph()
        graph.add_nodes_from(s for local in states.values() for s in local)
        for u, v in combinations(range(5), 2):
            iu, iv = incidences[u].index(v), incidences[v].index(u)
            graph.add_edges_from(
                (left, right)
                for left in states[u]
                for right in states[v]
                if left[1][iu] == right[1][iv]
            )
        graphs.append(graph)
    return tuple(graphs)


def intern(rows: list[np.ndarray]) -> tuple[list[np.ndarray], int]:
    sizes = [len(x) for x in rows]
    unique, inverse = np.unique(np.concatenate(rows), axis=0, return_inverse=True)
    return list(np.split(inverse, np.cumsum(sizes)[:-1])), len(unique)


def initialize(graphs: tuple[nx.Graph, nx.Graph]) -> tuple[list[np.ndarray], int]:
    if len(graphs) != 2 or len(graphs[0]) != len(graphs[1]) or not len(graphs[0]):
        raise ValueError("This bounded verifier requires two nonempty equal-order graphs")
    colors = []
    for graph in graphs:
        if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError("Expected undirected simple graphs")
        adjacency = nx.to_numpy_array(graph, nodelist=sorted(graph, key=repr), dtype=bool)
        colors.append(
            np.where(np.eye(len(graph), dtype=bool), 0, np.where(adjacency, 1, 2)).reshape(-1, 1)
        )
    flat, count = intern(colors)
    return [a.reshape(len(g), len(g)) for a, g in zip(flat, graphs, strict=True)], count


def refine(colors: list[np.ndarray], t: int) -> tuple[list[np.ndarray], int]:
    count = max(int(c.max()) for c in colors) + 1
    if t == 1:
        assert count**3 <= 2**64
        signatures = []
        for matrix in colors:
            c = matrix.astype(np.uint64)
            n = len(c)
            # Axes: u,v,w. Keep every operand unsigned to avoid float promotion.
            leaves = (c[:, :, None] * count + c[:, None, :]) * count + c.T[None, :, :]
            leaves.sort(axis=-1)
            signatures.append(np.concatenate((c.reshape(-1, 1), leaves.reshape(n * n, n)), axis=1))
    elif t == 2:
        if count**6 > 2**64:
            raise OverflowError("Leaf codes exceed uint64; this bounded verifier cannot continue")
        inner_rows = []
        for matrix in colors:
            c = matrix.astype(np.uint64)
            n = len(c)
            # Axes: u,v,w2,w1. Pack the complete six-color leaf injectively.
            leaves = np.broadcast_to(c[:, :, None, None], (n, n, n, n)).copy()
            for component in (
                c[:, None, None, :],
                c[:, None, :, None],
                c.T[None, :, None, :],
                c.T[None, :, :, None],
                c.T[None, None, :, :],
            ):
                leaves *= count
                leaves += component
            leaves.sort(axis=-1)
            inner_rows.append(leaves.reshape(n * n * n, n))
        inner_colors, _ = intern(inner_rows)
        signatures = []
        for c, inner in zip(colors, inner_colors, strict=True):
            outer = inner.reshape(len(c) ** 2, len(c))
            outer.sort(axis=-1)
            signatures.append(np.concatenate((c.reshape(-1, 1), outer), axis=1))
    else:
        raise ValueError("Only t=1 and t=2 are implemented")
    flat, new_count = intern(signatures)
    return [a.reshape(c.shape) for a, c in zip(flat, colors, strict=True)], new_count


def literal_refine(colors: list[np.ndarray], t: int) -> tuple[list[np.ndarray], int]:
    """Independent Python tuples, including a standard 2-FWL check at t=1."""
    signatures = []
    for c in colors:
        n = len(c)
        signatures.append([])
        for u in range(n):
            for v in range(n):
                if t == 1:
                    multi = tuple(sorted((int(c[w, v]), int(c[u, w])) for w in range(n)))
                else:
                    multi = tuple(
                        sorted(
                            tuple(
                                sorted(
                                    (
                                        int(c[u, v]),
                                        int(c[u, w1]),
                                        int(c[u, w2]),
                                        int(c[w1, v]),
                                        int(c[w2, v]),
                                        int(c[w1, w2]),
                                    )
                                    for w1 in range(n)
                                )
                            )
                            for w2 in range(n)
                        )
                    )
                signatures[-1].append((int(c[u, v]), multi))
    unique = {s: i for i, s in enumerate(sorted(set(sum(signatures, []))))}
    return [
        np.array([unique[s] for s in sig]).reshape(c.shape)
        for sig, c in zip(signatures, colors, strict=True)
    ], len(unique)


def same_partition(left: list[np.ndarray], right: list[np.ndarray]) -> bool:
    a = np.concatenate([x.flatten() for x in left])
    b = np.concatenate([x.flatten() for x in right])
    return np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])


def run(graphs: tuple[nx.Graph, nx.Graph], max_rounds: int = 6) -> dict:
    colors, count = initialize(graphs)
    trace, first, stable = [], None, None
    for r in range(max_rounds + 1):
        histograms = [np.bincount(c.flatten(), minlength=count) for c in colors]
        equal = np.array_equal(*histograms)
        trace.append(
            {
                "round": r,
                "joint_colors": count,
                "histograms_equal": bool(equal),
                "graph_histograms": [h.tolist() for h in histograms],
            }
        )
        if not equal:
            first = r
        if stable is not None or not equal or r == max_rounds:
            break
        colors, new_count = refine(colors, 2)
        # The old color is retained, so equal UNION color counts prove stability.
        if new_count == count:
            stable = r + 1
        count = new_count
    return {"first_separating_round": first, "stable_round": stable, "trace": trace}


def validate() -> dict:
    for seed in range(5):
        rng = np.random.default_rng(seed)
        matrices = [rng.integers(0, 4, size=(5, 5)) for _ in range(2)]
        graphs = (
            nx.gnp_random_graph(5, 0.3, seed=seed),
            nx.gnp_random_graph(5, 0.5, seed=seed + 5),
        )
        for starting in (matrices, initialize(graphs)[0]):
            for t in (1, 2):
                fast, literal = starting, starting
                for _ in range(3):
                    fast, nf = refine(fast, t)
                    literal, nl = literal_refine(literal, t)
                    assert nf == nl and same_partition(fast, literal)
    graph = nx.gnp_random_graph(9, 0.5, seed=14)
    relabeled = nx.relabel_nodes(graph, {i: (7 * i + 2) % 9 for i in graph})
    assert run((graph, relabeled))["first_separating_round"] is None
    for graph in (nx.empty_graph(1), nx.empty_graph(3), nx.complete_graph(3)):
        assert run((graph, graph))["stable_round"] == 1
    return {
        "independent_literal_checks": (
            "five random graph pairs and five asymmetric color-table pairs; "
            "t=1,2; three rounds each"
        ),
        "t1_reference": "ordinary joint 2-FWL sorted replacement-pair multisets",
        "isomorphic_relabeling_control": "passed",
        "incomplete_atomic_palette_controls": "passed",
    }


def graph_record(graph: nx.Graph) -> dict:
    nodes = sorted(graph, key=repr)
    index = {v: i for i, v in enumerate(nodes)}
    edges = sorted(tuple(sorted((index[u], index[v]))) for u, v in graph.edges())
    payload = {"n": len(nodes), "edges": edges}
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**payload, "labels": [repr(v) for v in nodes], "sha256_n_and_edges": digest}


def line_check(graphs: tuple[nx.Graph, nx.Graph], depth: int) -> dict:
    result = compare_ilg_wl(
        graphs[0].edges(),
        graphs[1].edges(),
        left_nodes=graphs[0].nodes(),
        right_nodes=graphs[1].nodes(),
        paper_k=3,
        line_depth=depth,
        rounds=4,
    ).to_dict()
    return {
        "depth": depth,
        "order": result["left_order"],
        "first_separating_round": result["first_separating_round"],
        "stable_round": result["rounds_executed"] if result["stable"] else None,
        "joint_colors": [r["colors"] for r in result["round_trace"]],
        "histograms_equal": [not r["distinguished"] for r in result["round_trace"]],
        "backend": result["backend"],
        "exactness": result["exactness"],
    }


def block_cliques(graph: nx.Graph) -> dict:
    blocks = [set(node[1]) for node in graph if node[0] == "block"]
    counts = dict.fromkeys(("four_concurrent", "exactly_three_concurrent", "pasch"), 0)
    for chosen in combinations(blocks, 4):
        if not all(left & right for left, right in combinations(chosen, 2)):
            continue
        if set.intersection(*chosen):
            counts["four_concurrent"] += 1
        elif any(set.intersection(*triple) for triple in combinations(chosen, 3)):
            counts["exactly_three_concurrent"] += 1
        else:
            multiplicities = Counter(x for block in chosen for x in block)
            assert len(multiplicities) == 6 and set(multiplicities.values()) == {2}
            counts["pasch"] += 1
    assert counts["four_concurrent"] == 195 and counts["exactly_three_concurrent"] == 260
    return {"four_clique_types": counts, "total_four_cliques": sum(counts.values())}


def build() -> dict:
    witnesses = {}
    for name, graphs, expected, prior_ilg in (
        (
            "sts13",
            sts_pair(),
            [3, 9, 26],
            {
                "joint_colors": [3, 5, 7, 7],
                "histograms_equal": [True] * 4,
                "stable_round": 3,
                "first_separating_round": None,
            },
        ),
        (
            "compressed_k5",
            parity_pair(),
            [3, 5, 5],
            {
                "joint_colors": [3, 8, 46],
                "histograms_equal": [True, True, False],
                "stable_round": None,
                "first_separating_round": 2,
            },
        ),
    ):
        assert all(nx.is_connected(g) for g in graphs)
        n, m = len(graphs[0]), graphs[0].number_of_edges()
        assert (n, m) == ((39, 78) if name == "sts13" else (40, 320))
        assert graphs[1].number_of_edges() == m
        result = run(graphs)
        assert [row["joint_colors"] for row in result["trace"]] == expected
        assert result["first_separating_round"] == (2 if name == "sts13" else None)
        assert result["stable_round"] == (None if name == "sts13" else 2)
        line = line_check(graphs, 1)
        assert all(line[k] == v for k, v in prior_ilg.items())
        witnesses[name] = {
            "graphs": [graph_record(g) for g in graphs],
            "feng_2_2": result,
            "ilg_3wl": line,
            "resources_per_graph": {
                "n": n,
                "m": m,
                "feng22_stored_colors": n * n,
                "ilg_depth1_top_only_stored_colors": m * m,
                "feng22_literal_color_entries_per_update": 6 * n**4,
                "ilg_depth1_top_only_literal_color_entries_per_update": 2 * m**3,
            },
        }
        if name == "sts13":
            second = line_check(graphs, 2)
            assert second["order"] == 273 and second["first_separating_round"] == 2
            assert second["joint_colors"] == [3, 7, 41]
            counts = [block_cliques(g) for g in graphs]
            assert [c["total_four_cliques"] for c in counts] == [468, 463]
            witnesses[name]["ilg_depth2"] = second
            witnesses[name]["block_intersection_four_cliques"] = counts
            witnesses[name]["resources_per_graph"].update(
                ilg_depth2_top_only_stored_colors=273**2,
                ilg_depth2_top_only_literal_color_entries_per_update=2 * 273**3,
            )
        else:
            cliques = [sum(len(c) == 5 for c in nx.enumerate_all_cliques(g)) for g in graphs]
            assert cliques == [64, 0]
            witnesses[name]["feng_2_3_inference"] = {
                "status": "structural deduction, not an executed refinement",
                "five_clique_counts": cliques,
                "separates_after_one_round": True,
                "reason": (
                    "The ten atomic pair colors of (u,v,w1,w2,w3) identify ordered "
                    "5-cliques; nested multiset sums recover their number"
                ),
                "literal_color_entries_per_graph_per_update": 10 * n**5,
            }
    return {
        "schema": "ilg-tower.feng22-incomparability.v1",
        "scope": (
            "Fixed depth-one ILG-3-WL versus fixed (2,2)-FWL; no claim for arbitrary depth or t"
        ),
        "definition": {
            "leaf": ["c(u,v)", "c(u,w1)", "c(u,w2)", "c(w1,v)", "c(w2,v)", "c(w1,w2)"],
            "aggregation": "multiset over w1, then multiset over w2; retain old color",
            "source": "Feng et al. (NeurIPS 2023), equation (6) and Definition A.2",
            "url": (
                "https://papers.nips.cc/paper_files/paper/2023/file/1cac8326ce3fbe79171db9754211530c-Paper-Conference.pdf"
            ),
        },
        "validation": validate(),
        "witnesses": witnesses,
        "construction": {
            "source": PRIOR_SOURCE,
            "sts13_generators": [[0, 1, 4], [0, 2, 7]],
            "removed_pasch": REMOVED,
            "added_pasch": ADDED,
            "parity": (
                "Eight parity-constrained 4-bit states per K5 vertex; agree on "
                "shared edge; all even versus one odd"
            ),
        },
        "resource_scope": (
            "Analytic counts, one graph and one synchronous update; top-only "
            "ILG; excludes construction, root adapter state, old/new copies, "
            "sorting and workspace; not wall times or peak bytes. Feng's old "
            "leaf color can be factored out, reducing 6n^4 to 5n^4+O(n^2)"
        ),
        "verifier_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "line_verifier_sources": {
            str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
            for path in (
                ROOT / "src/ilg_tower" / name
                for name in ("exact.py", "coherent.py", "graphs.py", "growth.py")
            )
        },
        "dependencies": {"numpy": np.__version__, "networkx": nx.__version__},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for name, witness in result["witnesses"].items():
        print(name, witness["feng_2_2"])
    print(args.output)
