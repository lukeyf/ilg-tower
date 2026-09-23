"""Controlled graph families for the measured WL cost experiment."""

from __future__ import annotations

import math

import networkx as nx


def generate(setting: dict, seed: int) -> nx.Graph:
    n, d, family = setting["n"], setting["d"], setting["family"]
    if family == "random_regular":
        graph = nx.random_regular_graph(d, n, seed=seed)
    elif family == "uniform_gnm":
        graph = nx.gnm_random_graph(n, n * d // 2, seed=seed)
    else:
        delta = setting["delta"]
        degrees = [d - delta] * (n // 2) + [d + delta] * (n // 2)
        graph = nx.havel_hakimi_graph(degrees)
        edges = graph.number_of_edges()
        # The same successful-swap budget is used for every realization.
        nx.double_edge_swap(graph, nswap=10 * edges, max_tries=100 * edges, seed=seed)
    return graph


def counts(graph: nx.Graph) -> tuple[dict, dict]:
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    degree = dict(graph.degree())
    values = list(degree.values())
    n2 = sum(math.comb(value, 2) for value in values)
    n3 = sum(math.comb(degree[u] + degree[v] - 2, 2) for u, v in graph.edges())
    orders = [n, m, n2, n3]
    mean = 2 * m / n
    stats = {
        "connected": nx.is_connected(graph),
        "component_count": nx.number_connected_components(graph),
        "edges": m,
        "degree_min": min(values),
        "degree_max": max(values),
        "degree_mean": mean,
        "degree_variance": sum((value - mean) ** 2 for value in values) / n,
        "edge_degree_product": sum(degree[u] * degree[v] for u, v in graph.edges()),
        "orders": orders,
        "line": {
            "stored_colors": [order**2 for order in orders],
            "replacement_tuples": [order**3 for order in orders],
        },
    }
    return stats, degree
