"""Small graph witnesses for exact resource comparisons."""

import networkx as nx


def rook_graph_4_4() -> nx.Graph:
    return nx.convert_node_labels_to_integers(nx.line_graph(nx.complete_bipartite_graph(4, 4)))


def shrikhande_graph() -> nx.Graph:
    """Cayley realization on Z4 x Z4."""

    graph = nx.Graph()
    graph.add_nodes_from(range(16))
    differences = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
    for first in range(4):
        for second in range(4):
            source = 4 * first + second
            for delta_first, delta_second in differences:
                target = 4 * ((first + delta_first) % 4) + (second + delta_second) % 4
                graph.add_edge(source, target)
    return graph
