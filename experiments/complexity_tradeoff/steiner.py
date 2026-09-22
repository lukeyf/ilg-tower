"""The two STS(13) incidence graphs used in the exact cost comparison."""

from itertools import combinations

import networkx as nx

REMOVED = ((0, 1, 4), (0, 2, 7), (1, 7, 9), (2, 4, 9))
ADDED = ((0, 1, 7), (0, 2, 4), (1, 4, 9), (2, 7, 9))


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
