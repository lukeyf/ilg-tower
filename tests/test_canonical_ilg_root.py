"""The root control keeps the frozen positive-depth scientific protocol."""
import ast
from pathlib import Path

import networkx as nx
import pytest
import torch

from experiments.neural import run_canonical_ilg as original
from experiments.neural import run_canonical_ilg_root as root
from ilg_tower import index_graph


def test_root_entrypoint_changes_only_documentation_and_allowed_depth():
    # Fail closed if either frozen copy drifts in initialization, optimization,
    # the 128-view cohorts, statistic, reliability check, or result binding.
    old = Path(original.__file__).read_text()
    new = Path(root.__file__).read_text()
    new = new.replace('choices=(0,),required=True)', 'choices=(1,2),required=True)')
    old_tree, new_tree = ast.parse(old), ast.parse(new)
    old_tree.body.pop(0)
    new_tree.body.pop(0)
    assert ast.dump(old_tree) == ast.dump(new_tree)
    assert root.source_hash() != original.source_hash()


@pytest.mark.parametrize('depth', [0, 1, 2])
def test_carrier_matches_explicit_graph_including_isolated_vertex(depth):
    graph = nx.Graph([(0, 1), (1, 2), (1, 3), (3, 4)])
    graph.add_node(5)
    indexed = index_graph(list(graph.edges()), nodes=range(len(graph)))
    got = root.build_line_backend(indexed, depth=depth, kind='dense').relations
    explicit = graph
    for _ in range(depth):
        # Relabel after each transform so the next edge order matches the
        # implementation's lexicographically ordered endpoint convention.
        vertices = sorted(tuple(sorted(edge)) for edge in explicit.edges())
        edges = [(i, j) for i, e in enumerate(vertices)
                 for j, f in enumerate(vertices) if i < j and set(e) & set(f)]
        explicit = nx.Graph()
        explicit.add_nodes_from(range(len(vertices)))
        explicit.add_edges_from(edges)
    expected = torch.full((len(explicit), len(explicit)), 2, dtype=got.dtype)
    expected.fill_diagonal_(0)
    for i, j in explicit.edges():
        expected[i, j] = expected[j, i] = 1
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert got.shape[0] == (6, 4, 4)[depth]


def test_seeded_preceding_constructions_and_profile_are_unchanged():
    def sequence(worker):
        torch.manual_seed(100)
        # The runner constructs one preceding model and advances by pair ID.
        worker.construct()
        models = [worker.construct() for _ in range(3)]
        return models, torch.random.get_rng_state()

    expected, old_rng = sequence(original)
    actual, new_rng = sequence(root)
    torch.testing.assert_close(new_rng, old_rng, rtol=0, atol=0)
    for left, right in zip(actual, expected, strict=True):
        assert left.state_dict().keys() == right.state_dict().keys()
        for name, value in left.state_dict().items():
            torch.testing.assert_close(value, right.state_dict()[name], rtol=0, atol=0)
    assert root.profile_for_arm('norm-fast-sorted-readout') == original.profile_for_arm(
        'norm-fast-sorted-readout')
