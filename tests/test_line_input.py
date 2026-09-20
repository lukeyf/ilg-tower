from __future__ import annotations

import numpy as np
import pytest
import torch

from ilg_tower.graphs import index_graph, line_graph_once
from ilg_tower.neural.line_input import prepare_line_input


def _graph():
    return index_graph([(0, 1), (1, 2), (2, 3), (3, 0), (1, 4)], nodes=range(6))


@pytest.mark.parametrize("depth", range(4))
def test_atomic_carrier_matches_explicit_iteration_and_parent_rows(depth):
    graph = _graph()
    current, parent = graph, None
    for _ in range(depth):
        parent, current = current, line_graph_once(current)
    prepared = prepare_line_input(graph, depth=depth, retain_parent_endpoints=True)
    expected = torch.full((current.order, current.order), 2, dtype=torch.long)
    for left, right in current.iter_edges():
        expected[left, right] = expected[right, left] = 1
    expected.fill_diagonal_(0)
    torch.testing.assert_close(prepared.relation_codes, expected)
    assert prepared.order == current.order
    if parent is None:
        assert prepared.parent_endpoints is None
        assert prepared.ledger_values == ()
    else:
        np.testing.assert_array_equal(prepared.parent_endpoints.numpy(), parent.endpoints)
        assert len(prepared.ledger_values) == depth + 1
    assert prepare_line_input(graph, depth=depth).parent_endpoints is None
    torch.testing.assert_close(prepared.to("cpu").relation_codes, expected)
