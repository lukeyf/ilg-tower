from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ilg_tower.neural import (  # noqa: E402
    FactoredJointPairLayer,
    relation_codes_from_adjacency,
    relation_codes_from_endpoints,
)


def _naive_factored_layer(layer, states, features, codes):
    n = states.shape[0]
    rel = layer.relation_embedding(codes)
    rows = []
    for i in range(n):
        columns = []
        for j in range(n):
            messages = []
            for g in range(n):
                value = torch.cat((features[g], rel[g, i], rel[g, j], states[g, j], states[i, g]))
                hidden = layer.message_activation(layer.message_first(value))
                messages.append(layer.message_second(hidden))
            aggregate = torch.stack(messages).sum(dim=0)
            update = layer.update(torch.cat((states[i, j], aggregate)))
            columns.append(states[i, j] + update if layer.residual else update)
        rows.append(torch.stack(columns))
    return torch.stack(rows)


def test_endpoint_relation_codes() -> None:
    endpoints = torch.tensor([[0, 1], [1, 2], [3, 4]], dtype=torch.long)
    observed = relation_codes_from_endpoints(endpoints)
    expected = torch.tensor([[0, 1, 2], [1, 0, 2], [2, 2, 0]])
    assert torch.equal(observed, expected)


@pytest.mark.parametrize(
    "endpoints, message",
    [
        (torch.tensor([[0.5, 1.5], [1.1, 2.1]]), "integer"),
        (torch.tensor([[False, True]]), "integer"),
        (torch.tensor([[1, 1]]), "loops"),
        (torch.tensor([[0, 1], [1, 0]]), "duplicate"),
    ],
)
def test_endpoint_relations_reject_inputs_that_change_the_simple_graph(endpoints, message):
    with pytest.raises(ValueError, match=message):
        relation_codes_from_endpoints(endpoints)


def test_endpoint_relations_accept_integer_widths_orientations_and_empty_input():
    expected = torch.tensor([[0, 1, 2], [1, 0, 2], [2, 2, 0]])
    for dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
        endpoints = torch.tensor([[1, 0], [1, 2], [4, 3]], dtype=dtype)
        assert torch.equal(relation_codes_from_endpoints(endpoints), expected)
        assert relation_codes_from_endpoints(torch.empty((0, 2), dtype=dtype)).shape == (0, 0)


def test_adjacency_relation_codes() -> None:
    adjacency = torch.tensor([[False, True, False], [True, False, True], [False, True, False]])
    assert torch.equal(
        relation_codes_from_adjacency(adjacency),
        torch.tensor([[0, 1, 2], [1, 0, 1], [2, 1, 0]]),
    )


def test_factored_layer_matches_unfactored_outputs_and_gradients() -> None:
    torch.manual_seed(7)
    layer = FactoredJointPairLayer(
        4,
        3,
        message_dim=5,
        relation_dim=2,
        pair_chunk_size=3,
        residual=True,
    ).double()
    states_a = torch.randn(4, 4, 4, dtype=torch.float64, requires_grad=True)
    states_b = states_a.detach().clone().requires_grad_(True)
    features_a = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    features_b = features_a.detach().clone().requires_grad_(True)
    codes = torch.tensor(
        [[0, 1, 2, 2], [1, 0, 1, 2], [2, 1, 0, 1], [2, 2, 1, 0]],
        dtype=torch.long,
    )
    factored = layer(states_a, features_a, codes)
    naive = _naive_factored_layer(layer, states_b, features_b, codes)
    assert torch.allclose(factored, naive, atol=1e-11, rtol=1e-11)
    factored.square().sum().backward()
    naive.square().sum().backward()
    assert torch.allclose(states_a.grad, states_b.grad, atol=1e-10, rtol=1e-10)
    assert torch.allclose(features_a.grad, features_b.grad, atol=1e-10, rtol=1e-10)


def test_optional_neural_import_has_an_actionable_torch_error() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(source_root), environment.get("PYTHONPATH", "")))
    )
    script = """
import importlib.abc
import sys

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return None

sys.meta_path.insert(0, BlockTorch())
import ilg_tower.neural
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "install `ilg-tower[neural]`" in completed.stderr
