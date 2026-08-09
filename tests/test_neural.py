from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import GraphResourceError, LineGraphLimits, index_graph  # noqa: E402
from ilg_tower.neural import (  # noqa: E402
    BilinearPairLayer,
    CumulativeILG3Model,
    FactoredJointPairLayer,
    LevelInput,
    relation_codes_from_adjacency,
    relation_codes_from_endpoints,
    uncolored_level_inputs,
)
from ilg_tower.neural.layers import estimated_dense_bytes  # noqa: E402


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


def test_bilinear_layer_is_permutation_equivariant() -> None:
    torch.manual_seed(11)
    layer = BilinearPairLayer(3).double()
    states = torch.randn(5, 5, 3, dtype=torch.float64)
    permutation = torch.tensor([3, 0, 4, 1, 2])
    expected = layer(states)[permutation][:, permutation]
    observed = layer(states[permutation][:, permutation])
    assert torch.allclose(observed, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("backend", ["factored", "bilinear"])
def test_cumulative_model_runs_all_depths(backend: str) -> None:
    torch.manual_seed(13)
    root_codes = torch.tensor([[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    line_codes = torch.tensor([[0, 1], [1, 0]])
    levels = [
        LevelInput(torch.ones(3, 1), root_codes),
        LevelInput(torch.ones(2, 1), line_codes),
    ]
    model = CumulativeILG3Model(
        1,
        4,
        2,
        max_depth=1,
        refinement_layers=2,
        backend=backend,
        pair_chunk_size=2,
    )
    output = model(levels)
    assert output.shape == (2,)
    assert bool(torch.isfinite(output).all())


def test_uncolored_inputs_use_recursive_endpoint_relations() -> None:
    graph = index_graph([(0, 1), (1, 2), (2, 3)], nodes=range(4))
    levels = uncolored_level_inputs(graph, 2)
    assert [level.object_features.shape[0] for level in levels] == [4, 3, 2]
    assert torch.equal(levels[1].relation_codes, torch.tensor([[0, 1, 2], [1, 0, 1], [2, 1, 0]]))


def test_neural_final_level_does_not_construct_unused_line_adjacency() -> None:
    # L(K1,6) has six vertices but 15 edges.  The final neural level only needs
    # the six root-edge parent rows, so a ten-edge construction cap is enough.
    star = index_graph((0, leaf) for leaf in range(1, 7))
    levels = uncolored_level_inputs(
        star,
        1,
        limits=LineGraphLimits(max_vertices=10, max_edges=10),
    )

    assert [level.object_features.shape[0] for level in levels] == [7, 6]
    assert levels[1].relation_codes.shape == (6, 6)


def test_neural_pair_state_guard_runs_before_quadratic_input_allocation() -> None:
    graph = index_graph([(0, 1), (1, 2), (2, 3)], nodes=range(4))
    with pytest.raises(GraphResourceError, match="16 pair states"):
        uncolored_level_inputs(graph, 1, max_pair_states=15)


@pytest.mark.parametrize("bad_limit", [True, -1, 4.5])
def test_neural_pair_state_limit_requires_a_nonnegative_integer(bad_limit: object) -> None:
    with pytest.raises(ValueError, match="max_pair_states"):
        uncolored_level_inputs(
            index_graph([]),
            0,
            max_pair_states=bad_limit,  # type: ignore[arg-type]
        )


def test_dense_tensor_component_estimate_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="pair_chunk_size"):
        estimated_dense_bytes(4, 8, pair_chunk_size=0)
    with pytest.raises(ValueError, match="message_dim"):
        estimated_dense_bytes(4, 8, message_dim=-1)
    with pytest.raises(ValueError, match="order"):
        estimated_dense_bytes(4.0, 8)  # type: ignore[arg-type]


def test_bilinear_layer_rejects_zero_widths() -> None:
    with pytest.raises(ValueError, match="state_dim"):
        BilinearPairLayer(0)
    with pytest.raises(ValueError, match="message_dim"):
        BilinearPairLayer(4, message_dim=0)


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
