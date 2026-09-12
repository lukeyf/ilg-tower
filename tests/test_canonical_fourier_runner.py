"""The official-cohort compressed profile: real equations, controls and resume."""

from copy import deepcopy

import networkx as nx
import numpy as np
import pytest
import torch

from experiments.neural.run_canonical_fourier import (
    construct_encoder,
    official_cohorts,
    predict,
    profile,
    recover_relabeling,
    train_with_checkpoint,
)
from ilg_tower.graphs import index_graph
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder


def test_official_cohorts_recover_exact_permutations_and_keep_own_controls():
    roots = [nx.path_graph(5), nx.star_graph(4)]
    raw = np.empty(51200, dtype=object)
    rng = np.random.default_rng(26)
    for name, first in (("main", 333 * 64), ("reliability", 733 * 64)):
        for j in range(4):
            source = roots[j % 2] if name == "main" else roots[1]
            p = rng.permutation(5)
            graph = nx.relabel_nodes(source, dict(enumerate(p)))
            raw[first + j] = nx.to_graph6_bytes(graph, nodes=range(5), header=False).strip()
    graphs, receipt = official_cohorts(raw, roots, 333, 2)
    assert [r["side"] for r in receipt["main"]] == [0, 1, 0, 1]
    assert [r["side"] for r in receipt["reliability"]] == [1] * 4
    assert [r["raw_index"] for r in receipt["reliability"]] == list(range(733 * 64, 733 * 64 + 4))
    for cohort in graphs.values():
        for graph, side, p in cohort:
            expected = {tuple(sorted((p[a], p[b]))) for a, b in roots[side].edges()}
            assert expected == {tuple(e) for e in graph.endpoints}
    raw[733 * 64] = nx.to_graph6_bytes(roots[0], header=False).strip()
    with pytest.raises(ValueError, match="own reliability"):
        official_cohorts(raw, roots, 333, 2)
    with pytest.raises(ValueError, match="specified root"):
        recover_relabeling(roots[0], roots[1])


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "jointilg3"])
def test_native_output_and_all_parameter_gradients_match_dense(kind):
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    action = [np.array([1, 0, 2, 3, 4])]
    base = build_fourier_backend(
        graph, action, depth=3, transform_chunk_entries=32, product_channel_chunk=1
    )
    family = FourierRelabelFamily(base, graph)
    p = np.array([4, 2, 0, 3, 1])
    mapped = index_graph(np.sort(p[graph.endpoints], axis=1).tolist(), nodes=range(5))
    view = family.relabel(mapped, p)
    dense = build_line_backend(mapped, depth=3)
    torch.manual_seed(873)
    encoder = construct_encoder(kind, hidden_dim=3, layers=2).double()
    reference = deepcopy(encoder)
    streamed = StreamingEncoder(encoder, row_chunk_size=7, channel_chunk_size=1)
    actual = predict(streamed, view, kind)
    expected = predict(reference, dense, kind)
    assert actual.shape == expected.shape == (16,)
    cotangent = torch.linspace(-0.2, 0.7, 16, dtype=torch.float64)
    actual.backward(cotangent)
    expected.backward(cotangent)
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)
    for (name, parameter), (other, target) in zip(
        encoder.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == other
        assert parameter.grad is not None and target.grad is not None
        torch.testing.assert_close(parameter.grad, target.grad, atol=2e-6, rtol=2e-6, msg=name)
    cfg = profile(kind)
    assert cfg["output_dim"] == 16 and cfg["adapter"] == "top-only"
    assert "weighted" in cfg["reduction"] and "not bitwise" in cfg["mathematical_equivalence"]
    assert cfg["output_layernorm"] == (kind == "jointilg3")


def test_resume_at_optimizer_boundary_matches_uninterrupted(tmp_path):
    torch.manual_seed(711)
    template = torch.nn.Sequential(
        torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 16)
    ).double()
    full, partial = deepcopy(template), deepcopy(template)
    inputs = torch.arange(128, dtype=torch.float64).reshape(64, 2) / 100
    cfg = dict(epochs=2, relabelings=32, batch_graphs=32, early_stop_loss=0.0)
    binding = dict(config=cfg, test_profile="deterministic optimizer-boundary recovery")
    full_dir, partial_dir = tmp_path / "full", tmp_path / "partial"
    full_dir.mkdir()
    partial_dir.mkdir()
    cursor, _, _ = train_with_checkpoint(
        full, lambda i: full(inputs[i]), binding=binding, directory=full_dir
    )
    assert cursor["training_complete"]
    cursor, _, _ = train_with_checkpoint(
        partial,
        lambda i: partial(inputs[i]),
        binding=binding,
        directory=partial_dir,
        stop_after_steps=1,
    )
    assert cursor["step_count"] == 1 and cursor["next_offset"] == 16
    assert not cursor["training_complete"]
    restored = deepcopy(template)
    cursor, _, resumed = train_with_checkpoint(
        restored, lambda i: restored(inputs[i]), binding=binding, directory=partial_dir
    )
    assert resumed == 1 and cursor["training_complete"]
    for name, value in full.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], atol=0, rtol=0)
    changed = dict(binding, config=dict(cfg, epochs=3))
    with pytest.raises(ValueError, match="binding mismatch"):
        train_with_checkpoint(
            restored, lambda i: restored(inputs[i]), binding=changed, directory=partial_dir
        )
