"""Tracing samples existing execution without retaining full pair states."""

from copy import deepcopy

import pytest
import torch

from experiments.neural.run_canonical_fourier import construct_encoder
from experiments.neural.trace_g2_roundoff import trace_forward
from ilg_tower.graphs import index_graph
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.streaming_executor import StreamingEncoder


@pytest.mark.parametrize("scaled", [False, True])
def test_trace_matches_production_and_samples_the_same_rows_across_tiles(scaled):
    graph = index_graph([(0, 1), (1, 2)], nodes=range(3))
    backend = build_line_backend(graph, depth=0)
    torch.manual_seed(137)
    encoder = construct_encoder("g2n2", hidden_dim=3, layers=2).double()
    if scaled:
        from ilg_tower.neural.cell_scale import apply_cell_scale

        apply_cell_scale(encoder, carrier_order=backend.order, reference_order=1)
    original = deepcopy(encoder)
    with torch.no_grad():
        expected = StreamingEncoder(original, row_chunk_size=3, channel_chunk_size=1)(backend)
    rng = torch.get_rng_state().clone()
    actual, detail = trace_forward(encoder, backend, rows=3, channels=1, sample_count=4)
    repeated, _ = trace_forward(encoder, backend, rows=3, channels=1, sample_count=4)
    wider, _ = trace_forward(encoder, backend, rows=3, channels=2, sample_count=4)
    assert torch.equal(actual["output"], expected)
    assert torch.equal(rng, torch.get_rng_state())
    assert detail["pair_sample_indices"] == [0, 2, 5, 8]
    assert set(detail["stage_seconds"]) == {"initial", "layer1", "layer2", "head"}
    for key in actual:
        assert actual[key].device.type == "cpu"
        assert torch.equal(actual[key], repeated[key])
        torch.testing.assert_close(actual[key], wider[key], atol=1e-8, rtol=1e-8)
        if key.endswith(("pair_sample", "pair_pre_sine")):
            assert actual[key].shape[0] == 4
        if key.endswith(("nodes", "node_pre_sine")):
            assert actual[key].shape[0] == 3
    for first, second in zip(encoder.parameters(), original.parameters(), strict=True):
        assert torch.equal(first, second)
