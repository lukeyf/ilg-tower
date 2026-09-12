from copy import deepcopy

import torch

from experiments.neural.probe_g2_scale_signals import LABELS, measure_scale
from experiments.neural.run_canonical_fourier import construct_encoder, predict
from ilg_tower.graphs import index_graph
from ilg_tower.neural.cell_scale import apply_cell_scale
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.streaming_executor import StreamingEncoder


def test_capture_preserves_forward_template_and_rng():
    graphs = (
        index_graph([(0, 1), (1, 2), (2, 3)], nodes=range(4)),
        index_graph([(0, 1), (0, 2), (0, 3)], nodes=range(4)),
    )
    prepared = [build_line_backend(graph, depth=0) for graph in graphs]
    views = dict(zip(LABELS, (prepared[0], prepared[1], prepared[0], prepared[0]), strict=True))
    torch.manual_seed(100)
    template = construct_encoder("g2n2", hidden_dim=3, layers=2).double()
    original = {key: value.clone() for key, value in template.state_dict().items()}
    rng = torch.get_rng_state().clone()
    events = []
    for reference in (128, 16, 2):
        expected_encoder = deepcopy(template)
        apply_cell_scale(expected_encoder, carrier_order=512, reference_order=reference)
        expected = StreamingEncoder(expected_encoder, row_chunk_size=131_072).eval()
        with torch.no_grad():
            outputs = torch.stack([predict(expected, views[name], "g2n2") for name in LABELS])
        record, payload = measure_scale(
            template,
            views,
            reference_order=reference,
            carrier_order=512,
            device=torch.device("cpu"),
            progress=lambda event, payload: events.append(event),
        )
        actual = torch.stack([payload["views"][name]["embedding"] for name in LABELS])
        assert torch.equal(actual, outputs)
        for name in LABELS:
            pooled = payload["views"][name]["pooled"]
            pre_sine = payload["views"][name]["head_pre_sine"]
            assert pooled.shape == (5 + 3 * 2 * 3,)
            with torch.no_grad():
                assert torch.equal(expected_encoder.head[0](pooled), pre_sine)
                assert torch.equal(
                    expected_encoder.head(pooled), payload["views"][name]["embedding"]
                )
        assert record["statistics"]["embedding"]["own_difference_norm"] == 0
        assert set(record["statistics"]["pooled_by_layer"]) == {"initial", "1", "2"}
        assert torch.equal(rng, torch.get_rng_state())
        assert all(
            torch.equal(original[key], value) for key, value in template.state_dict().items()
        )
    assert sum(event["phase"] == "view_complete" for event in events) == 12
