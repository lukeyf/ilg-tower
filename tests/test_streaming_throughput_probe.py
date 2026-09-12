"""Small CPU fixtures for performance-probe semantics, never capacity claims."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.neural import probe_streaming_throughput as probe
from experiments.neural.probe_streaming_throughput import (
    differences,
    main,
    measure_case,
    state_digest,
)
from experiments.neural.run_canonical_fourier import construct_encoder, predict
from ilg_tower.graphs import index_graph
from ilg_tower.neural.cell_scale import adam_parameters, apply_cell_scale
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder


def small_views():
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    action = [np.array([1, 0, 2, 3, 4])]
    base = build_fourier_backend(
        graph, action, depth=3, transform_chunk_entries=32, product_channel_chunk=1
    )
    family = FourierRelabelFamily(base, graph)
    permutation = np.array([4, 2, 0, 3, 1])
    mapped = index_graph(np.sort(permutation[graph.endpoints], axis=1).tolist(), nodes=range(5))
    first, second = family.relabel(graph, np.arange(5)), family.relabel(mapped, permutation)
    return dict(
        main0=first,
        main1=second,
        reliability0=first,
        reliability1=second,
        dense1=build_line_backend(mapped, depth=3),
    )


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "jointilg3"])
def test_rows_channels_outputs_and_all_gradients_match_unstreamed(kind):
    views = small_views()
    torch.manual_seed(873)
    template = construct_encoder(kind, hidden_dim=4, layers=2).double()
    reference = deepcopy(template)
    expected = predict(reference, views["dense1"], kind)
    cotangent = torch.linspace(-0.2, 0.7, 16, dtype=torch.float64)
    expected.backward(cotangent)
    for rows, channels in ((7, 1), (31, 1), (7, 2), (7, 4)):
        actual_model = StreamingEncoder(
            deepcopy(template), row_chunk_size=rows, channel_chunk_size=channels
        )
        actual = predict(actual_model, views["main1"], kind)
        actual.backward(cotangent)
        torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)
        for (name, p), (other, q) in zip(
            actual_model.encoder.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert name == other
            assert p.grad is not None and q.grad is not None
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-6, msg=name)


def test_complete_training_step_and_eval_leave_template_unchanged():
    views = small_views()
    torch.manual_seed(71)
    template = construct_encoder("g2n2", hidden_dim=4, layers=2).double()
    initial = state_digest(template.state_dict())
    reference = deepcopy(template)
    optimizer = torch.optim.Adam(reference.parameters(), lr=1e-4, weight_decay=1e-4)
    predictions = torch.stack(
        [predict(reference, views[label], "g2n2") for label in ("main0", "main1")]
    )
    loss = F.cosine_embedding_loss(
        predictions[:1], predictions[1:], predictions.new_tensor([-1]), margin=0.0
    )
    loss.backward()
    expected_gradients = {name: p.grad.clone() for name, p in reference.named_parameters()}
    optimizer.step()
    record, payload = measure_case(
        template,
        views,
        backbone="g2n2",
        phase="train",
        rows=7,
        channels=1,
        device=torch.device("cpu"),
    )
    assert record["optimizer_steps"] == 1 and record["gradients_measured"]
    assert record["final_parameters_finite"]
    assert record["view_labels"] == ["main0", "main1"]
    torch.testing.assert_close(payload["predictions"], predictions, atol=1e-8, rtol=1e-8)
    for name, expected in expected_gradients.items():
        torch.testing.assert_close(payload["gradients"][name], expected, atol=2e-6, rtol=2e-6)
    for name, expected in reference.state_dict().items():
        torch.testing.assert_close(payload["final_state"][name], expected, atol=1e-8, rtol=1e-8)
    evaluation, outputs = measure_case(
        template,
        views,
        backbone="g2n2",
        phase="eval",
        rows=31,
        channels=4,
        device=torch.device("cpu"),
    )
    assert evaluation["optimizer_steps"] == 0 and not evaluation["gradients_measured"]
    assert outputs["predictions"].shape == (4, 16) and not outputs["gradients"]
    assert state_digest(template.state_dict()) == initial
    assert state_digest(outputs["final_state"]) == initial


def test_default_only_previews_and_training_wide_channels_are_rejected(capsys):
    assert main([]) == 0
    assert '"phase": null' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--phase", "train", "--channel-tiles", "2"])


def test_difference_report_keeps_nonfinite_and_inventory_mismatch_explicit():
    result = differences({"x": torch.tensor([1.0, 2.0])}, {"x": torch.tensor([1.0, 1.0])})
    assert result["x"]["max_absolute"] == 1.0 and not result["x"]["bitwise_equal"]
    assert not differences({"x": torch.tensor([float("nan")])}, {"x": torch.tensor([1.0])})["x"][
        "finite"
    ]
    with pytest.raises(ValueError):
        differences({"x": torch.ones(1)}, {})


def test_default_cuda_is_resolved_before_allocator_cap(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(total_memory=85_000_000_000),
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device: calls.append((fraction, device)),
    )
    monkeypatch.setattr(probe, "file_sha256", lambda path: "wrong-dataset")
    with pytest.raises(ValueError, match="official dataset"):
        main(["--phase", "eval", "--out", str(tmp_path / "new-probe")])
    assert len(calls) == 1 and calls[0][1] == torch.device("cuda:3")
    assert calls[0][0] == pytest.approx(80 / 85)


def test_nonfinite_adam_parameter_state_is_rejected(monkeypatch):
    def invalid_step(optimizer):
        with torch.no_grad():
            optimizer.param_groups[0]["params"][0].fill_(float("inf"))

    monkeypatch.setattr(torch.optim.Adam, "step", invalid_step)
    template = construct_encoder("g2n2", hidden_dim=4, layers=2).double()
    with pytest.raises(FloatingPointError, match="final parameter state after Adam"):
        measure_case(
            template,
            small_views(),
            backbone="g2n2",
            phase="train",
            rows=7,
            channels=1,
            device=torch.device("cpu"),
        )


def test_scaled_probe_uses_scaled_adam_and_single_view_is_explicit():
    views = small_views()
    torch.manual_seed(712)
    template = construct_encoder("g2n2", hidden_dim=4, layers=2).double()
    scale = apply_cell_scale(template, carrier_order=2048, reference_order=1024)
    reference = StreamingEncoder(deepcopy(template), row_chunk_size=7, channel_chunk_size=1)
    optimizer = torch.optim.Adam(
        adam_parameters(reference.encoder, scale, learning_rate=1e-4),
        lr=1e-4,
        weight_decay=1e-4,
    )
    predicted = [predict(reference, views[label], "g2n2") for label in ("main0", "main1")]
    F.cosine_embedding_loss(
        predicted[0][None], predicted[1][None], predicted[0].new_tensor([-1]), margin=0.0
    ).backward()
    optimizer.step()
    _, payload = measure_case(
        template,
        views,
        backbone="g2n2",
        phase="train",
        rows=7,
        channels=1,
        device=torch.device("cpu"),
        cell_scale=scale,
    )
    for name, parameter in reference.encoder.state_dict().items():
        torch.testing.assert_close(payload["final_state"][name], parameter, atol=0, rtol=0)
    record, payload = measure_case(
        template,
        views,
        backbone="g2n2",
        phase="eval",
        rows=7,
        channels=1,
        device=torch.device("cpu"),
        cell_scale=scale,
        evaluation_views=1,
    )
    assert record["view_labels"] == ["main0"]
    assert payload["predictions"].shape == (1, 16)
