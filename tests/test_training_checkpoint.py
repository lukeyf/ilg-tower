"""Real interrupted Adam training, bound rejection, and atomic replacement."""

import copy

import pytest

torch = pytest.importorskip("torch")

from experiments.neural.training_checkpoint import (  # noqa: E402
    load_training_progress,
    save_training_progress,
)


def objects():
    model = torch.nn.Linear(2, 2).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, foreach=False)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0)
    return model, optimizer, scheduler


def binding():
    return {
        "config": {"epochs": 2, "relabelings": 4, "batch_graphs": 4},
        "dataset": "pinned",
        "roots": ["left", "right"],
        "source": "fixed",
    }


def update(model, optimizer):
    optimizer.zero_grad(set_to_none=False)
    value = torch.randn(3, 2, dtype=torch.float64)
    loss = model(value).square().sum()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def save(path, group, **changes):
    options = dict(epoch=0, next_offset=2, epoch_loss=1.0, epoch_losses=[], step_count=1)
    options.update(changes)
    save_training_progress(
        path, binding=binding(), model=group[0], optimizer=group[1], scheduler=group[2], **options
    )


def test_interrupted_training_restores_model_adam_scheduler_cursor_and_rng(tmp_path):
    torch.manual_seed(410)
    original = objects()
    first_loss = update(*original[:2])
    path = tmp_path / "progress.pt"
    save(path, original, epoch_loss=first_loss)
    expected_draw = torch.rand(5)
    second_loss = update(*original[:2])
    original[2].step((first_loss + second_loss) / 4)
    expected_final_draw = torch.rand(5)

    restored = objects()
    cursor = load_training_progress(
        path, binding=binding(), model=restored[0], optimizer=restored[1], scheduler=restored[2]
    )
    assert cursor["next_offset"] == 2 and cursor["step_count"] == 1
    assert torch.equal(torch.rand(5), expected_draw)
    assert update(*restored[:2]) == second_loss
    restored[2].step((first_loss + second_loss) / 4)
    assert torch.equal(torch.rand(5), expected_final_draw)
    for actual, expected in zip(restored[0].parameters(), original[0].parameters(), strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(
        restored[1].state.values(), original[1].state.values(), strict=True
    ):
        assert all(torch.equal(actual[name], expected[name]) for name in expected)
    assert restored[2].state_dict() == original[2].state_dict()
    save(
        path,
        restored,
        epoch=1,
        next_offset=0,
        epoch_loss=0.0,
        epoch_losses=[(first_loss + second_loss) / 4],
        step_count=2,
        training_complete=True,
    )
    assert torch.load(path, weights_only=True)["cursor"]["training_complete"]


@pytest.mark.parametrize(
    "damage", ["binding", "cursor", "model_nan", "adam_shape", "adam_nan", "rng", "truncated"]
)
def test_invalid_checkpoint_does_not_change_live_model_optimizer_or_rng(tmp_path, damage):
    group = objects()
    update(*group[:2])
    path = tmp_path / "progress.pt"
    save(path, group)
    requested = binding()
    payload = torch.load(path, weights_only=True)
    if damage == "binding":
        requested["source"] = "different"
    elif damage == "cursor":
        payload["cursor"]["next_offset"] = 1
    elif damage == "model_nan":
        next(iter(payload["model"].values())).flatten()[0] = float("nan")
    elif damage == "adam_shape":
        next(iter(payload["optimizer"]["state"].values()))["exp_avg"] = torch.zeros(99)
    elif damage == "adam_nan":
        next(iter(payload["optimizer"]["state"].values()))["exp_avg_sq"].flatten()[0] = float("inf")
    elif damage == "rng":
        payload["rng"]["cpu"] = torch.tensor([0], dtype=torch.uint8)
    torch.save(payload, path)
    if damage == "truncated":
        path.write_bytes(path.read_bytes()[:25])
    target = objects()
    before = copy.deepcopy(target[0].state_dict())
    rng = torch.get_rng_state().clone()
    with pytest.raises((ValueError, RuntimeError)):
        load_training_progress(
            path, binding=requested, model=target[0], optimizer=target[1], scheduler=target[2]
        )
    assert all(torch.equal(value, target[0].state_dict()[key]) for key, value in before.items())
    assert not target[1].state
    assert torch.equal(torch.get_rng_state(), rng)


def test_failed_atomic_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
    group = objects()
    update(*group[:2])
    path = tmp_path / "progress.pt"
    save(path, group)
    before = path.read_bytes()

    def broken_save(payload, destination):
        destination.write(b"partial")
        raise OSError("disk failure")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError, match="disk failure"):
        save(path, group)
    assert path.read_bytes() == before
    assert sorted(item.name for item in tmp_path.iterdir()) == ["progress.pt"]
