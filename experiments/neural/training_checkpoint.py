"""Atomic, bound Adam/plateau checkpoints at completed BREC batch boundaries.

Only parameters, optimizer/scheduler state, RNG, and the scalar training cursor
are retained. Graph plans and activation tapes are never serialized. Validation
uses temporary copies before any live training state or global RNG is changed.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import torch

from experiments._provenance import canonical_sha256

SCHEMA = "ilg-tower-brec-training-progress-v1"


def _binding(value):
    # Strip str subclasses (including TorchVersion) and disallow NaN/Infinity.
    try:
        result = json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("checkpoint binding must contain finite JSON data") from error
    if not isinstance(result, dict) or not isinstance(result.get("config"), dict):
        raise ValueError("checkpoint binding needs its complete config mapping")
    return result


def _finite_tree(value, *, path="state", scheduler=False):
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not bool(
            torch.isfinite(value).all()
        ):
            raise ValueError(f"nonfinite checkpoint tensor: {path}")
    elif isinstance(value, dict):
        for key, child in value.items():
            _finite_tree(child, path=f"{path}.{key}", scheduler=scheduler)
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            _finite_tree(child, path=f"{path}[{index}]", scheduler=scheduler)
    elif isinstance(value, float) and not math.isfinite(value):
        if not (
            scheduler and path in ("scheduler.best", "scheduler.mode_worse") and math.isinf(value)
        ):
            raise ValueError(f"nonfinite checkpoint scalar: {path}")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"unsupported checkpoint value: {path}")


def _cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_state(child) for child in value)
    if isinstance(value, list):
        return [_cpu_state(child) for child in value]
    return copy.deepcopy(value)


def _cursor(cursor, binding):
    names = {
        "epoch",
        "next_offset",
        "epoch_loss",
        "epoch_losses",
        "step_count",
        "training_complete",
    }
    if not isinstance(cursor, dict) or set(cursor) != names:
        raise ValueError("invalid training cursor fields")
    config = binding["config"]
    try:
        epochs, relabelings, batch_graphs = (
            config[k] for k in ("epochs", "relabelings", "batch_graphs")
        )
    except KeyError as error:
        raise ValueError("binding config needs epochs, relabelings, and batch_graphs") from error
    if (
        any(type(x) is not int or x <= 0 for x in (epochs, relabelings, batch_graphs))
        or batch_graphs % 2
    ):
        raise ValueError("invalid bound training schedule")
    epoch, offset, count = (cursor[k] for k in ("epoch", "next_offset", "step_count"))
    if any(type(x) is not int or x < 0 for x in (epoch, offset, count)):
        raise ValueError("training cursor indices must be nonnegative integers")
    if type(cursor["training_complete"]) is not bool:
        raise ValueError("training_complete must be Boolean")
    pairs = batch_graphs // 2
    if epoch > epochs or offset > relabelings or (offset % pairs and offset != relabelings):
        raise ValueError("training cursor is outside a completed batch boundary")
    losses = cursor["epoch_losses"]
    if not isinstance(losses, list) or len(losses) != epoch:
        raise ValueError("epoch must equal the number of finalized epoch losses")
    for loss in [cursor["epoch_loss"], *losses]:
        if (
            isinstance(loss, bool)
            or not isinstance(loss, (int, float))
            or not math.isfinite(loss)
            or loss < 0
        ):
            raise ValueError("loss cursor must contain finite nonnegative numbers")
    if offset == 0 and cursor["epoch_loss"] != 0:
        raise ValueError("a new epoch must have zero accumulated loss")
    if count != epoch * math.ceil(relabelings / pairs) + math.ceil(offset / pairs):
        raise ValueError("optimizer step count disagrees with the epoch/batch cursor")
    if cursor["training_complete"] and (offset != 0 or epoch == 0):
        raise ValueError("completed training must be saved after epoch finalization")
    if epoch == epochs and not cursor["training_complete"]:
        raise ValueError("maximum epochs reached without training_complete")
    return copy.deepcopy(cursor)


def _validate_states(payload, model, optimizer, scheduler):
    if not isinstance(optimizer, torch.optim.Adam):
        raise ValueError("training progress supports Adam only")
    if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        raise ValueError("training progress supports ReduceLROnPlateau only")
    state = payload["model"]
    live = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(live):
        raise ValueError("checkpoint model keys do not match")
    for name, value in state.items():
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != live[name].shape
            or value.dtype != live[name].dtype
        ):
            raise ValueError(f"checkpoint model tensor differs in shape or dtype: {name}")
    _finite_tree(state, path="model")
    opt = payload["optimizer"]
    if not isinstance(opt, dict) or set(opt) != {"state", "param_groups"}:
        raise ValueError("invalid Adam state layout")
    groups = opt["param_groups"]
    current_groups = optimizer.state_dict()["param_groups"]
    if not isinstance(groups, list) or len(groups) != len(current_groups):
        raise ValueError("Adam parameter groups differ")
    index_to_parameter = {}
    for saved, current, actual in zip(groups, current_groups, optimizer.param_groups, strict=True):
        if (
            not isinstance(saved, dict)
            or set(saved) != set(current)
            or len(saved["params"]) != len(current["params"])
        ):
            raise ValueError("Adam parameter group structure differs")
        for name in current:
            if name not in {"params", "lr"} and saved[name] != current[name]:
                raise ValueError(f"Adam fixed option differs: {name}")
        if saved["params"] != current["params"]:
            raise ValueError("Adam parameter order differs")
        if (
            isinstance(saved["lr"], bool)
            or not isinstance(saved["lr"], (int, float))
            or saved["lr"] < 0
        ):
            raise ValueError("invalid Adam learning rate")
        for index, parameter in zip(saved["params"], actual["params"], strict=True):
            if type(index) is not int or index in index_to_parameter:
                raise ValueError("Adam parameter identifiers must be unique integers")
            index_to_parameter[index] = parameter
    if not isinstance(opt["state"], dict) or not set(opt["state"]) <= set(index_to_parameter):
        raise ValueError("Adam state references an unknown parameter")
    for index, item in opt["state"].items():
        if not isinstance(item, dict) or not {"step", "exp_avg", "exp_avg_sq"} <= set(item):
            raise ValueError("incomplete Adam parameter state")
        parameter = index_to_parameter[index]
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in item and (
                not isinstance(item[name], torch.Tensor)
                or item[name].shape != parameter.shape
                or item[name].dtype != parameter.dtype
            ):
                raise ValueError(f"Adam moment shape/dtype mismatch: {name}")
            if name in item and name.endswith("sq") and bool((item[name] < 0).any()):
                raise ValueError(f"negative Adam second moment: {name}")
        step = item["step"]
        if not isinstance(step, torch.Tensor) or step.numel() != 1 or float(step) < 0:
            raise ValueError("invalid Adam step counter")
    _finite_tree(opt, path="optimizer")
    sched = payload["scheduler"]
    if not isinstance(sched, dict) or set(sched) != set(scheduler.state_dict()):
        raise ValueError("scheduler state structure differs")
    _finite_tree(sched, path="scheduler", scheduler=True)
    changing = {"best", "num_bad_epochs", "cooldown_counter", "last_epoch", "_last_lr"}
    for name, current in scheduler.state_dict().items():
        if name not in changing and sched[name] != current:
            raise ValueError(f"scheduler fixed option differs: {name}")
    for name in ("num_bad_epochs", "cooldown_counter", "last_epoch"):
        if type(sched[name]) is not int or sched[name] < 0:
            raise ValueError(f"invalid scheduler counter: {name}")
    if sched["_last_lr"] != [group["lr"] for group in groups]:
        raise ValueError("scheduler and optimizer learning rates disagree")
    rng = payload["rng"]
    if not isinstance(rng, dict) or set(rng) != {"cpu", "cuda"}:
        raise ValueError("invalid RNG state layout")
    try:
        torch.Generator(device="cpu").set_state(rng["cpu"])
        if rng["cuda"] is not None:
            if not torch.cuda.is_available() or len(rng["cuda"]) != torch.cuda.device_count():
                raise ValueError("CUDA RNG device count differs")
            for index, value in enumerate(rng["cuda"]):
                torch.Generator(device=f"cuda:{index}").set_state(value)
    except (RuntimeError, TypeError) as error:
        raise ValueError("invalid RNG state") from error
    # Native loaders validate optimizer options and scheduler coupling on
    # temporary objects. Invalid data cannot partially update the live model.
    trial_model, trial_optimizer, trial_scheduler = copy.deepcopy((model, optimizer, scheduler))
    trial_model.load_state_dict(state, strict=True)
    trial_optimizer.load_state_dict(opt)
    trial_scheduler.load_state_dict(sched)


def save_training_progress(
    path,
    *,
    binding,
    model,
    optimizer,
    scheduler,
    epoch,
    next_offset,
    epoch_loss,
    epoch_losses,
    step_count,
    training_complete=False,
):
    binding = _binding(binding)
    cursor = _cursor(
        dict(
            epoch=epoch,
            next_offset=next_offset,
            epoch_loss=epoch_loss,
            epoch_losses=epoch_losses,
            step_count=step_count,
            training_complete=training_complete,
        ),
        binding,
    )
    payload = dict(
        schema=SCHEMA,
        binding=binding,
        binding_sha256=canonical_sha256(binding),
        cursor=cursor,
        model=_cpu_state(model.state_dict()),
        optimizer=_cpu_state(optimizer.state_dict()),
        scheduler=_cpu_state(scheduler.state_dict()),
        rng={
            "cpu": torch.get_rng_state().clone(),
            "cuda": [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_initialized()
            else None,
        },
    )
    _validate_states(payload, model, optimizer, scheduler)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_training_progress(path, *, binding, model, optimizer, scheduler):
    binding = _binding(binding)
    try:
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("training checkpoint ZIP checksum mismatch")
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("training checkpoint cannot be decoded safely") from error
    expected = {
        "schema",
        "binding",
        "binding_sha256",
        "cursor",
        "model",
        "optimizer",
        "scheduler",
        "rng",
    }
    if not isinstance(payload, dict) or set(payload) != expected or payload["schema"] != SCHEMA:
        raise ValueError("unsupported training checkpoint schema")
    if payload["binding"] != binding or payload["binding_sha256"] != canonical_sha256(binding):
        raise ValueError("training checkpoint binding mismatch")
    cursor = _cursor(payload["cursor"], binding)
    _validate_states(payload, model, optimizer, scheduler)
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    torch.set_rng_state(payload["rng"]["cpu"])
    if payload["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
    return cursor
