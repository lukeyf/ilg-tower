"""Benchmark exact-factorized and bilinear paper-3 pair layers.

For small carriers, the runner also evaluates a vectorized literal form of
the unrestricted joint-message recurrence with the *same parameters* as the
factored layer. Output parity is checked before timings are recorded.
"""

from __future__ import annotations

import argparse
import statistics
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    runtime_metadata,
    source_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-neural-scaling-v1"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/scaling/run_neural.py",
    "src/ilg_tower/neural/layers.py",
)


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    required = {
        "schema_version",
        "experiment_id",
        "orders",
        "literal_max_order",
        "hidden_dim",
        "object_dim",
        "relation_dim",
        "pair_chunk_size",
        "dtype",
        "device",
        "warmup",
        "repeats",
        "backward",
        "output",
    }
    if set(raw) != required:
        raise ValueError(
            f"neural scaling config keys must be exactly {sorted(required)}, got {sorted(raw)}"
        )
    if raw["schema_version"] != 1:
        raise ValueError("unsupported neural scaling schema")
    if not isinstance(raw["orders"], list) or not raw["orders"]:
        raise ValueError("orders must be a nonempty array")
    if any(type(order) is not int or order < 1 for order in raw["orders"]):
        raise ValueError("orders must contain positive integers")
    for key, minimum in (
        ("literal_max_order", 0),
        ("hidden_dim", 1),
        ("object_dim", 1),
        ("relation_dim", 1),
        ("pair_chunk_size", 1),
        ("warmup", 0),
        ("repeats", 1),
    ):
        if type(raw[key]) is not int or raw[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if raw["dtype"] not in {"float32", "float64"}:
        raise ValueError("dtype must be float32 or float64")
    if raw["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps")
    if type(raw["backward"]) is not bool:
        raise ValueError("backward must be Boolean")
    return raw


def _resolve_device(requested: str):
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def _synchronize(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _literal_factored_forward(layer, pair_states, object_features, relation_codes):
    """Vectorized literal recurrence used only as a small-order benchmark."""

    import torch
    from torch.nn import functional as functional

    order = int(pair_states.shape[0])
    relation_vectors = layer.relation_embedding(relation_codes)
    object_route = object_features[None, None, :, :].expand(order, order, order, -1)
    relation_gi = relation_vectors.transpose(0, 1)[:, None, :, :].expand(order, order, order, -1)
    relation_gj = relation_vectors.permute(1, 0, 2)[None, :, :, :].expand(order, order, order, -1)
    state_gj = pair_states.permute(1, 0, 2)[None, :, :, :].expand(order, order, order, -1)
    state_ig = pair_states[:, None, :, :].expand(order, order, order, -1)
    messages = torch.cat((object_route, relation_gi, relation_gj, state_gj, state_ig), dim=-1)
    hidden = layer.message_activation(layer.message_first(messages))
    aggregated = layer.message_second(hidden).sum(dim=2)
    updated = layer.update(torch.cat((pair_states, aggregated), dim=-1))
    return pair_states + updated if layer.residual else updated


def _time_operation(
    operation: Callable[[], Any],
    *,
    parameters,
    input_tensors,
    backward: bool,
    warmup: int,
    repeats: int,
    device,
) -> dict[str, float | list[float]]:
    import torch

    timings: list[float] = []
    for iteration in range(warmup + repeats):
        for parameter in parameters:
            parameter.grad = None
        for tensor in input_tensors:
            tensor.grad = None
        _synchronize(device)
        started = time.perf_counter()
        output = operation()
        if backward:
            output.square().mean().backward()
        _synchronize(device)
        elapsed = time.perf_counter() - started
        if iteration >= warmup:
            timings.append(elapsed)
        del output
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "median_seconds": statistics.median(timings),
        "minimum_seconds": min(timings),
        "samples_seconds": timings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/neural_scaling.toml"))
    parser.add_argument("--output", type=Path, help="Override the config output path.")
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    output = args.output or Path(config["output"])

    import torch

    from ilg_tower.neural import BilinearPairLayer, FactoredJointPairLayer
    from ilg_tower.neural.layers import estimated_dense_bytes

    device = _resolve_device(config["device"])
    dtype = getattr(torch, config["dtype"])
    torch.manual_seed(20260809)
    records: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    for order in config["orders"]:
        states = torch.randn(
            order,
            order,
            config["hidden_dim"],
            device=device,
            dtype=dtype,
            requires_grad=config["backward"],
        )
        features = torch.randn(
            order,
            config["object_dim"],
            device=device,
            dtype=dtype,
            requires_grad=config["backward"],
        )
        codes = torch.randint(0, 3, (order, order), device=device)
        codes.fill_diagonal_(0)
        factored = FactoredJointPairLayer(
            config["hidden_dim"],
            config["object_dim"],
            relation_dim=config["relation_dim"],
            pair_chunk_size=config["pair_chunk_size"],
        ).to(device=device, dtype=dtype)
        bilinear = BilinearPairLayer(config["hidden_dim"]).to(device=device, dtype=dtype)

        factored_time = _time_operation(
            lambda factored=factored, states=states, features=features, codes=codes: factored(
                states, features, codes
            ),
            parameters=tuple(factored.parameters()),
            input_tensors=(states, features),
            backward=config["backward"],
            warmup=config["warmup"],
            repeats=config["repeats"],
            device=device,
        )
        bilinear_time = _time_operation(
            lambda bilinear=bilinear, states=states: bilinear(states),
            parameters=tuple(bilinear.parameters()),
            input_tensors=(states,),
            backward=config["backward"],
            warmup=config["warmup"],
            repeats=config["repeats"],
            device=device,
        )
        literal_time = None
        parity = None
        if order <= config["literal_max_order"]:
            with torch.no_grad():
                expected = _literal_factored_forward(factored, states, features, codes)
                observed = factored(states, features, codes)
                maximum_error = float((expected - observed).abs().max().cpu())
                tolerance = 1e-9 if dtype == torch.float64 else 2e-5
                parity = {"maximum_absolute_error": maximum_error, "tolerance": tolerance}
                if maximum_error > tolerance:
                    raise AssertionError(
                        f"literal/factored mismatch at order {order}: {maximum_error}"
                    )
            literal_time = _time_operation(
                lambda factored=factored, states=states, features=features, codes=codes: (
                    _literal_factored_forward(factored, states, features, codes)
                ),
                parameters=tuple(factored.parameters()),
                input_tensors=(states, features),
                backward=config["backward"],
                warmup=config["warmup"],
                repeats=config["repeats"],
                device=device,
            )

        dtype_bytes = torch.empty((), dtype=dtype).element_size()
        literal_input_width = (
            config["object_dim"] + 2 * config["relation_dim"] + 2 * config["hidden_dim"]
        )
        records.append(
            {
                "order": order,
                "factored": factored_time,
                "bilinear": bilinear_time,
                "literal": literal_time,
                "literal_factored_parity": parity,
                "literal_to_factored_median_speedup": (
                    literal_time["median_seconds"] / factored_time["median_seconds"]
                    if literal_time is not None
                    else None
                ),
                "resource_proxy": {
                    **estimated_dense_bytes(
                        order,
                        config["hidden_dim"],
                        dtype_bytes=dtype_bytes,
                        pair_chunk_size=config["pair_chunk_size"],
                    ),
                    "literal_message_input_bytes": (order**3 * literal_input_width * dtype_bytes),
                },
            }
        )

    payload = {
        "schema": SCHEMA,
        "config": config,
        "config_sha256": canonical_sha256(config),
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "runtime": {**runtime_metadata(), "torch": torch.__version__, "device": str(device)},
        "elapsed_seconds": time.perf_counter() - started_all,
        "records": records,
    }
    atomic_write_json(output, payload)
    print(f"wrote {len(records)} neural scaling records to {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
