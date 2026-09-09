"""Measure a backward prefix; deliberately stop before a full training step.

The model executes unchanged until the first large Fourier product VJP returns.
Only orchestration is patched. The resulting peak is an observed lower bound
on the complete-step peak, not a certificate that training fits.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from experiments.neural import benchmark_backbones as benchmark
from ilg_tower.neural import streaming_extra_layers as extra


class JointMemoryProbeComplete(RuntimeError):
    pass


started = time.monotonic()
events = []
original_layer = extra.joint_layer_vjp
original_product = extra.product_vjp
original_cell = benchmark.benchmark_cell


def record(phase):
    torch.cuda.synchronize()
    event = dict(
        phase=phase,
        elapsed_seconds=time.monotonic() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    events.append(event)
    print(json.dumps(event), flush=True)


def layer_probe(layer, norm, pairs, gradient, ops, *args, **kwargs):
    if ops.backend.pair_state_count == 150770480:
        record("first_large_layer_backward_entered")
    return original_layer(layer, norm, pairs, gradient, ops, *args, **kwargs)


def product_probe(backend, left, right, gradient):
    result = original_product(backend, left, right, gradient)
    if backend.pair_state_count == 150770480:
        record("first_large_product_backward_completed")
        raise JointMemoryProbeComplete("requested stop after one large product VJP")
    return result


def cell_probe(*args, **kwargs):
    result = original_cell(*args, **kwargs)
    if result.get("error_type") == "JointMemoryProbeComplete":
        result["status"] = "partial_memory_probe"
        result["stop_reason"] = result.pop("error")
        result.pop("error_type")
    result["probe_events"] = events
    result["probe_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["scope"] = "backward prefix only; no optimizer step or BREC score"
    result["measurement_note"] = (
        "Observed allocator peaks through the recorded stop point only. "
        "The full step, remaining channel/layer gradients and Adam are unmeasured. "
        "An 80 GB allocator cap is retained despite the conservative plan estimate."
    )
    return result


if __name__ == "__main__":
    extra.joint_layer_vjp = layer_probe
    extra.product_vjp = product_probe
    benchmark.benchmark_cell = cell_probe
    sys.exit(benchmark.main())
