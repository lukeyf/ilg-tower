"""Empirical CPU tensor-storage audits, not GPU allocator measurements.

The dispatch tracer deduplicates aliases and uses C++ storage weak references,
so a view cannot make a still-live allocation disappear from the accounting.
It observes tensor storages at PyTorch operator boundaries. BLAS workspaces,
allocator caching, Python objects, and pre-existing parameters/metadata are not
included. No claim about process RSS, GPU peak allocation, or throughput follows.
"""

from copy import deepcopy

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from ilg_tower.graphs import index_graph
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.streaming_executor import execute_streaming


class StorageTrace(TorchDispatchMode):
    """Small test-only audit of distinct live CPU storages seen by dispatch."""

    def __init__(self, *, exclude=(), pair_state_bytes):
        super().__init__()
        self.excluded = {value.untyped_storage()._cdata for value in exclude}
        self.storages = {}
        self.pair_state_bytes = pair_state_bytes
        self.peak_bytes = 0
        self.peak_pair_state_equivalents = 0
        self.peak_snapshot = []
        self.peak_pair_snapshot = []
        self.phase = "forward"
        self.peak_phase = None
        self.operation_count = 0

    def _record(self, value):
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            return
        storage = value.untyped_storage()
        key = storage._cdata
        if key not in self.excluded and key not in self.storages:
            self.storages[key] = (StorageWeakRef(storage), storage.nbytes(), tuple(value.shape))

    def sample(self, operation):
        expired = [key for key, (ref, _, _) in self.storages.items() if ref.expired()]
        for key in expired:
            del self.storages[key]
        live = sum(size for _, size, _ in self.storages.values())
        snapshot = [
            {"bytes": size, "first_shape": list(shape)} for _, size, shape in self.storages.values()
        ]
        full_states = [
            entry
            for entry in snapshot
            if entry["bytes"] >= self.pair_state_bytes
            and entry["bytes"] % self.pair_state_bytes == 0
        ]
        equivalents = sum(entry["bytes"] // self.pair_state_bytes for entry in full_states)
        if equivalents > self.peak_pair_state_equivalents:
            self.peak_pair_state_equivalents = equivalents
            self.peak_pair_snapshot = {
                "operation": operation,
                "phase": self.phase,
                "allocations": full_states,
            }
        if live > self.peak_bytes:
            self.peak_bytes = live
            self.peak_phase = self.phase
            self.peak_snapshot = {
                "operation": operation,
                "phase": self.phase,
                "allocations": sorted(snapshot, key=lambda row: -row["bytes"]),
            }
        return live

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        for value in tree_flatten((args, kwargs or {}))[0]:
            self._record(value)
        self.sample(str(func))
        result = func(*args, **(kwargs or {}))
        for value in tree_flatten(result)[0]:
            self._record(value)
        self.sample(str(func))
        self.operation_count += 1
        return result


def profile_encoder_storage(model, backend, *, streamed, row_chunk_size=96, channel_chunk_size=1):
    """Return CPU storage evidence and retain normal parameter gradients."""
    state_bytes = backend.pair_state_count * model.hidden_dim * 8
    trace = StorageTrace(
        exclude=(*model.parameters(), backend.relations), pair_state_bytes=state_bytes
    )
    saved = []

    def pack(value):
        saved.append((value.untyped_storage()._cdata, list(value.shape)))
        return value

    with trace:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
            output = (
                execute_streaming(
                    model,
                    backend,
                    row_chunk_size=row_chunk_size,
                    channel_chunk_size=channel_chunk_size,
                )
                if streamed
                else model(backend)
            )
        forward_live = trace.sample("forward_complete")
        forward_peak = trace.peak_bytes
        forward_full_states = trace.peak_pair_state_equivalents
        trace.phase = "backward"
        output.square().sum().backward()
    evidence = {
        "model": type(model).__name__,
        "executor": "streamed" if streamed else "canonical",
        "order": backend.order,
        "hidden_dim": model.hidden_dim,
        "layers": len(model.layers),
        "dtype": "float64",
        "pair_state_bytes": state_bytes,
        "forward_live_bytes": forward_live,
        "forward_peak_bytes": forward_peak,
        "observed_peak_bytes": trace.peak_bytes,
        "forward_peak_full_state_equivalents": forward_full_states,
        "peak_full_state_equivalents": trace.peak_pair_state_equivalents,
        "peak_full_state_snapshot": trace.peak_pair_snapshot,
        "peak_storage_snapshot": trace.peak_snapshot,
        "forward_saved_tensor_shapes": [shape for _, shape in saved],
        "forward_saved_only_parameters": all(key in trace.excluded for key, _ in saved),
        "operator_count": trace.operation_count,
    }
    return output.detach(), evidence


def test_storage_trace_tracks_alias_lifetime_without_double_counting():
    with StorageTrace(pair_state_bytes=800) as trace:
        parent = torch.ones(100, dtype=torch.float64)
        alias = parent[1:]
        assert trace.sample("alias") == 800
        del parent
        assert trace.sample("parent_deleted") == 800
        del alias
        assert trace.sample("last_alias_deleted") == 0
    assert trace.peak_bytes == 800


@pytest.mark.parametrize("layers", [1, 2, 4])
def test_fp64_width16_full_state_storage_remains_bounded_with_neural_depth(layers):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        order = 24
        graph = index_graph([(i, (i + 1) % order) for i in range(order)])
        backend = build_line_backend(graph, depth=0)
        torch.manual_seed(713)
        reference = PPGNPlusPlusEncoder(16, 4, layers=layers, normalization="layernorm").double()
        model = deepcopy(reference)
        actual, streamed = profile_encoder_storage(model, backend, streamed=True)
        expected, canonical = profile_encoder_storage(reference, backend, streamed=False)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        for (name, parameter), (_, target) in zip(
            model.named_parameters(), reference.named_parameters(), strict=True
        ):
            torch.testing.assert_close(parameter.grad, target.grad, atol=2e-8, rtol=2e-8, msg=name)
        assert streamed["forward_saved_only_parameters"]
        assert streamed["forward_live_bytes"] < streamed["pair_state_bytes"]
        # Equal-width forward holds input and output/preactivation. Reverse
        # additionally holds the incoming/recycled adjoint. Channel stripes,
        # row tiles, node arrays, and parameter gradients are counted separately.
        assert streamed["forward_peak_full_state_equivalents"] <= 2
        assert streamed["peak_full_state_equivalents"] <= 3, streamed["peak_full_state_snapshot"]
        assert streamed["observed_peak_bytes"] < canonical["observed_peak_bytes"]
        assert canonical["peak_full_state_equivalents"] >= 10 * layers
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.parametrize("kind", ["g2n2", "joint"])
def test_g2_and_sine_joint_recycle_full_pair_states_without_retained_aliases(kind):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        order = 24
        graph = index_graph([(i, (i + 1) % order) for i in range(order)])
        backend = build_line_backend(graph, depth=0)
        torch.manual_seed(713)
        if kind == "g2n2":
            reference = G2N2Encoder(16, 4, layers=3, normalization="layernorm").double()
        else:
            reference = JointILG3Encoder(
                16,
                4,
                layers=3,
                normalization="layernorm",
                activation_name="sine",
                activation_frequency=5,
                residual=True,
            ).double()
        model = deepcopy(reference)
        actual, streamed = profile_encoder_storage(model, backend, streamed=True)
        expected, canonical = profile_encoder_storage(reference, backend, streamed=False)
        torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)
        # This storage audit also checks a whole-gradient norm. The separate
        # layer tests impose tight elementwise tolerances. Wide sine networks
        # can amplify different summation orders, including near-zero entries.
        gradient = torch.cat([p.grad.flatten() for p in model.parameters()])
        target = torch.cat([p.grad.flatten() for p in reference.parameters()])
        relative_error = (gradient - target).norm() / target.norm().clamp_min(1)
        assert relative_error < 1e-6, relative_error.item()
        assert streamed["forward_saved_only_parameters"]
        assert streamed["forward_live_bytes"] < streamed["pair_state_bytes"]
        assert streamed["forward_peak_full_state_equivalents"] <= 2
        assert streamed["peak_full_state_equivalents"] <= 3, streamed["peak_full_state_snapshot"]
        assert streamed["observed_peak_bytes"] < canonical["observed_peak_bytes"]
    finally:
        torch.set_num_threads(old_threads)
