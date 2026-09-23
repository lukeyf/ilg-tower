"""Dense and exact orbital execution of differentiable pair-matrix programs.

The orbital backend changes storage and evaluation, never learned features.
Its fixed orbitals form a closed matrix algebra, so arbitrary pointwise maps,
matrix products, transposes, diagonal operations and weighted readouts agree
with dense execution for every parameter setting (up to floating arithmetic).
Orbital IDs are indices only. No stable WL computation is necessary.

Products regenerate bounded CPU relation chunks in forward and backward. They
never retain an orbital-by-vertex GPU relation table or all gathered messages.
The implementation supports first-order autograd; it deliberately rejects
double backward. GPU scatter accumulation is subject to its usual rounding
and determinism limits. This module has CPU parity tests, not a claim of
measured CUDA performance or universal BREC coverage.

Positive-depth orbital preparation uses the packaged symmetry helpers and
pynauty. Install the ``orbital`` extra to include this optional dependency.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from ..graphs import (
    GraphResourceError,
    IndexedGraph,
    LineGraphLevel,
    LineGraphLimits,
    line_graph_once,
)
from .line_input import prepare_line_input


def _integer(name: str, value: int, *, positive: bool = False) -> None:
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{name} must be an integer >= {int(positive)}")


def root_graph_digest(graph: IndexedGraph) -> str:
    """Bind cached structure to the exact indexed root, including its isolates."""

    digest = sha256(b"ilg-tower-matrix-backend-root-v1\0")
    digest.update(np.asarray([graph.order], dtype="<u8").tobytes())
    digest.update(np.asarray(graph.endpoints, dtype="<i8").tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class MatrixBackendLimits:
    """Decimal-byte budgets and explicit construction/product bounds.

    Training estimates reserve a configurable multiple of pair activations;
    they are estimates, not allocator-level guarantees. Individual product
    workspaces are separately bounded. CPU metadata is never silently moved
    onto the GPU. Over-budget preparation fails without an expressivity claim.
    """

    preferred_device_bytes: int = 40_000_000_000
    hard_device_bytes: int = 80_000_000_000
    max_cpu_plan_bytes: int = 8_000_000_000
    target_batch_size: int = 32
    replacement_chunk_size: int = 2048
    max_dense_order: int = 4096
    max_root_pair_states: int = 4_000_000
    max_orbitals: int = 2_000_000
    max_tower_vertices: int = 250_000
    max_tower_edges: int = 2_000_000

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            _integer(name, value, positive=True)
        if self.preferred_device_bytes > self.hard_device_bytes:
            raise ValueError("preferred device budget exceeds the hard budget")


def _index(array: np.ndarray, device: torch.device | str) -> Tensor:
    return torch.from_numpy(np.asarray(array, dtype=np.int64)).to(device)


class _Backend:
    def __init__(
        self,
        *,
        limits: MatrixBackendLimits | None = None,
        depth: int | None = None,
        root_digest: str | None = None,
    ) -> None:
        self.limits = limits or MatrixBackendLimits()
        self._depth = depth
        self._root_digest = root_digest
        self._cache_hit = False

    @property
    def depth(self) -> int | None:
        return self._depth

    @property
    def root_digest(self) -> str | None:
        return self._root_digest

    @property
    def cache_hit(self) -> bool:
        return self._cache_hit

    def memory_estimate(
        self,
        hidden_dim: int,
        layers: int,
        *,
        dtype: torch.dtype = torch.float32,
        checkpoint_layers: bool = False,
    ) -> dict[str, int | bool | str]:
        """Conservative activation proxy; excludes encoder-specific workspaces."""

        _integer("hidden_dim", hidden_dim, positive=True)
        _integer("layers", layers)
        if type(checkpoint_layers) is not bool:
            raise ValueError("checkpoint_layers must be Boolean")
        itemsize = torch.empty((), dtype=dtype).element_size()
        state = self.pair_state_count * hidden_dim * itemsize
        node = self.node_state_count * hidden_dim * itemsize
        # Four saved tensors and their gradients plus branch/MLP reserve.
        checkpoint_inputs = 0
        readout_masks = 0
        live_layer_reserve = 0
        if checkpoint_layers:
            # Current PPGN++/G2N2, branch widths <= hidden_dim. Nonreentrant
            # checkpoint retains layer inputs; all-layer sum readouts retain
            # masks/weights rather than another copy of all pair features.
            # Reserve 24 state equivalents for one recomputed layer and its
            # backwards temporaries. This is deliberately conservative and
            # still requires a measured allocator cap on the target GPU.
            checkpoint_inputs = (
                3 * self.pair_state_count + self.node_state_count
            ) * itemsize + max(layers - 1, 0) * (state + node)
            readout_masks = (3 * layers + 3) * self.pair_state_count * itemsize
            live_layer_reserve = 24 * (state + node)
            activations = checkpoint_inputs + readout_masks + live_layer_reserve
        else:
            activations = (12 * max(layers, 1) + 8) * (state + node)
        workspace = self._workspace_estimate(hidden_dim, itemsize)
        estimated = activations + workspace
        return {
            "order": self.order,
            "pair_states": self.pair_state_count,
            "node_states": self.node_state_count,
            "one_pair_state_bytes": state,
            "cpu_plan_bytes": self.cpu_plan_bytes,
            "activation_estimate_bytes": activations,
            "checkpoint_layers": checkpoint_layers,
            "checkpoint_input_estimate_bytes": checkpoint_inputs,
            "readout_mask_estimate_bytes": readout_masks,
            "live_layer_reserve_bytes": live_layer_reserve,
            "product_workspace_estimate_bytes": workspace,
            "estimated_device_bytes": estimated,
            "preferred_device_bytes": self.limits.preferred_device_bytes,
            "hard_device_bytes": self.limits.hard_device_bytes,
            "within_preferred_budget": estimated <= self.limits.preferred_device_bytes,
            "within_hard_budget": estimated <= self.limits.hard_device_bytes,
            "scope": (
                "one graph; estimate, not measured peak; excludes optimizer and model parameters"
            ),
        }

    def check_training_budget(
        self,
        hidden_dim: int,
        layers: int,
        *,
        dtype: torch.dtype = torch.float32,
        checkpoint_layers: bool = False,
    ) -> dict[str, int | bool | str]:
        result = self.memory_estimate(
            hidden_dim, layers, dtype=dtype, checkpoint_layers=checkpoint_layers
        )
        if not result["within_hard_budget"]:
            raise GraphResourceError("estimated training activations exceed the hard device budget")
        return result


class DensePairBackend(_Backend):
    """Reference pair tensors ``[N,N,h]`` and node tensors ``[N,h]``."""

    def __init__(
        self,
        relation_codes: Tensor,
        *,
        limits: MatrixBackendLimits | None = None,
        depth: int | None = None,
        root_digest: str | None = None,
    ) -> None:
        super().__init__(limits=limits, depth=depth, root_digest=root_digest)
        if (
            relation_codes.ndim != 2
            or relation_codes.shape[0] != relation_codes.shape[1]
            or relation_codes.dtype != torch.long
        ):
            raise ValueError("relation_codes must be a square torch.long tensor")
        self.relations = relation_codes.detach().cpu().clone()
        self.order = len(relation_codes)
        if self.order > self.limits.max_dense_order:
            raise GraphResourceError("dense carrier exceeds max_dense_order")
        equality = torch.eye(self.order, dtype=torch.bool)
        if (
            torch.any((self.relations < 0) | (self.relations > 2))
            or not torch.equal(self.relations == 0, equality)
            or not torch.equal(self.relations, self.relations.T)
        ):
            raise ValueError("relation codes do not describe a finite simple graph")
        self.pair_state_count = self.order**2
        self.node_state_count = self.order
        self.cpu_plan_bytes = self.relations.numel() * self.relations.element_size()

    def _pair(self, value: Tensor) -> None:
        if value.ndim != 3 or value.shape[:2] != (self.order, self.order):
            raise ValueError("dense pair tensor must have shape [N,N,h]")

    def _node(self, value: Tensor) -> None:
        if value.ndim != 2 or value.shape[0] != self.order:
            raise ValueError("dense node tensor must have shape [N,h]")

    def atomic_features(self, *, dtype: torch.dtype, device: torch.device | str) -> Tensor:
        return torch.nn.functional.one_hot(self.relations.to(device), 3).to(dtype)

    def diagonal_mask(self, *, dtype: torch.dtype, device: torch.device | str) -> Tensor:
        return (self.relations == 0).to(device=device, dtype=dtype).unsqueeze(-1)

    def node_ones(self, channels: int, *, dtype: torch.dtype, device: torch.device | str) -> Tensor:
        _integer("channels", channels, positive=True)
        return torch.ones((self.order, channels), dtype=dtype, device=device)

    def matmul(self, left: Tensor, right: Tensor) -> Tensor:
        self._pair(left)
        self._pair(right)
        _matched(left, right)
        needed = 5 * left.numel() * left.element_size()
        if needed > self.limits.hard_device_bytes:
            raise GraphResourceError("dense product exceeds the hard device budget")
        return torch.matmul(left.permute(2, 0, 1), right.permute(2, 0, 1)).permute(1, 2, 0)

    def transpose(self, value: Tensor) -> Tensor:
        self._pair(value)
        return value.transpose(0, 1)

    def diagonal(self, value: Tensor) -> Tensor:
        self._pair(value)
        return value.diagonal(dim1=0, dim2=1).T

    def diagonal_embed(self, value: Tensor) -> Tensor:
        self._node(value)
        return torch.diag_embed(value.T).permute(1, 2, 0)

    def matvec(self, pair: Tensor, node: Tensor) -> Tensor:
        self._pair(pair)
        self._node(node)
        _matched(pair, node)
        return torch.einsum("ijh,jh->ih", pair, node)

    def pair_pool(self, value: Tensor) -> Tensor:
        self._pair(value)
        return value.sum(dim=(0, 1))

    def node_pool(self, value: Tensor) -> Tensor:
        self._node(value)
        return value.sum(dim=0)

    def _workspace_estimate(self, channels: int, itemsize: int) -> int:
        return 5 * self.pair_state_count * channels * itemsize


def _matched(left: Tensor, right: Tensor) -> None:
    if (
        left.shape[-1] == 0
        or left.shape[-1] != right.shape[-1]
        or left.device != right.device
        or left.dtype != right.dtype
        or not left.is_floating_point()
    ):
        raise ValueError("operands need matching channels, floating dtype and device")


@dataclass
class _DenseRelations:
    labels: np.ndarray
    representatives: np.ndarray

    def rows(self, targets: np.ndarray, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        sources, destinations = self.representatives[targets].T
        return self.labels[sources, start:stop], self.labels[start:stop, destinations].T

    def arrays(self) -> tuple[np.ndarray, ...]:
        return self.labels, self.representatives


@dataclass
class _StreamRelations:
    """Only the CPU fields needed for chunked orbital relation reconstruction."""

    parent: IndexedGraph
    transporters: np.ndarray
    relation_by_source: np.ndarray
    point_sources: np.ndarray
    pair_sources: np.ndarray
    pair_targets: np.ndarray
    bases: np.ndarray
    edge_codes: np.ndarray
    dense_edge_lookup: np.ndarray | None = None

    def lookup(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if self.dense_edge_lookup is not None:
            mapped = self.dense_edge_lookup[left, right]
            if np.any(mapped < 0):
                raise ValueError("transporter sent an edge to a nonedge")
            return mapped
        smaller, larger = np.minimum(left, right), np.maximum(left, right)
        wanted = smaller.astype(np.int64) * self.parent.order + larger.astype(np.int64)
        mapped = np.searchsorted(self.edge_codes, wanted)
        if np.any(mapped >= len(self.edge_codes)) or not np.array_equal(
            self.edge_codes[mapped], wanted
        ):
            raise ValueError("transporter sent an edge to a nonedge")
        return mapped

    def rows(self, targets: np.ndarray, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        sources = self.pair_sources[targets]
        ends = self.parent.endpoints[self.pair_targets[targets]]
        actions = self.transporters[start:stop]
        mapped = self.lookup(actions[:, ends[:, 0]].T, actions[:, ends[:, 1]].T)
        right = self.relation_by_source[self.point_sources[None, start:stop], mapped]
        left = self.relation_by_source[sources, start:stop]
        return left, right

    def transpose_indices(self) -> np.ndarray:
        ends = self.parent.endpoints[self.bases[self.pair_sources]]
        targets = self.pair_targets
        mapped = self.lookup(
            self.transporters[targets, ends[:, 0]], self.transporters[targets, ends[:, 1]]
        )
        return self.relation_by_source[self.point_sources[targets], mapped]

    def arrays(self) -> tuple[np.ndarray, ...]:
        arrays = (
            self.parent.endpoints,
            self.transporters,
            self.relation_by_source,
            self.point_sources,
            self.pair_sources,
            self.pair_targets,
            self.bases,
            self.edge_codes,
        )
        return arrays if self.dense_edge_lookup is None else (*arrays, self.dense_edge_lookup)


@dataclass
class _RootLiftedRelations:
    """Transport root permutations through the ancestry of a final line vertex."""

    tower: tuple[IndexedGraph, ...]
    transporters: np.ndarray
    relation_by_source: np.ndarray
    point_sources: np.ndarray
    pair_sources: np.ndarray
    pair_targets: np.ndarray
    bases: np.ndarray
    max_workspace_bytes: int = 128 * 2**20

    def __post_init__(self) -> None:
        self.edge_codes = tuple(
            graph.endpoints[:, 0].astype(np.int64) * graph.order + graph.endpoints[:, 1]
            for graph in self.tower
        )

    def images(self, actions: np.ndarray, vertices: np.ndarray) -> np.ndarray:
        """Broadcast root actions against selected final vertices, preserving endpoints."""

        leading = np.broadcast_shapes(actions.shape[:-1], vertices.shape[:-1])
        cells = int(np.prod(leading)) * vertices.shape[-1] * (1 << len(self.tower))
        if 40 * cells > self.max_workspace_bytes:
            raise GraphResourceError("root ancestry expansion exceeds the CPU workspace budget")

        def lift(depth: int, indices: np.ndarray) -> np.ndarray:
            if depth == 0:
                return np.take_along_axis(actions, indices, axis=-1)
            ends = self.tower[depth - 1].endpoints[indices]
            parents = lift(depth - 1, ends.reshape(*indices.shape[:-1], -1))
            parents = parents.reshape(*parents.shape[:-1], indices.shape[-1], 2)
            smaller, larger = parents.min(axis=-1), parents.max(axis=-1)
            wanted = smaller.astype(np.int64) * self.tower[depth - 1].order + larger
            codes = self.edge_codes[depth - 1]
            mapped = np.searchsorted(codes, wanted)
            if np.any(mapped >= len(codes)) or not np.array_equal(codes[mapped], wanted):
                raise ValueError("a root transporter does not preserve an ancestry edge")
            return mapped

        return lift(len(self.tower), vertices)

    def rows(self, targets: np.ndarray, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        actions = self.transporters[start:stop, None, :]
        images = self.images(actions, self.pair_targets[targets][None, :, None])[..., 0].T
        right = self.relation_by_source[self.point_sources[None, start:stop], images]
        left = self.relation_by_source[self.pair_sources[targets], start:stop]
        return left, right

    def transpose_indices(self) -> np.ndarray:
        result = np.empty(len(self.pair_sources), dtype=np.int64)
        for start in range(0, len(result), 4096):
            stop = min(start + 4096, len(result))
            targets = self.pair_targets[start:stop]
            bases = self.bases[self.pair_sources[start:stop]]
            images = self.images(self.transporters[targets], bases[:, None])[:, 0]
            result[start:stop] = self.relation_by_source[self.point_sources[targets], images]
        return result

    def arrays(self) -> tuple[np.ndarray, ...]:
        return (
            *(graph.endpoints for graph in self.tower),
            *self.edge_codes,
            self.transporters,
            self.relation_by_source,
            self.point_sources,
            self.pair_sources,
            self.pair_targets,
            self.bases,
        )


class _OrbitalProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, left: Tensor, right: Tensor, backend: OrbitalPairBackend) -> Tensor:
        ctx.backend = backend
        ctx.save_for_backward(left, right)
        output = left.new_zeros(left.shape)
        for start, stop, a, b in backend._chunks(left):
            output[start:stop] += (left[a] * right[b]).sum(dim=1)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        left, right = ctx.saved_tensors
        grad_left = torch.zeros_like(left) if ctx.needs_input_grad[0] else None
        grad_right = torch.zeros_like(right) if ctx.needs_input_grad[1] else None
        for start, stop, a, b in ctx.backend._chunks(left):
            incoming = grad_output[start:stop, None, :]
            if grad_left is not None:
                grad_left.index_add_(
                    0, a.reshape(-1), (incoming * right[b]).reshape(-1, left.shape[-1])
                )
            if grad_right is not None:
                grad_right.index_add_(
                    0, b.reshape(-1), (incoming * left[a]).reshape(-1, right.shape[-1])
                )
        return grad_left, grad_right, None


class OrbitalPairBackend(_Backend):
    """Fixed closed orbitals: pair tensors ``[q,h]``, node tensors ``[p,h]``.

    Construct through ``from_generators`` for a bounded explicit graph, or
    ``build_line_backend`` for an endpoint-native line carrier. Group elements
    must be graph automorphisms. Any subgroup is sufficient for correctness;
    a larger valid group can improve compression without adding expressivity.
    """

    def __init__(
        self,
        *,
        order: int,
        provider: _DenseRelations | _StreamRelations | _RootLiftedRelations,
        atomic: np.ndarray,
        weights: np.ndarray,
        point_sizes: np.ndarray,
        sources: np.ndarray,
        targets: np.ndarray,
        diagonal: np.ndarray,
        transpose: np.ndarray,
        limits: MatrixBackendLimits | None = None,
        depth: int | None = None,
        root_digest: str | None = None,
    ) -> None:
        super().__init__(limits=limits, depth=depth, root_digest=root_digest)
        self.order = order
        self.provider = provider
        self.atomic = np.asarray(atomic, dtype=np.int64)
        self.weights = np.asarray(weights, dtype=np.int64)
        self.point_sizes = np.asarray(point_sizes, dtype=np.int64)
        self.sources = np.asarray(sources, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.int64)
        self.diagonal_indices = np.asarray(diagonal, dtype=np.int64)
        self.transpose_indices = np.asarray(transpose, dtype=np.int64)
        self.pair_state_count = len(self.weights)
        self.node_state_count = len(self.point_sizes)
        if self.pair_state_count > self.limits.max_orbitals:
            raise GraphResourceError("orbital count exceeds max_orbitals")
        if int(self.weights.sum()) != order**2 or int(self.point_sizes.sum()) != order:
            raise ValueError("orbital multiplicities do not cover the carrier")
        if not np.array_equal(
            self.transpose_indices[self.transpose_indices], np.arange(self.pair_state_count)
        ):
            raise ValueError("orbital transpose is not an involution")
        self.valencies = self.weights // self.point_sizes[self.sources]
        if not np.array_equal(self.valencies * self.point_sizes[self.sources], self.weights):
            raise ValueError("orbital row valencies are not integral")
        arrays = (
            *provider.arrays(),
            self.atomic,
            self.weights,
            self.point_sizes,
            self.sources,
            self.targets,
            self.diagonal_indices,
            self.transpose_indices,
            self.valencies,
        )
        self.cpu_plan_bytes = sum(array.nbytes for array in {id(a): a for a in arrays}.values())
        if self.cpu_plan_bytes > self.limits.max_cpu_plan_bytes:
            raise GraphResourceError("orbital metadata exceeds max_cpu_plan_bytes")

    @classmethod
    def from_generators(
        cls,
        graph: IndexedGraph,
        generators: Sequence[np.ndarray],
        *,
        limits: MatrixBackendLimits | None = None,
    ) -> OrbitalPairBackend:
        """Bounded explicit construction; an empty generator list is trivial.

        This constructor retains an N-by-N orbital lookup for small roots and
        audits. Positive-depth production preparation uses streamed endpoint
        transporters instead. Every supplied permutation is checked directly.
        """

        limits = limits or MatrixBackendLimits()
        order = graph.order
        if order**2 > limits.max_root_pair_states:
            raise GraphResourceError("explicit orbital construction exceeds max_root_pair_states")
        if 32 * order**2 > limits.max_cpu_plan_bytes:
            raise GraphResourceError("explicit orbital construction exceeds CPU plan budget")
        adjacency = np.zeros((order, order), dtype=bool)
        if graph.edge_count:
            u, v = graph.endpoints.T
            adjacency[u, v] = adjacency[v, u] = True
        actions = []
        for raw in generators:
            action = np.asarray(raw)
            if (
                action.shape != (order,)
                or action.dtype.kind not in "iu"
                or not np.array_equal(np.sort(action), np.arange(order))
                or not np.array_equal(adjacency[action[:, None], action[None, :]], adjacency)
            ):
                raise ValueError("every generator must be a graph automorphism")
            actions.append(action)
        labels = np.full((order, order), -1, dtype=np.int32)
        representatives = []
        for left in range(order):
            for right in range(order):
                if labels[left, right] >= 0:
                    continue
                color = len(representatives)
                if color >= limits.max_orbitals:
                    raise GraphResourceError("orbital count exceeds max_orbitals")
                representatives.append((left, right))
                labels[left, right] = color
                queue = [(left, right)]
                for a, b in queue:
                    for action in actions:
                        x, y = int(action[a]), int(action[b])
                        if labels[x, y] < 0:
                            labels[x, y] = color
                            queue.append((x, y))
        reps = np.asarray(representatives, dtype=np.int64).reshape(-1, 2)
        diagonal, point_labels = np.unique(np.diag(labels), return_inverse=True)
        a, b = reps.T
        return cls(
            order=order,
            provider=_DenseRelations(labels, reps),
            atomic=np.where(a == b, 0, np.where(adjacency[a, b], 1, 2)),
            weights=np.bincount(labels.ravel(), minlength=len(reps)),
            point_sizes=np.bincount(point_labels, minlength=len(diagonal)),
            sources=point_labels[a],
            targets=point_labels[b],
            diagonal=diagonal,
            transpose=labels[b, a],
            limits=limits,
            depth=0,
            root_digest=root_graph_digest(graph),
        )

    def _pair(self, value: Tensor) -> None:
        if value.ndim != 2 or value.shape[0] != self.pair_state_count:
            raise ValueError("orbital pair tensor must have shape [q,h]")

    def _node(self, value: Tensor) -> None:
        if value.ndim != 2 or value.shape[0] != self.node_state_count:
            raise ValueError("orbital node tensor must have shape [p,h]")

    def atomic_features(self, *, dtype: torch.dtype, device: torch.device | str) -> Tensor:
        return torch.nn.functional.one_hot(_index(self.atomic, device), 3).to(dtype)

    def diagonal_mask(self, *, dtype: torch.dtype, device: torch.device | str) -> Tensor:
        return torch.from_numpy(self.atomic == 0).to(device=device, dtype=dtype).unsqueeze(-1)

    def node_ones(self, channels: int, *, dtype: torch.dtype, device: torch.device | str) -> Tensor:
        _integer("channels", channels, positive=True)
        return torch.ones((self.node_state_count, channels), dtype=dtype, device=device)

    def matmul(self, left: Tensor, right: Tensor) -> Tensor:
        self._pair(left)
        self._pair(right)
        _matched(left, right)
        self._chunk_shape(left.shape[-1], left.element_size())
        return _OrbitalProduct.apply(left, right, self)

    def transpose(self, value: Tensor) -> Tensor:
        self._pair(value)
        return value[_index(self.transpose_indices, value.device)]

    def diagonal(self, value: Tensor) -> Tensor:
        self._pair(value)
        return value[_index(self.diagonal_indices, value.device)]

    def diagonal_embed(self, value: Tensor) -> Tensor:
        self._node(value)
        return value[_index(self.sources, value.device)] * self.diagonal_mask(
            dtype=value.dtype, device=value.device
        )

    def matvec(self, pair: Tensor, node: Tensor) -> Tensor:
        self._pair(pair)
        self._node(node)
        _matched(pair, node)
        weights = torch.from_numpy(self.valencies).to(device=pair.device, dtype=pair.dtype)
        messages = pair * node[_index(self.targets, pair.device)] * weights[:, None]
        result = pair.new_zeros((self.node_state_count, pair.shape[-1]))
        return result.index_add(0, _index(self.sources, pair.device), messages)

    def pair_pool(self, value: Tensor) -> Tensor:
        self._pair(value)
        weights = torch.from_numpy(self.weights).to(device=value.device, dtype=value.dtype)
        return (value * weights[:, None]).sum(dim=0)

    def node_pool(self, value: Tensor) -> Tensor:
        self._node(value)
        weights = torch.from_numpy(self.point_sizes).to(device=value.device, dtype=value.dtype)
        return (value * weights[:, None]).sum(dim=0)

    def _chunk_shape(self, channels: int, itemsize: int) -> tuple[int, int]:
        # Reserve operands, output and both gradients, plus a conservative
        # workspace factor for the two gathered features and their products.
        resident = 5 * self.pair_state_count * channels * itemsize
        hard_room = self.limits.hard_device_bytes - resident
        if hard_room <= 0:
            raise GraphResourceError("orbital product states exceed the hard device budget")
        preferred_room = self.limits.preferred_device_bytes - resident
        room = min(hard_room, max(preferred_room, hard_room // 8))
        bytes_per_cell = 5 * channels * itemsize + 2 * 8
        cells = room // bytes_per_cell
        if cells < 1:
            raise GraphResourceError("no room for an orbital product workspace")
        batch = max(1, min(self.limits.target_batch_size, self.pair_state_count, cells))
        replacements = max(1, min(self.limits.replacement_chunk_size, self.order, cells // batch))
        return batch, replacements

    def _workspace_estimate(self, channels: int, itemsize: int) -> int:
        batch = min(self.limits.target_batch_size, self.pair_state_count)
        replacements = min(self.limits.replacement_chunk_size, self.order)
        return batch * replacements * (5 * channels * itemsize + 16)

    def _chunks(self, prototype: Tensor) -> Iterator[tuple[int, int, Tensor, Tensor]]:
        batch, width = self._chunk_shape(prototype.shape[-1], prototype.element_size())
        for start in range(0, self.pair_state_count, batch):
            stop = min(start + batch, self.pair_state_count)
            targets = np.arange(start, stop, dtype=np.int64)
            for replacement in range(0, self.order, width):
                left, right = self.provider.rows(
                    targets, replacement, min(replacement + width, self.order)
                )
                yield start, stop, _index(left, prototype.device), _index(right, prototype.device)


def _bounded_orbital_plan(parent: IndexedGraph, limits: MatrixBackendLimits) -> Any:
    """The existing orbital plan, with caps enforced during stabilizer enumeration.

    Representatives are obtained by one minimum reduction per stabilizer,
    rather than scanning the whole carrier separately for every target orbit.
    Exact generator actions determine the partition; nauty's reported floating
    group order is diagnostic metadata, not a correctness assumption here.
    """

    from ..symmetry.orbital import (
        OrbitalPlan,
        _adjacency,
        _lift_generators_to_edges,
        _nauty_generators,
        _permutation_orbits,
    )

    started = perf_counter()
    adjacency = _adjacency(parent)
    generators, group_order = _nauty_generators(adjacency)
    edge_generators = _lift_generators_to_edges(parent, generators)
    labels, sizes = _permutation_orbits(edge_generators, parent.edge_count)
    first = np.full(len(sizes), parent.edge_count, dtype=np.int64)
    np.minimum.at(first, labels, np.arange(parent.edge_count))
    bases = tuple(int(value) for value in first)
    # Reserve stabilizer labels and source maps before entering the loop.
    reserved = 16 * len(sizes) * parent.edge_count
    if reserved > limits.max_cpu_plan_bytes // 2:
        raise GraphResourceError("stabilizer source rows exceed CPU plan budget")
    all_vertices = set(range(parent.order))
    stabilizer_labels, stabilizer_sizes, stabilizer_orders = [], [], []
    source_chunks, target_chunks, weight_chunks = [], [], []
    orbitals = 0
    for source, base in enumerate(bases):
        endpoints = set(map(int, parent.endpoints[base]))
        stabilizer, stabilizer_order = _nauty_generators(
            adjacency, vertex_coloring=[endpoints, all_vertices - endpoints]
        )
        lifted = _lift_generators_to_edges(parent, stabilizer)
        local_labels, local_sizes = _permutation_orbits(lifted, parent.edge_count)
        count = len(local_sizes)
        orbitals += count
        if orbitals > limits.max_orbitals:
            raise GraphResourceError("orbital count exceeds max_orbitals during preparation")
        if reserved + 96 * orbitals > limits.max_cpu_plan_bytes:
            raise GraphResourceError("orbital enumeration exceeds CPU plan budget")
        representatives = np.full(count, parent.edge_count, dtype=np.int32)
        np.minimum.at(representatives, local_labels, np.arange(parent.edge_count, dtype=np.int32))
        stabilizer_labels.append(local_labels)
        stabilizer_sizes.append(local_sizes)
        stabilizer_orders.append(stabilizer_order)
        source_chunks.append(np.full(count, source, dtype=np.int32))
        target_chunks.append(representatives)
        weight_chunks.append(np.asarray(local_sizes, dtype=np.int64) * sizes[source])
    weights = np.concatenate(weight_chunks)
    if int(weights.sum()) != parent.edge_count**2:
        raise ValueError("orbital weights do not cover the pair carrier")
    return OrbitalPlan(
        name="neural",
        predecessor=parent,
        adjacency=adjacency,
        group_order=group_order,
        generators=generators,
        edge_generators=edge_generators,
        edge_orbit_labels=labels,
        edge_orbit_sizes=sizes,
        edge_orbit_bases=bases,
        stabilizer_labels=tuple(stabilizer_labels),
        stabilizer_sizes=tuple(stabilizer_sizes),
        stabilizer_orders=tuple(stabilizer_orders),
        orbital_sources=np.concatenate(source_chunks),
        orbital_targets=np.concatenate(target_chunks),
        orbital_weights=weights,
        elapsed_seconds=perf_counter() - started,
    )


def _ancestry_stabilizer(tower: tuple[IndexedGraph, ...], target: int) -> tuple[np.ndarray, ...]:
    """Root generators fixing one line vertex, via a level-colored ancestry DAG.

    All original root vertices and edges remain. Each distinct positive-level
    ancestor gets one node colored by its level and adjacent to its two parents.
    Root automorphisms fixing the selected top vertex extend uniquely to this
    DAG. Conversely, colors and unordered parent pairs force every augmented
    automorphism to be the lifted restriction of its root action. The unique
    top node is fixed. Shared ancestors are merged by (level, vertex), and the
    number of added nodes is at most 2**depth - 1. This is the stabilizer in the
    lifted root group; maximality within the final graph's automorphism group
    is unnecessary for exact neural execution.
    """

    from ..symmetry.orbital import _nauty_generators

    root = tower[0]
    adjacency = [set() for _ in range(root.order)]
    for a, b in root.iter_edges():
        adjacency[a].add(b)
        adjacency[b].add(a)
    colors = [set(range(root.order))] + [set() for _ in tower]
    added: dict[tuple[int, int], int] = {}

    def attach(level: int, vertex: int) -> int:
        if level == 0:
            return vertex
        key = level, vertex
        if key in added:
            return added[key]
        a, b = map(int, tower[level - 1].endpoints[vertex])
        parents = attach(level - 1, a), attach(level - 1, b)
        node = len(adjacency)
        adjacency.append(set(parents))
        for parent in parents:
            adjacency[parent].add(node)
        colors[level].add(node)
        added[key] = node
        return node

    attach(len(tower), target)
    actions, _ = _nauty_generators(
        tuple(tuple(sorted(row)) for row in adjacency), vertex_coloring=colors
    )
    return tuple(action[: root.order].copy() for action in actions)


def _root_lifted_backend(
    graph: IndexedGraph, tower: tuple[IndexedGraph, ...], limits: MatrixBackendLimits
) -> OrbitalPairBackend:
    from ..symmetry.orbital import (
        _adjacency,
        _inverse,
        _lift_generators_to_edges,
        _nauty_generators,
        _permutation_orbits,
    )

    order = tower[-1].edge_count
    root_generators, group_hint = _nauty_generators(_adjacency(graph))
    if order >= 2048 and group_hint <= 4096:
        from ..burnside import BurnsideLimits, BurnsideResourceError, line_action_burnside_moments

        levels = tuple(
            LineGraphLevel(depth, current, None if depth == 0 else tower[depth - 1].endpoints)
            for depth, current in enumerate(tower)
        )
        try:
            moments = line_action_burnside_moments(
                root_generators,
                levels,
                limits=BurnsideLimits(
                    max_group_order=4096,
                    max_target_order=limits.max_tower_vertices,
                    max_estimated_peak_payload_bytes=min(
                        limits.max_cpu_plan_bytes // 2, 256 * 2**20
                    ),
                    max_lifted_action_entries=200_000_000,
                ),
            )
        except BurnsideResourceError:
            # A refused exact preflight supplies no negative inference.
            pass
        else:
            if moments.pair_orbits > limits.max_orbitals:
                raise GraphResourceError(
                    f"exact Burnside pair-orbit count {moments.pair_orbits} exceeds max_orbitals"
                )
    if order**2 > limits.max_orbitals * group_hint:
        # The identity term in Burnside's lemma gives q >= N^2 / |Gamma|.
        # Verify small group orders by complete root closure before using that
        # bound; nauty's floating group-order report only selects this attempt.
        identity = np.arange(graph.order, dtype=np.int32)
        group = [identity]
        seen_group = {identity.tobytes()}
        exceeded = False
        for element in group:
            for generator in root_generators:
                product = element[generator]
                key = product.tobytes()
                if key not in seen_group:
                    group.append(product)
                    seen_group.add(key)
                    if len(group) > 4096:
                        exceeded = True
                        break
            if exceeded:
                break
        if not exceeded and order**2 > limits.max_orbitals * len(group):
            lower_bound = (order**2 + len(group) - 1) // len(group)
            raise GraphResourceError(
                f"orbital count is at least {lower_bound} by exact group order {len(group)}; "
                "exceeds max_orbitals"
            )
    itemsize = 2 if graph.order < 65535 else 4
    transporter_bytes = order * graph.order * itemsize
    if transporter_bytes > limits.max_cpu_plan_bytes // 2:
        raise GraphResourceError("root transporters exceed CPU plan budget")

    def lift(generators: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
        if 8 * len(generators) * order > limits.max_cpu_plan_bytes // 2:
            raise GraphResourceError("lifted generator actions exceed CPU plan budget")
        for parent in tower:
            generators = _lift_generators_to_edges(parent, generators)
        return generators

    actions = lift(root_generators)
    point_labels, point_sizes = _permutation_orbits(actions, order)
    p = len(point_sizes)
    bases = np.full(p, order, dtype=np.int64)
    np.minimum.at(bases, point_labels, np.arange(order))
    if transporter_bytes + 16 * p * order > limits.max_cpu_plan_bytes:
        raise GraphResourceError("root-lifted source rows exceed CPU plan budget")
    relation_by_source = np.empty((p, order), dtype=np.int32)
    pair_sources, pair_targets, weight_chunks = [], [], []
    q = 0
    for source, base in enumerate(bases):
        stabilizers = lift(_ancestry_stabilizer(tower, int(base)))
        if any(int(action[base]) != base for action in stabilizers):
            raise ValueError("ancestry gadget did not fix its selected carrier vertex")
        labels, sizes = _permutation_orbits(stabilizers, order)
        count = len(sizes)
        if q + count > limits.max_orbitals:
            raise GraphResourceError("orbital count exceeds max_orbitals during root preparation")
        if transporter_bytes + 16 * p * order + 96 * (q + count) > limits.max_cpu_plan_bytes:
            raise GraphResourceError("root-lifted orbital metadata exceeds CPU plan budget")
        representatives = np.full(count, order, dtype=np.int32)
        np.minimum.at(representatives, labels, np.arange(order, dtype=np.int32))
        relation_by_source[source] = labels + q
        pair_sources.append(np.full(count, source, dtype=np.int32))
        pair_targets.append(representatives)
        weight_chunks.append(np.asarray(sizes, dtype=np.int64) * point_sizes[source])
        q += count
    sources, targets = np.concatenate(pair_sources), np.concatenate(pair_targets)
    transporters = np.empty((order, graph.order), dtype=np.uint16 if itemsize == 2 else np.uint32)
    seen = np.zeros(order, dtype=bool)
    moves = []
    for root_action, action in zip(root_generators, actions, strict=True):
        moves.extend(((action, _inverse(root_action)), (_inverse(action), root_action)))
    for base in bases:
        transporters[base] = np.arange(graph.order)
        seen[base] = True
        queue = deque([int(base)])
        while queue:
            current = queue.popleft()
            for action, inverse_root in moves:
                image = int(action[current])
                if not seen[image]:
                    transporters[image] = transporters[current, inverse_root]
                    seen[image] = True
                    queue.append(image)
    if not np.all(seen):
        raise ValueError("root transporters did not cover the carrier")
    provider = _RootLiftedRelations(
        tower,
        transporters,
        relation_by_source,
        point_labels,
        sources,
        targets,
        bases,
        max_workspace_bytes=limits.max_cpu_plan_bytes // 8,
    )
    for start in range(0, order, 4096):
        stop = min(start + 4096, order)
        images = provider.images(transporters[start:stop], np.arange(start, stop)[:, None])[:, 0]
        if not np.array_equal(images, bases[point_labels[start:stop]]):
            raise ValueError("a lifted root transporter has the wrong carrier image")
    ends = tower[-1].endpoints
    a, b = ends[bases[sources]], ends[targets]
    incident = (
        (a[:, 0] == b[:, 0]) | (a[:, 0] == b[:, 1]) | (a[:, 1] == b[:, 0]) | (a[:, 1] == b[:, 1])
    )
    return OrbitalPairBackend(
        order=order,
        provider=provider,
        atomic=np.where(bases[sources] == targets, 0, np.where(incident, 1, 2)),
        weights=np.concatenate(weight_chunks),
        point_sizes=np.asarray(point_sizes),
        sources=sources,
        targets=point_labels[targets],
        diagonal=relation_by_source[np.arange(p), bases],
        transpose=provider.transpose_indices(),
        limits=limits,
        depth=len(tower),
        root_digest=root_graph_digest(graph),
    )


def _build_line_backend(
    graph: IndexedGraph,
    *,
    depth: int,
    kind: str = "dense",
    limits: MatrixBackendLimits | None = None,
    orbital_preparation: str = "root_lifted",
) -> DensePairBackend | OrbitalPairBackend:
    """Prepare one root-bound carrier without an unused final line edge table.

    Dense preparation builds its atomic N-by-N matrix. The default positive-
    depth orbital route invokes nauty on the root and small colored ancestry
    DAGs, then lifts their actions through endpoint tables. The predecessor
    nauty route remains an explicit fallback. Both use valid subgroup actions,
    even if the line graph has additional automorphisms. Root depth uses a
    bounded explicit orbital lookup. Root digest/depth bind input provenance.
    """

    _integer("depth", depth)
    limits = limits or MatrixBackendLimits()
    if kind not in {"dense", "orbital"}:
        raise ValueError("kind must be 'dense' or 'orbital'")
    graph_limits = LineGraphLimits(limits.max_tower_vertices, limits.max_tower_edges)
    if kind == "dense":
        prepared = prepare_line_input(
            graph, depth=depth, max_order=limits.max_dense_order, limits=graph_limits
        )
        return DensePairBackend(
            prepared.relation_codes,
            limits=limits,
            depth=depth,
            root_digest=root_graph_digest(graph),
        )
    if graph.order > limits.max_tower_vertices or graph.edge_count > limits.max_tower_edges:
        raise GraphResourceError("root exceeds orbital construction limits")
    current = graph
    tower = [graph]
    for _ in range(1, depth):
        current = line_graph_once(current, limits=graph_limits)
        tower.append(current)
    if depth == 0 or current.edge_count == 0:
        carrier = graph if depth == 0 else IndexedGraph(0, [])
        from ..symmetry.orbital import _adjacency, _nauty_generators

        generators = _nauty_generators(_adjacency(carrier))[0] if carrier.order else ()
        backend = OrbitalPairBackend.from_generators(carrier, generators, limits=limits)
        backend._depth = depth
        backend._root_digest = root_graph_digest(graph)
        return backend
    if current.edge_count > limits.max_tower_vertices:
        raise GraphResourceError("final orbital carrier exceeds max_tower_vertices")
    if orbital_preparation == "root_lifted":
        return _root_lifted_backend(graph, tuple(tower), limits)
    if orbital_preparation != "predecessor":
        raise ValueError("orbital_preparation must be 'root_lifted' or 'predecessor'")
    from ..symmetry.orbital import build_stream_model

    # Transporters alone are N times predecessor order. Refuse before asking
    # nauty for stabilizers if even this unavoidable resident array is too big.
    transporter_bytes = current.edge_count * current.order * (2 if current.order < 65535 else 4)
    if transporter_bytes > limits.max_cpu_plan_bytes // 2:
        raise GraphResourceError("streamed transporters exceed CPU plan budget")
    plan = _bounded_orbital_plan(current, limits)
    if plan.orbital_count > limits.max_orbitals:
        raise GraphResourceError("orbital count exceeds max_orbitals")
    plan_bytes = sum(
        value.nbytes
        for value in (
            *plan.stabilizer_labels,
            *plan.generators,
            *plan.edge_generators,
            plan.edge_orbit_labels,
            plan.orbital_sources,
            plan.orbital_targets,
            plan.orbital_weights,
        )
    )
    relation_bytes = len(plan.edge_orbit_sizes) * plan.carrier_order * plan.relation_dtype.itemsize
    estimate = transporter_bytes + 3 * plan_bytes + 2 * relation_bytes + 80 * plan.orbital_count
    if estimate > limits.max_cpu_plan_bytes:
        raise GraphResourceError("streamed orbital preparation exceeds CPU plan budget")
    model = build_stream_model(
        plan, dense_edge_lookup_cap_bytes=min(16 * 2**20, limits.max_cpu_plan_bytes // 16)
    )
    bases = np.asarray(plan.edge_orbit_bases, dtype=np.int64)
    provider = _StreamRelations(
        current,
        model.transporters,
        model.relation_by_source,
        model.point_sources,
        plan.orbital_sources,
        plan.orbital_targets,
        bases,
        model.edge_codes,
        model.dense_edge_lookup,
    )
    return OrbitalPairBackend(
        order=plan.carrier_order,
        provider=provider,
        atomic=model.atomic_colors,
        weights=plan.orbital_weights,
        point_sizes=np.asarray(plan.edge_orbit_sizes),
        sources=plan.orbital_sources,
        targets=model.point_sources[plan.orbital_targets],
        diagonal=model.relation_by_source[np.arange(len(bases)), bases],
        transpose=provider.transpose_indices(),
        limits=limits,
        depth=depth,
        root_digest=root_graph_digest(graph),
    )


def _payload_digest(metadata: dict[str, Any], arrays: dict[str, np.ndarray]) -> str:
    digest = sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
    for name, array in sorted(arrays.items()):
        digest.update(name.encode() + b"\0")
        digest.update(str(array.dtype).encode() + b"\0")
        digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
        # Hashing a contiguous memory view avoids another full-sized bytes copy.
        if array.size:
            digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def save_backend(backend: DensePairBackend | OrbitalPairBackend, path: str | Path) -> None:
    """Persist exact CPU metadata without pickle or learned state.

    Files include a checksum and root/depth binding. They are reusable across
    weights, architectures, widths, and devices. Rebuild after changes to the
    cache schema or structural algorithms; this is schema version 1.
    """

    metadata: dict[str, Any] = {
        "schema": "ilg-tower-matrix-backend-v1",
        "order": backend.order,
        "depth": backend.depth,
        "root_digest": backend.root_digest,
    }
    if isinstance(backend, DensePairBackend):
        metadata["kind"] = "dense"
        arrays = {"relations": backend.relations.numpy()}
    else:
        metadata["kind"] = "orbital"
        arrays = {
            "atomic": backend.atomic,
            "weights": backend.weights,
            "point_sizes": backend.point_sizes,
            "sources": backend.sources,
            "targets": backend.targets,
            "diagonal": backend.diagonal_indices,
            "transpose": backend.transpose_indices,
        }
        provider = backend.provider
        if isinstance(provider, _DenseRelations):
            metadata["provider"] = "explicit"
            arrays.update(labels=provider.labels, representatives=provider.representatives)
        elif isinstance(provider, _RootLiftedRelations):
            metadata["provider"] = "root_lifted"
            metadata["tower_orders"] = [graph.order for graph in provider.tower]
            arrays.update(
                transporters=provider.transporters,
                relation_by_source=provider.relation_by_source,
                point_sources=provider.point_sources,
                pair_sources=provider.pair_sources,
                pair_targets=provider.pair_targets,
                bases=provider.bases,
            )
            arrays.update(
                {f"tower_endpoints_{i}": graph.endpoints for i, graph in enumerate(provider.tower)}
            )
        else:
            metadata["provider"] = "streamed"
            metadata["parent_order"] = provider.parent.order
            metadata["dense_edge_lookup"] = provider.dense_edge_lookup is not None
            arrays.update(
                parent_endpoints=provider.parent.endpoints,
                transporters=provider.transporters,
                relation_by_source=provider.relation_by_source,
                point_sources=provider.point_sources,
                pair_sources=provider.pair_sources,
                pair_targets=provider.pair_targets,
                bases=provider.bases,
                edge_codes=provider.edge_codes,
            )
            if provider.dense_edge_lookup is not None:
                arrays["dense_edge_lookup"] = provider.dense_edge_lookup
    metadata["payload_sha256"] = _payload_digest(metadata, arrays)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=destination.parent, prefix=destination.name, suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        np.savez(
            handle,
            metadata=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), dtype=np.uint8),
            **arrays,
        )
    temporary.replace(destination)


def load_backend(
    path: str | Path,
    *,
    expected_root_digest: str | None = None,
    expected_depth: int | None = None,
    limits: MatrixBackendLimits | None = None,
) -> DensePairBackend | OrbitalPairBackend:
    """Load a checksummed CPU plan and optionally require its root/depth binding."""

    limits = limits or MatrixBackendLimits()
    with ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > limits.max_cpu_plan_bytes // 2:
            raise GraphResourceError("cached plan exceeds conservative CPU loading budget")
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].tobytes())
        if metadata.get("schema") != "ilg-tower-matrix-backend-v1":
            raise ValueError("unknown matrix backend cache schema")
        if expected_root_digest is not None and metadata["root_digest"] != expected_root_digest:
            raise ValueError("cached backend root digest differs from the requested root")
        if expected_depth is not None and metadata["depth"] != expected_depth:
            raise ValueError("cached backend depth differs from the requested depth")
        if metadata["order"] > limits.max_tower_vertices:
            raise GraphResourceError("cached carrier exceeds max_tower_vertices")
        arrays = {name: archive[name] for name in archive.files if name != "metadata"}
    checksum = metadata.pop("payload_sha256")
    if checksum != _payload_digest(metadata, arrays):
        raise ValueError("matrix backend cache checksum mismatch")
    common = {
        "limits": limits,
        "depth": metadata["depth"],
        "root_digest": metadata["root_digest"],
    }
    if metadata["kind"] == "dense":
        return DensePairBackend(torch.from_numpy(arrays["relations"]), **common)
    if metadata["kind"] != "orbital":
        raise ValueError("unknown matrix backend cache kind")
    if metadata["provider"] == "explicit":
        provider: _DenseRelations | _StreamRelations | _RootLiftedRelations = _DenseRelations(
            arrays["labels"], arrays["representatives"]
        )
    elif metadata["provider"] == "root_lifted":
        provider = _RootLiftedRelations(
            tuple(
                IndexedGraph(order, arrays[f"tower_endpoints_{i}"])
                for i, order in enumerate(metadata["tower_orders"])
            ),
            *(
                arrays[name]
                for name in (
                    "transporters",
                    "relation_by_source",
                    "point_sources",
                    "pair_sources",
                    "pair_targets",
                    "bases",
                )
            ),
            max_workspace_bytes=limits.max_cpu_plan_bytes // 8,
        )
    elif metadata["provider"] == "streamed":
        provider = _StreamRelations(
            IndexedGraph(metadata["parent_order"], arrays["parent_endpoints"]),
            *(
                arrays[name]
                for name in (
                    "transporters",
                    "relation_by_source",
                    "point_sources",
                    "pair_sources",
                    "pair_targets",
                    "bases",
                    "edge_codes",
                )
            ),
            arrays.get("dense_edge_lookup"),
        )
    else:
        raise ValueError("unknown matrix backend relation provider")
    return OrbitalPairBackend(
        order=metadata["order"],
        provider=provider,
        **{
            name: arrays[name]
            for name in (
                "atomic",
                "weights",
                "point_sizes",
                "sources",
                "targets",
                "diagonal",
                "transpose",
            )
        },
        **common,
    )


# Modules whose code determines a cached plan. Hashing their bytes (without
# importing optional dependencies) makes a source edit rebuild the cache.
_CACHE_SOURCES = (
    "neural/matrix_backend.py",
    "neural/line_input.py",
    "neural/relations.py",
    "graphs.py",
    "exact.py",
    "burnside.py",
    "symmetry/orbital.py",
)


@lru_cache(maxsize=1)
def _source_digest() -> str:
    package = Path(__file__).resolve().parents[1]
    digest = sha256(b"ilg-tower-matrix-backend-sources-v1\0")
    for relative in _CACHE_SOURCES:
        digest.update(relative.encode())
        digest.update((package / relative).read_bytes())
    return digest.hexdigest()


def backend_cache_path(
    cache_dir: str | Path,
    graph: IndexedGraph,
    *,
    depth: int,
    kind: str,
    orbital_preparation: str = "root_lifted",
) -> Path:
    """The shared cache key used by preparation and experiment provenance."""

    strategy = f"-{orbital_preparation}" if kind == "orbital" else ""
    return (
        Path(cache_dir)
        / f"v1-{root_graph_digest(graph)}-{_source_digest()[:16]}-r{depth}-{kind}{strategy}.npz"
    )


def build_line_backend(
    graph: IndexedGraph,
    *,
    depth: int,
    kind: str = "dense",
    limits: MatrixBackendLimits | None = None,
    cache_dir: str | Path | None = None,
    orbital_preparation: str = "root_lifted",
) -> DensePairBackend | OrbitalPairBackend:
    """Build one root-bound carrier, optionally reusing a checksummed CPU plan.

    See ``_build_line_backend`` for representation details. The cache key
    includes exact indexed-root digest, depth, backend kind, schema version and
    a digest of the preparation source files.
    Preprocessing depends only on the graph, and must be charged separately in
    performance reports. A cache hit does not rerun graph automorphism search.
    """

    _integer("depth", depth)
    if kind not in {"dense", "orbital"}:
        raise ValueError("kind must be 'dense' or 'orbital'")
    if orbital_preparation not in {"root_lifted", "predecessor"}:
        raise ValueError("orbital_preparation must be 'root_lifted' or 'predecessor'")
    cache = None
    if cache_dir is not None:
        cache = backend_cache_path(
            cache_dir, graph, depth=depth, kind=kind, orbital_preparation=orbital_preparation
        )
        if cache.is_file():
            backend = load_backend(
                cache,
                expected_root_digest=root_graph_digest(graph),
                expected_depth=depth,
                limits=limits,
            )
            backend._cache_hit = True
            return backend
    backend = _build_line_backend(
        graph, depth=depth, kind=kind, limits=limits, orbital_preparation=orbital_preparation
    )
    if cache is not None:
        save_backend(backend, cache)
    return backend


__all__ = [
    "DensePairBackend",
    "MatrixBackendLimits",
    "OrbitalPairBackend",
    "backend_cache_path",
    "build_line_backend",
    "load_backend",
    "root_graph_digest",
    "save_backend",
]
