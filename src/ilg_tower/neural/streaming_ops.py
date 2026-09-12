"""Bounded structural operations for channel-streamed pair-matrix programs.

All pair states in this module are flat ``[q, channels]`` tensors. Dense
backends are reshaped only at the matrix-product boundary; orbital and Fourier
backends keep their compressed representation. Structural indices are copied
one row tile at a time. Native ILG can retain one byte per pair state for its
repeated atomic lookups, bounded to 160 MB and owned by one encoder execution.

``product_forward`` and ``product_vjp`` are first-order execution primitives,
not differentiable building blocks for higher-order autograd. The VJP replays
the existing backend on one channel stripe, preserving its exact product and
Fourier adjoints (including unequal stabilizer weights). No approximation or
new learned feature is introduced. Floating-point summation order may change.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from torch import Tensor

from .matrix_backend import DensePairBackend, OrbitalPairBackend, _integer, _matched

MAX_ATOMIC_CACHE_BYTES = 160_000_000


class PairStructure:
    """Row-tiled access to the three supported backends' fixed structure."""

    def __init__(self, backend, row_chunk_size: int = 65536, *, cache_relation_codes=False) -> None:
        if not isinstance(backend, (DensePairBackend, OrbitalPairBackend)):
            raise TypeError("streaming requires a dense, orbital, or Fourier pair backend")
        _integer("row_chunk_size", row_chunk_size, positive=True)
        self.backend = backend
        self.row_chunk_size = row_chunk_size
        self.order = backend.order
        self.pair_state_count = backend.pair_state_count
        self.node_state_count = backend.node_state_count
        self.is_dense = isinstance(backend, DensePairBackend)
        # Equality orbitals do not move under a Fourier relabeling gauge.
        # Keep only this small point-orbit-sized table, not Q atomic labels.
        self._sorted_diagonal_indices = (
            None if self.is_dense else np.sort(np.asarray(backend.diagonal_indices, dtype=np.int64))
        )
        self._row_index_cache: dict[torch.device, Tensor] = {}
        self._cache_relation_codes = (
            cache_relation_codes and self.pair_state_count <= MAX_ATOMIC_CACHE_BYTES
        )
        self._relation_code_cache: Tensor | None = None

    def rows(self) -> Iterator[tuple[int, int]]:
        for start in range(0, self.pair_state_count, self.row_chunk_size):
            yield start, min(start + self.row_chunk_size, self.pair_state_count)

    def _bounds(self, start: int, stop: int) -> None:
        if not 0 <= start <= stop <= self.pair_state_count:
            raise ValueError("row range is outside the pair representation")

    def flat(self, value: Tensor) -> Tensor:
        """Expose a native pair tensor as a flat view when its layout permits."""
        self.backend._pair(value)
        return value.reshape(self.pair_state_count, value.shape[-1])

    def native(self, value: Tensor) -> Tensor:
        self._pair(value)
        if self.is_dense:
            return value.reshape(self.order, self.order, value.shape[-1])
        return value

    def _pair(self, value: Tensor) -> None:
        if value.ndim != 2 or value.shape[0] != self.pair_state_count:
            raise ValueError("flat pair tensor must have shape [q, channels]")

    @staticmethod
    def _index(values: np.ndarray, device) -> Tensor:
        return torch.from_numpy(np.asarray(values, dtype=np.int64)).to(device=device)

    def relation_codes(self, start: int, stop: int, device) -> Tensor:
        """Atomic types: equality=0, adjacency=1, nonadjacency=2."""
        self._bounds(start, stop)
        cache = self._relation_cache(device)
        if cache is not None:
            return cache[start:stop].to(dtype=torch.long)
        return self._uncached_relation_codes(start, stop, device)

    def _uncached_relation_codes(self, start, stop, device):
        if self.is_dense:
            return self.backend.relations.reshape(-1)[start:stop].to(device=device)
        if hasattr(self.backend, "relation_codes_at"):
            return self._index(
                self.backend.relation_codes_at(np.arange(start, stop, dtype=np.int64)), device
            )
        return self._index(self.backend.atomic[start:stop], device)

    def _relation_cache(self, device):
        if not self._cache_relation_codes:
            return None
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if self._relation_code_cache is None or self._relation_code_cache.device != device:
            # No cache lives on a backend/cohort view. A device change replaces
            # the sole cache; construction never materializes a full long table.
            self._relation_code_cache = None
            cache = torch.empty(self.pair_state_count, dtype=torch.uint8, device=device)
            for start, stop in self.rows():
                cache[start:stop].copy_(self._uncached_relation_codes(start, stop, device))
            self._relation_code_cache = cache
        return self._relation_code_cache

    atomic_codes = relation_codes

    def relation_codes_at(self, indices: Tensor | np.ndarray, device) -> Tensor:
        """Gather arbitrary tile indices without copying the full code table."""
        selected = torch.as_tensor(indices).detach().to(device="cpu", dtype=torch.long)
        if selected.numel() and (
            selected.min().item() < 0 or selected.max().item() >= self.pair_state_count
        ):
            raise ValueError("relation index is outside the pair representation")
        cache = self._relation_cache(device)
        if cache is not None:
            return cache[selected.to(device=cache.device)].to(dtype=torch.long)
        if self.is_dense:
            return self.backend.relations.reshape(-1)[selected].to(device=device)
        if hasattr(self.backend, "relation_codes_at"):
            return self._index(self.backend.relation_codes_at(selected.numpy()), device)
        return self._index(self.backend.atomic[selected.numpy()], device)

    def diagonal(self, start: int, stop: int, prototype: Tensor) -> Tensor:
        self._bounds(start, stop)
        result = prototype.new_zeros((stop - start, 1))
        indices = self._diagonal_offsets(start, stop)
        if len(indices):
            result[self._index(indices, prototype.device)] = 1
        return result

    def _diagonal_offsets(self, start, stop):
        if self.is_dense:
            stride = self.order + 1
            first = (start + stride - 1) // stride
            last = (stop + stride - 1) // stride
            return np.arange(first, last, dtype=np.int64) * stride - start
        indices = self._sorted_diagonal_indices
        first, last = np.searchsorted(indices, (start, stop))
        return indices[first:last] - start

    def diagonal_selection(self, start: int, stop: int, device) -> tuple[Tensor, Tensor]:
        """Ordered local diagonal/off-diagonal indices without adjacency lookup.

        Repeated channel stripes select the same structural rows. Most large
        orbital tiles contain no diagonal entries, so they reuse one bounded
        device arange. Mixed tiles need only the fixed diagonal list and a
        NumPy complement; no CPU torch.nonzero thread pool or Q-sized cache is
        involved. Index order is identical to nonzero(relation_codes == 0).
        """
        self._bounds(start, stop)
        length = stop - start
        if length > self.row_chunk_size:
            raise ValueError("diagonal selection exceeds the configured row tile")
        device = torch.device(device)
        diagonal = self._diagonal_offsets(start, stop)
        if not len(diagonal) or len(diagonal) == length:
            rows = self._row_index_cache.get(device)
            if rows is None or rows.numel() < length:
                rows = torch.arange(length, dtype=torch.long, device=device)
                self._row_index_cache[device] = rows
            selected = rows[:length]
            return (selected, selected[:0]) if len(diagonal) else (selected[:0], selected)
        mask = np.ones(length, dtype=bool)
        mask[diagonal] = False
        return self._index(diagonal, device), self._index(np.flatnonzero(mask), device)

    def source_indices(self, start: int, stop: int, device) -> Tensor:
        self._bounds(start, stop)
        if self.is_dense:
            return torch.arange(start, stop, device=device) // max(self.order, 1)
        return self._index(self.backend.sources[start:stop], device)

    def target_indices(self, start: int, stop: int, device) -> Tensor:
        self._bounds(start, stop)
        if self.is_dense:
            return torch.arange(start, stop, device=device) % max(self.order, 1)
        return self._index(self.backend.targets[start:stop], device)

    def transpose_indices(self, start: int, stop: int, device) -> Tensor:
        self._bounds(start, stop)
        if self.is_dense:
            rows = torch.arange(start, stop, device=device)
            n = max(self.order, 1)
            return (rows % n) * n + rows // n
        return self._index(self.backend.transpose_indices[start:stop], device)

    def diagonal_indices(self, device) -> Tensor:
        if self.is_dense:
            return torch.arange(self.order, device=device) * (self.order + 1)
        return self._index(self.backend.diagonal_indices, device)

    def weights(self, start: int, stop: int, prototype: Tensor) -> Tensor:
        self._bounds(start, stop)
        if self.is_dense:
            return prototype.new_ones((stop - start, 1))
        return torch.from_numpy(self.backend.weights[start:stop]).to(prototype)[:, None]

    def valencies(self, start: int, stop: int, prototype: Tensor) -> Tensor:
        self._bounds(start, stop)
        if self.is_dense:
            return prototype.new_ones((stop - start, 1))
        return torch.from_numpy(self.backend.valencies[start:stop]).to(prototype)[:, None]

    def point_weights(self, prototype: Tensor) -> Tensor:
        if self.is_dense:
            return prototype.new_ones((self.node_state_count, 1))
        return torch.from_numpy(self.backend.point_sizes).to(prototype)[:, None]

    def pair_summary(self, pairs: Tensor) -> Tensor:
        """Concatenate weighted diagonal and off-diagonal sums."""
        self._pair(pairs)
        diagonal = pairs.new_zeros(pairs.shape[-1])
        off_diagonal = pairs.new_zeros(pairs.shape[-1])
        for start, stop in self.rows():
            mask = self.diagonal(start, stop, pairs)
            weight = self.weights(start, stop, pairs)
            diagonal = diagonal + (pairs[start:stop] * mask * weight).sum(dim=0)
            off_diagonal = off_diagonal + (pairs[start:stop] * (1 - mask) * weight).sum(dim=0)
        return torch.cat((diagonal, off_diagonal))

    def pair_summary_vjp(
        self, gradient: Tensor, start: int, stop: int, prototype: Tensor
    ) -> Tensor:
        """Return a row tile of the summary's exact Euclidean adjoint."""
        if gradient.ndim != 1 or gradient.numel() % 2:
            raise ValueError("pair summary gradient must be a vector of even length")
        left, right = gradient.chunk(2)
        mask = self.diagonal(start, stop, prototype).bool()
        return torch.where(mask, left[None, :], right[None, :]) * self.weights(
            start, stop, prototype
        )

    def node_pool(self, nodes: Tensor) -> Tensor:
        self.backend._node(nodes)
        return (nodes * self.point_weights(nodes)).sum(dim=0)

    def node_pool_vjp(self, gradient: Tensor, prototype: Tensor | None = None) -> Tensor:
        if gradient.ndim != 1:
            raise ValueError("node pool gradient must be a vector")
        return self.point_weights(gradient if prototype is None else prototype) * gradient[None, :]

    def matvec(self, pairs: Tensor, nodes: Tensor) -> Tensor:
        """Row-tiled exact matrix-vector product, including orbital valencies."""
        self._pair(pairs)
        self.backend._node(nodes)
        _matched(pairs, nodes)
        result = pairs.new_zeros((self.node_state_count, pairs.shape[-1]))
        for start, stop in self.rows():
            source = self.source_indices(start, stop, pairs.device)
            target = self.target_indices(start, stop, pairs.device)
            message = pairs[start:stop] * nodes[target] * self.valencies(start, stop, pairs)
            result = result.index_add(0, source, message)
        return result

    @torch.no_grad()
    def matvec_vjp(self, pairs: Tensor, nodes: Tensor, gradient: Tensor) -> tuple[Tensor, Tensor]:
        self._pair(pairs)
        self.backend._node(nodes)
        self.backend._node(gradient)
        _matched(pairs, nodes)
        _matched(nodes, gradient)
        dp, dn = torch.empty_like(pairs), torch.zeros_like(nodes)
        for start, stop in self.rows():
            source = self.source_indices(start, stop, pairs.device)
            target = self.target_indices(start, stop, pairs.device)
            incoming = gradient[source] * self.valencies(start, stop, pairs)
            dp[start:stop] = incoming * nodes[target]
            dn.index_add_(0, target, incoming * pairs[start:stop])
        return dp, dn


@torch.no_grad()
def product_forward(backend, left: Tensor, right: Tensor) -> Tensor:
    """Evaluate one channel stripe without retaining an autograd graph."""
    ops = PairStructure(backend)
    return ops.flat(backend.matmul(ops.native(left), ops.native(right)))


def product_vjp(backend, left: Tensor, right: Tensor, gradient: Tensor) -> tuple[Tensor, Tensor]:
    """Replay one stripe and return detached first derivatives of both inputs.

    Inputs may be noncontiguous channel views. Replay detaches those views; it
    does not copy their underlying full-width parent state. Fourier execution
    can conservatively hold ten stripe-sized arrays including caller operands
    and incoming gradient, plus the backend's bounded transform/GEMM scratch.
    This is a local operation estimate, not a whole-training CUDA memory bound.
    """
    ops = PairStructure(backend)
    ops._pair(left)
    ops._pair(right)
    ops._pair(gradient)
    _matched(left, gradient)
    with torch.enable_grad():
        replay_left = left.detach().requires_grad_(True)
        replay_right = right.detach().requires_grad_(True)
        output = ops.flat(backend.matmul(ops.native(replay_left), ops.native(replay_right)))
        dl, dr = torch.autograd.grad(
            output, (replay_left, replay_right), gradient, create_graph=False
        )
    return dl.detach(), dr.detach()
