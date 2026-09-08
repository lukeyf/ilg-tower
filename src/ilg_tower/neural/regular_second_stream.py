"""Repeatable final-target batches from analytic regular-line second queries.

This enumerates every ordered target pair in bounded batches, without creating
the complete second partition or its feature table. The quadratic target work
remains explicit and guarded. It is not a full-depth large-BREC fit claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..graphs import GraphResourceError
from .finite_round_plan import PairTransition
from .streamed_final import FinalPairBatch


@dataclass(frozen=True)
class RegularSecondFinalSource:
    query: object
    pair_batch_size: int = 1024
    max_total_pairs: int = 100_000

    def __post_init__(self):
        from .regular_second_tiles import PreparedRegularSecondTiles

        if not isinstance(self.query, PreparedRegularSecondTiles):
            raise TypeError("query must be prepared regular second-round tiles")
        if type(self.pair_batch_size) is not int or self.pair_batch_size < 1:
            raise ValueError("pair_batch_size must be a positive integer")
        if type(self.max_total_pairs) is not int or self.max_total_pairs < 0:
            raise ValueError("max_total_pairs must be a nonnegative integer")
        if self.order**2 > self.max_total_pairs:
            raise GraphResourceError("complete final target enumeration exceeds max_total_pairs")
        if self.order**2 > np.iinfo(np.int64).max:
            raise GraphResourceError("flattened final target indices exceed int64")
        effective = min(self.pair_batch_size, self.order**2)
        if effective > self.query.max_tile_pairs:
            raise GraphResourceError("final batch exceeds max_tile_pairs")
        # Includes the query output, slot selection, nonzero indices/counts,
        # contiguous transfer copies and target coordinates. Separate from
        # Python/framework allocation and caller-owned tensors.
        payload = self.query.resident_numpy_bytes + 6144 * effective + (8192 if effective else 0)
        if payload > self.query.max_working_bytes:
            raise GraphResourceError("final batch conversion exceeds max_working_bytes")

    @property
    def order(self):
        return self.query.order

    def batches(self, device):
        """Generate complete targets in flat row order on every invocation."""
        slots = np.asarray(self.query.prefix_class_slots, dtype=np.int64)
        to_prefix = np.full(8, -1, dtype=np.int64)
        to_prefix[slots] = np.arange(len(slots))
        for start in range(0, max(1, self.order**2), self.pair_batch_size):
            stop = min(start + self.pair_batch_size, self.order**2)
            ids = np.arange(start, stop, dtype=np.int64)
            rows = ids // self.order if self.order else ids
            columns = ids % self.order if self.order else ids
            tile = self.query.evaluate_pairs(
                self.query.vertex_wedges(rows), self.query.vertex_wedges(columns)
            )
            predecessor = to_prefix[tile.predecessor]
            if np.any(predecessor < 0):
                raise ArithmeticError("a requested target has an absent prefix color")
            histogram = tile.histogram[:, slots, :][:, :, slots]
            target, left, right = np.nonzero(histogram)
            counts = histogram[target, left, right]
            arrays = (predecessor, target, left, right, counts)
            transition = PairTransition(
                *(
                    torch.as_tensor(np.ascontiguousarray(value), dtype=torch.long, device=device)
                    for value in arrays
                )
            )
            weights = torch.ones(len(ids), dtype=torch.long, device=device)
            # No NumPy histogram or coordinate arrays survive while the caller
            # evaluates the neural batch. Only its sparse integer metadata does.
            del (
                ids,
                rows,
                columns,
                tile,
                predecessor,
                histogram,
                target,
                left,
                right,
                counts,
                arrays,
            )
            yield FinalPairBatch(transition, weights)
            del transition, weights


__all__ = ["RegularSecondFinalSource"]
