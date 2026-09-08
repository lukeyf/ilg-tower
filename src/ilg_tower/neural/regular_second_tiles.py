"""Bounded exact second-round queries on X=L³(root), for regular roots.

The prepared object stores only K=L(root) matrices and neighbor positions.
Disjoint wedge triples use the vectorized closed histogram formula; overlaps
use the independently tested constant-category query. No X vertex list, pair
table, second-round class namespace, or class multiplicities are constructed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np

from ..graphs import GraphResourceError, IndexedGraph
from .regular_line_prefix import RegularLinePrefix, compile_regular_r3_prefix
from .regular_second_plan import (
    _first_color,
    _first_line_matrices,
    _integer,
    _regular_degree,
    _second_histogram,
)


def _array(value, columns=None):
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "iu":
        raise TypeError("queries must be NumPy integer arrays")
    if (columns is None and value.ndim != 1) or (
        columns is not None and (value.ndim != 2 or value.shape[1] != columns)
    ):
        shape = "[M]" if columns is None else f"[M,{columns}]"
        raise ValueError(f"query array must have shape {shape}")
    return value


def _marginal(wedges, adjacency, common, degree, order):
    a, b, c = wedges.T
    tau = adjacency[b, c]
    u = common[a, b] + common[a, c]
    v = common[b, c]
    result = np.zeros((len(wedges), 8), dtype=np.int64)
    result[:, 0] = 1
    result[:, 1] = 2 * (degree - 1 - tau)
    result[:, 2] = 2 * (degree - 2 + tau)
    result[:, 7] = comb(degree - 2, 2)
    result[:, 6] = u + 2 * tau * (degree - 3)
    result[:, 5] = 2 * (degree - 1) * (degree - 2) - result[:, 6] + v - 1
    result[:, 4] = 2 * (degree - 1) ** 2 + 2 - u - 2 * v - 2 * tau * (degree - 2)
    result[:, 3] = order - result.sum(axis=1)
    return result, tau


def _disjoint_histograms(first, second, adjacency, common, degree, order):
    """Evaluate the complete eight-by-eight integer formula, including zeros."""
    mx, tx = _marginal(first, adjacency, common, degree, order)
    my, ty = _marginal(second, adjacency, common, degree, order)
    bmat = adjacency[first[:, :, None], second[:, None, :]]
    cmat = common[first[:, :, None], second[:, None, :]]
    b = bmat[:, 0, 0]
    r, s = bmat[:, 0, 1:].sum(axis=1), bmat[:, 1:, 0].sum(axis=1)
    t = bmat[:, 1:, 1:].sum(axis=(1, 2))
    px = (bmat[:, 1:, 0] * bmat[:, 1:, 1:].sum(axis=2)).sum(axis=1)
    py = (bmat[:, 0, 1:] * bmat[:, 1:, 1:].sum(axis=1)).sum(axis=1)
    qx = (bmat[:, 1:, 1] * bmat[:, 1:, 2]).sum(axis=1)
    qy = (bmat[:, 1, 1:] * bmat[:, 2, 1:]).sum(axis=1)
    ax, ay = degree - 2 - tx, degree - 2 - ty
    hx, hy = degree - 2 - b - r, degree - 2 - b - s
    w00 = cmat[:, 0, 0] - r - s
    w01 = cmat[:, 0, 1:].sum(axis=1) - 2 * b - t - ty * r
    w10 = cmat[:, 1:, 0].sum(axis=1) - 2 * b - t - tx * s
    w11 = cmat[:, 1:, 1:].sum(axis=(1, 2)) - 2 * r - 2 * s - (tx + ty) * t
    result = np.zeros((len(first), 8, 8), dtype=np.int64)
    result[:, 4, 4] = w11
    result[:, 4, 5] = w10 + ay * t - py - 2 * qy
    result[:, 4, 6], result[:, 4, 7] = ty * t, s * hy
    result[:, 5, 4] = w01 + ax * t - px - 2 * qx
    result[:, 5, 5] = w00 + ax * s + ay * r - px - py + qx + qy
    result[:, 5, 6], result[:, 5, 7] = px + ty * r, b * hy + s * (s - 1) // 2
    result[:, 6, 4], result[:, 6, 5], result[:, 6, 7] = tx * t, py + tx * s, b * s
    result[:, 7, 4], result[:, 7, 5], result[:, 7, 6] = r * hx, b * hx + r * (r - 1) // 2, b * r
    result[:, 1, 4], result[:, 1, 5] = t, s
    result[:, 2, 4], result[:, 2, 5] = 2 * r, 2 * b
    result[:, 4, 1], result[:, 5, 1] = t, r
    result[:, 4, 2], result[:, 5, 2] = 2 * s, 2 * b
    mixed_total = result.sum(axis=(1, 2))
    left = mx - result.sum(axis=2)
    right = my - result.sum(axis=1)
    result[:, :, 3], result[:, 3, :] = left, right
    result[:, 3, 3] = mx[:, 3] + my[:, 3] - order + mixed_total
    return result


@dataclass(frozen=True, slots=True)
class SecondRoundTile:
    """Predecessor canonical slots and exact histograms with matching prefixes.

    Aligned queries return [M] and [M,8,8]; Cartesian queries return [P,Q]
    and [P,Q,8,8]. Canonical slots are D,E-,E+,M0,M1,M2,M3,M4, including
    absent first colors. Values are structural counts, not neural inputs.
    """

    predecessor: np.ndarray
    histogram: np.ndarray


@dataclass(frozen=True, slots=True)
class PreparedRegularSecondTiles:
    """Prepare through the factory; query arrays remain on the CPU.

    Limits cover the explicit NumPy payload owned by this object and one
    query, separately from caller inputs, previously returned tiles, Python
    objects, and process RSS. No full-carrier state is retained.
    """

    prefix: RegularLinePrefix
    adjacency: np.ndarray = field(repr=False)
    common: np.ndarray = field(repr=False)
    neighbors: np.ndarray = field(repr=False)
    arm_row_starts: np.ndarray = field(repr=False)
    max_tile_pairs: int
    max_working_bytes: int

    @property
    def order(self):
        return self.prefix.order

    @property
    def first_colors(self):
        d = self.prefix.first_line_degree
        return ((0, 4 * d - 6), (1, 2 * d - 4), (1, 2 * d - 3), *((2, j) for j in range(5)))

    @property
    def prefix_class_slots(self):
        ids = {value: index for index, value in enumerate(self.first_colors)}
        return tuple(
            ids[item.atomic_relation, item.common_neighbors] for item in self.prefix.classes
        )

    @property
    def resident_numpy_bytes(self):
        return sum(
            a.nbytes for a in (self.adjacency, self.common, self.neighbors, self.arm_row_starts)
        )

    def query_payload_bound(self, pairs, input_rows):
        """Conservative peak explicit payload, including returned histograms."""
        _integer("pairs", pairs)
        _integer("input_rows", input_rows)
        extra = 2048 * pairs + 128 * input_rows + (8192 if pairs or input_rows else 0)
        return self.resident_numpy_bytes + extra

    def _guard(self, pairs, input_rows):
        if pairs > self.max_tile_pairs:
            raise GraphResourceError("query exceeds max_tile_pairs")
        if self.query_payload_bound(pairs, input_rows) > self.max_working_bytes:
            raise GraphResourceError("second-round tile exceeds max_working_bytes")

    def _validate_wedges(self, value):
        if not len(value):
            return value.astype(np.int64, copy=False)
        if not self.order:
            raise ValueError("empty top carrier has no target wedges")
        if int(value.min()) < 0 or int(value.max()) >= self.prefix.first_line_order:
            raise ValueError("wedge coordinate lies outside K")
        value = value.astype(np.int64, copy=False)
        a, b, c = value.T
        if np.any((a == b) | (a == c) | (b == c)):
            raise ValueError("a wedge requires three distinct coordinates")
        if not np.all(self.adjacency[a, b]) or not np.all(self.adjacency[a, c]):
            raise ValueError("wedge arms must be neighbors of its center")
        return value

    def vertex_wedges(self, indices):
        """Unrank bounded flat X vertex IDs, without enumerating the carrier.

        Centers increase first, then the two arms follow lexicographic K
        neighbor order. Integer row-start search avoids rounding an inverse
        quadratic formula. Input must be an integer NumPy array of shape [M].
        """
        indices = _array(indices)
        if len(indices) > self.max_tile_pairs:
            raise GraphResourceError("vertex batch exceeds max_tile_pairs")
        payload = self.resident_numpy_bytes + 256 * len(indices) + (4096 if len(indices) else 0)
        if payload > self.max_working_bytes:
            raise GraphResourceError("vertex batch exceeds max_working_bytes")
        if not len(indices):
            return np.empty((0, 3), dtype=np.int64)
        if int(indices.min()) < 0 or int(indices.max()) >= self.order:
            raise ValueError("top vertex index lies outside the carrier")
        indices = indices.astype(np.int64, copy=False)
        per_center = comb(self.prefix.first_line_degree, 2)
        center, rank = indices // per_center, indices % per_center
        left = np.searchsorted(self.arm_row_starts, rank, side="right") - 1
        right = left + 1 + rank - self.arm_row_starts[left]
        return np.stack(
            (center, self.neighbors[center, left], self.neighbors[center, right]), axis=1
        )

    def _evaluate(self, first, second):
        count = len(first)
        histogram = np.zeros((count, 8, 8), dtype=np.int64)
        predecessor = np.full(count, 3, dtype=np.uint8)
        disjoint = ~np.any(first[:, :, None] == second[:, None, :], axis=(1, 2))
        if np.any(disjoint):
            histogram[disjoint] = _disjoint_histograms(
                first[disjoint],
                second[disjoint],
                self.adjacency,
                self.common,
                self.prefix.first_line_degree,
                self.order,
            )
        ids = {value: index for index, value in enumerate(self.first_colors)}
        for index in np.flatnonzero(~disjoint):
            a, b, c = map(int, first[index])
            p, q, r = map(int, second[index])
            x, y = (a, (b, c)), (p, (q, r))
            predecessor[index] = ids[_first_color(x, y, self.prefix.first_line_degree)]
            for left, right, multiplicity in _second_histogram(
                x,
                y,
                self.adjacency,
                self.common,
                self.prefix.first_line_degree,
                ids,
                self.order,
                available_entries=64,
            ):
                histogram[index, left, right] = multiplicity
        if np.any(histogram < 0) or np.any(histogram.sum(axis=(1, 2)) != self.order):
            raise ArithmeticError("invalid second-round histogram mass")
        occupied = self.prefix_class_slots
        if np.any(~np.isin(predecessor, occupied)):
            raise ArithmeticError("predecessor is absent from the analytic first partition")
        for absent in set(range(8)) - set(occupied):
            if np.any(histogram[:, absent, :]) or np.any(histogram[:, :, absent]):
                raise ArithmeticError("histogram uses an absent first-round class")
        return SecondRoundTile(predecessor, histogram)

    def evaluate_pairs(self, first, second):
        """Evaluate aligned [M,3] target arrays; arm order is immaterial."""
        first, second = _array(first, 3), _array(second, 3)
        if len(first) != len(second):
            raise ValueError("aligned target arrays must have the same length")
        self._guard(len(first), len(first) + len(second))
        return self._evaluate(self._validate_wedges(first), self._validate_wedges(second))

    def evaluate_cartesian(self, first, second):
        """Evaluate a bounded [P,Q] Cartesian tile, preserving its shape."""
        first, second = _array(first, 3), _array(second, 3)
        p, q = len(first), len(second)
        self._guard(p * q, p + q)
        first, second = self._validate_wedges(first), self._validate_wedges(second)
        result = self._evaluate(np.repeat(first, q, axis=0), np.tile(second, (p, 1)))
        return SecondRoundTile(
            result.predecessor.reshape(p, q), result.histogram.reshape(p, q, 8, 8)
        )


def prepare_regular_second_tiles(
    root: IndexedGraph,
    *,
    max_intermediate_order=2048,
    max_working_bytes=256_000_000,
    max_tile_pairs=65536,
) -> PreparedRegularSecondTiles:
    """Prepare only K adjacency/codegrees, neighbor ranks and the exact prefix.

    The preparation payload is checked before either existing compiler builds
    matrices. Matrix multiplication is on K only; its arithmetic uses the same
    conservative |K|^5 signed-int64 guard as the analytic prefix compiler.
    """
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    for name, value in (
        ("max_intermediate_order", max_intermediate_order),
        ("max_working_bytes", max_working_bytes),
        ("max_tile_pairs", max_tile_pairs),
    ):
        _integer(name, value)
    root_degree = _regular_degree(root, max_intermediate_order)
    n = root.edge_count
    degree = 2 * root_degree - 2 if n else 0
    order = n * comb(degree, 2) if degree >= 2 else 0
    if order:
        if n**5 > np.iinfo(np.int64).max:
            raise GraphResourceError("first-line arithmetic exceeds the int64 safety bound")
        payload = 32 * n**2 + 512 * (n + root.order + 1) + 8192
        if payload > max_working_bytes:
            raise GraphResourceError("second-round preparation exceeds max_working_bytes")
    prefix = compile_regular_r3_prefix(
        root,
        max_intermediate_order=max_intermediate_order,
        max_working_bytes=max_working_bytes,
    )
    if order:
        adjacency, common = _first_line_matrices(root)
        neighbors = np.flatnonzero(adjacency).reshape(n, degree) % n
        i = np.arange(degree - 1, dtype=np.int64)
        row_starts = i * (2 * degree - i - 1) // 2
    else:
        adjacency = np.empty((0, 0), dtype=np.int64)
        common = np.empty((0, 0), dtype=np.int64)
        neighbors = np.empty((0, 0), dtype=np.int64)
        row_starts = np.empty(0, dtype=np.int64)
    for array in (adjacency, common, neighbors, row_starts):
        array.flags.writeable = False
    return PreparedRegularSecondTiles(
        prefix,
        adjacency,
        common,
        neighbors,
        row_starts,
        max_tile_pairs,
        max_working_bytes,
    )


__all__ = ["PreparedRegularSecondTiles", "SecondRoundTile", "prepare_regular_second_tiles"]
