"""Exact first-color matrix actions on X=L²(K), for regular simple K.

Research operator, not a pair-refinement compiler. A vector entry belongs to
one K wedge (center, left arm, right arm), with left < right. All eight matrix
actions are returned as rows; absent colors have zero rows. No X pair matrix
is formed. Integer weights may be positive, zero or negative.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations
from math import comb
from time import perf_counter

import numpy as np


def _pattern_color(matching):
    replacement = [3, 4, 5]
    for position, named in matching:
        replacement[position] = named
    first = {frozenset((0, 1)), frozenset((0, 2))}
    second = {
        frozenset((replacement[0], replacement[1])),
        frozenset((replacement[0], replacement[2])),
    }
    if first == second:
        return 0
    shared = first & second
    if shared:
        left = next(iter(first - shared))
        right = next(iter(second - shared))
        return 1 + int(bool(left & right))
    return 3 + sum(bool(left & right) for left in first for right in second)


def _route(matching):
    specified = dict(matching)
    if not specified:
        return ("total",)
    if len(specified) == 1:
        position, named = matching[0]
        return ("center" if position == 0 else "arm", named)
    if len(specified) == 2:
        if 0 in specified:
            arm = next(position for position in specified if position != 0)
            return "center_arm", specified[0], specified[arm]
        return "arm_arm", *sorted(specified.values())
    return "full", specified[0]


def _mobius_routes():
    matchings = tuple(
        tuple(zip(positions, named, strict=True))
        for size in range(4)
        for positions in combinations(range(3), size)
        for named in permutations(range(3), size)
    )
    assert len(matchings) == 34
    coefficients = {}
    for matching in matchings:
        beta = [0] * 8
        for size in range(len(matching) + 1):
            for subset in combinations(matching, size):
                beta[_pattern_color(subset)] += (-1) ** (len(matching) - size)
        route = _route(matching)
        row = coefficients.setdefault(route, [0] * 8)
        for color, value in enumerate(beta):
            row[color] += value
    routes = tuple((route, tuple(beta)) for route, beta in coefficients.items() if any(beta))
    return matchings, routes


PARTIAL_MATCHINGS, MOBIUS_ROUTES = _mobius_routes()
_MAX_ROW_L1 = max(sum(abs(beta[color]) for _, beta in MOBIUS_ROUTES) for color in range(8))
_INT64_MAX = int(np.iinfo(np.int64).max)


def _integer(name, value):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _payload_bound(host_order, order):
    # Wedges and rotated lookups; eight output rows; conservative gather,
    # multiplication, parity-check and neighbor-position preparation arrays.
    # Includes owned copies of integer weights; excludes caller inputs/Python.
    return 160 * order + 48 * host_order**2 + 4096 * host_order + 8192


@dataclass(frozen=True)
class IncidenceColorOperator:
    host_order: int
    host_degree: int
    wedges: np.ndarray
    rotated_lookup: np.ndarray
    adjacency: np.ndarray
    metrics: dict

    @property
    def order(self):
        return len(self.wedges)

    @property
    def degree(self):
        return self.host_degree

    @property
    def first_color_labels(self):
        d = self.host_degree
        return ((0, 4 * d - 6), (1, 2 * d - 4), (1, 2 * d - 3), *((2, t) for t in range(5)))

    def apply(self, weights):
        """Return shape (8, N): row c is exactly A_c @ weights in int64.

        The guard bounds absolute values of every intermediate signed sum,
        including cancellation in Möbius inversion. Floating weights are
        intentionally outside this audited research operator's contract.
        """
        weights = np.asarray(weights)
        if weights.ndim != 1 or len(weights) != self.order or weights.dtype.kind not in "biu":
            raise ValueError("weights must be one integer vector indexed by the stored wedges")
        bound = max(abs(int(weights.min(initial=0))), abs(int(weights.max(initial=0))))
        if 2 * self.order * bound * _MAX_ROW_L1 > _INT64_MAX:
            raise OverflowError("integer weights exceed the signed int64 Möbius safety bound")
        weights = weights.astype(np.int64, copy=False)
        output = np.zeros((8, self.order), dtype=np.int64)
        if not self.order:
            return output
        center, left, right = self.wedges.T
        center_sum = np.zeros(self.host_order, dtype=np.int64)
        arm_sum = np.zeros(self.host_order, dtype=np.int64)
        center_arm = np.zeros((self.host_order, self.host_order), dtype=np.int64)
        arm_arm = np.zeros_like(center_arm)
        np.add.at(center_sum, center, weights)
        center_sum *= 2
        np.add.at(arm_sum, left, weights)
        np.add.at(arm_sum, right, weights)
        np.add.at(center_arm, (center, left), weights)
        np.add.at(center_arm, (center, right), weights)
        np.add.at(arm_arm, (left, right), weights)
        np.add.at(arm_arm, (right, left), weights)
        total = 2 * int(weights.sum(dtype=np.int64))
        for route, beta in MOBIUS_ROUTES:
            kind, *indices = route
            if kind == "total":
                mass = total
            elif kind == "center":
                mass = center_sum[self.wedges[:, indices[0]]]
            elif kind == "arm":
                mass = arm_sum[self.wedges[:, indices[0]]]
            elif kind in ("center_arm", "arm_arm"):
                table = center_arm if kind == "center_arm" else arm_arm
                mass = table[self.wedges[:, indices[0]], self.wedges[:, indices[1]]]
            elif indices[0] == 0:
                mass = weights
            else:
                lookup = self.rotated_lookup[:, indices[0] - 1]
                mass = weights[np.maximum(lookup, 0)]
                mass[lookup < 0] = 0
            for color, coefficient in enumerate(beta):
                if coefficient:
                    output[color] += coefficient * mass
        if any(np.any(row % 2) for row in output):
            raise ArithmeticError("ordered-wedge inversion did not produce even masses")
        output //= 2
        return output


def prepare_incidence_color_operator(
    adjacency,
    *,
    max_wedges=2_000_000,
    max_host_order=2048,
    max_working_bytes=512_000_000,
):
    """Prepare bounded arrays on regular K and its wedges, never on X pairs.

    Wedges are ordered by increasing center, then lexicographic unordered
    neighbor pairs. The working-byte bound is a conservative explicit NumPy
    payload bound, including returned arrays and an apply workspace. It is
    neither a Python/RSS nor a GPU-memory measurement.
    """
    started = perf_counter()
    for name, value in (
        ("max_wedges", max_wedges),
        ("max_host_order", max_host_order),
        ("max_working_bytes", max_working_bytes),
    ):
        _integer(name, value)
    adjacency = np.asarray(adjacency)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square array")
    n = len(adjacency)
    if n > max_host_order or n > np.iinfo(np.int32).max:
        raise ValueError("host order exceeds max_host_order or int32 neighbor indexing")
    if _payload_bound(n, 0) > max_working_bytes:
        raise ValueError("host validation exceeds max_working_bytes")
    if adjacency.dtype.kind not in "biu" or np.any((adjacency != 0) & (adjacency != 1)):
        raise ValueError("adjacency must be binary and integer")
    if np.any(adjacency.diagonal()) or not np.array_equal(adjacency, adjacency.T):
        raise ValueError("adjacency must describe a simple undirected graph")
    degrees = np.count_nonzero(adjacency, axis=1)
    degree = int(degrees[0]) if n else 0
    if np.any(degrees != degree):
        raise ValueError("host K must be regular")
    per_center = comb(degree, 2)
    order = n * per_center
    if order > max_wedges:
        raise ValueError("wedge carrier exceeds max_wedges")
    payload = _payload_bound(n, order)
    if payload > max_working_bytes:
        raise ValueError("operator exceeds max_working_bytes")
    wedges = np.empty((order, 3), dtype=np.int64)
    rotated = np.empty((order, 2), dtype=np.int64)
    if order:
        positions = np.full((n, n), -1, dtype=np.int32)
        i, j = np.triu_indices(degree, 1)
        for center in range(n):
            neighbors = np.flatnonzero(adjacency[center])
            positions[center, neighbors] = np.arange(degree, dtype=np.int32)
            block = slice(center * per_center, (center + 1) * per_center)
            wedges[block, 0] = center
            wedges[block, 1] = neighbors[i]
            wedges[block, 2] = neighbors[j]
        for index, (center_pos, a_pos, b_pos) in enumerate(((1, 0, 2), (2, 0, 1))):
            center = wedges[:, center_pos]
            a = positions[center, wedges[:, a_pos]]
            b = positions[center, wedges[:, b_pos]]
            low = np.minimum(a, b).astype(np.int64)
            high = np.maximum(a, b).astype(np.int64)
            rank = low * (2 * degree - low - 1) // 2 + high - low - 1
            rotated[:, index] = center * per_center + rank
            rotated[(a < 0) | (b < 0), index] = -1
    wedges.flags.writeable = rotated.flags.writeable = False
    stored_adjacency = np.array(adjacency, dtype=bool, copy=True)
    stored_adjacency.flags.writeable = False
    metrics = {
        "partial_matchings": len(PARTIAL_MATCHINGS),
        "grouped_marginal_routes": len(MOBIUS_ROUTES),
        "maximum_coefficient_row_l1": _MAX_ROW_L1,
        "explicit_numpy_payload_bound_bytes": payload,
        "payload_excludes": "caller inputs, Python objects, process overhead",
        "top_pair_positions_enumerated": 0,
        "preparation_seconds": perf_counter() - started,
    }
    return IncidenceColorOperator(n, degree, wedges, rotated, stored_adjacency, metrics)
