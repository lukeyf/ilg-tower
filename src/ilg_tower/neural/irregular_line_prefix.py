"""Exact first 2-FWL round on L³(G), including irregular uncolored roots.

With K=L(G), the compiler counts degree-colored chosen four-edge patterns
on K. It never constructs L²(G), L³(G), or pairs on either graph. Counts
use Python integers; the only fixed-width multiplication counts common K
neighbors in uint16, after an explicit order/overflow check.

The working-byte guard bounds explicit NumPy payload, not Python objects,
input storage, or process RSS. A separate conservative histogram-entry
budget includes temporary records. The grouped-operation bound concerns
Python counting groups, separately from the O(|K|³) matrix multiplication.
These are resource guards, not wall-time guarantees. Only the FIRST round
is compiled: there is no later-round closure or training guarantee.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import comb
from time import perf_counter

import numpy as np

from ..graphs import GraphResourceError, IndexedGraph


def _integer(name: str, value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True, slots=True)
class IrregularPrefixClass:
    """One occurring ordered-pair class and row-major 3-by-3 transition."""

    atomic_relation: int
    source_degree: int
    target_degree: int
    common_neighbors: int
    multiplicity: int
    replacement_counts: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "atomic_relation": self.atomic_relation,
            "source_degree": self.source_degree,
            "target_degree": self.target_degree,
            "common_neighbors": self.common_neighbors,
            "multiplicity": self.multiplicity,
            "replacement_counts": [list(self.replacement_counts[i : i + 3]) for i in (0, 3, 6)],
        }


@dataclass(frozen=True, slots=True)
class IrregularLinePrefix:
    order: int
    initial_weights: tuple[int, int, int]
    classes: tuple[IrregularPrefixClass, ...]
    metrics: dict

    def to_dict(self) -> dict:
        keys = {
            (c.atomic_relation, c.source_degree, c.target_degree, c.common_neighbors): i
            for i, c in enumerate(self.classes)
        }
        diagonals = {
            c.source_degree: i for i, c in enumerate(self.classes) if not c.atomic_relation
        }
        return {
            "schema": "ilg-tower-irregular-r3-first-round-v1",
            "line_depth": 3,
            "refinement_rounds": 1,
            "scope": "first round only; no later-round closure or training guarantee",
            "order": self.order,
            "atomic_relations": [0, 1, 2],
            "initial_weights": list(self.initial_weights),
            "class_count": len(self.classes),
            "classes": [item.to_dict() for item in self.classes],
            "predecessor": [item.atomic_relation for item in self.classes],
            "transpose": [
                keys[c.atomic_relation, c.target_degree, c.source_degree, c.common_neighbors]
                for c in self.classes
            ],
            "source_diagonal": [diagonals[c.source_degree] for c in self.classes],
            "target_diagonal": [diagonals[c.target_degree] for c in self.classes],
            "diagonal_classes": list(diagonals.values()),
            "metrics": dict(self.metrics),
        }


@dataclass(slots=True)
class _EntryBudget:
    limit: int
    used: int = 0

    def charge(self, count: int = 1) -> None:
        if self.used + count > self.limit:
            raise GraphResourceError("first-round compiler exceeds max_histogram_entries")
        self.used += count

    def increment(self, histogram: dict, key: object, count: int) -> None:
        count = int(count)
        if count < 0:
            raise ArithmeticError("negative degree-colored pattern count")
        if count:
            if key not in histogram:
                self.charge()
                histogram[key] = count
            else:
                histogram[key] += count


@dataclass(slots=True)
class _Host:
    adjacency: np.ndarray
    degrees: list[int]
    palette: tuple[int, ...]
    neighbors: list[dict[int, int]]
    common: np.ndarray
    positive_pairs: np.ndarray
    edges: np.ndarray
    common_bins: int

    def shared(self, a: int, b: int) -> list[tuple[int, int]]:
        column = self.common[:, a, b]
        return [(self.palette[i], int(column[i])) for i in np.flatnonzero(column)]


def _workspace_bound(order: int, palette_size: int) -> int:
    # Common[p,n,n], adjacency, colored multiplication operands and output,
    # support/upper-triangle arrays, pair/edge indices and degree work vectors.
    # Python lists/dictionaries are governed separately by an entry budget.
    return (2 * palette_size + 40) * order**2 + 1024 * order * (palette_size + 1) + 4096


def _check_workspace(order: int, palette_size: int, max_bytes: int) -> int:
    # Each uint16 matrix dot product sums at most n binary products. Every
    # partial sum is nonnegative and <= n; no intermediate can wrap either.
    if order > int(np.iinfo(np.uint16).max):
        raise GraphResourceError("colored common-neighbor arithmetic exceeds uint16 safety bound")
    payload = _workspace_bound(order, palette_size)
    if payload > max_bytes:
        raise GraphResourceError("first-round compiler exceeds max_working_bytes")
    return payload


def _prepare_host(adjacency: np.ndarray, budget: _EntryBudget) -> _Host:
    """Private helper for a validated small binary simple-host adjacency.

    Production checks resource bounds before allocating adjacency. Tests also
    exercise this helper on arbitrary small K, independently of K=L(root).
    """
    n = len(adjacency)
    if n > int(np.iinfo(np.uint16).max):
        raise GraphResourceError("colored common-neighbor arithmetic exceeds uint16 safety bound")
    degrees_array = adjacency.sum(axis=1, dtype=np.int64)
    degrees = list(map(int, degrees_array))
    palette = tuple(sorted(set(degrees)))
    common = np.empty((len(palette), n, n), dtype=np.uint16)
    common_bins = 0
    for i, degree in enumerate(palette):
        selected = degrees_array == degree
        np.matmul(adjacency[:, selected], adjacency[selected, :], out=common[i])
        bins = int(np.count_nonzero(np.triu(common[i], 1)))
        budget.charge(bins)
        common_bins += bins
    neighbors = []
    for a in range(n):
        histogram = {
            degree: int(common[i, a, a]) for i, degree in enumerate(palette) if common[i, a, a]
        }
        budget.charge(len(histogram))
        neighbors.append(histogram)
    positive_pairs = np.argwhere(np.triu(np.any(common, axis=0), 1))
    edges = np.argwhere(np.triu(adjacency, 1))
    return _Host(adjacency, degrees, palette, neighbors, common, positive_pairs, edges, common_bins)


def _wedge_histogram(host: _Host, budget: _EntryBudget) -> dict[int, int]:
    histogram: dict[int, int] = {}
    for a, neighbors in enumerate(host.neighbors):
        for s, t in combinations_with_replacement(sorted(neighbors), 2):
            weight = comb(neighbors[s], 2) if s == t else neighbors[s] * neighbors[t]
            budget.increment(histogram, 2 * host.degrees[a] + s + t - 6, weight)
    return histogram


def _group_operations_bound(host: _Host, degree_count: int) -> int:
    """Conservative group-iteration accounting, excluding NumPy arithmetic.

    Includes preparation scans and all counting/finalization loops below.
    A unit is a bounded loop body on degree groups, not a CPU instruction;
    Python integer costs and NumPy matrix/reduction costs are not estimated.
    """
    n, p = len(host.degrees), len(host.palette)
    widths = [len(histogram) for histogram in host.neighbors]
    bound = 10 * (n * p + n * n + 1)
    for a_raw, b_raw in host.positive_pairs:
        a, b = int(a_raw), int(b_raw)
        c = int(np.count_nonzero(host.common[:, a, b]))
        bound += 4 * p + 5 * c * widths[a] * widths[b] + 5 * comb(c + 1, 2)
    h_degrees = set()
    for a_raw, b_raw in host.edges:
        a, b = int(a_raw), int(b_raw)
        pa, pb = widths[a], widths[b]
        c = int(np.count_nonzero(host.common[:, a, b]))
        h_degrees.add(host.degrees[a] + host.degrees[b] - 2)
        # Adjacency closure and the two directed extended-star/paw passes.
        bound += 20 * (pa + pb + 1) ** 2 + 20 * (p + c + 1)
        bound += 10 * (pb * comb(pa + 1, 2) + pa * comb(pb + 1, 2))
        bound += 12 * c * (pa + pb)
    for width in widths:
        bound += 8 * comb(width + 1, 2) + 16 * comb(width + 3, 4)
    # At most two common-neighbor values per H-degree for adjacent classes,
    # plus five values for nonadjacent classes and one diagonal per degree.
    classes = degree_count + (2 * len(h_degrees) + 5) * degree_count**2
    return bound + 30 * classes + 20 * degree_count**2


def _emit(histogram: dict, alpha: int, beta: int, count: int, budget: _EntryBudget) -> None:
    """An unordered target edge-pair contributes both ordered orientations."""
    budget.increment(histogram, (alpha, beta), count)
    budget.increment(histogram, (beta, alpha), count)


def _disjoint_pattern_histograms(host: _Host, budget: _EntryBudget) -> tuple[dict, ...]:
    """Ordered disjoint H-edge pairs grouped by 1,2,3,4 cross H-edges.

    Patterns are chosen edge-subgraphs of K; unrelated K chords are allowed.
    The four returned tables preserve the two ordered full-X degrees.
    """
    path: dict = {}
    two_cross: dict = {}
    paw_twice: dict = {}
    star: dict = {}
    degrees, neighbors = host.degrees, host.neighbors
    for a_raw, b_raw in host.positive_pairs:
        a, b = int(a_raw), int(b_raw)
        da, db = degrees[a], degrees[b]
        common = dict(host.shared(a, b))
        budget.charge(len(common))
        cross = int(host.adjacency[a, b])
        # P5: distinct endpoints of x-a-center-b-y, grouped by their degrees.
        for c, centers in common.items():
            for s, ns in neighbors[a].items():
                left = ns - (s == c) - cross * (s == db)
                for t, nt in neighbors[b].items():
                    right = nt - (t == c) - cross * (t == da)
                    collision = common.get(s, 0) - (s == c) if s == t else 0
                    count = centers * (left * right - collision)
                    _emit(path, 2 * da + s + c - 6, 2 * db + t + c - 6, count, budget)
        # Opposite K-vertex pairs identify the two different perfect matchings
        # of each C4, so no factor 1/2 is used for this target-pair histogram.
        for s, t in combinations_with_replacement(sorted(common), 2):
            count = comb(common[s], 2) if s == t else common[s] * common[t]
            _emit(two_cross, da + db + 2 * s - 6, da + db + 2 * t - 6, count, budget)

    for edge in host.edges:
        for a_raw, b_raw in (edge, edge[::-1]):
            a, b = int(a_raw), int(b_raw)
            da, db = degrees[a], degrees[b]
            common = dict(host.shared(a, b))
            budget.charge(len(common) + 2 * len(neighbors[a]))
            leaves = {t: count - (t == db) for t, count in neighbors[a].items()}
            leaves = {t: count for t, count in leaves.items() if count}
            leaf_sums: dict[int, int] = {}
            for s, t in combinations_with_replacement(sorted(leaves), 2):
                count = comb(leaves[s], 2) if s == t else leaves[s] * leaves[t]
                budget.increment(leaf_sums, s + t, count)
            # Extended 3-star, correcting extensions that hit either leaf.
            for s, nb in neighbors[b].items():
                extensions = nb - (s == da)
                for z, pairs in leaf_sums.items():
                    collision = common.get(s, 0) * (leaves.get(z - s, 0) - (z == 2 * s))
                    count = extensions * pairs - collision
                    _emit(two_cross, da + 2 * db + s - 6, 2 * da + z - 6, count, budget)
            # Triangle plus pendant. The ordered triangle partners b,c cause
            # every attachment/matching to occur twice, even by degree class.
            for c, triangles in common.items():
                for s, na in neighbors[a].items():
                    count = triangles * (na - (s == db) - (s == c))
                    _emit(paw_twice, da + 2 * db + c - 6, 2 * da + c + s - 6, count, budget)
                    _emit(paw_twice, 2 * da + db + s - 6, da + db + 2 * c - 6, count, budget)

    paw: dict = {}
    for key, count in paw_twice.items():
        quotient, remainder = divmod(count, 2)
        if remainder:
            raise ArithmeticError("degree-colored paw count is not divisible by two")
        budget.increment(paw, key, quotient)

    for a, histogram in enumerate(neighbors):
        for leaves in combinations_with_replacement(sorted(histogram), 4):
            weight = 1
            frequencies = Counter(leaves)
            budget.charge(len(frequencies))
            for degree, multiplicity in frequencies.items():
                weight *= comb(histogram[degree], multiplicity)
            if not weight:
                continue
            for i, j, k, ell in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
                alpha = 2 * degrees[a] + leaves[i] + leaves[j] - 6
                beta = 2 * degrees[a] + leaves[k] + leaves[ell] - 6
                _emit(star, alpha, beta, weight, budget)
    return path, two_cross, paw, star


def _adjacent_histogram(host: _Host, budget: _EntryBudget) -> dict:
    result: dict = {}
    for a_raw, b_raw in host.edges:
        a, b = int(a_raw), int(b_raw)
        da, db = host.degrees[a], host.degrees[b]
        h = da + db - 2
        left = {
            da + degree - 2: count - (degree == db)
            for degree, count in host.neighbors[a].items()
            if count - (degree == db)
        }
        right = {
            db + degree - 2: count - (degree == da)
            for degree, count in host.neighbors[b].items()
            if count - (degree == da)
        }
        budget.charge(len(left) + len(right))
        total: dict = {}
        for side in (left, right):
            for degree, count in side.items():
                budget.increment(total, degree, count)
        closure: dict = {}
        for degree, count in host.shared(a, b):
            s, t = da + degree - 2, db + degree - 2
            budget.increment(closure, (s, t), count)
            budget.increment(closure, (t, s), count)
        for s, ns in total.items():
            for t, nt in total.items():
                pairs = ns * nt - (ns if s == t else 0)
                closed = closure.get((s, t), 0)
                for side in (left, right):
                    closed += side.get(s, 0) * side.get(t, 0)
                    if s == t:
                        closed -= side.get(s, 0)
                alpha, beta = h + s - 2, h + t - 2
                budget.increment(result, (alpha, beta, h - 1), closed)
                budget.increment(result, (alpha, beta, h - 2), pairs - closed)
    return result


def _replacement_counts(n: int, rho: int, alpha: int, beta: int, mu: int) -> tuple[int, ...]:
    if rho == 0:
        values = (1, 0, 0, 0, alpha, 0, 0, 0, n - alpha - 1)
    elif rho == 1:
        values = (0, 1, 0, 1, mu, alpha - 1 - mu, 0, beta - 1 - mu, n - alpha - beta + mu)
    else:
        values = (0, 0, 1, 0, mu, alpha - mu, 1, beta - mu, n - 2 - alpha - beta + mu)
    if min(values) < 0 or sum(values) != n:
        raise ArithmeticError("invalid first-round replacement histogram")
    return values


def _assemble_classes(
    vertex_degrees: dict, adjacent: dict, disjoint: tuple[dict, ...], budget: _EntryBudget
) -> tuple[int, tuple[int, int, int], tuple[IrregularPrefixClass, ...]]:
    n = sum(vertex_degrees.values())
    multiplicities: dict = {}
    for degree, count in vertex_degrees.items():
        budget.increment(multiplicities, (0, degree, degree, degree), count)
    adjacent_degrees: dict = {}
    for (alpha, beta, mu), count in adjacent.items():
        budget.increment(multiplicities, (1, alpha, beta, mu), count)
        budget.increment(adjacent_degrees, (alpha, beta), count)
    for mu, histogram in enumerate(disjoint, 1):
        for (alpha, beta), count in histogram.items():
            budget.increment(multiplicities, (2, alpha, beta, mu), count)
    for alpha, na in vertex_degrees.items():
        for beta, nb in vertex_degrees.items():
            count = na * nb - (na if alpha == beta else 0)
            count -= adjacent_degrees.get((alpha, beta), 0)
            count -= sum(histogram.get((alpha, beta), 0) for histogram in disjoint)
            budget.increment(multiplicities, (2, alpha, beta, 0), count)
    if sum(multiplicities.values()) != n * n:
        raise ArithmeticError("first-round class multiplicities do not cover the carrier")
    budget.charge(len(multiplicities))
    classes = tuple(
        IrregularPrefixClass(
            rho, alpha, beta, mu, count, _replacement_counts(n, rho, alpha, beta, mu)
        )
        for (rho, alpha, beta, mu), count in sorted(multiplicities.items())
    )
    weights = (n, sum(d * count for d, count in vertex_degrees.items()), 0)
    weights = weights[:2] + (n * n - weights[0] - weights[1],)
    for rho in range(3):
        if sum(c.multiplicity for c in classes if c.atomic_relation == rho) != weights[rho]:
            raise ArithmeticError("first-round classes do not recover atomic multiplicities")
    for (rho, alpha, beta, mu), count in multiplicities.items():
        if multiplicities.get((rho, beta, alpha, mu)) != count:
            raise ArithmeticError("first-round multiplicities are not transpose symmetric")
    return n, weights, classes


def compile_irregular_r3_prefix(
    root: IndexedGraph,
    *,
    max_intermediate_order: int = 2048,
    max_working_bytes: int = 256_000_000,
    max_histogram_entries: int = 2_000_000,
    max_group_operations: int = 50_000_000,
) -> IrregularLinePrefix:
    """Compile exactly one round on L³(root), without enumerating its pairs.

    All finite simple uncolored roots are accepted, including regular roots,
    disconnected roots and arbitrarily many isolated root labels. Guards are
    checked on |L(root)|, explicit NumPy payload, cumulative histogram records,
    and a conservative counting-group bound. Group work is checked after
    bounded degree/common-neighbor preparation and before pattern enumeration.
    """
    started = perf_counter()
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    for name, value in (
        ("max_intermediate_order", max_intermediate_order),
        ("max_working_bytes", max_working_bytes),
        ("max_histogram_entries", max_histogram_entries),
        ("max_group_operations", max_group_operations),
    ):
        _integer(name, value)
    n = root.edge_count
    if n > max_intermediate_order:
        raise GraphResourceError("first line-graph order exceeds max_intermediate_order")
    # Active endpoint lists cost O(|E(root)|), including when root.order is huge.
    incidence: dict[int, list[int]] = {}
    for edge, (u, v) in enumerate(root.iter_edges()):
        incidence.setdefault(u, []).append(edge)
        incidence.setdefault(v, []).append(edge)
    degrees = [len(incidence[u]) + len(incidence[v]) - 2 for u, v in root.iter_edges()]
    palette_size = len(set(degrees))
    top_order = sum(comb(degree, 2) for degree in degrees)
    metrics = {
        "root_order": root.order,
        "root_edge_count": n,
        "first_line_order": n,
        "first_line_degree_palette_size": palette_size,
        "parent_order": sum(degrees) // 2,
        "top_pair_positions_enumerated": 0,
        "parent_pair_positions_enumerated": 0,
        "payload_estimate_excludes": "Python objects, caller input, and process overhead",
        "histogram_budget_scope": (
            "cumulative nonzero common bins and histogram records, including temporaries"
        ),
        "group_operation_scope": (
            "bounded counting groups; excludes NumPy arithmetic and Python integer cost"
        ),
        "max_group_operations": max_group_operations,
    }
    if not top_order:
        metrics.update(
            dense_matrix_order=0,
            largest_dense_array_entries=0,
            estimated_peak_numpy_payload_bytes=0,
            common_matrix_multiply_terms_bound=0,
            nonzero_common_neighbor_bins=0,
            histogram_entries_charged=0,
            group_operations_upper_bound=0,
            nonzero_transition_counts=0,
            preparation_seconds=perf_counter() - started,
        )
        return IrregularLinePrefix(0, (0, 0, 0), (), metrics)
    payload = _check_workspace(n, palette_size, max_working_bytes)
    adjacency = np.zeros((n, n), dtype=np.uint16)
    for incident in incidence.values():
        # No incidence-square temporary: only a bounded one-dimensional row.
        for edge in incident:
            adjacency[edge, incident] = 1
    np.fill_diagonal(adjacency, 0)
    budget = _EntryBudget(max_histogram_entries)
    host = _prepare_host(adjacency, budget)
    vertex_degrees = _wedge_histogram(host, budget)
    work = _group_operations_bound(host, len(vertex_degrees))
    if work > max_group_operations:
        raise GraphResourceError("first-round compiler exceeds max_group_operations")
    disjoint = _disjoint_pattern_histograms(host, budget)
    adjacent = _adjacent_histogram(host, budget)
    order, weights, classes = _assemble_classes(vertex_degrees, adjacent, disjoint, budget)
    if order != top_order:
        raise ArithmeticError("wedge multiplicities do not recover the third line-graph order")
    metrics.update(
        dense_matrix_order=n,
        largest_dense_array_entries=max(n * n, palette_size * n * n),
        estimated_peak_numpy_payload_bytes=payload,
        common_matrix_multiply_terms_bound=n**3,
        nonzero_common_neighbor_bins=host.common_bins,
        histogram_entries_charged=budget.used,
        group_operations_upper_bound=work,
        top_degree_palette_size=len(vertex_degrees),
        nonzero_transition_counts=sum(v > 0 for c in classes for v in c.replacement_counts),
        preparation_seconds=perf_counter() - started,
    )
    return IrregularLinePrefix(order, weights, classes, metrics)
