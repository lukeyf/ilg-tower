"""Exact first 2-FWL round on L^3(G) for uncolored regular roots.

Only an int64 adjacency matrix and its square on K=L(G) are constructed.
The compiler never enumerates pairs of H=L(K) or X=L(H). Five chosen
four-edge-pattern counts in K give the induced four-vertex counts in H,
which determine all first-round class multiplicities in X. This is a
ONE-ROUND plan: it provides no later-round partition or closure guarantee.

Atomic relation indices are 0=diagonal, 1=adjacent, 2=distinct nonadjacent.
They are structural indices, not extra learned features. All counts returned
to callers are Python integers, including the potentially large readout
multiplicities. The working-memory bound concerns explicit NumPy payload,
not Python overhead, process RSS, or the caller's retained input graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from time import perf_counter

import numpy as np

from ..graphs import GraphResourceError, IndexedGraph

_INT64_MAX = int(np.iinfo(np.int64).max)
_DEFAULT_MAX_ORDER = 2048
_DEFAULT_MAX_BYTES = 256_000_000


def _nonnegative_integer(name: str, value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _checked_divide(value: int, divisor: int, label: str) -> int:
    quotient, remainder = divmod(int(value), divisor)
    if remainder:
        raise ArithmeticError(f"{label} is not divisible by {divisor}")
    return quotient


def _workspace_bound(order: int, root_order: int) -> int:
    # Adjacency and common-neighbor matrices coexist. Remaining operations
    # use O(order + root_order) vectors; no third order-by-order array is made.
    return 16 * order**2 + 512 * (order + root_order + 1) + 4096


def _check_resources(order: int, root_order: int, max_order: int, max_bytes: int) -> int:
    _nonnegative_integer("max_intermediate_order", max_order)
    _nonnegative_integer("max_working_bytes", max_bytes)
    if order > max_order:
        raise GraphResourceError("first line-graph order exceeds max_intermediate_order")
    # Every nonnegative pattern total and row intermediate below is bounded
    # by order**5. Checking before int64 operations prevents silent overflow.
    if order**5 > _INT64_MAX:
        raise GraphResourceError("four-edge pattern arithmetic exceeds the int64 safety bound")
    payload = _workspace_bound(order, root_order)
    if payload > max_bytes:
        raise GraphResourceError("first-round compiler exceeds max_working_bytes")
    return payload


def _four_edge_pattern_counts(adjacency: np.ndarray) -> dict[str, int]:
    """Chosen edge-subgraphs, not induced subgraphs, of a small simple host.

    The caller supplies a validated symmetric binary int64 adjacency with a
    zero diagonal and has checked n**5 <= int64 max. The private helper is
    also exercised independently by the exhaustive pattern-count tests.
    """
    n = len(adjacency)
    if n**5 > _INT64_MAX:
        raise GraphResourceError("four-edge pattern arithmetic exceeds the int64 safety bound")
    common = adjacency @ adjacency
    degree = adjacency.sum(axis=1, dtype=np.int64)
    triangle_twice = np.einsum("ij,ij->i", adjacency, common, dtype=np.int64)
    if np.any(triangle_twice % 2):
        raise ArithmeticError("a vertex triangle count is not integral")
    triangle_at = triangle_twice // 2
    triangles = _checked_divide(sum(map(int, triangle_at)), 3, "triangle count")

    path5 = 0
    extended_star = 0
    cycle4_twice = 0
    for a in range(n):
        da = int(degree[a])
        # A four-edge path has a unique middle vertex. For its two neighbors
        # a,b, select distinct outer endpoints after excluding the middle and
        # the opposite arm. common[a,b] counts choices of the middle vertex.
        cross = adjacency[a, a + 1 :]
        shared = common[a, a + 1 :]
        possibilities = (da - 1 - cross) * (degree[a + 1 :] - 1 - cross) - (shared - 1)
        path5 += int(np.sum(shared * possibilities, dtype=np.int64))
        cycle4_twice += int(np.sum(shared * (shared - 1) // 2, dtype=np.int64))

        # Direct a center-to-extended-arm edge (a,b), select two other leaves
        # at a, then extend b. Subtract extensions hitting one selected leaf.
        neighbors = np.flatnonzero(adjacency[a])
        if da >= 2:
            base = comb(da - 1, 2) * (degree[neighbors] - 1)
            forbidden = common[a, neighbors] * (da - 2)
            extended_star += int(np.sum(base - forbidden, dtype=np.int64))

    paw = sum(int(triangle_at[v]) * (int(degree[v]) - 2) for v in range(n))
    star4 = sum(comb(int(d), 4) for d in degree if d >= 4)
    result = {
        "path5": path5,
        "extended_three_star": extended_star,
        "cycle4": _checked_divide(cycle4_twice, 2, "four-cycle count"),
        "paw": paw,
        "star4": star4,
        "triangles": triangles,
    }
    if any(value < 0 for value in result.values()):
        raise ArithmeticError("a chosen-pattern count is negative")
    return result


@dataclass(frozen=True, slots=True)
class RegularPrefixClass:
    """One occurring class and its 3-by-3 replacement histogram, row-major."""

    atomic_relation: int
    common_neighbors: int
    multiplicity: int
    replacement_counts: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "atomic_relation": self.atomic_relation,
            "common_neighbors": self.common_neighbors,
            "multiplicity": self.multiplicity,
            "replacement_counts": [list(self.replacement_counts[i : i + 3]) for i in (0, 3, 6)],
        }


@dataclass(frozen=True, slots=True)
class RegularLinePrefix:
    """Compact exact one-round plan on X=L^3(root), with fixed atomic indices.

    Initial weights have three entries even when an atomic relation is absent.
    Only occurring next-round classes are retained. Their order is deterministic
    by (atomic_relation, common_neighbors), and their transpose map is identity.
    Every nonempty carrier has one diagonal class, at next-round index zero.
    """

    root_order: int
    root_degree: int
    first_line_order: int
    first_line_degree: int
    parent_order: int
    parent_degree: int
    order: int
    degree: int
    initial_weights: tuple[int, int, int]
    classes: tuple[RegularPrefixClass, ...]
    pattern_counts: tuple[tuple[str, int], ...]
    estimated_peak_numpy_payload_bytes: int
    preparation_seconds: float

    def to_dict(self) -> dict:
        q = len(self.classes)
        return {
            "schema": "ilg-tower-regular-r3-first-round-v1",
            "line_depth": 3,
            "refinement_rounds": 1,
            "scope": "first round only; no later-round closure or training guarantee",
            "root_order": self.root_order,
            "root_degree": self.root_degree,
            "first_line_order": self.first_line_order,
            "first_line_degree": self.first_line_degree,
            "parent_order": self.parent_order,
            "parent_degree": self.parent_degree,
            "order": self.order,
            "degree": self.degree,
            "atomic_relations": [0, 1, 2],
            "initial_weights": list(self.initial_weights),
            "class_count": q,
            "classes": [item.to_dict() for item in self.classes],
            "predecessor": [item.atomic_relation for item in self.classes],
            "transpose": list(range(q)),
            "source_diagonal": [0] * q,
            "target_diagonal": [0] * q,
            "diagonal_classes": [0] if self.order else [],
            "pattern_counts_on_first_line": dict(self.pattern_counts),
            "metrics": {
                "dense_matrix_order": (
                    self.first_line_order if self.estimated_peak_numpy_payload_bytes else 0
                ),
                "largest_dense_array_entries": (
                    self.first_line_order**2 if self.estimated_peak_numpy_payload_bytes else 0
                ),
                "estimated_peak_numpy_payload_bytes": self.estimated_peak_numpy_payload_bytes,
                "payload_estimate_excludes": "Python objects, caller input, and process overhead",
                "preparation_seconds": self.preparation_seconds,
                "nonzero_transition_counts": sum(
                    value > 0 for item in self.classes for value in item.replacement_counts
                ),
                "top_pair_positions_enumerated": 0,
                "parent_pair_positions_enumerated": 0,
            },
        }


def _replacement_counts(order: int, degree: int, relation: int, common: int) -> tuple[int, ...]:
    if relation == 0:
        counts = (1, 0, 0, 0, degree, 0, 0, 0, order - degree - 1)
    elif relation == 1:
        rest = degree - 1 - common
        counts = (0, 1, 0, 1, common, rest, 0, rest, order - 2 * degree + common)
    else:
        rest = degree - common
        counts = (0, 0, 1, 0, common, rest, 1, rest, order - 2 - 2 * degree + common)
    if min(counts) < 0 or sum(counts) != order:
        raise ArithmeticError("invalid first-round replacement histogram")
    return counts


def compile_regular_r3_prefix(
    root: IndexedGraph,
    *,
    max_intermediate_order: int = _DEFAULT_MAX_ORDER,
    max_working_bytes: int = _DEFAULT_MAX_BYTES,
) -> RegularLinePrefix:
    """Compile the first round on L^3(root) without constructing L^2 or L^3.

    Refuse irregular roots and unsafe NumPy working sets before allocating the
    first-line adjacency. CPU work is one checked int64 O(|E(root)|^3) matrix
    multiplication plus quadratic counting. All later-round execution remains
    outside this function's contract. Empty and degree-one roots are supported.
    """
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    started = perf_counter()
    nk = root.edge_count
    # A nonempty regular root cannot have more vertices than edge endpoints.
    # This also avoids allocating a giant degree vector for an irregular graph
    # consisting of a few edges and an arbitrarily large set of isolates.
    if nk and root.order > 2 * nk:
        raise ValueError("root must be regular, including its isolated vertices")
    _nonnegative_integer("max_intermediate_order", max_intermediate_order)
    _nonnegative_integer("max_working_bytes", max_working_bytes)
    if nk:
        if nk > max_intermediate_order:
            raise GraphResourceError("first line-graph order exceeds max_intermediate_order")
        # Validate with small Python counters, including isolates. An empty
        # resulting carrier then needs no newly allocated NumPy payload.
        degrees = [0] * root.order
        for left, right in root.iter_edges():
            degrees[left] += 1
            degrees[right] += 1
        root_degree = degrees[0]
        if any(degree != root_degree for degree in degrees):
            raise ValueError("root must be regular, including its isolated vertices")
    else:
        root_degree = 0
    dk = 2 * root_degree - 2 if nk else 0
    parent_order = nk * dk // 2
    parent_degree = 2 * dk - 2 if parent_order else 0
    order = nk * comb(dk, 2) if dk >= 2 else 0
    degree = 2 * parent_degree - 2 if order else 0

    patterns = {
        "path5": 0,
        "extended_three_star": 0,
        "cycle4": 0,
        "paw": 0,
        "star4": 0,
        "triangles": 0,
    }
    payload = 0
    classes = []
    initial_weights = (order, order * degree, order * (order - degree - 1))
    if order:
        payload = _check_resources(nk, root.order, max_intermediate_order, max_working_bytes)
        adjacency = np.zeros((nk, nk), dtype=np.int64)
        for vertex in range(root.order):
            incident = np.flatnonzero(np.any(root.endpoints == vertex, axis=1))
            adjacency[np.ix_(incident, incident)] = 1
        np.fill_diagonal(adjacency, 0)
        patterns = _four_edge_pattern_counts(adjacency)
        triangles_parent = (nk * comb(dk, 3) if dk >= 3 else 0) + patterns["triangles"]
        disjoint = {
            1: 2 * patterns["path5"],
            2: 2 * patterns["extended_three_star"] + 4 * patterns["cycle4"],
            3: 4 * patterns["paw"],
            4: 6 * patterns["star4"],
        }
        disjoint[0] = initial_weights[2] - sum(disjoint.values())
        weights = {
            (0, degree): order,
            (1, parent_degree - 2): initial_weights[1] - 6 * triangles_parent,
            (1, parent_degree - 1): 6 * triangles_parent,
        }
        weights.update(((2, common), weight) for common, weight in disjoint.items())
        if any(weight < 0 for weight in weights.values()):
            raise ArithmeticError("a first-round class multiplicity is negative")
        for (relation, common), weight in sorted(weights.items()):
            if weight:
                classes.append(
                    RegularPrefixClass(
                        relation,
                        common,
                        weight,
                        _replacement_counts(order, degree, relation, common),
                    )
                )
        for relation in range(3):
            if (
                sum(c.multiplicity for c in classes if c.atomic_relation == relation)
                != initial_weights[relation]
            ):
                raise ArithmeticError("class weights do not recover the atomic partition")
        if len(classes) > 8:
            raise ArithmeticError("regular-line first-round class count exceeds eight")

    return RegularLinePrefix(
        root_order=root.order,
        root_degree=root_degree,
        first_line_order=nk,
        first_line_degree=dk,
        parent_order=parent_order,
        parent_degree=parent_degree,
        order=order,
        degree=degree,
        initial_weights=initial_weights,
        classes=tuple(classes),
        pattern_counts=tuple(sorted(patterns.items())),
        estimated_peak_numpy_payload_bytes=payload,
        preparation_seconds=perf_counter() - started,
    )


__all__ = ["RegularLinePrefix", "RegularPrefixClass", "compile_regular_r3_prefix"]
