"""Radius-six local evaluator for the pinned Q4 line-graph circuit.

The global column circuit admits an exact finite-support reduction.  For a
chosen middle vertex ``m`` of ``L(H)``, ``K2[:,m]`` is supported on
``B_2(m)``; hence ``U[:,m]`` is supported there and ``F2[:,m]`` is supported
on ``B_4(m)``.  Consider a length-six walk from ``u in B_2(m)`` to a
contributing ``x in B_4(m)``.  At time ``t`` every intermediate vertex has
distance at most

``min(2+t, 4+6-t) <= 6``

from ``m``.  Therefore the induced radius-six ball contains every walk used
by ``F6`` and evaluating the complete circuit inside that ball is exact.

This module profiles every subgroup-orbit representative with an exact
fail-fast decision at a declared vertex cap.  Local balls retain their exact
sizes; a ball is censored as soon as it proves size at least ``cap+1``.  The
profile supplies a transparent switching criterion without traversing an
already-saturated carrier repeatedly: use the local evaluator for all-local
profiles, a future mixed scheduler when only some balls pass the cap, and the
batched global evaluator when the balls saturate.  No dense ball adjacency is
formed; an induced-line adjacency matvec uses the predecessor's unsigned
incidence relation.
"""

from __future__ import annotations

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .graphs import IndexedGraph
from .line_hom_column import (
    Q4_CIRCUIT_SHA256,
    UINT64_MAX,
    LineHomColumnResourceError,
    _contribution_digest,
    _endpoint_digest,
    _peak_rss_bytes,
    _validate_modulus,
)
from .line_pair_round import LinePointOrbits

RADIUS = 6


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate_binding(root: IndexedGraph, point_orbits: LinePointOrbits) -> None:
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    if not isinstance(point_orbits, LinePointOrbits):
        raise TypeError("point_orbits must be a LinePointOrbits instance")
    if (
        point_orbits.root_order != root.order
        or point_orbits.line_order != root.edge_count
        or point_orbits.root_endpoints_sha256 != _endpoint_digest(root)
    ):
        raise ValueError("point orbits were constructed for a different predecessor graph")


@dataclass(frozen=True, slots=True)
class LineBallLimits:
    """Hard work and memory limits for exact radius-six profiling."""

    max_representatives: int = 100_000
    max_incidence_entries_visited: int = 1_000_000_000
    max_estimated_peak_payload_bytes: int = 256 * 1024 * 1024
    max_rss_bytes: int = 768 * 1024 * 1024
    rss_headroom_bytes: int = 128 * 1024 * 1024

    def __post_init__(self) -> None:
        for name, value in (
            ("max_representatives", self.max_representatives),
            ("max_incidence_entries_visited", self.max_incidence_entries_visited),
            ("max_estimated_peak_payload_bytes", self.max_estimated_peak_payload_bytes),
            ("max_rss_bytes", self.max_rss_bytes),
            ("rss_headroom_bytes", self.rss_headroom_bytes),
        ):
            _require_int(name, value, minimum=1 if name != "rss_headroom_bytes" else 0)


@dataclass(frozen=True, slots=True)
class LineBallProfile:
    """Exact local sizes and censored lower bounds for radius-six balls."""

    root_order: int
    line_order: int
    root_endpoints_sha256: str
    orbit_representatives_sha256: str
    radius: int
    local_ball_vertex_cap: int
    size_lower_bounds: np.ndarray
    censored: np.ndarray
    incidence_entries_visited: np.ndarray
    maximum_size_lower_bound: int
    local_orbits: int
    fallback_orbits: int
    local_weighted_points: int
    fallback_weighted_points: int
    recommended_backend: str
    estimated_peak_payload_bytes: int
    peak_rss_bytes: int
    elapsed_seconds: float
    profile_sha256: str

    def __post_init__(self) -> None:
        normalized: list[np.ndarray] = []
        for name, values in (
            ("size_lower_bounds", self.size_lower_bounds),
            ("incidence_entries_visited", self.incidence_entries_visited),
        ):
            array = np.asarray(values)
            if array.ndim != 1 or array.dtype.kind not in {"i", "u"}:
                raise ValueError(f"{name} must be a one-dimensional integer array")
            if array.dtype.kind == "i" and array.size and int(array.min()) < 0:
                raise ValueError(f"{name} must be nonnegative")
            value = np.array(array, dtype="<u8", order="C", copy=True)
            value.flags.writeable = False
            normalized.append(value)
        censored = np.asarray(self.censored)
        if censored.ndim != 1 or censored.dtype.kind != "b":
            raise ValueError("censored must be a one-dimensional Boolean array")
        censored_value = np.array(censored, dtype=np.bool_, order="C", copy=True)
        censored_value.flags.writeable = False
        if len(normalized[0]) != len(normalized[1]) or len(normalized[0]) != len(censored_value):
            raise ValueError("ball size and work arrays must have equal length")
        object.__setattr__(self, "size_lower_bounds", normalized[0])
        object.__setattr__(self, "censored", censored_value)
        object.__setattr__(self, "incidence_entries_visited", normalized[1])

    @property
    def point_orbits(self) -> int:
        return len(self.size_lower_bounds)

    def to_dict(self) -> dict[str, object]:
        return {
            "root_order": self.root_order,
            "line_order": self.line_order,
            "root_endpoints_sha256": self.root_endpoints_sha256,
            "orbit_representatives_sha256": self.orbit_representatives_sha256,
            "radius": self.radius,
            "local_ball_vertex_cap": self.local_ball_vertex_cap,
            "point_orbits": self.point_orbits,
            "minimum_size_lower_bound": (
                int(self.size_lower_bounds.min()) if self.size_lower_bounds.size else 0
            ),
            "maximum_size_lower_bound": self.maximum_size_lower_bound,
            "sum_size_lower_bounds": int(self.size_lower_bounds.astype(object).sum()),
            "censored_orbits": int(np.count_nonzero(self.censored)),
            "sizes_are_exact_for_uncensored_orbits": True,
            "incidence_entries_visited": int(self.incidence_entries_visited.astype(object).sum()),
            "local_orbits": self.local_orbits,
            "fallback_orbits": self.fallback_orbits,
            "local_weighted_points": self.local_weighted_points,
            "fallback_weighted_points": self.fallback_weighted_points,
            "recommended_backend": self.recommended_backend,
            "estimated_peak_payload_bytes": self.estimated_peak_payload_bytes,
            "peak_rss_bytes": self.peak_rss_bytes,
            "elapsed_seconds": self.elapsed_seconds,
            "profile_sha256": self.profile_sha256,
        }


@dataclass(frozen=True, slots=True)
class LocalLineHomResult:
    """Exact modular circuit result from radius-six induced balls."""

    value: int
    modulus: int
    workers: int
    point_orbits: int
    radius: int
    local_adjacency_matvecs: int
    representative_contributions: np.ndarray
    contribution_sha256: str
    profile_sha256: str
    elapsed_seconds: float
    peak_rss_bytes: int
    circuit_sha256: str = Q4_CIRCUIT_SHA256

    def __post_init__(self) -> None:
        if self.circuit_sha256 != Q4_CIRCUIT_SHA256:
            raise ValueError("result circuit digest does not identify the pinned Q4 circuit")
        values = np.asarray(self.representative_contributions)
        if values.ndim != 1 or values.dtype.kind not in {"i", "u"}:
            raise ValueError("representative contributions must be a one-dimensional array")
        normalized = np.array(values, dtype="<u8", order="C", copy=True)
        if normalized.size and int(normalized.max()) >= self.modulus:
            raise ValueError("a local contribution is not reduced modulo the prime")
        if len(normalized) != self.point_orbits:
            raise ValueError("one local contribution is required per point orbit")
        normalized.flags.writeable = False
        object.__setattr__(self, "representative_contributions", normalized)

    def to_dict(self) -> dict[str, object]:
        return {
            "value": self.value,
            "modulus": self.modulus,
            "workers": self.workers,
            "point_orbits": self.point_orbits,
            "radius": self.radius,
            "local_adjacency_matvecs": self.local_adjacency_matvecs,
            "contribution_sha256": self.contribution_sha256,
            "profile_sha256": self.profile_sha256,
            "elapsed_seconds": self.elapsed_seconds,
            "peak_rss_bytes": self.peak_rss_bytes,
            "circuit_sha256": self.circuit_sha256,
        }


def _incidence_csr(root: IndexedGraph) -> tuple[np.ndarray, np.ndarray]:
    edge_dtype = np.uint32 if root.edge_count <= np.iinfo(np.uint32).max else np.uint64
    vertices = root.endpoints.ravel()
    edge_ids = np.repeat(np.arange(root.edge_count, dtype=edge_dtype), 2)
    order = np.argsort(vertices, kind="stable")
    incidence = np.asarray(edge_ids[order], dtype=edge_dtype)
    degrees = np.bincount(vertices, minlength=root.order).astype(np.uint64, copy=False)
    offsets = np.empty(root.order + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(degrees, out=offsets[1:])
    return offsets, incidence


class _RadiusSixBFS:
    def __init__(self, root: IndexedGraph, offsets: np.ndarray, incidence: np.ndarray) -> None:
        self.root = root
        self.offsets = offsets
        self.incidence = incidence
        self.distance = np.full(root.edge_count, 255, dtype=np.uint8)
        queue_dtype = np.uint32 if root.edge_count <= np.iinfo(np.uint32).max else np.uint64
        self.queue = np.empty(root.edge_count, dtype=queue_dtype)

    def ball(
        self,
        representative: int,
        *,
        visit_cap: int | None = None,
        vertex_cap: int | None = None,
    ) -> tuple[np.ndarray, int, bool]:
        distance = self.distance
        queue = self.queue
        distance[representative] = 0
        queue[0] = representative
        head = 0
        tail = 1
        visits = 0
        while head < tail:
            edge = int(queue[head])
            head += 1
            depth = int(distance[edge])
            if depth == RADIUS:
                continue
            for vertex_value in self.root.endpoints[edge]:
                vertex = int(vertex_value)
                start = int(self.offsets[vertex])
                stop = int(self.offsets[vertex + 1])
                candidates = self.incidence[start:stop]
                if visit_cap is not None and visits + len(candidates) > visit_cap:
                    distance[queue[:tail]] = 255
                    raise LineHomColumnResourceError(
                        f"radius-six BFS exceeded {visit_cap:,} remaining incidence visits"
                    )
                visits += len(candidates)
                unseen = candidates[distance[candidates] == 255]
                if unseen.size:
                    if vertex_cap is not None and tail + len(unseen) > vertex_cap:
                        distance[queue[:tail]] = 255
                        return np.empty(0, dtype=np.int64), visits, True
                    distance[unseen] = depth + 1
                    queue[tail : tail + len(unseen)] = unseen
                    tail += len(unseen)
        members = np.array(queue[:tail], dtype=np.int64, copy=True)
        distance[members] = 255
        return members, visits, False


def _representative_digest(point_orbits: LinePointOrbits) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(point_orbits.representatives, dtype="<u8").tobytes())
    digest.update(np.asarray(point_orbits.sizes, dtype="<u8").tobytes())
    return digest.hexdigest()


def _profile_digest(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    size_lower_bounds: np.ndarray,
    censored: np.ndarray,
    visits: np.ndarray,
    cap: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(_endpoint_digest(root)))
    digest.update(bytes.fromhex(_representative_digest(point_orbits)))
    digest.update(np.asarray([RADIUS, cap], dtype="<u8").tobytes())
    digest.update(np.asarray(size_lower_bounds, dtype="<u8").tobytes())
    digest.update(np.asarray(censored, dtype=np.uint8).tobytes())
    digest.update(np.asarray(visits, dtype="<u8").tobytes())
    return digest.hexdigest()


def preflight_line_radius_six_balls(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    local_ball_vertex_cap: int = 50_000,
    limits: LineBallLimits | None = None,
) -> LineBallProfile:
    """Profile exact local balls and censor immediately after ``cap+1`` vertices."""

    _validate_binding(root, point_orbits)
    local_ball_vertex_cap = _require_int("local_ball_vertex_cap", local_ball_vertex_cap, minimum=1)
    limits = limits or LineBallLimits()
    orbit_count = point_orbits.orbit_count
    if orbit_count > limits.max_representatives:
        raise LineHomColumnResourceError(
            f"{orbit_count:,} representatives exceed the ball-profile cap "
            f"{limits.max_representatives:,}"
        )
    index_bytes = 4 if root.edge_count <= np.iinfo(np.uint32).max else 8
    retained_profile_phase = (
        root.endpoints.nbytes
        + (root.order + 1) * 8
        + 2 * root.edge_count * index_bytes
        + root.edge_count
        + root.edge_count * index_bytes
        + orbit_count * 17
    )
    incidence_build_phase = (
        root.endpoints.nbytes
        + (root.order + 1) * 8
        + 4 * root.edge_count * index_bytes
        + 2 * root.edge_count * 8
        + root.order * 8
        + orbit_count * 17
    )
    estimated_peak = max(retained_profile_phase, incidence_build_phase)
    if estimated_peak > limits.max_estimated_peak_payload_bytes:
        raise LineHomColumnResourceError(
            f"ball-profile payload {estimated_peak:,} bytes exceeds the cap "
            f"{limits.max_estimated_peak_payload_bytes:,}"
        )
    if max(estimated_peak + limits.rss_headroom_bytes, _peak_rss_bytes() + estimated_peak) > (
        limits.max_rss_bytes
    ):
        raise LineHomColumnResourceError("ball-profile launch RSS exceeds the cap")

    started = perf_counter()
    offsets, incidence = _incidence_csr(root)
    search = _RadiusSixBFS(root, offsets, incidence)
    size_lower_bounds = np.empty(orbit_count, dtype=np.uint64)
    censored = np.empty(orbit_count, dtype=np.bool_)
    visits = np.empty(orbit_count, dtype=np.uint64)
    total_visits = 0
    for index, representative in enumerate(point_orbits.representatives):
        members, count, was_censored = search.ball(
            int(representative),
            visit_cap=limits.max_incidence_entries_visited - total_visits,
            vertex_cap=local_ball_vertex_cap,
        )
        size_lower_bounds[index] = local_ball_vertex_cap + 1 if was_censored else len(members)
        censored[index] = was_censored
        visits[index] = count
        total_visits += count
        if total_visits > limits.max_incidence_entries_visited:
            raise LineHomColumnResourceError(
                f"radius-six BFS exceeded {limits.max_incidence_entries_visited:,} incidence visits"
            )
        if _peak_rss_bytes() > limits.max_rss_bytes:
            raise LineHomColumnResourceError("live RSS exceeded the cap during ball profiling")

    local_mask = ~censored
    local_orbits = int(np.count_nonzero(local_mask))
    fallback_orbits = orbit_count - local_orbits
    orbit_sizes = point_orbits.sizes.astype(object)
    local_points = sum(
        int(size) for size, local in zip(orbit_sizes, local_mask, strict=True) if bool(local)
    )
    fallback_points = root.edge_count - local_points
    recommendation = (
        "radius-six-local"
        if fallback_orbits == 0
        else "batched-global"
        if local_orbits == 0
        else "hybrid-local-global"
    )
    profile_sha = _profile_digest(
        root,
        point_orbits,
        size_lower_bounds,
        censored,
        visits,
        local_ball_vertex_cap,
    )
    return LineBallProfile(
        root_order=root.order,
        line_order=root.edge_count,
        root_endpoints_sha256=_endpoint_digest(root),
        orbit_representatives_sha256=_representative_digest(point_orbits),
        radius=RADIUS,
        local_ball_vertex_cap=local_ball_vertex_cap,
        size_lower_bounds=size_lower_bounds,
        censored=censored,
        incidence_entries_visited=visits,
        maximum_size_lower_bound=int(size_lower_bounds.max(initial=0)),
        local_orbits=local_orbits,
        fallback_orbits=fallback_orbits,
        local_weighted_points=local_points,
        fallback_weighted_points=fallback_points,
        recommended_backend=recommendation,
        estimated_peak_payload_bytes=estimated_peak,
        peak_rss_bytes=_peak_rss_bytes(),
        elapsed_seconds=perf_counter() - started,
        profile_sha256=profile_sha,
    )


def _validate_profile(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    profile: LineBallProfile,
) -> None:
    if (
        profile.root_order != root.order
        or profile.line_order != root.edge_count
        or profile.root_endpoints_sha256 != _endpoint_digest(root)
        or profile.orbit_representatives_sha256 != _representative_digest(point_orbits)
        or profile.radius != RADIUS
        or profile.point_orbits != point_orbits.orbit_count
    ):
        raise ValueError("radius-six profile is not bound to this graph and orbit partition")
    local_mask = ~profile.censored
    local_orbits = int(np.count_nonzero(local_mask))
    local_points = sum(
        int(size) for size, local in zip(point_orbits.sizes, local_mask, strict=True) if bool(local)
    )
    fallback_orbits = point_orbits.orbit_count - local_orbits
    recommendation = (
        "radius-six-local"
        if fallback_orbits == 0
        else "batched-global"
        if local_orbits == 0
        else "hybrid-local-global"
    )
    if (
        profile.profile_sha256
        != _profile_digest(
            root,
            point_orbits,
            profile.size_lower_bounds,
            profile.censored,
            profile.incidence_entries_visited,
            profile.local_ball_vertex_cap,
        )
        or np.any(profile.size_lower_bounds[profile.censored] != profile.local_ball_vertex_cap + 1)
        or np.any(profile.size_lower_bounds[~profile.censored] > profile.local_ball_vertex_cap)
        or profile.maximum_size_lower_bound != int(profile.size_lower_bounds.max(initial=0))
        or profile.local_orbits != local_orbits
        or profile.fallback_orbits != fallback_orbits
        or profile.local_weighted_points != local_points
        or profile.fallback_weighted_points != root.edge_count - local_points
        or profile.recommended_backend != recommendation
    ):
        raise ValueError("radius-six profile is not bound to this graph and orbit partition")


def _validate_local_arithmetic(maximum_degree: int, modulus: int) -> None:
    """Guard the unreduced incidence accumulation used by a local X matvec."""

    if 2 * maximum_degree * (modulus - 1) > UINT64_MAX:
        raise ValueError("one exact local incidence matvec can overflow uint64")
    if (modulus - 1) ** 2 > UINT64_MAX:
        raise ValueError("one exact local adjacency correction can overflow uint64")


def _local_x_matvec(
    endpoints: np.ndarray,
    vector: np.ndarray,
    *,
    root_order: int,
    modulus: int,
) -> np.ndarray:
    sums = np.zeros(root_order, dtype=np.uint64)
    np.add.at(sums, endpoints[:, 0], vector)
    np.add.at(sums, endpoints[:, 1], vector)
    sums %= np.uint64(modulus)
    output = sums[endpoints[:, 0]] + sums[endpoints[:, 1]]
    output %= np.uint64(modulus)
    # Reducing first is essential near the uint32 prime ceiling: the largest
    # subsequent sum is (p-1) + (p-2)(p-1) = (p-1)^2 < 2^64.
    output += np.uint64(modulus - 2) * vector
    output %= np.uint64(modulus)
    return output


def _local_contribution(
    root: IndexedGraph,
    members: np.ndarray,
    modulus: int,
) -> int:
    # BFS puts the representative first, hence its induced-ball index is zero.
    endpoints = root.endpoints[members]
    vector = np.zeros(len(members), dtype=np.uint64)
    vector[0] = 1
    kernel_two: np.ndarray | None = None
    for exponent in range(1, 7):
        vector = _local_x_matvec(
            endpoints,
            vector,
            root_order=root.order,
            modulus=modulus,
        )
        if exponent == 2:
            kernel_two = np.array(vector, copy=True)
    if kernel_two is None:
        raise AssertionError("the local K2 checkpoint was skipped")
    kernel_six = vector
    diagonal = int(kernel_six[0])
    kernel = (kernel_six * kernel_six) % np.uint64(modulus)
    kernel = (kernel * kernel_two) % np.uint64(modulus)
    del kernel_two, kernel_six

    vector = kernel
    factor_two: np.ndarray | None = None
    for exponent in range(1, 7):
        vector = _local_x_matvec(
            endpoints,
            vector,
            root_order=root.order,
            modulus=modulus,
        )
        if exponent == 2:
            factor_two = np.array(vector, copy=True)
    if factor_two is None:
        raise AssertionError("the local F2 checkpoint was skipped")
    factor_six = (vector * vector) % np.uint64(modulus)
    factor_six = (factor_six * factor_two) % np.uint64(modulus)
    factor_six = (factor_six * np.uint64(diagonal)) % np.uint64(modulus)
    safe_chunk = max(1, UINT64_MAX // (modulus - 1))
    total = 0
    for start in range(0, len(factor_six), safe_chunk):
        stop = min(len(factor_six), start + safe_chunk)
        total += int(np.sum(factor_six[start:stop], dtype=np.uint64))
        total %= modulus
    return total


def evaluate_line_hom_columns_local(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    profile: LineBallProfile,
    *,
    modulus: int,
    workers: int = 1,
    max_rss_bytes: int = 768 * 1024 * 1024,
) -> LocalLineHomResult:
    """Evaluate all columns locally when the exact profile admits every ball."""

    _validate_binding(root, point_orbits)
    _validate_profile(root, point_orbits, profile)
    modulus = _validate_modulus(modulus)
    _validate_local_arithmetic(root.max_degree, modulus)
    workers = _require_int("workers", workers, minimum=1)
    if workers not in (1, 2, 4):
        raise ValueError("workers must be one of 1, 2, or 4")
    max_rss_bytes = _require_int("max_rss_bytes", max_rss_bytes, minimum=1)
    if profile.fallback_orbits:
        raise LineHomColumnResourceError(
            f"{profile.fallback_orbits:,} balls exceed the local cap; "
            "use the global or hybrid route"
        )
    # Four local edge vectors, one predecessor-vertex accumulator, endpoints,
    # BFS distance/queue, and shared incidence CSR per concurrent worker.
    index_bytes = 4 if root.edge_count <= np.iinfo(np.uint32).max else 8
    shared = root.endpoints.nbytes + (root.order + 1) * 8 + 2 * root.edge_count * index_bytes
    per_worker = (
        profile.maximum_size_lower_bound * (4 * 8 + 2 * 8)
        + root.order * 8
        + root.edge_count * (1 + index_bytes)
    )
    incidence_build_extra = (
        (root.order + 1) * 8
        + 4 * root.edge_count * index_bytes
        + 2 * root.edge_count * 8
        + root.order * 8
    )
    additional = max(shared + workers * per_worker, incidence_build_extra)
    if _peak_rss_bytes() + additional > max_rss_bytes:
        raise LineHomColumnResourceError("local evaluator launch RSS exceeds the cap")

    started = perf_counter()
    offsets, incidence = _incidence_csr(root)
    representatives = point_orbits.representatives.astype(np.int64, copy=False)
    contributions = np.empty(point_orbits.orbit_count, dtype=np.uint64)

    thread_state = threading.local()

    def evaluate(index: int) -> tuple[int, int]:
        search = getattr(thread_state, "search", None)
        if search is None:
            search = _RadiusSixBFS(root, offsets, incidence)
            thread_state.search = search
        members, visits, censored = search.ball(
            int(representatives[index]),
            vertex_cap=profile.local_ball_vertex_cap,
        )
        if (
            censored
            or len(members) != int(profile.size_lower_bounds[index])
            or visits != int(profile.incidence_entries_visited[index])
        ):
            raise AssertionError("radius-six ball changed after preflight")
        return index, _local_contribution(root, members, modulus)

    if workers == 1:
        # Reuse one BFS workspace in the serial route.
        search = _RadiusSixBFS(root, offsets, incidence)
        for index, representative in enumerate(representatives):
            members, visits, censored = search.ball(
                int(representative),
                vertex_cap=profile.local_ball_vertex_cap,
            )
            if (
                censored
                or len(members) != int(profile.size_lower_bounds[index])
                or visits != int(profile.incidence_entries_visited[index])
            ):
                raise AssertionError("radius-six ball changed after preflight")
            contributions[index] = _local_contribution(root, members, modulus)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(0, point_orbits.orbit_count, workers):
                stop = min(point_orbits.orbit_count, start + workers)
                for index, value in executor.map(evaluate, range(start, stop)):
                    contributions[index] = value
                if _peak_rss_bytes() > max_rss_bytes:
                    raise LineHomColumnResourceError(
                        "live RSS exceeded the cap during local evaluation"
                    )
    if _peak_rss_bytes() > max_rss_bytes:
        raise LineHomColumnResourceError("live RSS exceeded the cap during local evaluation")

    total = 0
    for contribution, size in zip(contributions, point_orbits.sizes, strict=True):
        total = (total + int(contribution) * int(size)) % modulus
    return LocalLineHomResult(
        value=total,
        modulus=modulus,
        workers=workers,
        point_orbits=point_orbits.orbit_count,
        radius=RADIUS,
        local_adjacency_matvecs=12 * point_orbits.orbit_count,
        representative_contributions=contributions,
        contribution_sha256=_contribution_digest(point_orbits, contributions, modulus),
        profile_sha256=profile.profile_sha256,
        elapsed_seconds=perf_counter() - started,
        peak_rss_bytes=_peak_rss_bytes(),
    )
