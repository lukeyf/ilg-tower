"""Exact column-major evaluation for a bounded path--Hadamard circuit bank.

The target graph is ``L(H)`` and is accessed through the unsigned incidence
matrix of ``H``.  A path node ``K_l`` denotes ``A_{L(H)}^l``.  Circuit nodes
are formed by either entrywise parallel composition or a left-series
composition ``K_l @ C``.  A candidate is a parallel product of terminal
circuit nodes, optionally multiplied by rooted-cycle factors
``diag(K_l)``.  Summing its terminal matrix counts homomorphisms from the
explicit two-terminal series-parallel graph represented by the circuit.

All requested path powers in one recurrence are obtained from one Krylov
family on ``Q=B B.T``.  Independent orbit representatives are batched by
columns, and all series nodes at the same dependency level are concatenated
before their shared recurrence.  No dense pair or orbital matrix is formed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np

from .graphs import IndexedGraph
from .line_hom_column import (
    UINT64_MAX,
    ColumnBackend,
    _endpoint_digest,
    _mod_add_scaled,
    _modular_column_sums,
    _operators,
    _peak_rss_bytes,
    _sparse_memory_estimate,
    _validate_modulus,
)
from .line_pair_round import LinePointOrbits

NodeOperation = Literal["parallel", "series"]


class LineHomBankError(RuntimeError):
    """A bank, arithmetic, or structural invariant failed."""


class LineHomBankResourceError(LineHomBankError):
    """A declared work, payload, or live-RSS gate failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LineHomBankError(message)


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class PathHadamardNode:
    """One canonical non-path node in a topologically ordered circuit DAG."""

    identifier: str
    operation: NodeOperation
    children: tuple[str, ...]
    power: int | None
    cyclomatic_number: int

    def __post_init__(self) -> None:
        if not self.identifier or not self.identifier.isascii():
            raise ValueError("node identifier must be nonempty ASCII")
        if self.operation == "parallel":
            if len(self.children) < 2 or tuple(sorted(self.children)) != self.children:
                raise ValueError("parallel children must be a sorted tuple of length at least two")
            if self.power is not None:
                raise ValueError("parallel nodes do not carry a path power")
        elif self.operation == "series":
            if len(self.children) != 1:
                raise ValueError("series nodes need exactly one child")
            _require_int("series power", self.power, minimum=1)
        else:  # pragma: no cover - Literal guard for untyped callers
            raise ValueError("node operation must be parallel or series")
        _require_int("cyclomatic_number", self.cyclomatic_number)

    def record(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "operation": self.operation,
            "children": list(self.children),
            "power": self.power,
            "cyclomatic_number": self.cyclomatic_number,
        }


@dataclass(frozen=True, slots=True)
class PathHadamardCandidate:
    """One closed homomorphism-count circuit and its structural bindings."""

    identifier: str
    factors: tuple[str, ...]
    rooted_cycle_powers: tuple[int, ...]
    cyclomatic_number: int
    graph_sha256: str
    decomposition_sha256: str
    family: str
    priority: int

    def __post_init__(self) -> None:
        if not self.identifier or not self.identifier.isascii():
            raise ValueError("candidate identifier must be nonempty ASCII")
        if not self.factors or tuple(sorted(self.factors)) != self.factors:
            raise ValueError("candidate factors must be a nonempty sorted tuple")
        if any(type(power) is not int or power < 3 for power in self.rooted_cycle_powers):
            raise ValueError("a simple rooted cycle needs length at least three")
        _require_int("cyclomatic_number", self.cyclomatic_number)
        _require_int("priority", self.priority)
        for name, digest in (
            ("graph_sha256", self.graph_sha256),
            ("decomposition_sha256", self.decomposition_sha256),
        ):
            if len(digest) != 64:
                raise ValueError(f"{name} must be a SHA-256 digest")
            try:
                bytes.fromhex(digest)
            except ValueError as error:
                raise ValueError(f"{name} must be a SHA-256 digest") from error

    def record(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "factors": list(self.factors),
            "rooted_cycle_powers": list(self.rooted_cycle_powers),
            "cyclomatic_number": self.cyclomatic_number,
            "graph_sha256": self.graph_sha256,
            "decomposition_sha256": self.decomposition_sha256,
            "family": self.family,
            "priority": self.priority,
        }


@dataclass(frozen=True, slots=True)
class PathHadamardBank:
    """A pinned, topologically ordered, canonical circuit bank."""

    path_powers: tuple[int, ...]
    nodes: tuple[PathHadamardNode, ...]
    candidates: tuple[PathHadamardCandidate, ...]
    bank_sha256: str
    max_series_recurrences: int = 32

    def __post_init__(self) -> None:
        powers = self.path_powers
        if not powers or tuple(sorted(set(powers))) != powers:
            raise ValueError("path powers must be a nonempty increasing tuple")
        if powers[0] < 1 or powers[-1] > 16:
            raise ValueError("path powers must lie in [1,16]")
        _require_int("max_series_recurrences", self.max_series_recurrences, minimum=1)
        available = {f"K{power}": 0 for power in powers}
        node_ids: set[str] = set()
        series_count = 0
        for node in self.nodes:
            if node.identifier in available or node.identifier in node_ids:
                raise ValueError("circuit node identifiers are not unique")
            if any(child not in available for child in node.children):
                raise ValueError("circuit nodes are not in topological order")
            if node.operation == "parallel":
                expected_beta = (
                    sum(available[child] for child in node.children) + len(node.children) - 1
                )
            else:
                expected_beta = available[node.children[0]]
                if node.power not in powers:
                    raise ValueError("series power is absent from the shared path family")
                series_count += 1
            if node.cyclomatic_number != expected_beta:
                raise ValueError("node cyclomatic certificate is inconsistent")
            available[node.identifier] = expected_beta
            node_ids.add(node.identifier)
        if series_count > self.max_series_recurrences:
            raise ValueError("bank exceeds its series-recurrence cap")
        candidate_ids: set[str] = set()
        priorities: list[int] = []
        for candidate in self.candidates:
            if candidate.identifier in candidate_ids:
                raise ValueError("candidate identifiers are not unique")
            if any(factor not in available for factor in candidate.factors):
                raise ValueError("candidate references an unknown circuit node")
            if any(power not in powers for power in candidate.rooted_cycle_powers):
                raise ValueError("rooted-cycle power is absent from the path family")
            expected_beta = (
                sum(available[factor] for factor in candidate.factors)
                + len(candidate.factors)
                - 1
                + len(candidate.rooted_cycle_powers)
            )
            if candidate.cyclomatic_number != expected_beta:
                raise ValueError("candidate cyclomatic certificate is inconsistent")
            candidate_ids.add(candidate.identifier)
            priorities.append(candidate.priority)
        if priorities != list(range(len(self.candidates))):
            raise ValueError("candidate priorities must be consecutive and ordered")
        if self.bank_sha256 != path_hadamard_bank_sha256(
            powers,
            self.nodes,
            self.candidates,
            self.max_series_recurrences,
        ):
            raise ValueError("bank digest does not bind its canonical circuit records")

    @property
    def series_recurrences(self) -> int:
        return sum(node.operation == "series" for node in self.nodes)

    def prefix(self, count: int) -> PathHadamardBank:
        """Return a dependency-closed prefix containing the first candidates."""

        checked = _require_int("candidate count", count, minimum=1)
        if checked > len(self.candidates):
            raise ValueError("candidate count exceeds the bank")
        candidates = self.candidates[:checked]
        required = {factor for candidate in candidates for factor in candidate.factors}
        by_id = {node.identifier: node for node in self.nodes}
        stack = list(required)
        while stack:
            identifier = stack.pop()
            node = by_id.get(identifier)
            if node is None:
                continue
            for child in node.children:
                if child not in required and child in by_id:
                    required.add(child)
                    stack.append(child)
        nodes = tuple(node for node in self.nodes if node.identifier in required)
        digest = path_hadamard_bank_sha256(
            self.path_powers,
            nodes,
            candidates,
            self.max_series_recurrences,
        )
        return PathHadamardBank(
            self.path_powers,
            nodes,
            candidates,
            digest,
            self.max_series_recurrences,
        )


def path_hadamard_bank_sha256(
    path_powers: tuple[int, ...],
    nodes: tuple[PathHadamardNode, ...],
    candidates: tuple[PathHadamardCandidate, ...],
    max_series_recurrences: int,
) -> str:
    return _canonical_sha256(
        {
            "path_powers": list(path_powers),
            "nodes": [node.record() for node in nodes],
            "candidates": [candidate.record() for candidate in candidates],
            "max_series_recurrences": max_series_recurrences,
        }
    )


@dataclass(frozen=True, slots=True)
class LineHomBankLimits:
    """Hard resource limits for the exact bank evaluator."""

    edge_chunk_size: int = 262_144
    series_group_size: int = 4
    max_series_recurrences: int = 32
    max_q_scalar_matvecs: int = 2_000_000
    max_edge_column_updates: int = 100_000_000_000
    max_candidate_row_updates: int = 100_000_000_000
    max_estimated_peak_payload_bytes: int = 640 * 1024**2
    max_rss_bytes: int = 896 * 1024**2
    rss_headroom_bytes: int = 128 * 1024**2

    def __post_init__(self) -> None:
        for name, value in (
            ("edge_chunk_size", self.edge_chunk_size),
            ("series_group_size", self.series_group_size),
            ("max_series_recurrences", self.max_series_recurrences),
            ("max_q_scalar_matvecs", self.max_q_scalar_matvecs),
            ("max_edge_column_updates", self.max_edge_column_updates),
            ("max_candidate_row_updates", self.max_candidate_row_updates),
            ("max_estimated_peak_payload_bytes", self.max_estimated_peak_payload_bytes),
            ("max_rss_bytes", self.max_rss_bytes),
            ("rss_headroom_bytes", self.rss_headroom_bytes),
        ):
            _require_int(name, value, minimum=0 if name == "rss_headroom_bytes" else 1)
        if self.series_group_size > self.max_series_recurrences:
            raise ValueError("series_group_size exceeds max_series_recurrences")


@dataclass(frozen=True, slots=True)
class LineHomBankPreflight:
    root_vertices: int
    root_edges: int
    point_orbits: int
    candidates: int
    circuit_nodes: int
    series_recurrences: int
    path_powers: tuple[int, ...]
    modulus: int
    backend: ColumnBackend
    batch_size: int
    column_batches: int
    q_block_matvecs: int
    q_scalar_matvecs: int
    incidence_block_calls: int
    transpose_block_calls: int
    edge_column_updates: int
    candidate_row_updates: int
    input_payload_bytes: int
    sparse_operator_retained_bytes: int
    sparse_build_peak_extra_bytes: int
    retained_node_payload_bytes: int
    worker_workspace_bytes: int
    contribution_payload_bytes: int
    estimated_peak_payload_bytes: int
    observed_process_peak_rss_bytes: int
    estimated_launch_rss_bytes: int
    admitted: bool
    rejection_reasons: tuple[str, ...]
    bank_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in (
                (field, getattr(self, field)) for field in self.__dataclass_fields__
            )
        }


@dataclass(frozen=True, slots=True)
class LineHomBankResult:
    values: np.ndarray
    candidate_identifiers: tuple[str, ...]
    orbit_contributions: np.ndarray
    contribution_sha256: str
    modulus: int
    backend: ColumnBackend
    batch_size: int
    elapsed_seconds: float
    peak_rss_bytes: int
    preflight: LineHomBankPreflight
    bank_sha256: str

    def __post_init__(self) -> None:
        values = np.asarray(self.values)
        contributions = np.asarray(self.orbit_contributions)
        count = len(self.candidate_identifiers)
        if values.shape != (count,) or values.dtype.kind not in {"i", "u"}:
            raise ValueError("bank values have the wrong shape or dtype")
        if contributions.shape != (count, self.preflight.point_orbits):
            raise ValueError("orbit contributions have the wrong shape")
        if contributions.dtype.kind not in {"i", "u"}:
            raise ValueError("orbit contributions must be integer")
        normalized_values = np.asarray(values, dtype="<u8", order="C")
        normalized_contributions = np.asarray(contributions, dtype="<u8", order="C")
        if (normalized_values.size and int(normalized_values.max()) >= self.modulus) or (
            normalized_contributions.size and int(normalized_contributions.max()) >= self.modulus
        ):
            raise ValueError("bank result is not reduced modulo the declared prime")
        normalized_values.flags.writeable = False
        normalized_contributions.flags.writeable = False
        object.__setattr__(self, "values", normalized_values)
        object.__setattr__(self, "orbit_contributions", normalized_contributions)

    def to_dict(self) -> dict[str, object]:
        return {
            "values": [int(value) for value in self.values],
            "candidate_identifiers": list(self.candidate_identifiers),
            "contribution_sha256": self.contribution_sha256,
            "modulus": self.modulus,
            "backend": self.backend,
            "batch_size": self.batch_size,
            "elapsed_seconds": self.elapsed_seconds,
            "peak_rss_bytes": self.peak_rss_bytes,
            "preflight": self.preflight.to_dict(),
            "bank_sha256": self.bank_sha256,
        }


def _validate_problem(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    bank: PathHadamardBank,
    *,
    modulus: object,
    backend: object,
    batch_size: object,
) -> tuple[int, ColumnBackend, int]:
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    if not isinstance(point_orbits, LinePointOrbits):
        raise TypeError("point_orbits must be a LinePointOrbits instance")
    if not isinstance(bank, PathHadamardBank):
        raise TypeError("bank must be a PathHadamardBank")
    if (
        point_orbits.root_order != root.order
        or point_orbits.line_order != root.edge_count
        or point_orbits.root_endpoints_sha256 != _endpoint_digest(root)
    ):
        raise ValueError("point orbits were constructed for a different predecessor graph")
    checked_modulus = _validate_modulus(modulus)
    if backend not in {"numpy", "scipy"}:
        raise ValueError("backend must be 'numpy' or 'scipy'")
    checked_batch = _require_int("batch_size", batch_size, minimum=1)
    if checked_batch not in (1, 2, 4, 8):
        raise ValueError("batch_size must be one of 1, 2, 4, or 8")
    return checked_modulus, backend, checked_batch  # type: ignore[return-value]


def _node_levels(bank: PathHadamardBank) -> tuple[tuple[PathHadamardNode, ...], ...]:
    levels = {f"K{power}": 0 for power in bank.path_powers}
    output: dict[int, list[PathHadamardNode]] = {}
    for node in bank.nodes:
        # Every non-path node lives strictly after all of its children.  This
        # keeps a parallel node whose children are series results out of the
        # same evaluation wave as those still-uncomputed series nodes.
        level = max(levels[child] for child in node.children) + 1
        levels[node.identifier] = level
        output.setdefault(level, []).append(node)
    return tuple(tuple(output[level]) for level in sorted(output))


def _series_groups(
    level: tuple[PathHadamardNode, ...],
    group_size: int,
) -> tuple[tuple[PathHadamardNode, ...], ...]:
    """Group ready series nodes by power, then into bounded seed blocks."""

    by_power: dict[int, list[PathHadamardNode]] = {}
    for node in level:
        if node.operation == "series":
            by_power.setdefault(int(node.power), []).append(node)
    groups: list[tuple[PathHadamardNode, ...]] = []
    for power in sorted(by_power):
        nodes = by_power[power]
        groups.extend(
            tuple(nodes[start : start + group_size]) for start in range(0, len(nodes), group_size)
        )
    return tuple(groups)


def preflight_line_hom_bank(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    bank: PathHadamardBank,
    *,
    modulus: int,
    backend: ColumnBackend = "scipy",
    batch_size: int = 2,
    limits: LineHomBankLimits | None = None,
) -> LineHomBankPreflight:
    """Return exact work counts and a conservative peak-payload admission."""

    limits = limits or LineHomBankLimits()
    modulus, backend, batch_size = _validate_problem(
        root,
        point_orbits,
        bank,
        modulus=modulus,
        backend=backend,
        batch_size=batch_size,
    )
    if bank.series_recurrences > limits.max_series_recurrences:
        raise ValueError("bank exceeds the evaluator's series-recurrence cap")
    if 2 * root.max_degree * (modulus - 1) > UINT64_MAX:
        raise ValueError("one exact Q matvec can overflow uint64")

    orbit_count = point_orbits.orbit_count
    column_batches = (orbit_count + batch_size - 1) // batch_size
    initial_q_calls = max(bank.path_powers) - 1
    initial_transpose_calls = (len(bank.path_powers) + 1) // 2
    q_block_calls_per_batch = initial_q_calls
    q_scalar_calls_per_orbit = initial_q_calls
    incidence_block_calls_per_batch = 0
    incidence_scalar_columns_per_orbit = 0
    transpose_per_orbit = initial_transpose_calls
    padded_output_planes = 2 * initial_transpose_calls
    for level in _node_levels(bank):
        for group in _series_groups(level, limits.series_group_size):
            recurrence_steps = max(int(node.power) for node in group) - 1
            q_block_calls_per_batch += recurrence_steps
            q_scalar_calls_per_orbit += recurrence_steps * len(group)
            incidence_block_calls_per_batch += 1
            incidence_scalar_columns_per_orbit += len(group)
            distinct_powers = len({int(node.power) for node in group})
            calls = (distinct_powers + 1) // 2
            transpose_per_orbit += calls
            padded_output_planes += 2 * calls * len(group)
    q_scalar_matvecs = q_scalar_calls_per_orbit * orbit_count
    q_block_matvecs = q_block_calls_per_batch * column_batches
    incidence_block_calls = incidence_block_calls_per_batch * column_batches
    transpose_block_calls = transpose_per_orbit * column_batches
    # Q and incidence touch both endpoints.  Transpose accounting uses the
    # padded paired projections performed by the exact implementation.
    edge_column_updates = (
        root.edge_count
        * orbit_count
        * (
            2 * q_scalar_calls_per_orbit
            + 2 * incidence_scalar_columns_per_orbit
            + 2 * padded_output_planes
        )
    )
    candidate_row_updates = root.edge_count * orbit_count * len(bank.candidates)

    graph_payload = int(root.endpoints.nbytes)
    orbit_payload = sum(
        int(array.nbytes)
        for array in (point_orbits.labels, point_orbits.representatives, point_orbits.sizes)
    )
    input_payload = graph_payload + orbit_payload + root.order * 8
    sparse_retained = 0
    sparse_build_extra = 0
    if backend == "scipy":
        sparse_retained, sparse_build_extra = _sparse_memory_estimate(root)
    plane_bytes = root.edge_count * batch_size * 8
    retained_node_payload = (len(bank.path_powers) + len(bank.nodes)) * plane_bytes
    largest_group = min(limits.series_group_size, max(1, bank.series_recurrences))
    vertex_planes = max(bank.path_powers) + largest_group + 2
    # One grouped series recurrence retains its concatenated input and as many
    # grouped edge outputs as there are requested powers.  The two extra
    # planes cover a paired transpose result before it is inserted in the
    # family map; three more cover aggregation and bounded temporaries.
    grouped_edge_planes = largest_group * (len(bank.path_powers) + 3) + 3
    workspace = (
        grouped_edge_planes * plane_bytes
        + vertex_planes * largest_group * root.order * batch_size * 8
        + min(limits.edge_chunk_size, max(1, root.edge_count)) * batch_size * 8
    )
    contribution_payload = len(bank.candidates) * orbit_count * 8
    evaluation_extra = sparse_retained + retained_node_payload + workspace + contribution_payload
    estimated_peak = input_payload + max(sparse_build_extra, evaluation_extra)
    observed_rss = _peak_rss_bytes()
    estimated_launch_rss = max(
        estimated_peak + limits.rss_headroom_bytes,
        observed_rss + evaluation_extra,
    )

    reasons: list[str] = []
    if q_scalar_matvecs > limits.max_q_scalar_matvecs:
        reasons.append(
            f"{q_scalar_matvecs:,} scalar Q matvecs exceed cap {limits.max_q_scalar_matvecs:,}"
        )
    if edge_column_updates > limits.max_edge_column_updates:
        reasons.append(
            f"{edge_column_updates:,} edge-column updates exceed cap "
            f"{limits.max_edge_column_updates:,}"
        )
    if candidate_row_updates > limits.max_candidate_row_updates:
        reasons.append(
            f"{candidate_row_updates:,} candidate-row updates exceed cap "
            f"{limits.max_candidate_row_updates:,}"
        )
    if estimated_peak > limits.max_estimated_peak_payload_bytes:
        reasons.append(
            f"estimated peak payload {estimated_peak:,} bytes exceeds cap "
            f"{limits.max_estimated_peak_payload_bytes:,}"
        )
    if estimated_launch_rss >= limits.max_rss_bytes:
        reasons.append(
            f"estimated launch RSS {estimated_launch_rss:,} bytes reaches or exceeds cap "
            f"{limits.max_rss_bytes:,}"
        )

    return LineHomBankPreflight(
        root_vertices=root.order,
        root_edges=root.edge_count,
        point_orbits=orbit_count,
        candidates=len(bank.candidates),
        circuit_nodes=len(bank.nodes),
        series_recurrences=bank.series_recurrences,
        path_powers=bank.path_powers,
        modulus=modulus,
        backend=backend,
        batch_size=batch_size,
        column_batches=column_batches,
        q_block_matvecs=q_block_matvecs,
        q_scalar_matvecs=q_scalar_matvecs,
        incidence_block_calls=incidence_block_calls,
        transpose_block_calls=transpose_block_calls,
        edge_column_updates=edge_column_updates,
        candidate_row_updates=candidate_row_updates,
        input_payload_bytes=input_payload,
        sparse_operator_retained_bytes=sparse_retained,
        sparse_build_peak_extra_bytes=sparse_build_extra,
        retained_node_payload_bytes=retained_node_payload,
        worker_workspace_bytes=workspace,
        contribution_payload_bytes=contribution_payload,
        estimated_peak_payload_bytes=estimated_peak,
        observed_process_peak_rss_bytes=observed_rss,
        estimated_launch_rss_bytes=estimated_launch_rss,
        admitted=not reasons,
        rejection_reasons=tuple(reasons),
        bank_sha256=bank.bank_sha256,
    )


def _line_power_family(
    operators: object,
    seed: np.ndarray,
    edge_vector: np.ndarray | None,
    *,
    unit_edges: np.ndarray | None,
    powers: tuple[int, ...],
    modulus: int,
) -> dict[int, np.ndarray]:
    """Apply selected ``X`` powers using one shared ``Q`` recurrence."""

    selected = set(powers)
    polynomials: dict[int, np.ndarray] = {}
    polynomial = np.array(seed, copy=True)  # P_1(Q) seed = seed.
    for power in range(1, max(powers) + 1):
        if power in selected:
            polynomials[power] = np.array(polynomial, copy=True)
        if power == max(powers):
            break
        following = operators.q_matvec(polynomial)
        _mod_add_scaled(following, polynomial, -2, modulus)
        _mod_add_scaled(following, seed, pow(-2, power, modulus), modulus)
        polynomial = following

    outputs: dict[int, np.ndarray] = {}
    ordered = tuple(sorted(polynomials))
    for offset in range(0, len(ordered), 2):
        first_power = ordered[offset]
        second_power = ordered[min(offset + 1, len(ordered) - 1)]
        first, second = operators.transpose_pair(
            polynomials[first_power],
            polynomials[second_power],
        )
        for power, output in ((first_power, first), (second_power, second)):
            if power in outputs:
                continue
            coefficient = pow(-2, power, modulus)
            if edge_vector is None:
                if unit_edges is None or len(unit_edges) != seed.shape[1]:
                    raise AssertionError("one-hot family needs one unit edge per column")
                columns = np.arange(seed.shape[1], dtype=np.int64)
                output[unit_edges, columns] += np.uint64(coefficient)
                output[unit_edges, columns] %= np.uint64(modulus)
            else:
                _mod_add_scaled(output, edge_vector, coefficient, modulus)
            outputs[power] = output
    return outputs


def _parallel_product(
    children: tuple[np.ndarray, ...],
    modulus: int,
) -> np.ndarray:
    output = np.array(children[0], copy=True)
    word = np.uint64(modulus)
    for child in children[1:]:
        np.multiply(output, child, out=output)
        output %= word
    return output


def _contribution_digest(
    bank: PathHadamardBank,
    point_orbits: LinePointOrbits,
    contributions: np.ndarray,
    modulus: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(bank.bank_sha256))
    digest.update(np.asarray([modulus, *contributions.shape], dtype="<u8").tobytes())
    digest.update(np.asarray(point_orbits.representatives, dtype="<u8").tobytes())
    digest.update(np.asarray(point_orbits.sizes, dtype="<u8").tobytes())
    digest.update(np.asarray(contributions, dtype="<u8").tobytes(order="C"))
    return digest.hexdigest()


def evaluate_line_hom_bank(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    bank: PathHadamardBank,
    *,
    modulus: int,
    backend: ColumnBackend = "scipy",
    batch_size: int = 2,
    limits: LineHomBankLimits | None = None,
) -> LineHomBankResult:
    """Evaluate every candidate exactly modulo ``modulus`` by orbit columns."""

    limits = limits or LineHomBankLimits()
    plan = preflight_line_hom_bank(
        root,
        point_orbits,
        bank,
        modulus=modulus,
        backend=backend,
        batch_size=batch_size,
        limits=limits,
    )
    if not plan.admitted:
        raise LineHomBankResourceError("; ".join(plan.rejection_reasons))
    started = perf_counter()
    operators = _operators(root, modulus, backend, limits.edge_chunk_size)
    if _peak_rss_bytes() >= limits.max_rss_bytes:
        raise LineHomBankResourceError("live RSS reached the cap while building operators")

    representatives = point_orbits.representatives.astype(np.int64, copy=False)
    contributions = np.empty(
        (len(bank.candidates), point_orbits.orbit_count),
        dtype=np.uint64,
    )
    levels = _node_levels(bank)
    modulus_word = np.uint64(modulus)
    for block_start in range(0, point_orbits.orbit_count, batch_size):
        block_stop = min(point_orbits.orbit_count, block_start + batch_size)
        block_representatives = representatives[block_start:block_stop]
        block_columns = np.arange(len(block_representatives), dtype=np.int64)
        endpoints = root.endpoints[block_representatives]
        seed = np.zeros((root.order, len(block_representatives)), dtype=np.uint64)
        seed[endpoints[:, 0], block_columns] = 1
        seed[endpoints[:, 1], block_columns] = 1
        values: dict[str, np.ndarray] = {
            f"K{power}": array
            for power, array in _line_power_family(
                operators,
                seed,
                None,
                unit_edges=block_representatives,
                powers=bank.path_powers,
                modulus=modulus,
            ).items()
        }
        del seed

        for level in levels:
            for node in level:
                if node.operation == "parallel":
                    values[node.identifier] = _parallel_product(
                        tuple(values[child] for child in node.children),
                        modulus,
                    )
            for group in _series_groups(level, limits.series_group_size):
                children = tuple(values[node.children[0]] for node in group)
                stacked = np.concatenate(children, axis=1)
                stacked_seed = operators.incidence(stacked)
                requested = tuple(sorted({int(node.power) for node in group}))
                families = _line_power_family(
                    operators,
                    stacked_seed,
                    stacked,
                    unit_edges=None,
                    powers=requested,
                    modulus=modulus,
                )
                width = len(block_representatives)
                for group_index, node in enumerate(group):
                    start = group_index * width
                    stop = start + width
                    values[node.identifier] = np.array(
                        families[int(node.power)][:, start:stop],
                        copy=True,
                    )
                del stacked, stacked_seed, families

        for candidate_index, candidate in enumerate(bank.candidates):
            product = _parallel_product(
                tuple(values[factor] for factor in candidate.factors),
                modulus,
            )
            totals = _modular_column_sums(product, modulus, limits.edge_chunk_size)
            del product
            for cycle_power in candidate.rooted_cycle_powers:
                diagonal = values[f"K{cycle_power}"][block_representatives, block_columns]
                totals *= diagonal
                totals %= modulus_word
            contributions[candidate_index, block_start:block_stop] = totals
        del values
        if _peak_rss_bytes() >= limits.max_rss_bytes:
            raise LineHomBankResourceError("live RSS reached the cap during bank evaluation")

    totals = np.zeros(len(bank.candidates), dtype=np.uint64)
    for orbit_index, orbit_size in enumerate(point_orbits.sizes):
        scaled = contributions[:, orbit_index] * np.uint64(int(orbit_size) % modulus)
        scaled %= modulus_word
        totals += scaled
        totals %= modulus_word
    digest = _contribution_digest(bank, point_orbits, contributions, modulus)
    return LineHomBankResult(
        values=totals,
        candidate_identifiers=tuple(candidate.identifier for candidate in bank.candidates),
        orbit_contributions=contributions,
        contribution_sha256=digest,
        modulus=modulus,
        backend=backend,
        batch_size=batch_size,
        elapsed_seconds=perf_counter() - started,
        peak_rss_bytes=_peak_rss_bytes(),
        preflight=plan,
        bank_sha256=bank.bank_sha256,
    )
