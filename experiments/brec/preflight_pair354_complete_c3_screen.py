"""Source-only oracle and resource plan for a complete-support c3 screen.

This module deliberately does not load or evaluate BREC pair 354.  It checks
the algebra needed by a future external-memory positive screen on two tiny,
independently labelled graphs.  In particular, it rejects all uses of a
cross-mate disagreement set as if that set were a colour support.

For one side ``S``, let ``kappa_S`` be the three-lane, 16-bit coarsening of
the existing public second-round fingerprint defined below.  The stored lanes
are the *definition* of ``kappa_S``; no raw 19-bit residue is cast to uint16.
For a selected complete colour ``b`` the screened feature is

    F_b^S(x,y) = sum_{z : kappa_S(x,z)=b} kappa_S(z,y),

with lane-wise reduction.  The candidate comparison is the exact weighted
histogram of ``(kappa_S(x,y), F_b^S(x,y))``.  It is a deterministic image of
literal third-round pair refinement, so a mismatch is a sound positive
certificate.  Equality remains inconclusive.

The scalable identity uses a separate action, orbit labelling, representative
table, and transporter for each side.  If ``q_x`` maps the representative of
``x``'s orbit to ``x``, invariance gives

    kappa_S(x,y) = kappa_S(rep(x), q_x^{-1}(y)).

No cross-side transporter cancellation or conjugacy is assumed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, deque
from dataclasses import asdict, dataclass
from typing import Final

import numpy as np

from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_pair_second_round import (
    PUBLIC_MOMENT_MODULI,
    second_signature_fingerprint,
    sparse_second_round_signature,
)

LINE_VERTICES: Final = 400_110
POINT_ORBITS: Final = 1_061
REPRESENTATIVE_STATES: Final = LINE_VERTICES * POINT_ORBITS
RAW_MODULI: Final = PUBLIC_MOMENT_MODULI
COARSENING_MODULI: Final = (65_521, 65_519, 65_497)
COARSENING_SALTS: Final = (
    0x6A09E667F3BCC909,
    0xBB67AE8584CAA73B,
    0x3C6EF372FE94F82B,
)
MASK64: Final = np.uint64(0xFFFF_FFFF_FFFF_FFFF)
RSS_CAP_BYTES: Final = 896 * 1024**2
NATIVE_NUMERIC_BUDGET_BYTES: Final = 704 * 1024**2
BUILD_CHUNK_COLUMNS: Final = 4_000
EXTERNAL_RECORD_BYTES: Final = 16


class CompleteC3PreflightError(RuntimeError):
    """The source oracle or a numeric resource gate failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CompleteC3PreflightError(message)


def _splitmix64(values: np.ndarray | np.uint64) -> np.ndarray | np.uint64:
    with np.errstate(over="ignore"):
        values = (values + np.uint64(0x9E3779B97F4A7C15)) & MASK64
        values = (
            (values ^ (values >> np.uint64(30)))
            * np.uint64(0xBF58476D1CE4E5B9)
        ) & MASK64
        values = (
            (values ^ (values >> np.uint64(27)))
            * np.uint64(0x94D049BB133111EB)
        ) & MASK64
    return values ^ (values >> np.uint64(31))


def pack_mixed_radix(values: np.ndarray, moduli: tuple[int, ...]) -> np.ndarray:
    """Losslessly pack validated residue lanes into uint64."""

    array = np.asarray(values)
    _require(array.ndim >= 1 and array.shape[-1] == len(moduli), "lane shape changed")
    _require(array.dtype.kind in "iu", "residue lanes must be integral")
    result = np.zeros(array.shape[:-1], dtype=np.uint64)
    for lane, modulus in enumerate(moduli):
        current = array[..., lane]
        _require(
            not current.size
            or (int(current.min()) >= 0 and int(current.max()) < modulus),
            "a residue lies outside its declared modulus",
        )
        result = result * np.uint64(modulus) + current.astype(np.uint64)
    return result


def coarsen_public_fingerprints(fingerprints: np.ndarray) -> np.ndarray:
    """Return the exact uint16 representation of the declared coarsening.

    The raw public residues are first range-checked and losslessly packed into
    uint64.  Only then is a new three-lane deterministic coarsening computed.
    Thus a raw value such as 524286 is never truncated to 65534.
    """

    joint = pack_mixed_radix(fingerprints, RAW_MODULI)
    lanes = np.stack(
        [
            (
                _splitmix64(joint ^ np.uint64(salt)) % np.uint64(modulus)
            ).astype("<u2")
            for salt, modulus in zip(
                COARSENING_SALTS, COARSENING_MODULI, strict=True
            )
        ],
        axis=-1,
    )
    for lane, modulus in enumerate(COARSENING_MODULI):
        _require(int(lanes[..., lane].max(initial=0)) < modulus, "coarsening overflow")
    return lanes


def _lift_vertex_action(root: IndexedGraph, permutation: np.ndarray) -> np.ndarray:
    """Lift a root-vertex automorphism to the sorted edge carrier."""

    permutation = np.asarray(permutation, dtype=np.int64)
    _require(
        permutation.shape == (root.order,)
        and np.array_equal(np.sort(permutation), np.arange(root.order)),
        "root action is not a permutation",
    )
    codes = (
        root.endpoints[:, 0].astype(np.uint64) * np.uint64(root.order)
        + root.endpoints[:, 1].astype(np.uint64)
    )
    mapped = np.sort(permutation[root.endpoints], axis=1)
    mapped_codes = (
        mapped[:, 0].astype(np.uint64) * np.uint64(root.order)
        + mapped[:, 1].astype(np.uint64)
    )
    positions = np.searchsorted(codes, mapped_codes)
    _require(
        np.all(positions < root.edge_count)
        and np.array_equal(codes[positions], mapped_codes),
        "root action is not an automorphism",
    )
    return positions.astype(np.uint32)


@dataclass(frozen=True, slots=True)
class SideTransport:
    """A validated, side-specific transporter forest."""

    actions: np.ndarray
    labels: np.ndarray
    representatives: np.ndarray
    sizes: np.ndarray
    parent: np.ndarray
    parent_generator: np.ndarray

    @classmethod
    def build(cls, actions: np.ndarray) -> SideTransport:
        actions = np.asarray(actions, dtype=np.uint32)
        _require(actions.ndim == 2 and actions.shape[0] > 0, "actions must be a matrix")
        order = actions.shape[1]
        identity = np.arange(order, dtype=np.uint32)
        for action in actions:
            _require(np.array_equal(np.sort(action), identity), "action is not a permutation")

        sentinel = np.iinfo(np.uint32).max
        labels = np.full(order, sentinel, dtype=np.uint32)
        parent = np.full(order, sentinel, dtype=np.uint32)
        parent_generator = np.full(order, 255, dtype=np.uint8)
        representatives: list[int] = []
        sizes: list[int] = []
        for start in range(order):
            if labels[start] != sentinel:
                continue
            orbit = len(representatives)
            representatives.append(start)
            labels[start] = orbit
            parent[start] = start
            queue: deque[int] = deque([start])
            size = 0
            while queue:
                current = queue.popleft()
                size += 1
                for generator, action in enumerate(actions):
                    image = int(action[current])
                    if labels[image] == sentinel:
                        labels[image] = orbit
                        parent[image] = current
                        parent_generator[image] = generator
                        queue.append(image)
                    else:
                        _require(int(labels[image]) == orbit, "action crosses orbit labels")
            sizes.append(size)
        return cls(
            actions=np.array(actions, copy=True),
            labels=labels,
            representatives=np.asarray(representatives, dtype=np.uint32),
            sizes=np.asarray(sizes, dtype=np.uint32),
            parent=parent,
            parent_generator=parent_generator,
        )

    def inverse_transporter(self, vertex: int) -> np.ndarray:
        """Return ``q_vertex^{-1}`` in the side's own carrier coordinates."""

        _require(0 <= vertex < len(self.labels), "vertex lies outside transport carrier")
        path: list[int] = []
        current = vertex
        while int(self.parent[current]) != current:
            path.append(int(self.parent_generator[current]))
            current = int(self.parent[current])
        permutation = np.arange(len(self.labels), dtype=np.uint32)
        for generator in reversed(path):
            permutation = self.actions[generator, permutation]
        inverse = np.empty_like(permutation)
        inverse[permutation] = np.arange(len(permutation), dtype=np.uint32)
        representative = int(self.representatives[int(self.labels[vertex])])
        _require(int(permutation[representative]) == vertex, "transporter endpoint changed")
        return inverse

    def materialize(self, representative_rows: np.ndarray) -> np.ndarray:
        """Materialize a tiny complete table from side-specific rows."""

        rows = np.asarray(representative_rows)
        order = len(self.labels)
        _require(rows.shape[:2] == (len(self.representatives), order), "row shape changed")
        output = np.empty((order, *rows.shape[1:]), dtype=rows.dtype)
        for left in range(order):
            output[left] = rows[int(self.labels[left]), self.inverse_transporter(left)]
        return output


def _raw_fingerprint_table(root: IndexedGraph) -> np.ndarray:
    order = root.edge_count
    table = np.empty((order, order, len(RAW_MODULI)), dtype="<u4")
    for left in range(order):
        for right in range(order):
            signature = sparse_second_round_signature(root, left, right)
            table[left, right] = [
                second_signature_fingerprint(
                    signature, modulus=modulus, channel=channel
                )
                for channel, modulus in enumerate(RAW_MODULI)
            ]
    return table


def _screen_histogram(table: np.ndarray, selected_key: int) -> Counter[tuple[int, ...]]:
    """Independent direct oracle for one exact coarsened screen."""

    keys = pack_mixed_radix(table, COARSENING_MODULI)
    order = table.shape[0]
    histogram: Counter[tuple[int, ...]] = Counter()
    moduli = np.asarray(COARSENING_MODULI, dtype=np.uint64)
    for left in range(order):
        middles = np.flatnonzero(keys[left] == selected_key)
        for right in range(order):
            total = table[middles, right].astype(np.uint64).sum(axis=0) % moduli
            histogram[tuple(int(value) for value in (*table[left, right], *total))] += 1
    return histogram


def _transport_screen_histogram(
    representative_rows: np.ndarray,
    transport: SideTransport,
    selected_key: int,
) -> Counter[tuple[int, ...]]:
    """Orbit-weighted implementation using complete representative support."""

    keys = pack_mixed_radix(representative_rows, COARSENING_MODULI)
    moduli = np.asarray(COARSENING_MODULI, dtype=np.uint64)
    order = representative_rows.shape[1]
    histogram: Counter[tuple[int, ...]] = Counter()
    for outer in range(len(transport.representatives)):
        middles = np.flatnonzero(keys[outer] == selected_key)
        total = np.zeros((order, len(COARSENING_MODULI)), dtype=np.uint64)
        for middle in middles:
            orbit = int(transport.labels[middle])
            inverse = transport.inverse_transporter(int(middle))
            total += representative_rows[orbit, inverse]
        total %= moduli
        weight = int(transport.sizes[outer])
        for right in range(order):
            record = tuple(
                int(value)
                for value in (*representative_rows[outer, right], *total[right])
            )
            histogram[record] += weight
    return histogram


@dataclass(frozen=True, slots=True)
class Pair354CompleteScreenPlan:
    representative_states_per_side: int
    raw_residue_bytes_per_side: int
    coarsened_table_bytes_per_side: int
    coarsened_tables_both_sides_bytes: int
    build_chunk_columns: int
    raw_chunk_bytes: int
    packed_joint_chunk_bytes: int
    coarsened_chunk_bytes: int
    native_numeric_budget_bytes: int
    estimated_build_numeric_bytes: int
    rss_cap_bytes: int
    numeric_headroom_bytes: int
    full_fingerprint_triples_both_sides: int
    assumed_selected_support_references_left: int
    assumed_selected_support_references_right: int
    dense_lane_row_lookups: int
    assumed_active_outer_rows_left: int
    assumed_active_outer_rows_right: int
    exact_signed_histogram_records: int
    exact_signed_histogram_scratch_bytes: int
    exact_count_scratch_upper_one_side_bytes: int
    conservative_peak_disk_bytes: int
    in_core_admitted: bool
    external_sequential_admitted: bool


def pair354_resource_plan(
    *,
    support_left: int = 400,
    support_right: int = 400,
    active_rows_left: int = 15,
    active_rows_right: int = 15,
) -> Pair354CompleteScreenPlan:
    """Return exact storage/work arithmetic for a conditional ten-key bank.

    The support and active-row defaults describe the previously intended
    ``5 x 48 + 5 x 32`` ten-key bank on each side.  They are planning inputs,
    not accepted pair-354 measurements.  A real run must first recompute them
    from each complete side-specific table and re-run this admission gate.
    """

    for value in (support_left, support_right, active_rows_left, active_rows_right):
        _require(type(value) is int and value >= 0, "plan counts must be nonnegative")
    raw_side = REPRESENTATIVE_STATES * len(RAW_MODULI) * np.dtype("<u4").itemsize
    coarsened_side = (
        REPRESENTATIVE_STATES
        * len(COARSENING_MODULI)
        * np.dtype("<u2").itemsize
    )
    chunk_states = POINT_ORBITS * BUILD_CHUNK_COLUMNS
    raw_chunk = chunk_states * len(RAW_MODULI) * np.dtype("<u4").itemsize
    joint_chunk = chunk_states * np.dtype("<u8").itemsize
    coarsened_chunk = (
        chunk_states * len(COARSENING_MODULI) * np.dtype("<u2").itemsize
    )
    estimated_build = (
        NATIVE_NUMERIC_BUDGET_BYTES + raw_chunk + joint_chunk + coarsened_chunk
    )
    signed_records = (
        2 * LINE_VERTICES * (active_rows_left + active_rows_right)
    )
    histogram_scratch = signed_records * EXTERNAL_RECORD_BYTES
    # One packed (48-bit key, 16-bit orbit weight) record per state.  Process
    # and delete one side before producing the other side's count spill.
    count_scratch = REPRESENTATIVE_STATES * np.dtype("<u8").itemsize
    peak_disk = 2 * coarsened_side + max(count_scratch, histogram_scratch)
    return Pair354CompleteScreenPlan(
        representative_states_per_side=REPRESENTATIVE_STATES,
        raw_residue_bytes_per_side=raw_side,
        coarsened_table_bytes_per_side=coarsened_side,
        coarsened_tables_both_sides_bytes=2 * coarsened_side,
        build_chunk_columns=BUILD_CHUNK_COLUMNS,
        raw_chunk_bytes=raw_chunk,
        packed_joint_chunk_bytes=joint_chunk,
        coarsened_chunk_bytes=coarsened_chunk,
        native_numeric_budget_bytes=NATIVE_NUMERIC_BUDGET_BYTES,
        estimated_build_numeric_bytes=estimated_build,
        rss_cap_bytes=RSS_CAP_BYTES,
        numeric_headroom_bytes=RSS_CAP_BYTES - estimated_build,
        full_fingerprint_triples_both_sides=2 * REPRESENTATIVE_STATES,
        assumed_selected_support_references_left=support_left,
        assumed_selected_support_references_right=support_right,
        dense_lane_row_lookups=LINE_VERTICES * (support_left + support_right),
        assumed_active_outer_rows_left=active_rows_left,
        assumed_active_outer_rows_right=active_rows_right,
        exact_signed_histogram_records=signed_records,
        exact_signed_histogram_scratch_bytes=histogram_scratch,
        exact_count_scratch_upper_one_side_bytes=count_scratch,
        conservative_peak_disk_bytes=peak_disk,
        in_core_admitted=False,
        external_sequential_admitted=(estimated_build < RSS_CAP_BYTES),
    )


def run_source_oracle() -> dict[str, object]:
    """Run the independent two-side differential oracle."""

    cycle_edges = sorted(
        tuple(sorted((vertex, (vertex + 1) % 5))) for vertex in range(5)
    )
    relabelling = np.asarray([0, 2, 4, 1, 3], dtype=np.int64)
    relabelled_edges = sorted(
        tuple(sorted((int(relabelling[left]), int(relabelling[right]))))
        for left, right in cycle_edges
    )
    left_root = IndexedGraph(5, np.asarray(cycle_edges, dtype=np.int64))
    right_root = IndexedGraph(5, np.asarray(relabelled_edges, dtype=np.int64))
    left_rotation = np.asarray([1, 2, 3, 4, 0], dtype=np.int64)
    inverse_relabelling = np.argsort(relabelling)
    right_rotation = relabelling[left_rotation[inverse_relabelling]]
    left_action = _lift_vertex_action(left_root, left_rotation)
    right_action = _lift_vertex_action(right_root, right_rotation)
    _require(not np.array_equal(left_action, right_action), "side actions unexpectedly align")

    left_transport = SideTransport.build(left_action[None, :])
    right_transport = SideTransport.build(right_action[None, :])
    raw_left = _raw_fingerprint_table(left_root)
    raw_right = _raw_fingerprint_table(right_root)
    _require(
        int(max(raw_left.max(), raw_right.max())) > np.iinfo(np.uint16).max,
        "width control failed",
    )
    left = coarsen_public_fingerprints(raw_left)
    right = coarsen_public_fingerprints(raw_right)
    left_rows = left[left_transport.representatives]
    right_rows = right[right_transport.representatives]
    reconstructed_left = left_transport.materialize(left_rows)
    reconstructed_right = right_transport.materialize(right_rows)
    _require(np.array_equal(reconstructed_left, left), "left transporter oracle failed")
    _require(np.array_equal(reconstructed_right, right), "right transporter oracle failed")

    wrong_right = left_transport.materialize(right_rows)
    wrong_transport_mismatches = int(np.count_nonzero(wrong_right != right))
    _require(wrong_transport_mismatches > 0, "wrong cross-side transporter was not detected")

    left_keys = pack_mixed_radix(left_rows, COARSENING_MODULI)
    right_keys = pack_mixed_radix(right_rows, COARSENING_MODULI)
    disagreement = left_keys != right_keys
    palette = np.union1d(left_keys, right_keys)
    omitted_left = 0
    omitted_right = 0
    matched_mass_keys = 0
    screened_keys = 0
    for key in palette.tolist():
        left_support = left_keys == key
        right_support = right_keys == key
        omitted_left += int(np.count_nonzero(left_support & ~disagreement))
        omitted_right += int(np.count_nonzero(right_support & ~disagreement))
        left_mass = int(
            sum(
                int(left_transport.sizes[row]) * int(np.count_nonzero(left_support[row]))
                for row in range(len(left_transport.sizes))
            )
        )
        right_mass = int(
            sum(
                int(right_transport.sizes[row]) * int(np.count_nonzero(right_support[row]))
                for row in range(len(right_transport.sizes))
            )
        )
        if left_mass != right_mass or left_mass == 0:
            continue
        matched_mass_keys += 1
        direct_left = _screen_histogram(left, key)
        direct_right = _screen_histogram(right, key)
        transported_left = _transport_screen_histogram(
            left_rows, left_transport, key
        )
        transported_right = _transport_screen_histogram(
            right_rows, right_transport, key
        )
        _require(direct_left == transported_left, "left screen transport failed")
        _require(direct_right == transported_right, "right screen transport failed")
        _require(direct_left == direct_right, "isomorphic source controls separated")
        screened_keys += 1
    _require(omitted_left > 0 and omitted_right > 0, "D-only support bug was not exposed")
    _require(screened_keys > 0, "no matched-mass source key was screened")

    plan = pair354_resource_plan()
    _require(plan.numeric_headroom_bytes > 0, "external build numeric estimate exceeds cap")
    return {
        "schema": "ilg-tower-complete-c3-source-oracle-v1",
        "status": "passed",
        "source_graphs": "two independently labelled C5 roots",
        "carrier_order": left_root.edge_count,
        "side_action_mismatches": int(np.count_nonzero(left_action != right_action)),
        "wrong_cross_side_transporter_lane_mismatches": wrong_transport_mismatches,
        "representative_disagreement_states": int(np.count_nonzero(disagreement)),
        "omitted_full_support_states_if_D_only_left": omitted_left,
        "omitted_full_support_states_if_D_only_right": omitted_right,
        "raw_residue_max": int(max(raw_left.max(), raw_right.max())),
        "raw_residue_exceeds_uint16": True,
        "stored_coarsening_dtype": left.dtype.str,
        "stored_coarsening_moduli": list(COARSENING_MODULI),
        "matched_mass_keys": matched_mass_keys,
        "screened_keys": screened_keys,
        "pair354_conditional_ten_key_plan": asdict(plan),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(run_source_oracle(), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
