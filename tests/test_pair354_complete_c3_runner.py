from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.brec.evaluate_pair354_complete_c3_screen import (
    MIN_FREE_BYTES,
    RSS_CAP_BYTES,
    _contract,
    _independent_sample,
    _selected_supports,
    _side_correction,
)
from experiments.brec.preflight_pair354_complete_c3_screen import (
    COARSENING_MODULI,
    SideTransport,
    _lift_vertex_action,
    _raw_fingerprint_table,
    coarsen_public_fingerprints,
    pack_mixed_radix,
)
from ilg_tower.external_kappa_screen import (
    HISTOGRAM_RECORD_DTYPE,
    HistogramSpill,
    reduce_histogram_spill,
)
from ilg_tower.graphs import IndexedGraph


class _Watchdog:
    def update(self, _stage: str) -> None:
        pass


def _cycle_controls() -> tuple[
    tuple[IndexedGraph, SideTransport, np.ndarray],
    tuple[IndexedGraph, SideTransport, np.ndarray],
]:
    edges = sorted(tuple(sorted((vertex, (vertex + 1) % 5))) for vertex in range(5))
    relabelling = np.asarray([0, 2, 4, 1, 3], dtype=np.int64)
    relabelled = sorted(
        tuple(sorted((int(relabelling[left]), int(relabelling[right]))))
        for left, right in edges
    )
    left_root = IndexedGraph(5, np.asarray(edges, dtype=np.int64))
    right_root = IndexedGraph(5, np.asarray(relabelled, dtype=np.int64))
    left_rotation = np.asarray([1, 2, 3, 4, 0], dtype=np.int64)
    inverse = np.argsort(relabelling)
    right_rotation = relabelling[left_rotation[inverse]]
    output = []
    for root, rotation in (
        (left_root, left_rotation),
        (right_root, right_rotation),
    ):
        transport = SideTransport.build(_lift_vertex_action(root, rotation)[None, :])
        table = coarsen_public_fingerprints(_raw_fingerprint_table(root))
        rows = table[transport.representatives]
        output.append((root, transport, rows))
    return output[0], output[1]


def test_independent_scalar_sample_uses_representative_vertex_not_orbit_index() -> None:
    root = IndexedGraph(
        4,
        np.asarray([(0, 1), (0, 2), (0, 3)], dtype=np.int64),
    )
    action = _lift_vertex_action(root, np.asarray([0, 2, 1, 3], dtype=np.int64))
    transport = SideTransport.build(action[None, :])
    assert transport.representatives.tolist() == [0, 2]
    table = coarsen_public_fingerprints(_raw_fingerprint_table(root))
    rows = table[transport.representatives]
    outer = 1
    keys = pack_mixed_radix(rows, COARSENING_MODULI)
    selected = int(keys[outer, transport.representatives[outer]])
    middles = np.flatnonzero(keys[outer] == selected).astype(np.uint32)
    receipt = _independent_sample(
        side="control",
        root=root,
        table=rows,
        transport=transport,
        selected_key=selected,
        groups={outer: middles},
    )
    assert receipt["outer_representative_row"] == 1
    assert receipt["outer_representative_vertex"] == 2


def test_runner_side_corrections_use_external_exact_histogram(tmp_path: Path) -> None:
    left, right = _cycle_controls()
    left_keys = pack_mixed_radix(left[2], COARSENING_MODULI)
    right_keys = pack_mixed_radix(right[2], COARSENING_MODULI)
    selected = min(
        set(int(value) for value in left_keys.ravel())
        & set(int(value) for value in right_keys.ravel())
    )
    spill = HistogramSpill(tmp_path / "spill")
    left_groups = _selected_supports(left[2], [selected])[selected]
    right_groups = _selected_supports(right[2], [selected])[selected]
    _side_correction(
        side="left",
        table=left[2],
        transport=left[1],
        selected_key=selected,
        groups=left_groups,
        side_sign=1,
        spill=spill,
        watchdog=_Watchdog(),  # type: ignore[arg-type]
    )
    _side_correction(
        side="right",
        table=right[2],
        transport=right[1],
        selected_key=selected,
        groups=right_groups,
        side_sign=-1,
        spill=spill,
        watchdog=_Watchdog(),  # type: ignore[arg-type]
    )
    assert left_groups and right_groups
    reduction = reduce_histogram_spill(
        spill,
        tmp_path / "delta.bin",
        leaf_bytes=2 * HISTOGRAM_RECORD_DTYPE.itemsize,
    )
    assert reduction.nonzero_bins == 0
    assert reduction.output_path is None


def test_production_external_resource_bounds_are_below_gates() -> None:
    contract = _contract()
    assert max(contract["external_disk_upper_bytes"].values()) < MIN_FREE_BYTES
    assert (
        max(contract["external_leaf_numeric_memory_upper"].values())
        + 128 * 1024**2
        < RSS_CAP_BYTES
    )
