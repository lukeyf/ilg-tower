from __future__ import annotations

from pathlib import Path

import numpy as np

from ilg_tower.external_kappa_screen import (
    HISTOGRAM_RECORD_DTYPE,
    HistogramSpill,
    compare_count_spills,
    reduce_histogram_spill,
    spill_row_counts,
)


def _identity_keys(row: np.ndarray) -> np.ndarray:
    return np.asarray(row, dtype="<u8")


def test_external_counts_force_recursion_and_select_symmetrically(tmp_path: Path) -> None:
    left_rows = np.asarray(
        [
            [1, 1, 2, 3, 3, 3, 258, 514],
            [1, 2, 2, 4, 4, 5, 258, 770],
            [1, 1, 2, 4, 6, 6, 514, 770],
        ],
        dtype="<u8",
    )
    # Same complete weighted histogram, but different representative support
    # geometry.  Rows 0 and 1 have equal weight, permitting a row swap.
    right_rows = left_rows[[1, 0, 2]]
    weights = np.asarray([2, 2, 5], dtype="<u8")
    left = spill_row_counts(
        left_rows,
        weights,
        tmp_path / "left",
        key_encoder=_identity_keys,
    )
    right = spill_row_counts(
        right_rows,
        weights,
        tmp_path / "right",
        key_encoder=_identity_keys,
    )
    # Forty-eight bytes admits only two raw count records and forces recursive
    # byte partitioning for the deliberately colliding low-byte keys.
    result = compare_count_spills(
        left,
        right,
        tmp_path / "reduce",
        rare_count=4,
        leaf_bytes=48,
    )
    assert result.mismatch is None
    assert result.distinct_keys == len(np.unique(left_rows))
    assert result.representative_mass_left == left_rows.size
    assert result.representative_mass_right == right_rows.size
    assert result.weighted_mass_left == result.weighted_mass_right == 72
    assert len(result.rare_records) == 4
    assert {record["key"] for record in result.rare_records}.issubset(set(left_rows.ravel()))
    assert sum(count for _, count in result.support_distribution_left) == result.distinct_keys
    assert sum(count for _, count in result.support_distribution_right) == result.distinct_keys


def test_external_counts_detect_weighted_palette_mismatch(tmp_path: Path) -> None:
    left_rows = np.asarray([[1, 2], [1, 3]], dtype="<u8")
    right_rows = np.asarray([[1, 2], [2, 3]], dtype="<u8")
    weights = np.asarray([1, 3], dtype="<u8")
    left = spill_row_counts(left_rows, weights, tmp_path / "left", key_encoder=_identity_keys)
    right = spill_row_counts(right_rows, weights, tmp_path / "right", key_encoder=_identity_keys)
    result = compare_count_spills(
        left,
        right,
        tmp_path / "reduce",
        rare_count=1,
        leaf_bytes=48,
    )
    assert result.mismatch is not None
    assert result.mismatch["kind"] in {"palette", "weighted_mass"}


def test_external_signed_histogram_reduces_exactly_with_recursion(
    tmp_path: Path,
) -> None:
    spill = HistogramSpill(tmp_path / "spill")
    old = np.asarray([1, 1, 1, 2, 2, 258, 514, 770], dtype="<u8")
    feature = np.asarray([5, 5, 6, 7, 7, 9, 9, 9], dtype="<u8")
    spill.append(old, feature, 3)
    spill.append(old[:5], feature[:5], -3)
    spill.append(np.asarray([1, 258], dtype="<u8"), np.asarray([6, 9], dtype="<u8"), -3)
    output = tmp_path / "delta.bin"
    reduction = reduce_histogram_spill(
        spill,
        output,
        leaf_bytes=2 * HISTOGRAM_RECORD_DTYPE.itemsize,
    )
    assert reduction.input_records == 15
    assert reduction.nonzero_bins == 3
    records = np.fromfile(output, dtype=HISTOGRAM_RECORD_DTYPE)
    observed = {
        (int(record["old"]), int(record["feature"])): int(record["delta"]) for record in records
    }
    assert observed == {(1, 6): -3, (514, 9): 3, (770, 9): 3}
    assert reduction.output_sha256 is not None


def test_external_signed_histogram_deletes_zero_delta(tmp_path: Path) -> None:
    spill = HistogramSpill(tmp_path / "spill")
    old = np.arange(20, dtype="<u8")
    feature = old[::-1].copy()
    spill.append(old, feature, 11)
    spill.append(old, feature, -11)
    output = tmp_path / "delta.bin"
    reduction = reduce_histogram_spill(spill, output, leaf_bytes=72)
    assert reduction.nonzero_bins == 0
    assert reduction.output_path is None
    assert not output.exists()
