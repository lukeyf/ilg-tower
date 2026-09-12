from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments._provenance import canonical_sha256
from experiments.brec import evaluate_pair354_contracted_third_round as runner
from ilg_tower.line_pair_third_screen import (
    contracted_third_screen_from_orbit_blocks,
)


def _write_blocks(path: Path, blocks: np.ndarray) -> None:
    output = np.memmap(path, mode="w+", dtype="<u4", shape=blocks.shape, order="C")
    output[...] = blocks
    output.flush()
    del output


def _small_evidence(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20_260_825)
    blocks = np.empty((3, 3, len(runner.MODULI), len(runner.MOMENT_ORDERS)), dtype="<u4")
    for channel, modulus in enumerate(runner.MODULI):
        blocks[:, :, channel, :] = rng.integers(
            0,
            modulus,
            size=(3, 3, len(runner.MOMENT_ORDERS)),
            dtype=np.uint32,
        )
    weights = np.asarray([2, 1, 3], dtype=np.uint64)
    path = tmp_path / f"small{runner.EVIDENCE_SUFFIX}"
    _write_blocks(path, blocks)
    return path, blocks, weights


def test_independent_physical_reducer_matches_public_reference(tmp_path: Path) -> None:
    path, blocks, weights = _small_evidence(tmp_path)
    before = path.read_bytes()
    observed = runner._independent_physical_reduction(
        path,
        orbit_weights=weights,
        line_vertices=6,
        point_orbits=3,
    )
    expected = contracted_third_screen_from_orbit_blocks(
        blocks,
        orbit_weights=weights,
        line_vertices=6,
    )
    assert observed == expected.values
    assert path.read_bytes() == before


def test_independent_reducer_fails_closed_on_size_weight_and_residue(tmp_path: Path) -> None:
    path, blocks, weights = _small_evidence(tmp_path)
    with pytest.raises(runner.Pair354ContractedThirdError, match="missing"):
        runner._independent_physical_reduction(
            path.with_name("missing"),
            orbit_weights=weights,
            line_vertices=6,
            point_orbits=3,
        )
    with pytest.raises(runner.Pair354ContractedThirdError, match="sum"):
        runner._independent_physical_reduction(
            path,
            orbit_weights=[2, 1, 2],
            line_vertices=6,
            point_orbits=3,
        )
    blocks[0, 0, 1, 0] = runner.MODULI[1]
    _write_blocks(path, blocks)
    with pytest.raises(runner.Pair354ContractedThirdError, match="unreduced"):
        runner._independent_physical_reduction(
            path,
            orbit_weights=weights,
            line_vertices=6,
            point_orbits=3,
        )


def test_logical_digest_binds_shape_and_native_input(tmp_path: Path) -> None:
    path, _, _ = _small_evidence(tmp_path)
    first = runner._logical_evidence_sha256(
        path,
        line_vertices=6,
        point_orbits=3,
        endpoint_sha256="12" * 32,
        orbit_sha256="34" * 32,
    )
    second = runner._logical_evidence_sha256(
        path,
        line_vertices=6,
        point_orbits=3,
        endpoint_sha256="56" * 32,
        orbit_sha256="34" * 32,
    )
    assert first != second
    with pytest.raises(runner.Pair354ContractedThirdError, match="size"):
        runner._logical_evidence_sha256(
            path,
            line_vertices=6,
            point_orbits=4,
            endpoint_sha256="12" * 32,
            orbit_sha256="34" * 32,
        )


def test_content_addressed_evidence_is_reopened_and_tampering_is_rejected(
    tmp_path: Path,
) -> None:
    temporary, _, weights = _small_evidence(tmp_path)
    logical = runner._logical_evidence_sha256(
        temporary,
        line_vertices=6,
        point_orbits=3,
        endpoint_sha256="12" * 32,
        orbit_sha256="34" * 32,
    )
    evidence_dir = tmp_path / "evidence"
    receipt = runner._promote_evidence(
        temporary,
        evidence_dir=evidence_dir,
        logical_sha256=logical,
        point_orbits=3,
    )
    reduced = runner._validate_evidence_receipt(
        receipt,
        evidence_dir=evidence_dir,
        orbit_weights=weights,
        line_vertices=6,
        point_orbits=3,
        endpoint_sha256="12" * 32,
        orbit_sha256="34" * 32,
    )
    assert len(reduced) == len(runner.MODULI)

    promoted = Path(receipt["path"])
    with promoted.open("r+b") as handle:
        original = handle.read(1)
        handle.seek(0)
        handle.write(bytes([original[0] ^ 1]))
    with pytest.raises(runner.Pair354ContractedThirdError, match="digest"):
        runner._validate_evidence_receipt(
            receipt,
            evidence_dir=evidence_dir,
            orbit_weights=weights,
            line_vertices=6,
            point_orbits=3,
            endpoint_sha256="12" * 32,
            orbit_sha256="34" * 32,
        )


def _side(*, sketch: list[int], value: int) -> dict[str, object]:
    values = [
        [[value for _ in runner.MOMENT_ORDERS] for _ in runner.MOMENT_ORDERS] for _ in runner.MODULI
    ]
    return {
        "joint_histogram_sketch": sketch,
        "contracted": {"values": values, "sha256": canonical_sha256(values)},
    }


def test_comparison_is_one_way_and_equality_remains_inconclusive() -> None:
    equal = {
        "left": _side(sketch=[1, 2, 3], value=7),
        "right": _side(sketch=[1, 2, 3], value=7),
    }
    comparison = runner._comparison(equal, mode="evaluate")
    assert comparison["separated"] is False
    assert comparison["conclusion"] == "equal-public-third-screens-inconclusive"
    assert comparison["equality_is_inconclusive"] is True
    assert "inconclusive" in runner._exactness_record()["equality"]

    contraction = dict(equal)
    contraction["right"] = _side(sketch=[1, 2, 3], value=8)
    assert runner._comparison(contraction, mode="evaluate")["conclusion"] == (
        "contracted-third-round-distinguished"
    )
    sketch = dict(equal)
    sketch["right"] = _side(sketch=[1, 2, 4], value=8)
    assert runner._comparison(sketch, mode="evaluate")["conclusion"] == (
        "joint-second-fingerprint-histogram-sketch-distinguished"
    )


def test_side_schedule_is_stable_and_never_overlaps() -> None:
    active: list[str] = []
    events: list[tuple[str, str]] = []

    def worker(side: str) -> str:
        assert not active
        active.append(side)
        events.append(("start", side))
        events.append(("finish", side))
        assert active.pop() == side
        return side.upper()

    assert runner._strictly_sequential_sides(worker) == {"left": "LEFT", "right": "RIGHT"}
    assert events == [
        ("start", "left"),
        ("finish", "left"),
        ("start", "right"),
        ("finish", "right"),
    ]
