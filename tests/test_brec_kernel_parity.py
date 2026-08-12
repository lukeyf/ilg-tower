from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from experiments._provenance import canonical_sha256, content_sha256
from experiments.brec.audit_kernel_parity import (
    SCHEDULES,
    load_config,
    run_parity_audit,
    validate_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_DIGEST = "a" * 64


@dataclass(frozen=True)
class _TinyGraph:
    order: int
    edge_rows: tuple[tuple[int, int], ...]

    def nodes(self) -> tuple[int, ...]:
        return tuple(range(self.order))

    def edges(self) -> tuple[tuple[int, int], ...]:
        return self.edge_rows


class _TinyDataset:
    def __init__(self, rows: dict[tuple[int, int], _TinyGraph]) -> None:
        self.rows = rows

    def __getitem__(self, key: tuple[int, int]) -> _TinyGraph:
        return self.rows[key]


def _config(*, indices: list[int] | None = None) -> dict[str, object]:
    chosen = [0, 1] if indices is None else indices
    return {
        "schema_version": 1,
        "experiment_id": "tiny-kernel-parity",
        "brec_path": "tiny.npy",
        "brec_sha256": FAKE_DIGEST,
        "indices": chosen,
        "depths": [0, 1, 2],
        "max_rounds": 3,
        "max_carrier_vertices": 64,
        "max_line_edges": 4096,
        "max_pair_states": 8192,
        "max_forced_count_colors": 128,
        "max_count_workspace_bytes": 32 * 1024 * 1024,
        "max_signature_bytes": 32 * 1024 * 1024,
        "row_chunk_size": 2,
        "accumulator": "auto",
        "minimum_fully_passed_pairs": len(chosen),
        "output": "unused.json",
    }


def _dataset() -> _TinyDataset:
    path = _TinyGraph(4, ((0, 1), (1, 2), (2, 3)))
    cycle = _TinyGraph(4, ((0, 1), (1, 2), (2, 3), (0, 3)))
    return _TinyDataset(
        {
            (0, 0): path,
            (0, 1): path,
            (1, 0): cycle,
            (1, 1): cycle,
        }
    )


def _fake_source() -> dict[str, object]:
    files = {"fake.py": "b" * 64}
    return {"files": files, "sha256": canonical_sha256(files)}


def test_injected_tiny_dataset_records_roundwise_parity_and_atomic_provenance(
    tmp_path: Path,
) -> None:
    output = tmp_path / "nested" / "parity.json"
    payload = run_parity_audit(
        _config(),
        _dataset(),
        artifact_sha256=FAKE_DIGEST,
        output=output,
        source=_fake_source(),
        config_path="tiny.toml",
    )

    assert payload["summary"]["fully_passed_pairs"] == 2
    assert payload["summary"]["minimum_attained"] is True
    assert payload["summary"]["parity_passed"] is True
    assert payload["artifact"]["observed_sha256"] == FAKE_DIGEST
    assert payload["source_sha256"] == _fake_source()["sha256"]
    assert payload["config_sha256"] == canonical_sha256(validate_config(_config()))

    for pair in payload["records"]:
        assert pair["status"] == "passed"
        assert [row["depth"] for row in pair["depths"]] == [0, 1, 2]
        for depth in pair["depths"]:
            assert depth["status"] == "passed"
            assert set(depth["color_trajectories"]) == set(SCHEDULES)
            assert len({tuple(row) for row in depth["color_trajectories"].values()}) == 1
            assert len({tuple(row) for row in depth["partition_digests"].values()}) == 1
            if depth["rounds_checked"]:
                first = depth["rounds"][1]["routes"]
                assert first["forced_count"]["backend"] == "count"
                assert first["forced_multiset"]["backend"] == "multiset"
                assert first["alternating_count_first"]["backend"] == "count"
                assert first["alternating_multiset_first"]["backend"] == "multiset"

    saved = __import__("json").loads(output.read_text(encoding="utf-8"))
    assert saved["content_sha256"] == content_sha256(saved)
    assert saved["artifact"]["observed_sha256"] == FAKE_DIGEST


def test_forced_count_infeasibility_is_skipped_without_backend_substitution(
    tmp_path: Path,
) -> None:
    config = _config(indices=[0])
    config["max_forced_count_colors"] = 2
    config["minimum_fully_passed_pairs"] = 0
    payload = run_parity_audit(
        config,
        _dataset(),
        artifact_sha256=FAKE_DIGEST,
        output=tmp_path / "skipped.json",
        source=_fake_source(),
    )

    assert payload["summary"]["failed_pairs"] == 0
    assert payload["summary"]["fully_passed_pairs"] == 0
    assert payload["summary"]["depth_status_counts"] == {"passed": 1, "skipped": 2}
    skipped = [depth for depth in payload["records"][0]["depths"] if depth["status"] == "skipped"]
    assert all("incoming color count 3" in depth["reason"] for depth in skipped)


def test_digest_mismatch_is_rejected_before_dataset_access(tmp_path: Path) -> None:
    class _NoAccess:
        def __getitem__(self, key: tuple[int, int]) -> object:
            raise AssertionError(f"dataset was accessed at {key}")

    with pytest.raises(ValueError, match="artifact digest mismatch"):
        run_parity_audit(
            _config(indices=[0]),
            _NoAccess(),
            artifact_sha256="c" * 64,
            output=tmp_path / "never.json",
            source=_fake_source(),
        )
    assert not (tmp_path / "never.json").exists()


def test_default_config_selects_at_least_twenty_cases_at_all_required_depths() -> None:
    config = load_config(REPO_ROOT / "configs/brec_kernel_parity.toml")
    assert len(config["indices"]) >= 20
    assert config["minimum_fully_passed_pairs"] >= 20
    assert config["depths"] == [0, 1, 2]


def test_config_is_strict_about_depths_and_minimum() -> None:
    invalid_depths = _config()
    invalid_depths["depths"] = [0, 1]
    with pytest.raises(ValueError, match=r"exactly \[0, 1, 2\]"):
        validate_config(invalid_depths)

    invalid_minimum = _config(indices=[0])
    invalid_minimum["minimum_fully_passed_pairs"] = 2
    with pytest.raises(ValueError, match="cannot exceed"):
        validate_config(invalid_minimum)
