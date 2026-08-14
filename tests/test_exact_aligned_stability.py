from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import experiments.brec.audit_exact_aligned_stability as aligned


class _NoopWatchdog:
    def update(self, stage: str, next_color: int = 0) -> None:
        del stage, next_color

    def check(self) -> None:
        return


def _stable_trace(*, ordered_pairs: int = 60) -> list[dict[str, object]]:
    histogram = {
        "nonzero_colors": 3,
        "ordered_pairs": ordered_pairs,
        "sha256": "a" * 64,
    }
    return [
        {
            "refinements_applied": 1,
            "input_colors": 3,
            "output_colors": 3,
            "candidate_stable": True,
            "fingerprint_singletons": 0,
            "left_histogram": histogram,
            "right_histogram": histogram,
            "seconds": 1.0,
        }
    ]


def test_exact_message_sort_ignores_replacement_order() -> None:
    colors = np.asarray([2, 0, 1], dtype=np.uint32)
    left_first = np.asarray([[0, 1, 2, 0]], dtype=np.uint32)
    left_second = np.asarray([[1, 2, 0, 2]], dtype=np.uint32)
    right_first = left_first[:, [2, 0, 3, 1]]
    right_second = left_second[:, [2, 0, 3, 1]]

    left = aligned._encode_and_sort_message_rows(left_first, left_second, colors, 3)
    right = aligned._encode_and_sort_message_rows(right_first, right_second, colors, 3)

    np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(left, np.sort(3 * colors[left_first] + colors[left_second]))


def test_exact_message_sort_detects_a_literal_difference() -> None:
    colors = np.asarray([0, 1, 2], dtype=np.uint32)
    first = np.asarray([[0, 1, 2]], dtype=np.uint32)
    second = np.asarray([[1, 2, 0]], dtype=np.uint32)
    changed = second.copy()
    changed[0, 1] = 1

    left = aligned._encode_and_sort_message_rows(first, second, colors, 3)
    right = aligned._encode_and_sort_message_rows(first, changed, colors, 3)

    assert not np.array_equal(left, right)


def test_signature_stream_digest_is_batch_independent() -> None:
    rows = np.arange(5 * 7, dtype=np.uint64).reshape(5, 7)
    whole = aligned._signature_stream_hasher(5, 7)
    aligned._update_signature_stream(whole, rows)
    chunked = aligned._signature_stream_hasher(5, 7)
    aligned._update_signature_stream(chunked, rows[:2])
    aligned._update_signature_stream(chunked, rows[2:4])
    aligned._update_signature_stream(chunked, rows[4:])

    assert whole.hexdigest() == chunked.hexdigest()


def test_alignment_uses_the_shared_color_namespace() -> None:
    left_colors = np.asarray([2, 0, 1], dtype=np.uint32)
    right_colors = np.asarray([1, 2, 0], dtype=np.uint32)
    left_weights = np.asarray([30, 10, 20], dtype=np.int64)
    right_weights = np.asarray([20, 30, 10], dtype=np.int64)
    left_atomic = np.asarray([2, 0, 1], dtype=np.uint32)
    right_atomic = np.asarray([1, 2, 0], dtype=np.uint32)

    inverse_left, inverse_right = aligned._aligned_inverses(
        left_colors,
        right_colors,
        left_weights,
        right_weights,
        left_atomic,
        right_atomic,
        3,
    )

    np.testing.assert_array_equal(inverse_left, [1, 2, 0])
    np.testing.assert_array_equal(inverse_right, [2, 0, 1])


def test_alignment_rejects_an_unbalanced_orbital() -> None:
    colors = np.arange(3, dtype=np.uint32)
    with pytest.raises(aligned.AlignedStabilityError, match="weights differ"):
        aligned._aligned_inverses(
            colors,
            colors,
            np.asarray([1, 2, 3]),
            np.asarray([1, 2, 4]),
            np.asarray([0, 1, 2]),
            np.asarray([0, 1, 2]),
            3,
        )


def test_alignment_rejects_an_atomic_color_mismatch() -> None:
    colors = np.arange(3, dtype=np.uint32)
    with pytest.raises(aligned.AlignedStabilityError, match="atomic colors differ"):
        aligned._aligned_inverses(
            colors,
            colors,
            np.asarray([1, 2, 3]),
            np.asarray([1, 2, 3]),
            np.asarray([0, 1, 2]),
            np.asarray([0, 2, 2]),
            3,
        )


def test_color_checkpoint_is_atomic_and_content_valid(tmp_path: Path) -> None:
    left = np.asarray([2, 0, 1], dtype=np.uint32)
    right = np.asarray([1, 2, 0], dtype=np.uint32)
    record = aligned._write_color_checkpoint(
        tmp_path,
        left=left,
        right=right,
        color_count=3,
        refinements=1,
        candidate_stable=True,
        trace=_stable_trace(),
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
    )

    record_path = tmp_path / "colors_round_001.json"
    observed_left, observed_right, observed_record = aligned._load_color_checkpoint(
        record_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
    )

    np.testing.assert_array_equal(observed_left, left)
    np.testing.assert_array_equal(observed_right, right)
    assert observed_record["content_sha256"] == record["content_sha256"]
    assert not list(tmp_path.glob("*.tmp"))


def test_color_checkpoint_refuses_array_tampering(tmp_path: Path) -> None:
    aligned._write_color_checkpoint(
        tmp_path,
        left=np.asarray([0, 1], dtype=np.uint32),
        right=np.asarray([0, 1], dtype=np.uint32),
        color_count=2,
        refinements=1,
        candidate_stable=False,
        trace=[],
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
    )
    array_path = tmp_path / "colors_round_001.npz"
    array_path.write_bytes(array_path.read_bytes() + b"tamper")

    with pytest.raises(aligned.CheckpointError, match="file digest"):
        aligned._load_color_checkpoint(
            tmp_path / "colors_round_001.json",
            config_sha256="config",
            source_sha256="source",
            plan_coordinate_sha256="plan",
        )


def test_color_checkpoint_refuses_a_different_plan_coordinate_map(
    tmp_path: Path,
) -> None:
    aligned._write_color_checkpoint(
        tmp_path,
        left=np.asarray([0, 1], dtype=np.uint32),
        right=np.asarray([0, 1], dtype=np.uint32),
        color_count=2,
        refinements=1,
        candidate_stable=True,
        trace=[],
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="first-plan",
    )

    with pytest.raises(aligned.CheckpointError, match="provenance"):
        aligned._load_color_checkpoint(
            tmp_path / "colors_round_001.json",
            config_sha256="config",
            source_sha256="source",
            plan_coordinate_sha256="different-plan",
        )


def test_progress_resume_binds_plan_and_color_checkpoint(tmp_path: Path) -> None:
    chain = bytes(range(32))
    aligned._write_progress(
        tmp_path,
        next_color=7,
        chain=chain,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        colors_record_sha256="colors",
        elapsed_seconds=1.5,
    )

    assert aligned._load_progress(
        tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        colors_record_sha256="colors",
        color_count=9,
    ) == (7, chain)
    with pytest.raises(aligned.CheckpointError, match="stale"):
        aligned._load_progress(
            tmp_path,
            config_sha256="config",
            source_sha256="source",
            plan_coordinate_sha256="different-plan",
            colors_record_sha256="colors",
            color_count=9,
        )


def test_color_checkpoint_refuses_rehashed_non_uint32_arrays(tmp_path: Path) -> None:
    record = aligned._write_color_checkpoint(
        tmp_path,
        left=np.asarray([0, 1, 2], dtype=np.uint32),
        right=np.asarray([0, 1, 2], dtype=np.uint32),
        color_count=3,
        refinements=1,
        candidate_stable=True,
        trace=_stable_trace(),
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
    )
    array_path = tmp_path / "colors_round_001.npz"
    aligned._atomic_write_npz(
        array_path,
        left=np.asarray([0, 1, 2], dtype=np.int64),
        right=np.asarray([0, 1, 2], dtype=np.int64),
    )
    record["npz_sha256"] = aligned.file_sha256(array_path)
    record["left_sha256"] = aligned._array_sha256(np.asarray([0, 1, 2], dtype=np.int64))
    record["right_sha256"] = record["left_sha256"]
    aligned.atomic_write_json(tmp_path / "colors_round_001.json", record)

    with pytest.raises(aligned.CheckpointError, match="dtype or rank"):
        aligned._load_color_checkpoint(
            tmp_path / "colors_round_001.json",
            config_sha256="config",
            source_sha256="source",
            plan_coordinate_sha256="plan",
        )


def test_color_checkpoint_refuses_huge_color_count_before_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    aligned._write_color_checkpoint(
        tmp_path,
        left=np.asarray([0, 1, 2], dtype=np.uint32),
        right=np.asarray([0, 1, 2], dtype=np.uint32),
        color_count=1 << 32,
        refinements=1,
        candidate_stable=True,
        trace=_stable_trace(),
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
    )

    def forbidden_arange(*args: object, **kwargs: object) -> np.ndarray:
        del args, kwargs
        raise AssertionError("namespace allocation must not be attempted")

    monkeypatch.setattr(aligned.np, "arange", forbidden_arange)
    with pytest.raises(aligned.CheckpointError, match="color range"):
        aligned._load_color_checkpoint(
            tmp_path / "colors_round_001.json",
            config_sha256="config",
            source_sha256="source",
            plan_coordinate_sha256="plan",
        )


def _synthetic_model(colors: np.ndarray) -> SimpleNamespace:
    by_color_weight = np.asarray([10, 20, 30], dtype=np.int64)
    by_color_atomic = np.asarray([0, 1, 2], dtype=np.uint32)
    weights = np.empty(3, dtype=np.int64)
    atomic = np.empty(3, dtype=np.uint32)
    weights[np.arange(3)] = by_color_weight[colors]
    atomic[np.arange(3)] = by_color_atomic[colors]
    return SimpleNamespace(
        plan=SimpleNamespace(orbital_weights=weights),
        atomic_colors=atomic,
        carrier_order=3,
    )


def test_replay_sha_drift_makes_stale_progress_restart_from_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    colors = np.asarray([0, 1, 2], dtype=np.uint32)
    models = (_synthetic_model(colors), _synthetic_model(colors))
    checkpoint_dir = tmp_path / "checkpoints"

    def fake_fingerprints(
        model: SimpleNamespace, current: np.ndarray, *, batch_size: int
    ) -> np.ndarray:
        del model, batch_size
        return current[:, np.newaxis].astype(np.uint64)

    monkeypatch.setattr(aligned, "_fingerprints", fake_fingerprints)
    first_times = iter((0.0, 1.0))
    monkeypatch.setattr(aligned.time, "perf_counter", lambda: next(first_times))
    first = aligned._replay_candidate(
        models,
        checkpoint_dir=checkpoint_dir,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=2,
        max_rounds=2,
        resume=False,
        watchdog=_NoopWatchdog(),
    )
    aligned._write_progress(
        checkpoint_dir,
        next_color=3,
        chain=b"x" * 32,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        colors_record_sha256=first[3]["content_sha256"],
        elapsed_seconds=1.0,
    )

    second_times = iter((10.0, 12.0))
    monkeypatch.setattr(aligned.time, "perf_counter", lambda: next(second_times))
    second = aligned._replay_candidate(
        models,
        checkpoint_dir=checkpoint_dir,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=2,
        max_rounds=2,
        resume=True,
        watchdog=_NoopWatchdog(),
    )
    assert first[3]["content_sha256"] != second[3]["content_sha256"]

    calls: list[np.ndarray] = []

    def fake_sorted(
        model: SimpleNamespace,
        current: np.ndarray,
        orbital_indices: np.ndarray,
        color_count: int,
    ) -> np.ndarray:
        del model, current, color_count
        calls.append(orbital_indices.copy())
        return np.zeros((len(orbital_indices), 3), dtype=np.uint64)

    monkeypatch.setattr(aligned, "_sorted_rows", fake_sorted)
    verification_times = iter(float(value) for value in range(20, 40))
    monkeypatch.setattr(aligned.time, "perf_counter", lambda: next(verification_times))
    result = aligned._verify_aligned_stability(
        models,
        (second[0], second[1]),
        color_count=second[2],
        colors_record=second[3],
        checkpoint_dir=checkpoint_dir,
        output_dir=tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=2,
        checkpoint_interval=1,
        resume=True,
        watchdog=_NoopWatchdog(),
    )

    assert result["status"] == "exact_nonseparation"
    np.testing.assert_array_equal(np.concatenate(calls[::2]), np.arange(3))
    np.testing.assert_array_equal(np.concatenate(calls[1::2]), np.arange(3))


def test_resumed_stable_checkpoint_is_replayed_from_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atomic = np.asarray([0, 1, 2], dtype=np.uint32)
    models = (_synthetic_model(atomic), _synthetic_model(atomic))
    forged = np.asarray([0, 2, 1], dtype=np.uint32)
    aligned._write_color_checkpoint(
        tmp_path,
        left=forged,
        right=forged,
        color_count=3,
        refinements=1,
        candidate_stable=True,
        trace=_stable_trace(),
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
    )

    def fake_fingerprints(
        model: SimpleNamespace, colors: np.ndarray, *, batch_size: int
    ) -> np.ndarray:
        del model, batch_size
        return colors[:, np.newaxis].astype(np.uint64)

    monkeypatch.setattr(aligned, "_fingerprints", fake_fingerprints)
    with pytest.raises(aligned.CheckpointError, match="deterministic atomic replay"):
        aligned._replay_candidate(
            models,
            checkpoint_dir=tmp_path,
            config_sha256="config",
            source_sha256="source",
            plan_coordinate_sha256="plan",
            batch_size=2,
            max_rounds=2,
            resume=True,
            watchdog=_NoopWatchdog(),
        )


def test_synthetic_aligned_verifier_certifies_literal_equality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    left_colors = np.asarray([2, 0, 1], dtype=np.uint32)
    right_colors = np.asarray([1, 2, 0], dtype=np.uint32)
    models = (_synthetic_model(left_colors), _synthetic_model(right_colors))

    def fake_sorted(
        model: SimpleNamespace,
        colors: np.ndarray,
        orbital_indices: np.ndarray,
        color_count: int,
    ) -> np.ndarray:
        del model, color_count
        shared = colors[orbital_indices].astype(np.uint64)
        return np.stack((shared, shared + 4, shared + 9), axis=1)

    monkeypatch.setattr(aligned, "_sorted_rows", fake_sorted)
    result = aligned._verify_aligned_stability(
        models,
        (left_colors, right_colors),
        color_count=3,
        colors_record={"content_sha256": "colors"},
        checkpoint_dir=tmp_path / "checkpoints",
        output_dir=tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=2,
        checkpoint_interval=1,
        resume=False,
        watchdog=_NoopWatchdog(),
    )

    assert result["status"] == "exact_nonseparation"
    assert result["stable"] is True
    progress = json.loads((tmp_path / "checkpoints" / "exact_progress.json").read_text())
    assert progress["next_color"] == 3


def test_parallel_replay_runs_both_graph_sides_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    colors = np.asarray([0, 1, 2], dtype=np.uint32)
    models = (_synthetic_model(colors), _synthetic_model(colors))
    barrier = threading.Barrier(2)
    thread_ids: set[int] = set()
    lock = threading.Lock()

    def fake_fingerprints(
        model: SimpleNamespace, current: np.ndarray, *, batch_size: int
    ) -> np.ndarray:
        del model, batch_size
        with lock:
            thread_ids.add(threading.get_ident())
        barrier.wait(timeout=2)
        return current[:, np.newaxis].astype(np.uint64)

    monkeypatch.setattr(aligned, "_fingerprints", fake_fingerprints)
    result = aligned._replay_candidate(
        models,
        checkpoint_dir=tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=3,
        max_rounds=2,
        resume=False,
        watchdog=_NoopWatchdog(),
        side_workers=2,
    )
    assert result[2] == 3
    assert len(thread_ids) == 2


def test_parallel_exact_rows_preserve_literal_canonical_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    colors = np.asarray([0, 1, 2], dtype=np.uint32)
    models = (_synthetic_model(colors), _synthetic_model(colors))
    barrier = threading.Barrier(2)
    thread_ids: set[int] = set()
    lock = threading.Lock()

    def fake_sorted(
        model: SimpleNamespace,
        current: np.ndarray,
        orbital_indices: np.ndarray,
        color_count: int,
    ) -> np.ndarray:
        del model, color_count
        with lock:
            thread_ids.add(threading.get_ident())
        barrier.wait(timeout=2)
        shared = current[orbital_indices].astype(np.uint64)
        return np.stack((shared, shared + 4, shared + 9), axis=1)

    monkeypatch.setattr(aligned, "_sorted_rows", fake_sorted)
    result = aligned._verify_aligned_stability(
        models,
        (colors, colors),
        color_count=3,
        colors_record={"content_sha256": "colors"},
        checkpoint_dir=tmp_path / "checkpoints",
        output_dir=tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=3,
        checkpoint_interval=3,
        resume=False,
        watchdog=_NoopWatchdog(),
        side_workers=2,
    )
    assert result["status"] == "exact_nonseparation"
    assert len(thread_ids) == 2


def test_exact_row_pipeline_runs_two_batches_without_reordering_colors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    colors = np.asarray([0, 1, 2], dtype=np.uint32)
    models = (_synthetic_model(colors), _synthetic_model(colors))
    first_group = threading.Barrier(4)
    thread_ids: set[int] = set()
    calls = 0
    lock = threading.Lock()

    def fake_sorted(
        model: SimpleNamespace,
        current: np.ndarray,
        orbital_indices: np.ndarray,
        color_count: int,
    ) -> np.ndarray:
        nonlocal calls
        del model, color_count
        with lock:
            calls += 1
            ordinal = calls
            thread_ids.add(threading.get_ident())
        if ordinal <= 4:
            first_group.wait(timeout=2)
        shared = current[orbital_indices].astype(np.uint64)
        return np.stack((shared, shared + 4, shared + 9), axis=1)

    monkeypatch.setattr(aligned, "_sorted_rows", fake_sorted)
    result = aligned._verify_aligned_stability(
        models,
        (colors, colors),
        color_count=3,
        colors_record={"content_sha256": "colors"},
        checkpoint_dir=tmp_path / "checkpoints",
        output_dir=tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=1,
        checkpoint_interval=1,
        resume=False,
        watchdog=_NoopWatchdog(),
        side_workers=2,
        batches_in_flight=2,
    )
    assert result["status"] == "exact_nonseparation"
    assert len(thread_ids) == 4


def test_parallel_preflight_charges_both_side_workspaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aligned,
        "_stream_preflight",
        lambda plans, batch_size, signature_cap_bytes: {
            "estimated_working_set_bytes": 1_000,
            "batch_workspace_bytes": 2_000,
        },
    )
    plans = (
        SimpleNamespace(carrier_order=10),
        SimpleNamespace(carrier_order=10),
    )
    serial = aligned._preflight_gate(plans, batch_size=4, rss_cap_bytes=800_000_000, side_workers=1)
    parallel = aligned._preflight_gate(
        plans,
        batch_size=4,
        rss_cap_bytes=800_000_000,
        side_workers=2,
        exact_batches_in_flight=2,
    )
    assert serial["parallel_batch_workspace_bytes"] == 0
    assert parallel["parallel_batch_workspace_bytes"] == 2_000
    assert parallel["exact_sort_scratch_bytes"] == 4 * serial["exact_sort_scratch_bytes"]
    assert (
        parallel["estimated_peak_with_headroom_bytes"]
        > serial["estimated_peak_with_headroom_bytes"]
    )


def test_synthetic_aligned_verifier_persists_exact_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    left_colors = np.asarray([0, 1, 2], dtype=np.uint32)
    right_colors = np.asarray([0, 1, 2], dtype=np.uint32)
    models = (_synthetic_model(left_colors), _synthetic_model(right_colors))

    def fake_sorted(
        model: SimpleNamespace,
        colors: np.ndarray,
        orbital_indices: np.ndarray,
        color_count: int,
    ) -> np.ndarray:
        del color_count
        shared = colors[orbital_indices].astype(np.uint64)
        rows = np.stack((shared, shared + 4, shared + 9), axis=1)
        if model is models[1]:
            rows[shared == 1, 2] += 1
        return rows

    monkeypatch.setattr(aligned, "_sorted_rows", fake_sorted)
    result = aligned._verify_aligned_stability(
        models,
        (left_colors, right_colors),
        color_count=3,
        colors_record={"content_sha256": "colors"},
        checkpoint_dir=tmp_path / "checkpoints",
        output_dir=tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=2,
        checkpoint_interval=1,
        resume=False,
        watchdog=_NoopWatchdog(),
    )

    assert result["status"] == "distinguished"
    assert result["first_differing_color"] == 1
    assert (tmp_path / "mismatch_rows.npz").is_file()
    witness = json.loads((tmp_path / "mismatch_rows.json").read_text())
    assert witness["left_code"] != witness["right_code"]


def _completed_result_payload(
    *,
    settings: dict[str, object],
    source: dict[str, object],
) -> dict[str, object]:
    config_sha256 = aligned._config_sha256(settings, str(source["sha256"]))
    plan = {
        "predecessor_vertices": 5,
        "carrier_vertices": 3,
        "automorphism_group_order": 1,
        "carrier_vertex_orbits": 3,
        "ordered_pair_orbitals": 3,
        "ordered_pair_weight_sum": 9,
        "preflight_seconds": 0.1,
    }
    root = {"vertices": 4, "edges": 3, "endpoints_sha256": "b" * 64}
    return {
        "schema": aligned.SCHEMA,
        "dataset_sha256": aligned.BREC_ARTIFACT_SHA256,
        "source": source,
        "source_sha256": source["sha256"],
        "config_sha256": config_sha256,
        "plan_coordinate_sha256": "c" * 64,
        "settings": settings,
        "result": {
            "index": aligned.DEFAULT_INDEX,
            "category": aligned.category_for_index(aligned.DEFAULT_INDEX),
            "subcategory": aligned.subcategory_for_index(aligned.DEFAULT_INDEX),
            "depth": aligned.DEFAULT_DEPTH,
            "plan_coordinate_sha256": "c" * 64,
            "left_root": root,
            "right_root": root,
            "plans": {"left": plan, "right": plan},
            "preflight": {
                "within_cap": True,
                "rss_cap_bytes": settings["rss_cap_bytes"],
                "estimated_peak_with_headroom_bytes": 100,
                "streamed": {"joint_orbitals": 6},
            },
            "candidate_colors": {
                "color_count": 3,
                "refinements": 1,
                "checkpoint_content_sha256": "d" * 64,
                "left_sha256": "e" * 64,
                "right_sha256": "e" * 64,
            },
            "comparison": {
                "status": "exact_nonseparation",
                "distinguished": False,
                "exact_positive_certificate": False,
                "stable": True,
                "colors_compared": 3,
                "signature_chain_sha256": "f" * 64,
            },
            "peak_rss_bytes": 50,
        },
    }


def test_completed_resume_recomputes_config_source_and_terminal_semantics(
    tmp_path: Path,
) -> None:
    settings: dict[str, object] = {
        "index": aligned.DEFAULT_INDEX,
        "depth": aligned.DEFAULT_DEPTH,
        "batch_size": 2,
        "checkpoint_interval": 1,
        "max_replay_rounds": 2,
        "max_tower_edges": 10,
        "rss_cap_bytes": 1_000,
        "fingerprint_parameters": [
            {"prime": prime, "base": base, "moments": list(aligned.FINGERPRINT_MOMENTS)}
            for prime, base in aligned.FINGERPRINT_PARAMETERS
        ],
        "exact_row_encoding": "color(z,y) * color_count + color(x,z)",
        "exact_row_canonicalization": "numpy stable uint64 sort followed by literal equality",
    }
    files = {"source.py": "a" * 64}
    source: dict[str, object] = {
        "files": files,
        "sha256": aligned.canonical_sha256(files),
    }
    payload = _completed_result_payload(settings=settings, source=source)
    path = tmp_path / "pair_000354.json"
    aligned.atomic_write_json(path, payload)
    config_sha256 = aligned._config_sha256(settings, str(source["sha256"]))
    assert aligned._resumable_result(
        path,
        config_sha256=config_sha256,
        settings=settings,
        source=source,
    )

    forged = json.loads(path.read_text())
    forged["result"]["comparison"].update(
        {"distinguished": True, "exact_positive_certificate": True, "stable": False}
    )
    aligned.atomic_write_json(path, forged)
    assert (
        aligned._resumable_result(
            path,
            config_sha256=config_sha256,
            settings=settings,
            source=source,
        )
        is None
    )

    aligned.atomic_write_json(path, payload)
    forged = json.loads(path.read_text())
    forged["settings"]["depth"] = 99
    aligned.atomic_write_json(path, forged)
    assert (
        aligned._resumable_result(
            path,
            config_sha256=config_sha256,
            settings=settings,
            source=source,
        )
        is None
    )


def test_exact_progress_cursor_is_non_authoritative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    colors = np.asarray([0, 1, 2], dtype=np.uint32)
    models = (_synthetic_model(colors), _synthetic_model(colors))
    aligned._write_progress(
        tmp_path / "checkpoints",
        next_color=3,
        chain=b"x" * 32,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        colors_record_sha256="colors",
        elapsed_seconds=1.0,
    )
    calls: list[np.ndarray] = []

    def fake_sorted(
        model: SimpleNamespace,
        current: np.ndarray,
        orbital_indices: np.ndarray,
        color_count: int,
    ) -> np.ndarray:
        del model, current, color_count
        calls.append(orbital_indices.copy())
        return np.zeros((len(orbital_indices), 3), dtype=np.uint64)

    monkeypatch.setattr(aligned, "_sorted_rows", fake_sorted)
    result = aligned._verify_aligned_stability(
        models,
        (colors, colors),
        color_count=3,
        colors_record={"content_sha256": "colors"},
        checkpoint_dir=tmp_path / "checkpoints",
        output_dir=tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=2,
        checkpoint_interval=1,
        resume=True,
        watchdog=_NoopWatchdog(),
    )
    assert result["status"] == "exact_nonseparation"
    assert len(calls) == 4
    np.testing.assert_array_equal(np.concatenate(calls[::2]), np.arange(3))
    np.testing.assert_array_equal(np.concatenate(calls[1::2]), np.arange(3))


def test_malformed_exact_progress_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    colors = np.asarray([0, 1, 2], dtype=np.uint32)
    models = (_synthetic_model(colors), _synthetic_model(colors))
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "exact_progress.json").write_text("not json", encoding="utf-8")

    monkeypatch.setattr(
        aligned,
        "_sorted_rows",
        lambda model, current, orbital_indices, color_count: np.zeros(
            (len(orbital_indices), 3), dtype=np.uint64
        ),
    )
    result = aligned._verify_aligned_stability(
        models,
        (colors, colors),
        color_count=3,
        colors_record={"content_sha256": "colors"},
        checkpoint_dir=checkpoint_dir,
        output_dir=tmp_path,
        config_sha256="config",
        source_sha256="source",
        plan_coordinate_sha256="plan",
        batch_size=2,
        checkpoint_interval=1,
        resume=True,
        watchdog=_NoopWatchdog(),
    )
    assert result["status"] == "exact_nonseparation"


def test_execute_refuses_non_depth_three_before_loading_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit_exact_aligned_stability.py", "--execute", "--depth", "2"],
    )
    with pytest.raises(SystemExit, match="pair354 at depth3"):
        aligned.main()


def test_watchdog_refuses_a_non_strict_cap(tmp_path: Path) -> None:
    with pytest.raises(aligned.ResourceRefusal, match="below"):
        aligned.RSSWatchdog(
            aligned.ABSOLUTE_RSS_CAP_BYTES,
            tmp_path / "emergency.json",
            "config",
        )
