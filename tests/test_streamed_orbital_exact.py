from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

import experiments.brec.audit_streamed_orbital_depth as streamed
from experiments.brec.audit_orbital_depth import preflight_orbital_model
from ilg_tower.graphs import IndexedGraph


@pytest.mark.parametrize("width", [1, 2, streamed.FINGERPRINT_FIELDS])
def test_lexicographic_row_classes_match_numpy_unique(width: int) -> None:
    generator = np.random.default_rng(2022 + width)
    rows = generator.integers(0, 31, size=(503, width), dtype=np.uint64)
    rows[251:] = rows[:252]

    inverse, counts = streamed._lexicographic_row_classes(rows)
    _, expected_inverse, expected_counts = np.unique(
        rows, axis=0, return_inverse=True, return_counts=True
    )

    np.testing.assert_array_equal(inverse, expected_inverse)
    np.testing.assert_array_equal(counts, expected_counts)


def test_lexicographic_row_classes_handles_empty_input() -> None:
    inverse, counts = streamed._lexicographic_row_classes(np.empty((0, 2), dtype=np.uint64))
    assert inverse.dtype == np.int64
    assert counts.dtype == np.int64
    assert len(inverse) == len(counts) == 0


def test_batched_literal_signatures_match_scalar_canonical_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    colors = np.asarray([2, 0, 3, 1], dtype=np.uint32)
    first = np.asarray([[0, 1, 2, 0, 3], [2, 1, 2, 3, 0], [1, 1, 0, 0, 3]], dtype=np.uint32)
    second = np.asarray([[1, 2, 0, 1, 3], [0, 3, 1, 2, 0], [3, 0, 2, 2, 1]], dtype=np.uint32)
    monkeypatch.setattr(
        streamed,
        "_relation_rows",
        lambda model, indices: (first[indices], second[indices]),
    )

    indices = np.asarray([2, 0, 1], dtype=np.int64)
    observed = streamed._literal_signatures_for_indices(
        SimpleNamespace(), colors, indices, color_count=4
    )
    expected = [
        streamed._literal_signature(
            int(colors[index]), colors[first[index]], colors[second[index]], 4
        )
        for index in indices
    ]
    assert observed == expected


def test_two_row_fingerprint_buckets_stream_without_signature_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left = SimpleNamespace(orbital_count=3)
    right = SimpleNamespace(orbital_count=3)
    colors = (
        np.asarray([0, 1, 2], dtype=np.uint32),
        np.asarray([0, 1, 2], dtype=np.uint32),
    )
    left_first = np.asarray([[0, 1, 2, 0], [0, 0, 1, 1], [0, 1, 2, 2]], dtype=np.uint32)
    left_second = np.asarray([[1, 2, 0, 1], [0, 1, 0, 1], [2, 1, 0, 2]], dtype=np.uint32)
    right_first = np.asarray([[2, 0, 0, 1], [0, 0, 1, 2], [2, 2, 1, 0]], dtype=np.uint32)
    right_second = np.asarray([[0, 1, 1, 2], [0, 1, 0, 1], [0, 2, 1, 2]], dtype=np.uint32)

    def relation_rows(model: SimpleNamespace, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if model is left:
            return left_first[indices], left_second[indices]
        return right_first[indices], right_second[indices]

    monkeypatch.setattr(streamed, "_relation_rows", relation_rows)
    fingerprints = (
        np.asarray([[0], [1], [2]], dtype=np.uint64),
        np.asarray([[0], [1], [3]], dtype=np.uint64),
    )

    refined, count, audit = streamed._exact_classes_from_fingerprints(
        (left, right),
        colors,
        fingerprints,
        color_count=3,
        batch_size=2,
        signature_cap_bytes=0,
        side_workers=2,
    )

    assert count == 5
    assert refined[0][0] == refined[1][0]
    assert refined[0][1] != refined[1][1]
    assert refined[0][2] != refined[1][2]
    left_signature = streamed._literal_signature(
        1, colors[0][left_first[1]], colors[0][left_second[1]], 3
    )
    right_signature = streamed._literal_signature(
        1, colors[1][right_first[1]], colors[1][right_second[1]], 3
    )
    assert bool(refined[0][1] < refined[1][1]) is (left_signature < right_signature)
    assert audit["streamed_pair_buckets"] == 2
    assert audit["retained_large_buckets"] == 0
    assert audit["retained_literal_signature_bytes"] == 0


def test_two_row_fast_path_includes_old_color_under_forced_routing_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left = SimpleNamespace(orbital_count=1)
    right = SimpleNamespace(orbital_count=1)
    colors = (
        np.asarray([0], dtype=np.uint32),
        np.asarray([1], dtype=np.uint32),
    )
    fingerprints = (
        np.zeros((1, 1), dtype=np.uint64),
        np.zeros((1, 1), dtype=np.uint64),
    )

    # Force the merge-only router to collide and the replacement multisets to
    # agree.  The complete literal signatures still differ in their old color.
    monkeypatch.setattr(
        streamed,
        "_sorted_message_codes_for_indices",
        lambda model, model_colors, orbital_indices, color_count: np.zeros(
            (len(orbital_indices), 3), dtype=np.uint64
        ),
    )

    refined, color_count, audit = streamed._exact_classes_from_fingerprints(
        (left, right),
        colors,
        fingerprints,
        color_count=2,
        batch_size=1,
        signature_cap_bytes=0,
        side_workers=2,
    )

    np.testing.assert_array_equal(refined[0], [0])
    np.testing.assert_array_equal(refined[1], [1])
    assert color_count == 2
    assert audit["streamed_pair_bucket_mismatches"] == 1
    assert audit["retained_literal_signature_bytes"] == 0


def test_large_collision_bucket_uses_full_literal_equality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left = SimpleNamespace(orbital_count=2)
    right = SimpleNamespace(orbital_count=2)
    colors = (
        np.asarray([0, 1], dtype=np.uint32),
        np.asarray([0, 1], dtype=np.uint32),
    )
    left_first = np.asarray([[0, 1, 0], [0, 0, 1]], dtype=np.uint32)
    left_second = np.asarray([[1, 0, 1], [0, 1, 1]], dtype=np.uint32)
    right_first = left_first[:, ::-1].copy()
    right_second = left_second[:, ::-1].copy()

    def relation_rows(model: SimpleNamespace, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arrays = (left_first, left_second) if model is left else (right_first, right_second)
        return arrays[0][indices], arrays[1][indices]

    monkeypatch.setattr(streamed, "_relation_rows", relation_rows)
    fingerprints = (
        np.zeros((2, 1), dtype=np.uint64),
        np.zeros((2, 1), dtype=np.uint64),
    )

    refined, count, audit = streamed._exact_classes_from_fingerprints(
        (left, right),
        colors,
        fingerprints,
        color_count=2,
        batch_size=2,
        signature_cap_bytes=1_000_000,
        side_workers=2,
    )

    assert count == 2
    np.testing.assert_array_equal(refined[0], refined[1])
    assert refined[0][0] != refined[0][1]
    assert audit["retained_large_buckets"] == 1
    assert audit["retained_literal_signature_bytes"] > 0
    assert (
        audit["retained_literal_signature_bytes"]
        == audit["peak_bucket_literal_signature_bytes"]
        == audit["sum_bucket_literal_signature_bytes"]
    )


def test_large_buckets_match_global_literal_oracle_under_peak_bucket_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket_count = 7
    orbitals_per_side = 2 * bucket_count
    left = SimpleNamespace(orbital_count=orbitals_per_side)
    right = SimpleNamespace(orbital_count=orbitals_per_side)
    colors = (
        np.zeros(orbitals_per_side, dtype=np.uint32),
        np.zeros(orbitals_per_side, dtype=np.uint32),
    )
    fingerprint_column = np.repeat(np.arange(bucket_count, dtype=np.uint64), 2)[:, np.newaxis]
    fingerprints = (fingerprint_column.copy(), fingerprint_column.copy())

    # Each four-row bucket deliberately interleaves its lexicographic literal
    # ranks across the two graph sides: left gets ranks 0/2, right gets 1/3.
    signatures: tuple[list[bytes], list[bytes]] = ([], [])
    for bucket in range(bucket_count):
        bucket_signatures = [
            streamed._literal_signature_from_sorted(
                0, np.asarray([4 * bucket + rank], dtype=np.uint64)
            )
            for rank in range(4)
        ]
        signatures[0].extend((bucket_signatures[0], bucket_signatures[2]))
        signatures[1].extend((bucket_signatures[1], bucket_signatures[3]))

    def literal_signatures(
        model: SimpleNamespace,
        model_colors: np.ndarray,
        orbital_indices: np.ndarray,
        color_count: int,
    ) -> list[bytes]:
        del model_colors, color_count
        side = 0 if model is left else 1
        return [signatures[side][int(index)] for index in orbital_indices]

    monkeypatch.setattr(streamed, "_literal_signatures_for_indices", literal_signatures)

    # This is the old/global full-literal oracle: intern complete
    # (fingerprint, literal signature) records in one lexicographic namespace.
    records = [
        (tuple(int(word) for word in fingerprints[side][orbital]), signature)
        for side in range(2)
        for orbital, signature in enumerate(signatures[side])
    ]
    ordered_records = sorted(set(records))
    oracle_ids = {record: color for color, record in enumerate(ordered_records)}
    expected_joint = np.asarray([oracle_ids[record] for record in records], dtype=np.uint32)
    expected = (
        expected_joint[:orbitals_per_side],
        expected_joint[orbitals_per_side:],
    )

    per_bucket_bytes = sum(len(signature) + 160 for signature in set(signatures[0][:2]))
    # Account for all four distinct signatures, while deriving the value from
    # the concrete byte representation used by the verifier.
    per_bucket_bytes *= 2
    total_bytes = bucket_count * per_bucket_bytes
    assert total_bytes > per_bucket_bytes

    audits: list[dict[str, int]] = []
    for batch_size, side_workers in ((1, 1), (3, 2)):
        refined, color_count, audit = streamed._exact_classes_from_fingerprints(
            (left, right),
            colors,
            fingerprints,
            color_count=1,
            batch_size=batch_size,
            signature_cap_bytes=per_bucket_bytes,
            side_workers=side_workers,
        )
        np.testing.assert_array_equal(refined[0], expected[0])
        np.testing.assert_array_equal(refined[1], expected[1])
        assert color_count == len(ordered_records)
        assert audit["peak_bucket_literal_signature_bytes"] == per_bucket_bytes
        assert audit["retained_literal_signature_bytes"] == per_bucket_bytes
        assert audit["sum_bucket_literal_signature_bytes"] == total_bytes
        audits.append(audit)

    assert audits[0] == audits[1]
    with pytest.raises(
        streamed.StreamResourceError,
        match="bucket-local literal-signature cache exceeded cap",
    ):
        streamed._exact_classes_from_fingerprints(
            (left, right),
            colors,
            fingerprints,
            color_count=1,
            batch_size=2,
            signature_cap_bytes=per_bucket_bytes - 1,
        )


def test_joint_fingerprint_kernel_runs_sides_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = (SimpleNamespace(), SimpleNamespace())
    colors = [np.asarray([0], dtype=np.uint32), np.asarray([1], dtype=np.uint32)]
    barrier = threading.Barrier(2)
    threads: set[int] = set()
    lock = threading.Lock()

    def fingerprint(
        model: SimpleNamespace,
        model_colors: np.ndarray,
        *,
        batch_size: int,
        key_words: int,
        routing_profile: str,
    ) -> np.ndarray:
        del model, batch_size, key_words, routing_profile
        with lock:
            threads.add(threading.get_ident())
        barrier.wait(timeout=2)
        return model_colors[:, np.newaxis].astype(np.uint64)

    monkeypatch.setattr(streamed, "_fingerprints", fingerprint)
    observed = streamed._joint_fingerprints(models, colors, batch_size=1, side_workers=2)
    np.testing.assert_array_equal(observed[0], [[0]])
    np.testing.assert_array_equal(observed[1], [[1]])
    assert len(threads) == 2


def test_exact_pair_buckets_pipeline_two_batches_across_four_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left = SimpleNamespace(orbital_count=2)
    right = SimpleNamespace(orbital_count=2)
    colors = (
        np.asarray([0, 1], dtype=np.uint32),
        np.asarray([0, 1], dtype=np.uint32),
    )
    fingerprints = (
        np.asarray([[0], [1]], dtype=np.uint64),
        np.asarray([[0], [1]], dtype=np.uint64),
    )
    barrier = threading.Barrier(4)
    threads: set[int] = set()
    lock = threading.Lock()

    def sorted_rows(
        model: SimpleNamespace,
        model_colors: np.ndarray,
        orbital_indices: np.ndarray,
        color_count: int,
    ) -> np.ndarray:
        del model, model_colors, color_count
        with lock:
            threads.add(threading.get_ident())
        barrier.wait(timeout=2)
        return orbital_indices[:, np.newaxis].astype(np.uint64)

    monkeypatch.setattr(streamed, "_sorted_message_codes_for_indices", sorted_rows)
    refined, color_count, audit = streamed._exact_classes_from_fingerprints(
        (left, right),
        colors,
        fingerprints,
        color_count=2,
        batch_size=1,
        signature_cap_bytes=0,
        side_workers=2,
        exact_batches_in_flight=2,
    )

    assert color_count == 2
    np.testing.assert_array_equal(refined[0], refined[1])
    assert audit["streamed_pair_bucket_mismatches"] == 0
    assert len(threads) == 4


def test_exact_batch_pipeline_is_charged_and_requires_side_workers() -> None:
    predecessor = IndexedGraph(
        4,
        np.asarray([[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]], dtype=np.int64),
    )
    plan = preflight_orbital_model("diamond", predecessor)
    serial = streamed._stream_preflight(
        (plan, plan),
        batch_size=3,
        signature_cap_bytes=0,
        side_workers=2,
        exact_batches_in_flight=1,
    )
    pipelined = streamed._stream_preflight(
        (plan, plan),
        batch_size=3,
        signature_cap_bytes=0,
        side_workers=2,
        exact_batches_in_flight=2,
    )
    assert pipelined["concurrent_exact_batch_tasks"] == 4
    assert pipelined["estimated_working_set_bytes"] > serial["estimated_working_set_bytes"]
    with pytest.raises(ValueError, match="require two side workers"):
        streamed._stream_preflight(
            (plan, plan),
            batch_size=3,
            signature_cap_bytes=0,
            side_workers=1,
            exact_batches_in_flight=2,
        )


def test_dense_endpoint_lookup_matches_sparse_search_exactly() -> None:
    predecessor = IndexedGraph(
        4,
        np.asarray([[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]], dtype=np.int64),
    )
    plan = preflight_orbital_model("diamond", predecessor)
    dense = streamed.build_stream_model(plan)
    sparse = streamed.build_stream_model(plan, dense_edge_lookup_cap_bytes=0)
    indices = np.arange(plan.orbital_count, dtype=np.int64)

    assert dense.dense_edge_lookup is not None
    assert sparse.dense_edge_lookup is None
    dense_rows = streamed._relation_rows(dense, indices)
    sparse_rows = streamed._relation_rows(sparse, indices)
    np.testing.assert_array_equal(dense_rows[0], sparse_rows[0])
    np.testing.assert_array_equal(dense_rows[1], sparse_rows[1])
    assert dense.audit()["stream_dense_edge_lookup_bytes"] == predecessor.order**2 * 4

    full = streamed._fingerprints(
        dense,
        dense.atomic_colors,
        batch_size=3,
        key_words=streamed.FINGERPRINT_FIELDS,
    )
    packed = streamed._fingerprints(
        dense,
        dense.atomic_colors,
        batch_size=3,
        key_words=streamed.DEFAULT_FINGERPRINT_KEY_WORDS,
    )
    np.testing.assert_array_equal(packed, streamed._compress_keys(full))
    assert packed.shape == (plan.orbital_count, 2)
    fast = streamed._fingerprints(
        dense,
        dense.atomic_colors,
        batch_size=3,
        key_words=streamed.DEFAULT_FINGERPRINT_KEY_WORDS,
        routing_profile=streamed.FAST_EXACT_ROUTING,
    )
    assert fast.shape == packed.shape
    assert np.array_equal(
        fast,
        streamed._fingerprints(
            sparse,
            sparse.atomic_colors,
            batch_size=2,
            key_words=streamed.DEFAULT_FINGERPRINT_KEY_WORDS,
            routing_profile=streamed.FAST_EXACT_ROUTING,
        ),
    )

    plans = (plan, plan)
    full_preflight = streamed._stream_preflight(
        plans,
        batch_size=3,
        signature_cap_bytes=0,
        fingerprint_key_words=streamed.FINGERPRINT_FIELDS,
    )
    packed_preflight = streamed._stream_preflight(
        plans,
        batch_size=3,
        signature_cap_bytes=0,
        fingerprint_key_words=streamed.DEFAULT_FINGERPRINT_KEY_WORDS,
    )
    assert (
        packed_preflight["fingerprint_workspace_bytes"]
        < full_preflight["fingerprint_workspace_bytes"]
    )

    full_result = streamed.streamed_joint_refinement(
        dense,
        sparse,
        mode="exact",
        batch_size=3,
        signature_cap_bytes=1_000_000,
        round_limit=None,
        side_workers=2,
        fingerprint_key_words=streamed.FINGERPRINT_FIELDS,
    )
    packed_result = streamed.streamed_joint_refinement(
        dense,
        sparse,
        mode="exact",
        batch_size=3,
        signature_cap_bytes=1_000_000,
        round_limit=None,
        side_workers=2,
        fingerprint_key_words=streamed.DEFAULT_FINGERPRINT_KEY_WORDS,
    )
    fast_result = streamed.streamed_joint_refinement(
        dense,
        sparse,
        mode="exact",
        batch_size=3,
        signature_cap_bytes=1_000_000,
        round_limit=None,
        side_workers=2,
        fingerprint_key_words=streamed.DEFAULT_FINGERPRINT_KEY_WORDS,
        routing_profile=streamed.FAST_EXACT_ROUTING,
    )
    assert full_result["stable"] is packed_result["stable"] is True
    assert [row["colors"] for row in full_result["trace"]] == [
        row["colors"] for row in packed_result["trace"]
    ]
    assert [row["colors"] for row in full_result["trace"]] == [
        row["colors"] for row in fast_result["trace"]
    ]
