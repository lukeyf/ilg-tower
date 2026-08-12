from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from ilg_tower.coherent import (
    FLOAT64_EXACT_INTEGER_MAX,
    PairKernelConfig,
    PairSignatureLimitError,
    choose_count_accumulator,
    estimate_pair_workspace_bytes,
    refine_joint_pair_round,
    select_pair_backend,
)


def _same_joint_partition(
    left: Sequence[np.ndarray],
    right: Sequence[np.ndarray],
) -> bool:
    left_flat = np.concatenate([matrix.reshape(-1) for matrix in left])
    right_flat = np.concatenate([matrix.reshape(-1) for matrix in right])
    if left_flat.shape != right_flat.shape:
        return False
    left_to_right: dict[int, int] = {}
    right_to_left: dict[int, int] = {}
    for left_color, right_color in zip(left_flat, right_flat, strict=True):
        left_value = int(left_color)
        right_value = int(right_color)
        if left_to_right.setdefault(left_value, right_value) != right_value:
            return False
        if right_to_left.setdefault(right_value, left_value) != left_value:
            return False
    return True


def _refines(new: Sequence[np.ndarray], old: Sequence[np.ndarray]) -> bool:
    new_flat = np.concatenate([matrix.reshape(-1) for matrix in new])
    old_flat = np.concatenate([matrix.reshape(-1) for matrix in old])
    new_to_old: dict[int, int] = {}
    for new_color, old_color in zip(new_flat, old_flat, strict=True):
        new_value = int(new_color)
        old_value = int(old_color)
        if new_to_old.setdefault(new_value, old_value) != old_value:
            return False
    return True


def _compress_joint_palette(
    matrices: tuple[np.ndarray, np.ndarray],
) -> tuple[tuple[np.ndarray, np.ndarray], int]:
    values = sorted({int(value) for matrix in matrices for value in matrix.reshape(-1)})
    if not values:
        return matrices, 0
    remap = np.zeros(max(values) + 1, dtype=np.uint64)
    for new, old in enumerate(values):
        remap[old] = new
    return (remap[matrices[0]], remap[matrices[1]]), len(values)


def _random_atomic_colors(
    order: int,
    rng: np.random.Generator,
    *,
    density: float = 0.42,
) -> np.ndarray:
    colors = np.full((order, order), 2, dtype=np.uint64)
    np.fill_diagonal(colors, 0)
    for left in range(order):
        for right in range(left + 1, order):
            if rng.random() < density:
                colors[left, right] = 1
                colors[right, left] = 1
    return colors


def _random_case(
    case_index: int,
    rng: np.random.Generator,
) -> tuple[tuple[np.ndarray, np.ndarray], int]:
    # The deterministic prefix guarantees empty, singleton, and unequal-order
    # cases independently of the random seed.
    boundary_orders = ((0, 0), (0, 1), (1, 0), (1, 1), (1, 3), (4, 1), (2, 4))
    if case_index < len(boundary_orders):
        left_order, right_order = boundary_orders[case_index]
    else:
        left_order = int(rng.integers(0, 5))
        right_order = int(rng.integers(0, 5))
        if case_index % 3 == 0 and left_order == right_order:
            right_order = (right_order + 1) % 5

    if case_index % 2 == 0:
        raw = (
            _random_atomic_colors(left_order, rng),
            _random_atomic_colors(right_order, rng),
        )
    else:
        state_count = left_order**2 + right_order**2
        color_count = min(4, state_count)
        if color_count == 0:
            raw = (
                np.empty((left_order, left_order), dtype=np.uint64),
                np.empty((right_order, right_order), dtype=np.uint64),
            )
        else:
            raw = (
                rng.integers(0, color_count, (left_order, left_order), dtype=np.uint64),
                rng.integers(0, color_count, (right_order, right_order), dtype=np.uint64),
            )
    return _compress_joint_palette(raw)


def _scatter_refine_joint_pair_round(
    matrices: tuple[np.ndarray, np.ndarray],
    incoming_color_count: int,
) -> tuple[tuple[np.ndarray, np.ndarray], int]:
    """Small literal count oracle, intentionally independent of both kernels."""

    signatures: list[list[tuple[int, tuple[int, ...]]]] = []
    namespace: set[tuple[int, tuple[int, ...]]] = set()
    for colors in matrices:
        graph_signatures = []
        for row in range(colors.shape[0]):
            for column in range(colors.shape[0]):
                counts = np.zeros(
                    (incoming_color_count, incoming_color_count),
                    dtype=np.uint64,
                )
                for replacement in range(colors.shape[0]):
                    right_color = int(colors[replacement, column])
                    left_color = int(colors[row, replacement])
                    counts[right_color, left_color] += 1
                signature = (
                    int(colors[row, column]),
                    tuple(int(value) for value in counts.reshape(-1)),
                )
                graph_signatures.append(signature)
                namespace.add(signature)
        signatures.append(graph_signatures)

    canonical = {signature: color for color, signature in enumerate(sorted(namespace))}
    outputs = []
    for colors, graph_signatures in zip(matrices, signatures, strict=True):
        output = np.fromiter(
            (canonical[signature] for signature in graph_signatures),
            dtype=np.uint64,
            count=colors.size,
        ).reshape(colors.shape)
        outputs.append(output)
    return (outputs[0], outputs[1]), len(namespace)


def test_count_multiset_and_alternating_schedules_agree_on_256_seeded_cases() -> None:
    rng = np.random.default_rng(0xC0A3E3)
    count_config = PairKernelConfig(backend="count", row_chunk_size=2)
    multiset_config = PairKernelConfig(backend="multiset")

    for case_index in range(256):
        initial, incoming_colors = _random_case(case_index, rng)

        count = refine_joint_pair_round(initial, incoming_colors, config=count_config)
        multiset = refine_joint_pair_round(initial, incoming_colors, config=multiset_config)
        assert _same_joint_partition(count.colors, multiset.colors), case_index
        assert count.color_count == multiset.color_count
        assert _refines(count.colors, initial)
        assert _refines(multiset.colors, initial)

        # Compare an all-multiset reference with an adversarial schedule that
        # changes the representation every round.
        reference_colors = initial
        reference_count = incoming_colors
        alternating_colors = initial
        alternating_count = incoming_colors
        for round_index in range(3):
            reference = refine_joint_pair_round(
                reference_colors,
                reference_count,
                config=multiset_config,
            )
            alternating = refine_joint_pair_round(
                alternating_colors,
                alternating_count,
                config=count_config if round_index % 2 == 0 else multiset_config,
            )
            assert _same_joint_partition(reference.colors, alternating.colors), (
                case_index,
                round_index,
            )
            assert reference.color_count == alternating.color_count
            reference_colors = reference.colors
            reference_count = reference.color_count
            alternating_colors = alternating.colors
            alternating_count = alternating.color_count


def test_count_and_multiset_match_literal_scatter_on_200_wider_random_pairs() -> None:
    rng = np.random.default_rng(0x3F7A11)
    for case_index in range(200):
        left_order = int(rng.integers(2, 13))
        right_order = int(rng.integers(2, 13))
        if case_index % 2 == 0 and left_order == right_order:
            right_order = 2 + (right_order - 1) % 11
        left_density = float(rng.uniform(0.02, 0.98))
        right_density = float(rng.uniform(0.02, 0.98))
        matrices, incoming_colors = _compress_joint_palette(
            (
                _random_atomic_colors(left_order, rng, density=left_density),
                _random_atomic_colors(right_order, rng, density=right_density),
            )
        )

        scatter_colors, scatter_count = _scatter_refine_joint_pair_round(
            matrices,
            incoming_colors,
        )
        count = refine_joint_pair_round(
            matrices,
            incoming_colors,
            config=PairKernelConfig(backend="count", row_chunk_size=3),
        )
        multiset = refine_joint_pair_round(
            matrices,
            incoming_colors,
            config=PairKernelConfig(backend="multiset"),
        )

        assert scatter_count == count.color_count == multiset.color_count, case_index
        assert _same_joint_partition(scatter_colors, count.colors), case_index
        assert _same_joint_partition(scatter_colors, multiset.colors), case_index


def test_explicit_empty_complete_disconnected_and_isolate_cases_match() -> None:
    def atomic(order: int, edges: set[tuple[int, int]]) -> np.ndarray:
        colors = np.full((order, order), 2, dtype=np.uint64)
        np.fill_diagonal(colors, 0)
        for left, right in edges:
            colors[left, right] = colors[right, left] = 1
        return colors

    complete = {(left, right) for left in range(6) for right in range(left + 1, 6)}
    disconnected = {(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)}
    isolate = {(0, 1), (1, 2), (2, 3)}
    cases = (
        (atomic(6, set()), atomic(5, set())),
        (atomic(6, complete), atomic(6, disconnected)),
        (atomic(5, isolate), atomic(4, {(0, 1), (1, 2), (2, 3)})),
    )
    for matrices in cases:
        count = refine_joint_pair_round(
            matrices,
            3,
            config=PairKernelConfig(backend="count", row_chunk_size=2),
        )
        multiset = refine_joint_pair_round(
            matrices,
            3,
            config=PairKernelConfig(backend="multiset"),
        )
        scatter, scatter_count = _scatter_refine_joint_pair_round(matrices, 3)
        assert scatter_count == count.color_count == multiset.color_count
        assert _same_joint_partition(scatter, count.colors)
        assert _same_joint_partition(scatter, multiset.colors)


def test_float64_gemm_and_uint64_accumulation_induce_the_same_partition() -> None:
    rng = np.random.default_rng(20260812)
    for _ in range(32):
        matrices, color_count = _random_case(17, rng)
        floating = refine_joint_pair_round(
            matrices,
            color_count,
            config=PairKernelConfig(backend="count", accumulator="float64", row_chunk_size=1),
        )
        integer = refine_joint_pair_round(
            matrices,
            color_count,
            config=PairKernelConfig(backend="count", accumulator="uint64", row_chunk_size=3),
        )
        assert _same_joint_partition(floating.colors, integer.colors)


def test_adaptive_route_uses_the_incoming_palette_only() -> None:
    config = PairKernelConfig(backend="adaptive", count_color_limit=3)
    assert select_pair_backend(0, config) == "count"
    assert select_pair_backend(3, config) == "count"
    assert select_pair_backend(4, config) == "multiset"

    colors = np.zeros((2, 2), dtype=np.uint64)
    result = refine_joint_pair_round((colors, colors), 4, config=config)
    assert result.backend == "multiset"
    assert result.incoming_color_count == 4


def test_accumulator_selection_has_an_explicit_exactness_guard() -> None:
    assert choose_count_accumulator(FLOAT64_EXACT_INTEGER_MAX, "auto") == "float64"
    assert choose_count_accumulator(FLOAT64_EXACT_INTEGER_MAX + 1, "auto") == "uint64"
    with pytest.raises(ValueError, match=r"max_order <= 2\*\*53"):
        choose_count_accumulator(FLOAT64_EXACT_INTEGER_MAX + 1, "float64")


def test_workspace_estimate_tracks_palette_chunk_and_backend() -> None:
    small_count = estimate_pair_workspace_bytes(
        (20, 30),
        3,
        backend="count",
        row_chunk_size=2,
    )
    large_count = estimate_pair_workspace_bytes(
        (20, 30),
        6,
        backend="count",
        row_chunk_size=4,
    )
    multiset = estimate_pair_workspace_bytes(
        (20, 30),
        6,
        backend="multiset",
    )
    assert 0 < multiset < small_count < large_count


def test_joint_namespace_aligns_equal_signatures_across_graphs() -> None:
    colors = np.array([[0, 1], [1, 0]], dtype=np.uint64)
    for backend in ("count", "multiset"):
        result = refine_joint_pair_round(
            (colors, colors.copy()),
            2,
            config=PairKernelConfig(backend=backend),  # type: ignore[arg-type]
        )
        assert np.array_equal(result.colors[0], result.colors[1])


def test_input_validation_rejects_non_square_or_out_of_palette_colors() -> None:
    empty = np.empty((0, 0), dtype=np.uint64)
    with pytest.raises(ValueError, match="square"):
        refine_joint_pair_round((np.zeros((2, 3), dtype=np.uint64), empty), 1)
    with pytest.raises(ValueError, match="smaller"):
        refine_joint_pair_round((np.ones((1, 1), dtype=np.uint64), empty), 1)
    with pytest.raises(ValueError, match="exactly two"):
        refine_joint_pair_round((empty,), 0)


def test_signature_storage_limit_has_a_specific_failure() -> None:
    colors = np.zeros((2, 2), dtype=np.uint64)
    with pytest.raises(PairSignatureLimitError, match="unique pair-round signatures"):
        refine_joint_pair_round(
            (colors, colors),
            1,
            config=PairKernelConfig(backend="count", max_signature_bytes=0),
        )
