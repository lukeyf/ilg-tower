from __future__ import annotations

import ctypes
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmarks import benchmark_line_pair_second_moment_native as native
from ilg_tower.graphs import IndexedGraph, index_graph
from ilg_tower.line_pair_round import (
    ATOMIC_NONEDGE,
    LinePointOrbits,
    line_point_orbits_from_automorphisms,
)
from ilg_tower.line_pair_second_round import (
    SparseSecondRoundLimits,
    preflight_sparse_second_round,
    second_signature_fingerprint,
    sparse_second_round_moments,
    sparse_second_round_signature,
)
from ilg_tower.line_pair_third_screen import (
    contracted_third_screen_from_orbit_blocks,
    contracted_third_screen_from_representative_rows,
    joint_histogram_sketch_from_representative_rows,
    public_third_screen_tokens,
)


@pytest.fixture(scope="module")
def compiled() -> Iterator[native.CompiledNativeSecondMoment]:
    if shutil.which("clang++") is None:
        pytest.skip("clang++ is required for the native evaluator test")
    value = native.CompiledNativeSecondMoment("clang++")
    try:
        yield value
    finally:
        value.close()


def _root(seed: int) -> IndexedGraph:
    rng = np.random.default_rng(354_200 + seed)
    order = 5 + seed % 3
    # Retaining a spanning path avoids vacuous empty-line-graph cases while
    # leaving enough random chords to vary every first-color coordinate.
    edges = {(vertex, vertex + 1) for vertex in range(order - 1)}
    edges.update(
        (left, right)
        for left in range(order)
        for right in range(left + 1, order)
        if rng.random() < 0.37
    )
    return index_graph(sorted(edges), nodes=range(order))


def _oracle(
    root: IndexedGraph,
    orbits: LinePointOrbits,
    *,
    moduli: tuple[int, ...] = (native.MODULUS,),
) -> tuple[int, ...]:
    result = sparse_second_round_moments(
        root,
        orbits,
        moduli=moduli,
        moment_orders=native.MOMENT_ORDERS,
    )
    return tuple(int(value) for row in result.values for value in row)


def _representative_oracle(
    root: IndexedGraph,
    orbits: LinePointOrbits,
    *,
    moduli: tuple[int, ...] = (native.MODULUS,),
) -> tuple[tuple[int, ...], ...]:
    rows = []
    for representative in orbits.representatives:
        signature_row = [
            sparse_second_round_signature(root, int(representative), target)
            for target in range(root.edge_count)
        ]
        rows.append(
            tuple(
                sum(pow(value, order, modulus) for value in values) % modulus
                for channel, modulus in enumerate(moduli)
                for values in (
                    [
                        second_signature_fingerprint(
                            signature,
                            modulus=modulus,
                            channel=channel,
                        )
                        for signature in signature_row
                    ],
                )
                for order in native.MOMENT_ORDERS
            )
        )
    return tuple(rows)


def _moments_with_old_color_forced_to_baseline(
    root: IndexedGraph,
) -> tuple[int, int, int, int]:
    """Return the historical broken schedule that omitted old-color corrections."""

    fingerprints: list[int] = []
    for left in range(root.edge_count):
        for right in range(root.edge_count):
            old_color, messages = sparse_second_round_signature(root, left, right)
            old_baseline = (
                ATOMIC_NONEDGE,
                old_color[1],
                old_color[2],
                0,
            )
            fingerprints.append(
                second_signature_fingerprint(
                    (old_baseline, messages),
                    modulus=native.MODULUS,
                    channel=0,
                )
            )
    return tuple(
        sum(pow(value, order, native.MODULUS) for value in fingerprints) % native.MODULUS
        for order in native.MOMENT_ORDERS
    )  # type: ignore[return-value]


def _raw_arguments(
    problem: native.NativeInput,
    limits: native.NativeSecondMomentLimits,
    endpoint_digest: np.ndarray,
    orbit_digest: np.ndarray,
    config_digest: np.ndarray,
) -> tuple[object, ...]:
    """Build the fixed C ABI arguments without trusting wrapper conveniences."""

    for digest in (endpoint_digest, orbit_digest, config_digest):
        assert digest.dtype == np.uint8 and digest.shape == (32,)
    return (
        problem.root_vertices,
        native._pointer(problem.endpoints),
        len(problem.endpoints),
        native._pointer(problem.labels),
        native._pointer(problem.representatives),
        native._pointer(problem.weights),
        len(problem.representatives),
        limits.workers,
        limits.channels,
        limits.memory_bytes,
        limits.max_representative_row_states,
        limits.max_nested_deviation_updates,
        limits.max_radius_four_targets,
        native._pointer(endpoint_digest),
        native._pointer(orbit_digest),
        native._pointer(config_digest),
    )


def test_private_compile_receipt_and_self_test(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    receipt = compiled.build_receipt
    assert compiled.library.ilg_pair2_abi_version() == 2
    assert compiled.library.ilg_pair2_modulus() == native.MODULUS
    assert receipt.source_sha256 == receipt.verified_source_sha256
    assert receipt.header_sha256 == receipt.verified_header_sha256
    assert len(bytes.fromhex(receipt.binary_sha256)) == 32
    assert len(bytes.fromhex(receipt.binding_sha256)) == 32

    observed = native.native_self_test(compiled)
    assert observed["passed"] is True
    assert observed["moduli"] == list(native.MODULI)
    assert observed["moment_orders"] == list(native.MOMENT_ORDERS)
    assert observed["nested_deviation_updates"] > 0
    assert len(observed["token_probe"]) == 3


@pytest.mark.parametrize("workers", (1, 2, 4))
@pytest.mark.parametrize("seed", range(4))
def test_randomized_native_matches_scalar_oracle_and_exact_preflight(
    compiled: native.CompiledNativeSecondMoment,
    workers: int,
    seed: int,
) -> None:
    root = _root(seed)
    orbits = line_point_orbits_from_automorphisms(root, ())
    limits = native.NativeSecondMomentLimits(workers=workers)

    observed = native.evaluate_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=limits,
    )
    expected = _oracle(root, orbits)
    scalar_plan = preflight_sparse_second_round(
        root,
        orbits,
        limits=SparseSecondRoundLimits(
            workers=workers,
            moduli=(native.MODULUS,),
            moment_orders=native.MOMENT_ORDERS,
        ),
    )

    assert observed.moments == expected
    assert observed.representative_ids == tuple(int(value) for value in orbits.representatives)
    assert observed.representative_moments == _representative_oracle(root, orbits)
    assert observed.evaluated_representatives == orbits.orbit_count
    assert observed.nested_deviation_updates == scalar_plan.nested_deviation_updates
    assert np.array_equal(
        observed.first_channel_histogram,
        native._scalar_first_channel_histogram(root, orbits),
    )
    assert observed.evaluated_target_replacements <= observed.plan.radius_four_target_evaluations
    for field in (
        "ordered_pair_states",
        "representative_row_states",
        "representative_deviation_entries",
        "weighted_deviation_entries",
        "nested_deviation_updates",
        "weighted_nested_deviation_updates",
        "radius_four_target_evaluations",
        "weighted_radius_four_targets",
        "line_degree_classes",
        "max_deviation_support",
        "max_radius_four_ball",
    ):
        assert getattr(observed.plan, field) == getattr(scalar_plan, field)


def test_old_color_correction_is_part_of_the_native_identity(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = index_graph(
        [(0, 1), (0, 2), (1, 2), (2, 3)],
        nodes=range(4),
    )
    orbits = line_point_orbits_from_automorphisms(root, ())
    expected = _oracle(root, orbits)
    broken_without_old_color_correction = _moments_with_old_color_forced_to_baseline(root)
    assert expected != broken_without_old_color_correction

    results = [
        native.evaluate_native_second_moments(
            root,
            orbits,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=workers),
        )
        for workers in (1, 2, 4)
    ]
    assert [result.moments for result in results] == [expected, expected, expected]
    assert results[0].distinguished_from(results[0]) is False
    with pytest.raises(ValueError, match="incomparable"):
        results[0].distinguished_from(results[1])


def test_exact_orbit_weighting_matches_scalar_oracle(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    order = 7
    root = index_graph(
        [(vertex, (vertex + 1) % order) for vertex in range(order)],
        nodes=range(order),
    )
    rotation = np.asarray([(vertex + 1) % order for vertex in range(order)])
    orbits = line_point_orbits_from_automorphisms(root, (rotation,))
    assert orbits.orbit_count == 1
    assert int(orbits.sizes[0]) == root.edge_count
    for channels in (1, 3):
        moduli = native.MODULI[:channels]
        expected = _oracle(root, orbits, moduli=moduli)
        for workers in (1, 2, 4):
            observed = native.evaluate_native_second_moments(
                root,
                orbits,
                compiled=compiled,
                limits=native.NativeSecondMomentLimits(
                    workers=workers,
                    channels=channels,
                ),
            )
            assert observed.moments == expected
            assert observed.representative_moments == _representative_oracle(
                root,
                orbits,
                moduli=moduli,
            )
            assert observed.plan.representative_row_states == root.edge_count
            assert np.array_equal(
                observed.first_channel_histogram,
                native._scalar_first_channel_histogram(root, orbits),
            )


@pytest.mark.parametrize("workers", (1, 2, 4))
@pytest.mark.parametrize("seed", range(4))
def test_three_channel_fused_native_matches_literal_scalar_oracle(
    compiled: native.CompiledNativeSecondMoment,
    workers: int,
    seed: int,
) -> None:
    root = _root(seed + 20)
    orbits = line_point_orbits_from_automorphisms(root, ())
    observed = native.evaluate_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=native.NativeSecondMomentLimits(workers=workers, channels=3),
    )

    assert observed.moduli == native.MODULI
    assert observed.moments == _oracle(root, orbits, moduli=native.MODULI)
    assert observed.representative_moments == _representative_oracle(
        root,
        orbits,
        moduli=native.MODULI,
    )
    assert np.array_equal(
        observed.first_channel_histogram,
        native._scalar_first_channel_histogram(root, orbits),
    )


def test_contracted_third_blocks_match_independent_scalar_oracle_and_threads(
    compiled: native.CompiledNativeSecondMoment,
    tmp_path: Path,
) -> None:
    root = index_graph(
        [(vertex, vertex + 1) for vertex in range(5)],
        nodes=range(6),
    )
    reflection = np.arange(5, -1, -1, dtype=np.int64)
    orbits = line_point_orbits_from_automorphisms(root, (reflection,))
    assert tuple(int(value) for value in orbits.sizes) == (2, 2, 1)

    token_rows = np.empty(
        (orbits.orbit_count, root.edge_count, len(native.MODULI)),
        dtype=np.uint32,
    )
    fingerprint_rows = np.empty_like(token_rows)
    expected_blocks = np.zeros(
        (
            orbits.orbit_count,
            orbits.orbit_count,
            len(native.MODULI),
            len(native.MOMENT_ORDERS),
        ),
        dtype=np.uint32,
    )
    for outer, representative in enumerate(orbits.representatives):
        for target in range(root.edge_count):
            signature = sparse_second_round_signature(
                root,
                int(representative),
                target,
            )
            fingerprint = tuple(
                second_signature_fingerprint(
                    signature,
                    modulus=modulus,
                    channel=channel,
                )
                for channel, modulus in enumerate(native.MODULI)
            )
            tokens = public_third_screen_tokens(fingerprint)
            fingerprint_rows[outer, target, :] = fingerprint
            token_rows[outer, target, :] = tokens
            target_orbit = int(orbits.labels[target])
            for channel, (token, modulus) in enumerate(
                zip(tokens, native.MODULI, strict=True)
            ):
                for moment, order in enumerate(native.MOMENT_ORDERS):
                    expected_blocks[outer, target_orbit, channel, moment] = (
                        int(expected_blocks[outer, target_orbit, channel, moment])
                        + pow(token, order, modulus)
                    ) % modulus

    outputs = []
    for workers in (1, 4):
        path = tmp_path / f"third-blocks-{workers}.u32le"
        block_output = np.memmap(
            path,
            mode="w+",
            dtype="<u4",
            shape=expected_blocks.shape,
        )
        result = native.evaluate_native_contracted_third_blocks(
            root,
            orbits,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=workers, channels=3),
            output=block_output,
        )
        assert np.array_equal(result.orbit_blocks, expected_blocks)
        assert result.second_round.moments == _oracle(
            root,
            orbits,
            moduli=native.MODULI,
        )
        assert result.joint_histogram_sketch == (
            joint_histogram_sketch_from_representative_rows(
                fingerprint_rows,
                orbit_weights=orbits.sizes,
            )
        )
        outputs.append(result)

    assert outputs[0].evidence_sha256 == outputs[1].evidence_sha256
    reduced = contracted_third_screen_from_orbit_blocks(
        outputs[0].orbit_blocks,
        orbit_weights=orbits.sizes,
        line_vertices=root.edge_count,
    )
    scalar = contracted_third_screen_from_representative_rows(
        token_rows,
        orbit_labels=orbits.labels,
        representatives=orbits.representatives,
        orbit_weights=orbits.sizes,
    )
    assert reduced == scalar

    joint = np.asarray((417_019, 99_003, 52_117), dtype=np.uint32)
    for channel, _modulus in enumerate(native.MODULI):
        observed = int(
            compiled.library.ilg_pair2_public_joint_token(
                native._pointer(joint),
                channel,
                native.THIRD_SCREEN_TOKEN_DOMAIN,
            )
        )
        assert observed == public_third_screen_tokens(
            tuple(int(value) for value in joint)
        )[channel]


def test_contracted_third_wrapper_fails_closed_on_channel_and_output_shape(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = _root(41)
    orbits = line_point_orbits_from_automorphisms(root, ())
    with pytest.raises(ValueError, match="all public channels"):
        native.evaluate_native_contracted_third_blocks(
            root,
            orbits,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=1, channels=1),
        )
    wrong = np.empty((1,), dtype="<u4")
    with pytest.raises(native.NativeSecondMomentError, match="output"):
        native.evaluate_native_contracted_third_blocks(
            root,
            orbits,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=1, channels=3),
            output=wrong,
        )


def test_contracted_third_preflights_before_internal_block_allocation(
    compiled: native.CompiledNativeSecondMoment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _root(42)
    orbits = line_point_orbits_from_automorphisms(root, ())
    forbidden_shape = (orbits.orbit_count, orbits.orbit_count, 3, 4)
    original_empty = np.empty

    def guarded_empty(shape: object, *args: object, **kwargs: object) -> np.ndarray:
        if shape == forbidden_shape:
            raise AssertionError("quadratic output allocated before preflight")
        return original_empty(shape, *args, **kwargs)

    monkeypatch.setattr(native.np, "empty", guarded_empty)
    with pytest.raises(native.NativeSecondMomentError, match="cap"):
        native.evaluate_native_contracted_third_blocks(
            root,
            orbits,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(
                workers=1,
                channels=3,
                memory_bytes=1,
                max_rss_bytes=2,
            ),
        )


def test_contracted_third_accepts_an_empty_carrier(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = IndexedGraph(3, np.empty((0, 2), dtype=np.int64))
    orbits = line_point_orbits_from_automorphisms(root, ())
    result = native.evaluate_native_contracted_third_blocks(
        root,
        orbits,
        compiled=compiled,
        limits=native.NativeSecondMomentLimits(workers=1, channels=3),
    )
    assert result.orbit_blocks.shape == (0, 0, 3, 4)
    assert result.joint_histogram_sketch == (0, 0, 0)
    assert result.second_round.moments == (0,) * 12


def test_selected_fingerprints_match_scalar_oracle_threads_and_memmap(
    compiled: native.CompiledNativeSecondMoment,
    tmp_path: Path,
) -> None:
    root = index_graph(
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 4)],
        nodes=range(6),
    )
    orbits = line_point_orbits_from_automorphisms(root, ())
    targets = np.asarray([0, 2, 5], dtype=np.int64)
    expected = np.empty(
        (orbits.orbit_count, targets.size, len(native.MODULI)),
        dtype="<u4",
    )
    for orbit, representative in enumerate(orbits.representatives):
        for selected, target in enumerate(targets):
            signature = sparse_second_round_signature(
                root,
                int(representative),
                int(target),
            )
            for channel, modulus in enumerate(native.MODULI):
                expected[orbit, selected, channel] = second_signature_fingerprint(
                    signature,
                    modulus=modulus,
                    channel=channel,
                )

    results = []
    for workers in (1, 4):
        output = np.memmap(
            tmp_path / f"selected-{workers}.u32le",
            mode="w+",
            dtype="<u4",
            shape=expected.shape,
        )
        result = native.evaluate_native_selected_fingerprints(
            root,
            orbits,
            targets,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=workers, channels=3),
            output=output,
        )
        assert np.array_equal(result.fingerprints, expected)
        assert np.array_equal(result.selected_targets, targets)
        assert result.second_round.moments == _oracle(
            root,
            orbits,
            moduli=native.MODULI,
        )
        results.append(result)

    assert results[0].evidence_sha256 == results[1].evidence_sha256


def test_selected_fingerprint_wrapper_fails_closed_before_output_allocation(
    compiled: native.CompiledNativeSecondMoment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _root(44)
    orbits = line_point_orbits_from_automorphisms(root, ())
    targets = np.asarray([0, root.edge_count - 1], dtype=np.int64)
    shape = (orbits.orbit_count, targets.size, len(native.MODULI))

    with pytest.raises(ValueError, match="all public channels"):
        native.evaluate_native_selected_fingerprints(
            root,
            orbits,
            targets,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=1, channels=1),
        )
    for malformed in (
        np.asarray([], dtype=np.int64),
        np.asarray([1, 1], dtype=np.int64),
        np.asarray([1, 0], dtype=np.int64),
        np.asarray([-1], dtype=np.int64),
        np.asarray([root.edge_count], dtype=np.int64),
        np.asarray([0.0]),
    ):
        with pytest.raises(ValueError, match="selected targets"):
            native.evaluate_native_selected_fingerprints(
                root,
                orbits,
                malformed,
                compiled=compiled,
                limits=native.NativeSecondMomentLimits(workers=1, channels=3),
            )
    with pytest.raises(native.NativeSecondMomentError, match="output"):
        native.evaluate_native_selected_fingerprints(
            root,
            orbits,
            targets,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=1, channels=3),
            output=np.empty(shape, dtype="<u8"),
        )
    with monkeypatch.context() as context:
        context.setattr(native.sys, "byteorder", "big")
        with pytest.raises(native.NativeSecondMomentError, match="little-endian"):
            native.evaluate_native_selected_fingerprints(
                root,
                orbits,
                targets,
                compiled=compiled,
                limits=native.NativeSecondMomentLimits(workers=1, channels=3),
            )

    original_empty = np.empty

    def guarded_empty(value: object, *args: object, **kwargs: object) -> np.ndarray:
        if value == shape:
            raise AssertionError("selected output allocated before preflight")
        return original_empty(value, *args, **kwargs)

    monkeypatch.setattr(native.np, "empty", guarded_empty)
    with pytest.raises(native.NativeSecondMomentError, match="cap"):
        native.evaluate_native_selected_fingerprints(
            root,
            orbits,
            targets,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(
                workers=1,
                channels=3,
                memory_bytes=1,
                max_rss_bytes=2,
            ),
        )


def test_fused_channels_preserve_the_complete_first_channel_pushforward(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = _root(31)
    orbits = line_point_orbits_from_automorphisms(root, ())
    one = native.evaluate_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=native.NativeSecondMomentLimits(workers=4, channels=1),
    )
    three = native.evaluate_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=native.NativeSecondMomentLimits(workers=4, channels=3),
    )

    assert one.moments == three.moments[: len(native.MOMENT_ORDERS)]
    assert np.array_equal(one.first_channel_histogram, three.first_channel_histogram)
    assert one.first_channel_histogram_sha256 != three.first_channel_histogram_sha256
    with pytest.raises(ValueError, match="incomparable"):
        one.distinguished_from(three)


def test_common_neighbour_coordinates_above_uint8_remain_exact(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    leaves = 260
    root = index_graph([(0, leaf) for leaf in range(1, leaves + 1)], nodes=range(leaves + 1))
    rotation = np.arange(leaves + 1, dtype=np.int64)
    rotation[1:] = np.roll(rotation[1:], -1)
    orbits = line_point_orbits_from_automorphisms(root, (rotation,))
    assert orbits.orbit_count == 1
    assert sparse_second_round_signature(root, 0, 0)[0][3] == leaves - 1
    assert sparse_second_round_signature(root, 0, 1)[0][3] == leaves - 2

    observed = native.evaluate_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=native.NativeSecondMomentLimits(workers=4, channels=3),
    )
    assert observed.moments == _oracle(root, orbits, moduli=native.MODULI)
    assert np.array_equal(
        observed.first_channel_histogram,
        native._scalar_first_channel_histogram(root, orbits),
    )


def test_preflight_plan_is_bound_to_input_orbits_and_config(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = _root(8)
    orbits = line_point_orbits_from_automorphisms(root, ())
    one_worker = native.preflight_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=native.NativeSecondMomentLimits(workers=1),
    )
    two_workers = native.preflight_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=native.NativeSecondMomentLimits(workers=2),
    )
    three_channels = native.preflight_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=native.NativeSecondMomentLimits(workers=1, channels=3),
    )

    assert one_worker.root_vertices == root.order
    assert one_worker.line_vertices == root.edge_count
    assert len(bytes.fromhex(one_worker.endpoint_sha256)) == 32
    assert len(bytes.fromhex(one_worker.orbit_sha256)) == 32
    assert len(bytes.fromhex(one_worker.config_sha256)) == 32
    assert one_worker.endpoint_sha256 == two_workers.endpoint_sha256
    assert one_worker.orbit_sha256 == two_workers.orbit_sha256
    assert one_worker.config_sha256 != two_workers.config_sha256
    assert one_worker.digest != two_workers.digest
    assert one_worker.config_sha256 != three_channels.config_sha256
    assert one_worker.per_worker_payload_bytes < three_channels.per_worker_payload_bytes


def test_wrapper_rejects_orbits_bound_to_another_endpoint_table(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    path = index_graph([(0, 1), (1, 2), (2, 3), (3, 4)], nodes=range(5))
    star = index_graph([(0, 1), (0, 2), (0, 3), (0, 4)], nodes=range(5))
    star_orbits = line_point_orbits_from_automorphisms(star, ())
    assert path.order == star.order and path.edge_count == star.edge_count

    with pytest.raises(ValueError, match="different root|endpoint"):
        native.preflight_native_second_moments(
            path,
            star_orbits,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=1),
        )


def test_native_rejects_malformed_orbit_partition_and_resource_cap(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = _root(9)
    orbits = line_point_orbits_from_automorphisms(root, ())
    # Cross the Python dataclass boundary deliberately: this test targets the
    # independent native validation, so it constructs the kind of hostile
    # object a corrupted deserializer could otherwise hand to the wrapper.
    malformed = object.__new__(LinePointOrbits)
    object.__setattr__(malformed, "root_order", orbits.root_order)
    object.__setattr__(malformed, "line_order", orbits.line_order)
    object.__setattr__(malformed, "root_endpoints_sha256", orbits.root_endpoints_sha256)
    labels = orbits.labels.copy()
    labels[0] = 1
    object.__setattr__(malformed, "labels", labels)
    object.__setattr__(malformed, "representatives", orbits.representatives.copy())
    object.__setattr__(malformed, "sizes", orbits.sizes.copy())
    with pytest.raises(native.NativeSecondMomentError, match="orbit"):
        native.preflight_native_second_moments(
            root,
            malformed,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(workers=1),
        )

    valid_orbits = line_point_orbits_from_automorphisms(root, ())
    with pytest.raises(native.NativeSecondMomentError, match="cap"):
        native.preflight_native_second_moments(
            root,
            valid_orbits,
            compiled=compiled,
            limits=native.NativeSecondMomentLimits(
                workers=1,
                max_representative_row_states=1,
            ),
        )


def test_native_rejects_zero_config_digest_and_tampered_admitted_plan(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = _root(10)
    orbits = line_point_orbits_from_automorphisms(root, ())
    problem = native.NativeInput.from_problem(root, orbits)
    limits = native.NativeSecondMomentLimits(workers=2)
    plan = native._CNativePlan()
    endpoint_digest = np.frombuffer(bytes.fromhex(problem.endpoint_sha256), dtype=np.uint8)
    orbit_digest = np.frombuffer(bytes.fromhex(problem.orbit_sha256), dtype=np.uint8)

    zero_digest = np.zeros(32, dtype=np.uint8)
    status = compiled.library.ilg_pair2_preflight(
        *_raw_arguments(problem, limits, endpoint_digest, orbit_digest, zero_digest),
        ctypes.byref(plan),
    )
    assert status != 0
    assert b"config binding" in compiled.library.ilg_pair2_last_error()

    valid_digest = np.arange(1, 33, dtype=np.uint8)
    status = compiled.library.ilg_pair2_preflight(
        *_raw_arguments(problem, limits, endpoint_digest, orbit_digest, valid_digest),
        ctypes.byref(plan),
    )
    assert status == 0
    plan.representative_row_states += 1
    output = np.empty(4, dtype=np.uint32)
    histogram = np.empty(native.MODULUS, dtype="<u8")
    representative_ids = np.empty(orbits.orbit_count, dtype=np.uint32)
    representative_moments = np.empty((orbits.orbit_count, 4), dtype=np.uint32)
    metrics = np.empty(4, dtype=np.uint64)
    status = compiled.library.ilg_pair2_evaluate(
        *_raw_arguments(problem, limits, endpoint_digest, orbit_digest, valid_digest),
        ctypes.byref(plan),
        native._pointer(output),
        native._pointer(histogram),
        native._pointer(representative_ids),
        native._pointer(representative_moments),
        native._pointer(metrics),
    )
    assert status != 0
    assert b"preflight plan changed" in compiled.library.ilg_pair2_last_error()


def test_c_abi_rejects_line_vertex_count_outside_exact_uint32_indexing(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = _root(11)
    orbits = line_point_orbits_from_automorphisms(root, ())
    problem = native.NativeInput.from_problem(root, orbits)
    limits = native.NativeSecondMomentLimits(workers=1)
    endpoint_digest = np.frombuffer(bytes.fromhex(problem.endpoint_sha256), dtype=np.uint8)
    orbit_digest = np.frombuffer(bytes.fromhex(problem.orbit_sha256), dtype=np.uint8)
    config_digest = np.arange(1, 33, dtype=np.uint8)
    arguments = list(_raw_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest))
    arguments[2] = 2**32
    plan = native._CNativePlan()
    status = compiled.library.ilg_pair2_preflight(*arguments, ctypes.byref(plan))
    assert status != 0
    assert b"uint32 indexing" in compiled.library.ilg_pair2_last_error()


def test_third_c_abi_rejects_zero_workers_without_dividing_by_zero(
    compiled: native.CompiledNativeSecondMoment,
) -> None:
    root = _root(43)
    orbits = line_point_orbits_from_automorphisms(root, ())
    problem = native.NativeInput.from_problem(root, orbits)
    limits = native.NativeSecondMomentLimits(workers=1, channels=3)
    endpoint_digest = np.frombuffer(bytes.fromhex(problem.endpoint_sha256), dtype=np.uint8)
    orbit_digest = np.frombuffer(bytes.fromhex(problem.orbit_sha256), dtype=np.uint8)
    config_digest = np.arange(1, 33, dtype=np.uint8)
    arguments = list(
        _raw_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest)
    )
    plan = native._CNativePlan()
    assert compiled.library.ilg_pair2_preflight(*arguments, ctypes.byref(plan)) == 0
    arguments[7] = 0
    row_width = 12
    moments = np.empty(row_width, dtype=np.uint32)
    histogram = np.empty(native.MODULUS, dtype="<u8")
    representative_ids = np.empty(orbits.orbit_count, dtype=np.uint32)
    representative_moments = np.empty(
        (orbits.orbit_count, row_width), dtype=np.uint32
    )
    metrics = np.empty(4, dtype=np.uint64)
    blocks = np.empty(
        (orbits.orbit_count, orbits.orbit_count, 3, 4), dtype="<u4"
    )
    sketch = np.empty(3, dtype=np.uint64)
    status = compiled.library.ilg_pair2_evaluate_third_blocks(
        *arguments,
        ctypes.byref(plan),
        native._pointer(moments),
        native._pointer(histogram),
        native._pointer(representative_ids),
        native._pointer(representative_moments),
        native._pointer(metrics),
        native._pointer(blocks),
        blocks.size,
        native._pointer(sketch),
        sketch.size,
    )
    assert status != 0
    assert b"workers" in compiled.library.ilg_pair2_last_error()


def test_cpp_result_comparator_rejects_incomparable_configuration(
    compiled: native.CompiledNativeSecondMoment,
    tmp_path: Path,
) -> None:
    harness = tmp_path / "compare_config.cpp"
    executable = tmp_path / "compare_config"
    harness.write_text(
        r"""#include "line_pair_second_moment_native_api.hpp"
#include <cstdint>
#include <stdexcept>

using namespace ilg_tower::pair_second_moment;

int main() {
  MomentResult left;
  left.residues = {1U, 2U, 3U, 4U};
  left.representative_ids = {0U, 1U, 2U, 3U, 4U, 5U, 6U};
  left.representative_residues.resize(28U, 0U);
  left.first_channel_histogram.resize(524287U, 0U);
  left.first_channel_histogram[0] = 49U;
  left.line_vertices = 7U;
  left.moduli = {524287U};
  left.moment_orders = {1U, 2U, 3U, 4U};
  left.token_map_version = 1U;
  left.config_sha256.fill(0x5aU);
  left.channels = 1U;
  left.moments_per_channel = 4U;
  left.point_orbits = 7U;
  left.evaluated_representatives = 7U;
  auto different_order = left;
  different_order.line_vertices = 8U;
  if (CompareMomentResults(left, different_order) != Conclusion::kDistinguished) {
    return 2;
  }
  auto different_histogram = left;
  different_histogram.first_channel_histogram[0] -= 1U;
  different_histogram.first_channel_histogram[1] += 1U;
  if (CompareMomentResults(left, different_histogram) != Conclusion::kDistinguished) {
    return 3;
  }
  auto right = left;
  right.config_sha256[11] ^= 1U;
  try {
    (void)CompareMomentResults(left, right);
  } catch (const std::invalid_argument&) {
    return 0;
  }
  return 1;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiled.build_receipt.compiler_path,
            "-std=c++20",
            "-O0",
            "-pthread",
            str(harness),
            str(native.SOURCE),
            "-I",
            str(native.HEADER.parent),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)
