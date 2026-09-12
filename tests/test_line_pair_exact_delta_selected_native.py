from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.benchmarks import benchmark_line_pair_second_moment_native as native
from ilg_tower.graphs import IndexedGraph, index_graph
from ilg_tower.line_pair_round import (
    LinePointOrbits,
    line_point_orbits_from_automorphisms,
)
from ilg_tower.line_pair_second_round import (
    second_signature_fingerprint,
    sparse_second_round_signature,
)
from ilg_tower.line_pair_third_screen import joint_fingerprint_key

SPECIALIZED_SOURCE = native.SOURCE.with_name("line_pair_exact_delta_selected_native.cpp")
_VOID = ctypes.c_void_p


@pytest.fixture(scope="module")
def selected_library(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ctypes.CDLL]:
    compiler = shutil.which("clang++")
    if compiler is None:
        pytest.skip("clang++ is required for the selected-state native audit")
    output = tmp_path_factory.mktemp("selected-native") / (
        "selected.dylib" if sys.platform == "darwin" else "selected.so"
    )
    subprocess.run(
        [
            compiler,
            *native.NATIVE_COMPILE_FLAGS,
            str(SPECIALIZED_SOURCE),
            "-I",
            str(SPECIALIZED_SOURCE.parent),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(output))
    # The specialized translation unit includes the production kernel, so it
    # must expose and satisfy the complete production v2 ABI as well.
    native.configure_native_library(library)
    library.ilg_pair2_selected_joint_keys.argtypes = [
        ctypes.c_uint32,
        _VOID,
        ctypes.c_uint64,
        _VOID,
        ctypes.c_uint32,
        _VOID,
        ctypes.c_uint64,
        ctypes.c_uint32,
        _VOID,
        _VOID,
    ]
    library.ilg_pair2_selected_joint_keys.restype = ctypes.c_int
    yield library


def _cases() -> tuple[tuple[str, IndexedGraph, LinePointOrbits], ...]:
    path = index_graph([(vertex, vertex + 1) for vertex in range(6)], nodes=range(7))
    path_reflection = np.arange(6, -1, -1, dtype=np.int64)

    cycle_order = 7
    cycle = index_graph(
        [(vertex, (vertex + 1) % cycle_order) for vertex in range(cycle_order)],
        nodes=range(cycle_order),
    )
    cycle_rotation = np.asarray(
        [(vertex + 1) % cycle_order for vertex in range(cycle_order)],
        dtype=np.int64,
    )

    star_leaves = 9
    star = index_graph(
        [(0, leaf) for leaf in range(1, star_leaves + 1)],
        nodes=range(star_leaves + 1),
    )
    star_rotation = np.arange(star_leaves + 1, dtype=np.int64)
    star_rotation[1:] = np.roll(star_rotation[1:], -1)

    matching = index_graph([(0, 1), (2, 3), (4, 5)], nodes=range(6))
    triangle_tail = index_graph(
        [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)],
        nodes=range(5),
    )
    random_cases = []
    for seed in range(3):
        rng = np.random.default_rng(354_900 + seed)
        order = 6 + seed
        edges = {(vertex, vertex + 1) for vertex in range(order - 1)}
        edges.update(
            (left, right)
            for left in range(order)
            for right in range(left + 1, order)
            if rng.random() < 0.38
        )
        root = index_graph(sorted(edges), nodes=range(order))
        random_cases.append(
            (
                f"random-{seed}",
                root,
                line_point_orbits_from_automorphisms(root, ()),
            )
        )
    return (
        (
            "path-reflection",
            path,
            line_point_orbits_from_automorphisms(path, (path_reflection,)),
        ),
        (
            "cycle-rotation",
            cycle,
            line_point_orbits_from_automorphisms(cycle, (cycle_rotation,)),
        ),
        (
            "star-rotation",
            star,
            line_point_orbits_from_automorphisms(star, (star_rotation,)),
        ),
        ("matching", matching, line_point_orbits_from_automorphisms(matching, ())),
        (
            "triangle-tail",
            triangle_tail,
            line_point_orbits_from_automorphisms(triangle_tail, ()),
        ),
        *random_cases,
    )


def _all_references(root: IndexedGraph, orbits: LinePointOrbits) -> np.ndarray:
    values = np.arange(orbits.orbit_count * root.edge_count, dtype="<u4")
    values.flags.writeable = False
    return values


def _oracle_keys(
    root: IndexedGraph,
    orbits: LinePointOrbits,
    references: np.ndarray,
) -> np.ndarray:
    keys = np.empty(references.size, dtype="<u8")
    for position, raw_reference in enumerate(references):
        reference = int(raw_reference)
        orbit, target = divmod(reference, root.edge_count)
        signature = sparse_second_round_signature(
            root,
            int(orbits.representatives[orbit]),
            target,
        )
        residues = tuple(
            second_signature_fingerprint(
                signature,
                modulus=modulus,
                channel=channel,
            )
            for channel, modulus in enumerate(native.MODULI)
        )
        keys[position] = joint_fingerprint_key(residues)
    keys.flags.writeable = False
    return keys


def _selected_keys(
    library: ctypes.CDLL,
    root: IndexedGraph,
    orbits: LinePointOrbits,
    references: np.ndarray,
    *,
    workers: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    endpoints = np.ascontiguousarray(root.endpoints, dtype="<u4")
    representatives = np.ascontiguousarray(orbits.representatives, dtype="<u4")
    refs = np.ascontiguousarray(references, dtype="<u4")
    output = np.full(refs.size, np.iinfo(np.uint64).max, dtype="<u8")
    metrics = np.full(4, np.iinfo(np.uint64).max, dtype="<u8")
    status = library.ilg_pair2_selected_joint_keys(
        root.order,
        native._pointer(endpoints),
        root.edge_count,
        native._pointer(representatives),
        representatives.size,
        native._pointer(refs),
        refs.size,
        workers,
        native._pointer(output),
        native._pointer(metrics),
    )
    return int(status), output, metrics


def _generic_selected_fingerprints(
    library: ctypes.CDLL,
    root: IndexedGraph,
    orbits: LinePointOrbits,
    *,
    workers: int,
) -> np.ndarray:
    limits = native.NativeSecondMomentLimits(workers=workers, channels=len(native.MODULI))
    problem = native.NativeInput.from_problem(root, orbits)
    problem.validate_bindings()
    endpoint_digest = native._digest_array(problem.endpoint_sha256)
    orbit_digest = native._digest_array(problem.orbit_sha256)
    config_digest = native._config_digest_array(limits)
    arguments = native._native_arguments(
        problem,
        limits,
        endpoint_digest,
        orbit_digest,
        config_digest,
    )
    plan = native._CNativePlan()
    assert library.ilg_pair2_preflight(*arguments, ctypes.byref(plan)) == 0

    targets = np.arange(root.edge_count, dtype="<u4")
    fingerprints = np.empty(
        (orbits.orbit_count, targets.size, len(native.MODULI)),
        dtype="<u4",
    )
    moments = np.empty(len(native.MODULI) * len(native.MOMENT_ORDERS), dtype="<u4")
    histogram = np.empty(native.MODULUS, dtype="<u8")
    representative_ids = np.empty(orbits.orbit_count, dtype="<u4")
    representative_moments = np.empty(
        (orbits.orbit_count, len(native.MODULI) * len(native.MOMENT_ORDERS)),
        dtype="<u4",
    )
    metrics = np.empty(4, dtype="<u8")
    status = library.ilg_pair2_evaluate_selected_fingerprints(
        *arguments,
        ctypes.byref(plan),
        native._pointer(moments),
        native._pointer(histogram),
        native._pointer(representative_ids),
        native._pointer(representative_moments),
        native._pointer(metrics),
        native._pointer(targets),
        targets.size,
        native._pointer(fingerprints),
        fingerprints.size,
    )
    assert status == 0, library.ilg_pair2_last_error()
    return fingerprints


def _compiled_view(library: ctypes.CDLL) -> SimpleNamespace:
    return SimpleNamespace(
        library=library,
        build_receipt=SimpleNamespace(binding_sha256="ab" * 32),
    )


def test_every_specialized_key_matches_literal_scalar_oracle_and_threads(
    selected_library: ctypes.CDLL,
) -> None:
    for name, root, orbits in _cases():
        references = _all_references(root, orbits)
        expected = _oracle_keys(root, orbits, references)
        one_status, one, one_metrics = _selected_keys(
            selected_library,
            root,
            orbits,
            references,
            workers=1,
        )
        four_status, four, four_metrics = _selected_keys(
            selected_library,
            root,
            orbits,
            references,
            workers=4,
        )
        assert one_status == four_status == 0, name
        assert np.array_equal(one, expected), name
        assert np.array_equal(four, expected), name
        assert np.array_equal(one, four), name
        assert int(one_metrics[0]) == int(four_metrics[0]) == references.size
        assert int(one_metrics[2]) == int(four_metrics[2]) > 0
        assert int(one_metrics[3]) == int(four_metrics[3]) == root.edge_count


def test_specialized_keys_match_production_generic_selected_fingerprints(
    selected_library: ctypes.CDLL,
) -> None:
    for name, root, orbits in _cases():
        references = _all_references(root, orbits)
        status, specialized, _ = _selected_keys(
            selected_library,
            root,
            orbits,
            references,
            workers=4,
        )
        assert status == 0, name
        generic = _generic_selected_fingerprints(
            selected_library,
            root,
            orbits,
            workers=4,
        )
        packed = np.empty(references.size, dtype="<u8")
        for position, residues in enumerate(generic.reshape(-1, len(native.MODULI))):
            packed[position] = joint_fingerprint_key(
                tuple(int(value) for value in residues)
            )
        assert np.array_equal(specialized, packed), name


def test_generic_python_wrapper_matches_scalar_threads_and_memmap(
    selected_library: ctypes.CDLL,
    tmp_path: Path,
) -> None:
    _, root, orbits = _cases()[0]
    targets = np.asarray([0, 2, root.edge_count - 1], dtype=np.int64)
    expected = np.empty((orbits.orbit_count, targets.size, len(native.MODULI)), dtype="<u4")
    for orbit, representative in enumerate(orbits.representatives):
        for target_index, target in enumerate(targets):
            signature = sparse_second_round_signature(
                root,
                int(representative),
                int(target),
            )
            expected[orbit, target_index, :] = [
                second_signature_fingerprint(
                    signature,
                    modulus=modulus,
                    channel=channel,
                )
                for channel, modulus in enumerate(native.MODULI)
            ]

    one = native.evaluate_native_selected_fingerprints(
        root,
        orbits,
        targets,
        compiled=_compiled_view(selected_library),
        limits=native.NativeSecondMomentLimits(workers=1, channels=3),
    )
    path = tmp_path / "selected.u32le"
    mapped = np.memmap(path, mode="w+", dtype="<u4", shape=expected.shape)
    four = native.evaluate_native_selected_fingerprints(
        root,
        orbits,
        targets,
        compiled=_compiled_view(selected_library),
        limits=native.NativeSecondMomentLimits(workers=4, channels=3),
        output=mapped,
    )
    assert np.array_equal(one.fingerprints, expected)
    assert np.array_equal(four.fingerprints, expected)
    assert np.array_equal(one.fingerprints, four.fingerprints)
    assert one.selected_targets.flags.writeable is False
    assert four.fingerprints.flags.writeable is False
    del mapped
    reopened = np.memmap(path, mode="r", dtype="<u4", shape=expected.shape)
    assert np.array_equal(reopened, expected)


def test_generic_python_wrapper_rejects_shape_range_and_cap_before_output(
    selected_library: ctypes.CDLL,
) -> None:
    _, root, orbits = _cases()[0]
    compiled = _compiled_view(selected_library)
    limits = native.NativeSecondMomentLimits(workers=1, channels=3)
    for targets in ([1, 1], [-1], [root.edge_count]):
        with pytest.raises(ValueError, match="selected targets"):
            native.evaluate_native_selected_fingerprints(
                root,
                orbits,
                targets,
                compiled=compiled,
                limits=limits,
            )
    wrong_endian = np.empty((orbits.orbit_count, 1, 3), dtype=">u4")
    with pytest.raises(native.NativeSecondMomentError, match="little-endian"):
        native.evaluate_native_selected_fingerprints(
            root,
            orbits,
            [0],
            compiled=compiled,
            limits=limits,
            output=wrong_endian,
        )

    plan = native.preflight_native_second_moments(
        root,
        orbits,
        compiled=compiled,
        limits=limits,
    )
    selected_bytes = orbits.orbit_count * 3 * 4 + 4
    capped = native.NativeSecondMomentLimits(
        workers=1,
        channels=3,
        memory_bytes=plan.estimated_peak_payload_bytes + selected_bytes - 1,
        max_rss_bytes=limits.max_rss_bytes,
    )
    with pytest.raises(native.NativeSecondMomentError, match="memory cap"):
        native.evaluate_native_selected_fingerprints(
            root,
            orbits,
            [0],
            compiled=compiled,
            limits=capped,
        )


def test_generic_python_wrapper_rejects_non_little_endian_host(
    selected_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, root, orbits = _cases()[0]
    monkeypatch.setattr(native.sys, "byteorder", "big")
    with pytest.raises(native.NativeSecondMomentError, match="little-endian host"):
        native.evaluate_native_selected_fingerprints(
            root,
            orbits,
            [0],
            compiled=_compiled_view(selected_library),
            limits=native.NativeSecondMomentLimits(workers=1, channels=3),
        )


def test_noncartesian_selected_reference_subset_preserves_order_and_values(
    selected_library: ctypes.CDLL,
) -> None:
    _, root, orbits = _cases()[0]
    edge_count = root.edge_count
    references = np.asarray(
        sorted(
            {
                0,
                edge_count - 1,
                edge_count,
                2 * edge_count + edge_count // 2,
                orbits.orbit_count * edge_count - 1,
            }
        ),
        dtype="<u4",
    )
    status, observed, metrics = _selected_keys(
        selected_library,
        root,
        orbits,
        references,
        workers=4,
    )
    assert status == 0
    assert np.array_equal(observed, _oracle_keys(root, orbits, references))
    assert int(metrics[0]) == references.size
    assert int(metrics[3]) == len(np.unique(references % edge_count))


def test_specialized_common_neighbour_coordinates_at_uint8_cap_are_exact(
    selected_library: ctypes.CDLL,
) -> None:
    leaves = 256
    root = index_graph([(0, leaf) for leaf in range(1, leaves + 1)], nodes=range(leaves + 1))
    rotation = np.arange(leaves + 1, dtype=np.int64)
    rotation[1:] = np.roll(rotation[1:], -1)
    orbits = line_point_orbits_from_automorphisms(root, (rotation,))
    assert orbits.orbit_count == 1
    assert sparse_second_round_signature(root, 0, 0)[0][3] == leaves - 1
    references = np.asarray([0, 1, leaves - 1], dtype="<u4")
    status, observed, _ = _selected_keys(
        selected_library,
        root,
        orbits,
        references,
        workers=4,
    )
    assert status == 0
    assert np.array_equal(observed, _oracle_keys(root, orbits, references))

    too_many_leaves = leaves + 1
    over_cap = index_graph(
        [(0, leaf) for leaf in range(1, too_many_leaves + 1)],
        nodes=range(too_many_leaves + 1),
    )
    over_cap_orbits = line_point_orbits_from_automorphisms(over_cap, ())
    over_cap_references = np.asarray([0], dtype="<u4")
    status, _, _ = _selected_keys(
        selected_library,
        over_cap,
        over_cap_orbits,
        over_cap_references,
        workers=1,
    )
    assert status != 0
    assert b"line degree exceeds cache cap" in selected_library.ilg_pair2_last_error()


def test_specialized_c_abi_rejects_malformed_references_ranges_and_workers(
    selected_library: ctypes.CDLL,
) -> None:
    _, root, orbits = _cases()[0]
    edges = root.edge_count
    valid = np.asarray([0, edges - 1, edges], dtype="<u4")
    for malformed in (
        np.asarray([edges - 1, 0], dtype="<u4"),
        np.asarray([0, 0], dtype="<u4"),
        np.asarray([orbits.orbit_count * edges], dtype="<u4"),
    ):
        status, _, _ = _selected_keys(
            selected_library,
            root,
            orbits,
            malformed,
            workers=1,
        )
        assert status != 0

    for workers in (0, 65):
        status, _, _ = _selected_keys(
            selected_library,
            root,
            orbits,
            valid,
            workers=workers,
        )
        assert status != 0

    endpoints = np.ascontiguousarray(root.endpoints, dtype="<u4")
    bad_representatives = np.array(orbits.representatives, dtype="<u4", copy=True)
    bad_representatives[-1] = root.edge_count
    output = np.empty(valid.size, dtype="<u8")
    metrics = np.empty(4, dtype="<u8")
    status = selected_library.ilg_pair2_selected_joint_keys(
        root.order,
        native._pointer(endpoints),
        root.edge_count,
        native._pointer(bad_representatives),
        bad_representatives.size,
        native._pointer(valid),
        valid.size,
        1,
        native._pointer(output),
        native._pointer(metrics),
    )
    assert status != 0

    status = selected_library.ilg_pair2_selected_joint_keys(
        root.order,
        native._pointer(endpoints),
        root.edge_count,
        native._pointer(np.asarray(orbits.representatives, dtype="<u4")),
        orbits.orbit_count,
        None,
        1,
        1,
        native._pointer(output),
        native._pointer(metrics),
    )
    assert status != 0


def test_generic_c_abi_rejects_bad_selected_shape_pointer_and_target_order(
    selected_library: ctypes.CDLL,
) -> None:
    _, root, orbits = _cases()[0]
    limits = native.NativeSecondMomentLimits(workers=1, channels=3)
    problem = native.NativeInput.from_problem(root, orbits)
    endpoint_digest = native._digest_array(problem.endpoint_sha256)
    orbit_digest = native._digest_array(problem.orbit_sha256)
    config_digest = native._config_digest_array(limits)
    arguments = native._native_arguments(
        problem,
        limits,
        endpoint_digest,
        orbit_digest,
        config_digest,
    )
    plan = native._CNativePlan()
    assert selected_library.ilg_pair2_preflight(*arguments, ctypes.byref(plan)) == 0
    targets = np.asarray([1, 0], dtype="<u4")
    fingerprints = np.empty((orbits.orbit_count, targets.size, 3), dtype="<u4")
    moments = np.empty(12, dtype="<u4")
    histogram = np.empty(native.MODULUS, dtype="<u8")
    representative_ids = np.empty(orbits.orbit_count, dtype="<u4")
    representative_moments = np.empty((orbits.orbit_count, 12), dtype="<u4")
    metrics = np.empty(4, dtype="<u8")

    def call(*, output: object, values: int) -> int:
        return int(
            selected_library.ilg_pair2_evaluate_selected_fingerprints(
                *arguments,
                ctypes.byref(plan),
                native._pointer(moments),
                native._pointer(histogram),
                native._pointer(representative_ids),
                native._pointer(representative_moments),
                native._pointer(metrics),
                native._pointer(targets),
                targets.size,
                output,
                values,
            )
        )

    assert call(output=native._pointer(fingerprints), values=fingerprints.size) != 0
    assert b"strictly increasing" in selected_library.ilg_pair2_last_error()
    targets[:] = [0, 1]
    assert call(output=native._pointer(fingerprints), values=fingerprints.size - 1) != 0
    assert b"value count" in selected_library.ilg_pair2_last_error()
    assert call(output=None, values=fingerprints.size) != 0
    assert b"null required pointer" in selected_library.ilg_pair2_last_error()


def test_specialized_c_abi_rejects_wrapped_line_vertex_count(
    selected_library: ctypes.CDLL,
) -> None:
    _, root, orbits = _cases()[0]
    endpoints = np.ascontiguousarray(root.endpoints, dtype="<u4")
    representatives = np.ascontiguousarray(orbits.representatives, dtype="<u4")
    references = np.asarray([0], dtype="<u4")
    output = np.empty(1, dtype="<u8")
    metrics = np.empty(4, dtype="<u8")
    # This hostile advertised count would wrap when doubled.  It must be
    # rejected before constructing an endpoint span.
    wrapped_count = (1 << 63) + root.edge_count
    status = selected_library.ilg_pair2_selected_joint_keys(
        root.order,
        native._pointer(endpoints),
        wrapped_count,
        native._pointer(representatives),
        representatives.size,
        native._pointer(references),
        references.size,
        1,
        native._pointer(output),
        native._pointer(metrics),
    )
    assert status != 0
