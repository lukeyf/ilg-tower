from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmarks.benchmark_line_hom_bank_native import (
    MAX_NATIVE_COLUMNS,
    MODULUS,
    NATIVE_BUILD_SCHEMA,
    NATIVE_COMPILE_FLAGS,
    SOURCE,
    CompiledNativeBank,
    NativeBankLimits,
    NativeBankResourceError,
    NativeKernels,
    build_native_carrier,
    circulant_root,
    evaluate_native_bank,
    pair_shaped_synthetic_root,
    preflight_native_bank,
    synthetic_bank,
    synthetic_orbits,
)
from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_hom_bank import (
    LineHomBankLimits,
    PathHadamardBank,
    PathHadamardCandidate,
    PathHadamardNode,
    evaluate_line_hom_bank,
    path_hadamard_bank_sha256,
)


@pytest.fixture(scope="module")
def compiled() -> CompiledNativeBank:
    try:
        library = CompiledNativeBank()
    except (FileNotFoundError, RuntimeError) as error:  # pragma: no cover - toolchain CI
        pytest.skip(f"C++20 compiler is unavailable: {error}")
    yield library
    library.close()


def _reference_limits() -> LineHomBankLimits:
    return LineHomBankLimits(
        series_group_size=4,
        max_series_recurrences=4,
        max_q_scalar_matvecs=1_000_000,
        max_edge_column_updates=10_000_000_000,
        max_candidate_row_updates=10_000_000_000,
        max_estimated_peak_payload_bytes=512 * 1024**2,
        max_rss_bytes=896 * 1024**2,
        rss_headroom_bytes=1,
    )


def _native_limits(**overrides: int) -> NativeBankLimits:
    settings = {
        "series_group_size": 4,
        "max_series_recurrences": 4,
        "max_q_scalar_matvecs": 1_000_000,
        "max_edge_column_updates": 10_000_000_000,
        "max_candidate_row_updates": 10_000_000_000,
        "max_estimated_payload_bytes": 512 * 1024**2,
        "max_rss_bytes": 896 * 1024**2,
        "rss_headroom_bytes": 1,
    }
    settings.update(overrides)
    return NativeBankLimits(**settings)


def _five_wide_series_bank() -> PathHadamardBank:
    powers = (1, 2, 3, 4, 5)
    nodes = tuple(PathHadamardNode(f"S{power}", "series", (f"K{power}",), 1, 0) for power in powers)
    candidate = PathHadamardCandidate(
        "five-wide",
        tuple(node.identifier for node in nodes),
        (),
        4,
        hashlib.sha256(b"five-wide-graph").hexdigest(),
        hashlib.sha256(b"five-wide-decomposition").hexdigest(),
        "synthetic",
        0,
    )
    digest = path_hadamard_bank_sha256(powers, nodes, (candidate,), 5)
    return PathHadamardBank(powers, nodes, (candidate,), digest, 5)


def test_temporary_build_receipt_binds_source_compiler_flags_and_binary(
    compiled: CompiledNativeBank,
) -> None:
    receipt = compiled.build_receipt
    assert receipt.schema == NATIVE_BUILD_SCHEMA
    assert receipt.flags == NATIVE_COMPILE_FLAGS
    assert receipt.source_sha256 == hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert receipt.source_sha256 == receipt.verified_source_sha256
    private_source = compiled.library_path.with_name("verified_line_hom_bank_native.cpp")
    assert private_source.resolve() != SOURCE.resolve()
    assert private_source.read_bytes() == SOURCE.read_bytes()
    assert receipt.compiler_version
    assert (
        receipt.compiler_sha256
        == hashlib.sha256(Path(receipt.compiler_path).read_bytes()).hexdigest()
    )
    assert receipt.binary_sha256 == hashlib.sha256(compiled.library_path.read_bytes()).hexdigest()
    assert len(receipt.binding_sha256) == 64


@pytest.mark.parametrize("batch_size", [4, 8, 16])
@pytest.mark.parametrize("workers", [1, 2, 4])
def test_native_bank_matches_canonical_reference_for_all_blocks_and_threads(
    compiled: CompiledNativeBank, batch_size: int, workers: int
) -> None:
    root = circulant_root(31, 6)
    orbits = synthetic_orbits(root, 19)  # exercises a non-full tail block
    bank = synthetic_bank()
    reference = evaluate_line_hom_bank(
        root,
        orbits,
        bank,
        modulus=MODULUS,
        backend="numpy",
        batch_size=4,
        limits=_reference_limits(),
    )
    observed = evaluate_native_bank(
        root,
        orbits,
        bank,
        compiled=compiled,
        batch_size=batch_size,
        workers=workers,
        limits=_native_limits(),
    )
    np.testing.assert_array_equal(observed.values.astype(np.uint64), reference.values)
    np.testing.assert_array_equal(
        observed.contributions.astype(np.uint64), reference.orbit_contributions
    )
    assert observed.plan.admitted is True
    assert observed.plan.batch_size == batch_size
    assert observed.plan.workers == workers
    assert observed.plan.max_series_group_width == 2
    assert observed.plan.max_native_columns == 2 * batch_size
    assert observed.native_build_sha256 == compiled.build_receipt.binding_sha256


def test_native_sparse_and_pointwise_primitives_are_exact(
    compiled: CompiledNativeBank,
) -> None:
    root = circulant_root(29, 8)
    carrier = build_native_carrier(root)
    kernels = NativeKernels(
        compiled,
        carrier,
        workers=4,
        max_rss_bytes=896 * 1024**2,
    )
    generator = np.random.default_rng(20260815)
    columns = 16
    vertex = generator.integers(0, MODULUS, (root.order, columns), dtype=np.uint32)
    seed = generator.integers(0, MODULUS, (root.order, columns), dtype=np.uint32)
    edge = generator.integers(0, MODULUS, (root.edge_count, columns), dtype=np.uint32)
    left = root.endpoints[:, 0]
    right = root.endpoints[:, 1]

    expected_q = carrier.degrees.astype(np.uint64)[:, None] * vertex
    np.add.at(expected_q, left, vertex[right])
    np.add.at(expected_q, right, vertex[left])
    expected_q %= MODULUS
    np.testing.assert_array_equal(kernels.q(vertex), expected_q.astype(np.uint32))
    with pytest.raises(ValueError, match="alias"):
        kernels.q(vertex, vertex)

    coefficient = pow(-2, 3, MODULUS)
    expected_recurrence = (
        expected_q + coefficient * seed.astype(np.uint64) + 2 * MODULUS - 2 * vertex
    ) % MODULUS
    recurrence = np.empty_like(vertex)
    kernels.q_recurrence(vertex, seed, coefficient, recurrence)
    np.testing.assert_array_equal(recurrence, expected_recurrence.astype(np.uint32))
    with pytest.raises(ValueError, match="alias"):
        kernels.q_recurrence(vertex, seed, coefficient, vertex)

    expected_b = np.zeros((root.order, columns), dtype=np.uint64)
    np.add.at(expected_b, left, edge)
    np.add.at(expected_b, right, edge)
    expected_b %= MODULUS
    np.testing.assert_array_equal(kernels.incidence(edge), expected_b.astype(np.uint32))

    expected_bt = (
        vertex[left].astype(np.uint64) + vertex[right] + coefficient * edge.astype(np.uint64)
    ) % MODULUS
    np.testing.assert_array_equal(
        kernels.transpose_affine(vertex, edge, coefficient), expected_bt.astype(np.uint32)
    )

    other = generator.integers(0, MODULUS, edge.shape, dtype=np.uint32)
    product = (edge.astype(np.uint64) * other) % MODULUS
    observed_product = kernels.hadamard(edge, other)
    np.testing.assert_array_equal(observed_product, product.astype(np.uint32))
    expected_sums = product.sum(axis=0, dtype=np.uint64) % MODULUS
    np.testing.assert_array_equal(kernels.column_sums(observed_product), expected_sums)
    np.testing.assert_array_equal(kernels.column_dot_sums(edge, other), expected_sums)
    factors = generator.integers(0, MODULUS, columns, dtype=np.uint32)
    mutable = np.asarray(expected_sums, dtype=np.uint32)
    kernels.multiply_columns(mutable, factors)
    np.testing.assert_array_equal(
        mutable, (expected_sums * factors.astype(np.uint64) % MODULUS).astype(np.uint32)
    )

    # Validation must precede uint32 coercion: 2^32+1 would otherwise wrap to
    # the valid-looking residue one.
    wrapped_vertex = np.full(vertex.shape, 2**32 + 1, dtype=np.uint64)
    wrapped_edge = np.full(edge.shape, 2**32 + 1, dtype=np.uint64)
    wrapped_factors = np.full(columns, 2**32 + 1, dtype=np.uint64)
    with pytest.raises(ValueError, match="not reduced"):
        kernels.q(wrapped_vertex)
    with pytest.raises(ValueError, match="not reduced"):
        kernels.hadamard(wrapped_edge, edge)
    with pytest.raises(ValueError, match="not reduced"):
        kernels.column_dot_sums(wrapped_edge, edge)
    with pytest.raises(ValueError, match="not reduced"):
        kernels.multiply_columns(mutable, wrapped_factors)


@pytest.mark.parametrize(
    "coefficient",
    [-1, MODULUS, 2**32 + 1, True, np.int64(1), 1.0, "1"],
)
def test_native_scalar_residue_boundary_rejects_before_ctypes(
    compiled: CompiledNativeBank, coefficient: object
) -> None:
    root = circulant_root(17, 4)
    carrier = build_native_carrier(root)
    kernels = NativeKernels(
        compiled,
        carrier,
        workers=1,
        max_rss_bytes=896 * 1024**2,
    )
    vertex = np.ones((root.order, 4), dtype=np.uint32)
    edge = np.ones((root.edge_count, 4), dtype=np.uint32)
    output = np.empty_like(vertex)
    with pytest.raises(ValueError, match="coefficient"):
        kernels.q_recurrence(vertex, vertex, coefficient, output)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="coefficient"):
        kernels.transpose_affine(vertex, edge, coefficient)  # type: ignore[arg-type]


@pytest.mark.parametrize("coefficient", [0, MODULUS - 1])
def test_native_scalar_residue_boundary_accepts_endpoints(
    compiled: CompiledNativeBank, coefficient: int
) -> None:
    root = circulant_root(17, 4)
    carrier = build_native_carrier(root)
    kernels = NativeKernels(
        compiled,
        carrier,
        workers=1,
        max_rss_bytes=896 * 1024**2,
    )
    vertex = np.ones((root.order, 4), dtype=np.uint32)
    edge = np.ones((root.edge_count, 4), dtype=np.uint32)
    q_value = kernels.q(vertex).astype(np.uint64)
    recurrence = np.empty_like(vertex)
    kernels.q_recurrence(vertex, vertex, coefficient, recurrence)
    expected_recurrence = (
        q_value + coefficient * vertex.astype(np.uint64) + 2 * MODULUS - 2 * vertex
    ) % MODULUS
    np.testing.assert_array_equal(recurrence, expected_recurrence.astype(np.uint32))
    expected_projection = (
        vertex[root.endpoints[:, 0]].astype(np.uint64)
        + vertex[root.endpoints[:, 1]]
        + coefficient * edge.astype(np.uint64)
    ) % MODULUS
    np.testing.assert_array_equal(
        kernels.transpose_affine(vertex, edge, coefficient),
        expected_projection.astype(np.uint32),
    )


def test_native_full_phc_witness_bank_matches_reference(
    compiled: CompiledNativeBank,
) -> None:
    from experiments.brec.audit_pair354_phc_witness_bank import build_bank

    root = circulant_root(17, 4)
    orbits = synthetic_orbits(root, 7)
    bank = build_bank()[0]
    reference_limits = LineHomBankLimits(
        series_group_size=4,
        max_series_recurrences=32,
        max_q_scalar_matvecs=1_000_000,
        max_edge_column_updates=10_000_000_000,
        max_candidate_row_updates=10_000_000_000,
        max_estimated_peak_payload_bytes=512 * 1024**2,
        max_rss_bytes=896 * 1024**2,
        rss_headroom_bytes=1,
    )
    reference = evaluate_line_hom_bank(
        root,
        orbits,
        bank,
        modulus=MODULUS,
        backend="numpy",
        batch_size=4,
        limits=reference_limits,
    )
    native = evaluate_native_bank(
        root,
        orbits,
        bank,
        compiled=compiled,
        batch_size=8,
        workers=4,
        limits=NativeBankLimits(
            max_q_scalar_matvecs=1_000_000,
            max_edge_column_updates=10_000_000_000,
            max_candidate_row_updates=10_000_000_000,
            max_estimated_payload_bytes=512 * 1024**2,
            max_rss_bytes=896 * 1024**2,
            rss_headroom_bytes=1,
        ),
    )
    np.testing.assert_array_equal(native.values.astype(np.uint64), reference.values)
    np.testing.assert_array_equal(
        native.contributions.astype(np.uint64), reference.orbit_contributions
    )


def test_native_full_theta_completion_core_matches_reference_and_pair_plan(
    compiled: CompiledNativeBank,
) -> None:
    from experiments.brec.audit_pair354_theta_completion_bank import (
        build_cycle_neighbor_core_bank,
    )

    bank = build_cycle_neighbor_core_bank()
    root = circulant_root(17, 4)
    orbits = synthetic_orbits(root, 7)
    reference = evaluate_line_hom_bank(
        root,
        orbits,
        bank,
        modulus=MODULUS,
        backend="numpy",
        batch_size=4,
        limits=LineHomBankLimits(
            max_series_recurrences=20,
            max_q_scalar_matvecs=1_000_000,
            max_edge_column_updates=10_000_000_000,
            max_candidate_row_updates=10_000_000_000,
            max_estimated_peak_payload_bytes=512 * 1024**2,
            max_rss_bytes=896 * 1024**2,
            rss_headroom_bytes=1,
        ),
    )
    native = evaluate_native_bank(
        root,
        orbits,
        bank,
        compiled=compiled,
        batch_size=8,
        workers=4,
        limits=NativeBankLimits(
            max_series_recurrences=20,
            max_q_scalar_matvecs=1_000_000,
            max_edge_column_updates=10_000_000_000,
            max_candidate_row_updates=10_000_000_000,
            max_estimated_payload_bytes=512 * 1024**2,
            max_rss_bytes=896 * 1024**2,
            rss_headroom_bytes=1,
        ),
    )
    np.testing.assert_array_equal(native.values.astype(np.uint64), reference.values)
    np.testing.assert_array_equal(
        native.contributions.astype(np.uint64), reference.orbit_contributions
    )

    pair_root = pair_shaped_synthetic_root()
    pair_plan = preflight_native_bank(
        pair_root,
        synthetic_orbits(pair_root, 1_061),
        bank,
        batch_size=8,
        workers=4,
        limits=NativeBankLimits(
            max_series_recurrences=20,
            max_candidate_row_updates=100_000_000_000,
        ),
        observed_peak_rss_bytes=0,
    )
    assert pair_plan.admitted is True
    assert pair_plan.q_scalar_matvecs == 68_965
    assert pair_plan.edge_column_updates == 174_900_884_520
    assert pair_plan.candidate_row_updates == 69_620_740_440


def test_native_preflight_refuses_arithmetic_work_and_memory_hazards(
    compiled: CompiledNativeBank,
) -> None:
    bank = synthetic_bank()

    star_edges = np.column_stack(
        (
            np.zeros(4_100, dtype=np.int64),
            np.arange(1, 4_101, dtype=np.int64),
        )
    )
    star = IndexedGraph(4_101, star_edges)
    arithmetic = preflight_native_bank(
        star,
        synthetic_orbits(star, 1),
        bank,
        batch_size=4,
        workers=1,
        limits=_native_limits(),
        observed_peak_rss_bytes=0,
    )
    assert arithmetic.arithmetic_safe is False
    assert any("overflow" in reason for reason in arithmetic.rejection_reasons)

    root = circulant_root(31, 6)
    orbits = synthetic_orbits(root, 19)
    work = preflight_native_bank(
        root,
        orbits,
        bank,
        batch_size=4,
        workers=1,
        limits=_native_limits(
            max_q_scalar_matvecs=1,
            max_edge_column_updates=1,
            max_candidate_row_updates=1,
        ),
        observed_peak_rss_bytes=0,
    )
    assert work.work_safe is False
    assert len(work.rejection_reasons) >= 3

    memory_limits = _native_limits(
        max_estimated_payload_bytes=1,
        max_rss_bytes=1,
        rss_headroom_bytes=0,
    )
    memory = preflight_native_bank(
        root,
        orbits,
        bank,
        batch_size=16,
        workers=4,
        limits=memory_limits,
        observed_peak_rss_bytes=0,
    )
    assert memory.memory_safe is False
    with pytest.raises(NativeBankResourceError):
        evaluate_native_bank(
            root,
            orbits,
            bank,
            compiled=compiled,
            batch_size=16,
            workers=4,
            limits=memory_limits,
        )


def test_native_preflight_refuses_five_wide_batch_sixteen_group(
    compiled: CompiledNativeBank,
) -> None:
    root = circulant_root(17, 4)
    orbits = synthetic_orbits(root, 7)
    bank = _five_wide_series_bank()
    limits = _native_limits(series_group_size=5, max_series_recurrences=5)
    refused = preflight_native_bank(
        root,
        orbits,
        bank,
        batch_size=16,
        workers=4,
        limits=limits,
        observed_peak_rss_bytes=0,
    )
    assert refused.max_series_group_width == 5
    assert refused.max_native_columns == 80
    assert refused.max_native_columns > MAX_NATIVE_COLUMNS
    assert refused.kernel_width_safe is False
    assert refused.admitted is False
    assert any("same-level/same-power" in reason for reason in refused.rejection_reasons)
    with pytest.raises(NativeBankResourceError, match="same-level/same-power"):
        evaluate_native_bank(
            root,
            orbits,
            bank,
            compiled=compiled,
            batch_size=16,
            workers=4,
            limits=limits,
        )
