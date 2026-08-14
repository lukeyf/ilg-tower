from __future__ import annotations

import hashlib

import numpy as np

from experiments.benchmarks.benchmark_line_hom_bank_native import (
    MODULUS,
    CompiledNativeBank,
    NativeBankLimits,
    circulant_root,
    evaluate_native_bank,
    synthetic_orbits,
)
from experiments.benchmarks.line_hom_cycle_reroot import (
    CycleNeighborLimits,
    dense_cycle_neighbor_reference,
    evaluate_six_cycle_roots,
    preflight_cycle_neighbor_reroot,
    preflight_six_cycle_roots,
)
from experiments.brec.audit_pair354_theta_completion_bank import (
    build_bank,
    build_cycle_neighbor_core_bank,
)


def _line_adjacency(endpoints: np.ndarray) -> np.ndarray:
    left = endpoints[:, None, :]
    right = endpoints[None, :, :]
    adjacency = np.any(left[:, :, :, None] == right[:, :, None, :], axis=(2, 3))
    np.fill_diagonal(adjacency, False)
    return adjacency.astype(np.int64)


def test_cycle_neighbor_native_transport_matches_dense_exact_oracle() -> None:
    root = circulant_root(12, 2)
    orbits = synthetic_orbits(root, root.edge_count)
    rng = np.random.default_rng(354)
    core = rng.integers(0, MODULUS, size=(7, root.edge_count), dtype=np.uint32)
    binding = hashlib.sha256(b"synthetic-cycle-neighbor-binding").hexdigest()
    limits = CycleNeighborLimits(
        max_support_updates=1_000_000,
        max_edge_column_updates=1_000_000,
        max_estimated_payload_bytes=64 * 1024**2,
        max_rss_bytes=896 * 1024**2,
        rss_headroom_bytes=8 * 1024**2,
    )

    plan = preflight_cycle_neighbor_reroot(
        root,
        orbits,
        core,
        binding_sha256=binding,
        batch_size=4,
        workers=2,
        limits=limits,
        observed_peak_rss_bytes=0,
    )
    assert plan.admitted
    assert plan.adjacent_support_entries == 2 * root.edge_count
    assert plan.support_updates == core.shape[0] * 2 * root.edge_count
    fused_plan = preflight_six_cycle_roots(
        root,
        orbits,
        core,
        binding_sha256=binding,
        batch_size=4,
        workers=2,
        limits=limits,
        observed_peak_rss_bytes=0,
    )
    expected_missing = (
        4 * core.shape[0] * (orbits.orbit_count + plan.maximum_line_degree_at_representative)
    )
    assert fused_plan.output_payload_bytes - plan.output_payload_bytes == 4 * core.size
    assert (
        fused_plan.estimated_payload_bytes - plan.estimated_payload_bytes - 4 * 4 * root.edge_count
        == expected_missing
    )

    with CompiledNativeBank() as compiled:
        result = evaluate_six_cycle_roots(
            root,
            orbits,
            core,
            binding_sha256=binding,
            compiled=compiled,
            batch_size=4,
            workers=2,
            limits=limits,
        )

    reference = dense_cycle_neighbor_reference(_line_adjacency(root.endpoints), core)
    np.testing.assert_array_equal(result.neighbor_contributions, reference)
    expected_totals = np.sum(reference.astype(np.uint64), axis=1) % MODULUS
    np.testing.assert_array_equal(result.neighbor_values, expected_totals.astype(np.uint32))
    adjacency = _line_adjacency(root.endpoints).astype(object)
    diagonal_six = np.diag(np.linalg.matrix_power(adjacency, 6)).astype(np.uint64)
    attachment = (core.astype(np.uint64) * diagonal_six[None, :]) % MODULUS
    np.testing.assert_array_equal(result.attachment_contributions, attachment.astype(np.uint32))
    np.testing.assert_array_equal(
        result.attachment_values,
        (np.sum(attachment, axis=1) % MODULUS).astype(np.uint32),
    )
    np.testing.assert_array_equal(result.attachment_values, result.neighbor_values)
    assert result.plan.binding_sha256 == binding
    assert len(result.neighbor_contribution_sha256) == 64
    assert len(result.attachment_contribution_sha256) == 64


def test_cycle_neighbor_preflight_rejects_work_and_shape_violations() -> None:
    root = circulant_root(10, 2)
    orbits = synthetic_orbits(root, root.edge_count)
    binding = "ab" * 32
    core = np.ones((3, root.edge_count), dtype=np.uint32)
    plan = preflight_cycle_neighbor_reroot(
        root,
        orbits,
        core,
        binding_sha256=binding,
        batch_size=4,
        workers=1,
        limits=CycleNeighborLimits(
            max_support_updates=1,
            max_edge_column_updates=1,
            max_estimated_payload_bytes=1,
            max_rss_bytes=1,
            rss_headroom_bytes=0,
        ),
        observed_peak_rss_bytes=0,
    )
    assert not plan.admitted
    assert len(plan.rejection_reasons) == 4

    try:
        preflight_cycle_neighbor_reroot(
            root,
            orbits,
            core[:, :-1],
            binding_sha256=binding,
            batch_size=4,
            workers=1,
        )
    except ValueError as error:
        assert "shape" in str(error)
    else:  # pragma: no cover
        raise AssertionError("bad core shape was admitted")


def test_fused_roots_match_full_bank_and_root_sum_identity() -> None:
    root = circulant_root(10, 2)
    orbits = synthetic_orbits(root, root.edge_count)
    full = build_bank()[0].prefix(3)
    core = build_cycle_neighbor_core_bank().prefix(3)
    native_limits = NativeBankLimits(
        max_candidate_row_updates=1_000_000,
        max_edge_column_updates=10_000_000,
        max_estimated_payload_bytes=64 * 1024**2,
        max_rss_bytes=896 * 1024**2,
        rss_headroom_bytes=8 * 1024**2,
    )
    reroot_limits = CycleNeighborLimits(
        max_support_updates=1_000_000,
        max_edge_column_updates=1_000_000,
        max_estimated_payload_bytes=64 * 1024**2,
        max_rss_bytes=896 * 1024**2,
        rss_headroom_bytes=8 * 1024**2,
    )
    with CompiledNativeBank() as compiled:
        core_result = evaluate_native_bank(
            root,
            orbits,
            core,
            compiled=compiled,
            batch_size=4,
            workers=2,
            limits=native_limits,
        )
        full_result = evaluate_native_bank(
            root,
            orbits,
            full,
            compiled=compiled,
            batch_size=4,
            workers=2,
            limits=native_limits,
        )
        roots = evaluate_six_cycle_roots(
            root,
            orbits,
            core_result.contributions,
            binding_sha256=full.bank_sha256,
            compiled=compiled,
            batch_size=4,
            workers=2,
            limits=reroot_limits,
        )

    np.testing.assert_array_equal(roots.attachment_contributions, full_result.contributions)
    np.testing.assert_array_equal(roots.attachment_values, full_result.values)
    np.testing.assert_array_equal(roots.neighbor_values, full_result.values)
