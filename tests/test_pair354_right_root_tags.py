from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments._provenance import canonical_sha256, content_sha256, source_manifest
from experiments.brec.audit_pair354_right_root_tag_bank import audit
from experiments.brec.evaluate_pair354_right_root_tag_bank import (
    DEFAULT_BANK_RESULT,
    DEFAULT_TAG_BANK,
    REPO_ROOT,
    SOURCE_PATHS,
    Pair354RightRootTagEvaluationError,
    _cached_result_valid,
    _comparison,
    _load_production_input,
    _preflight,
    _request_sha256,
    _runtime_context,
    _side_request,
    _side_runtime_record,
    _terminate_process_tree,
    _valid_side_runtime,
    _validate_side_request,
    _watch_spawned_process,
)
from ilg_tower.right_root_tags import (
    RightRootTagLimits,
    build_right_root_tag_bank,
    combine_tagged_contributions,
    incidence_line_matvec,
    preflight_right_root_tags,
    right_root_tag_bank_record,
    rooted_tree_shapes,
)
from ilg_tower.rooted_gluing import RootedGraphInput, validate_rooted_graph


def _sleep_worker() -> None:
    time.sleep(30)


def _production_settings(mode: str = "evaluate") -> dict[str, object]:
    return {
        "pair_index": 354,
        "depth": 4,
        "mode": mode,
        "modulus": 524_287,
        "invariant_batch_size": 8,
        "cycle_batch_size": 8,
        "max_tags": 128,
        "max_combined_candidates": 4_096,
        "max_q_scalar_matvecs": 4_000,
        "max_q_block_matvecs": 512,
        "max_endpoint_column_updates": 3_500_000_000,
        "max_cycle_dot_multiplications": 1_500_000_000,
        "max_active_numeric_bytes": 128 * 1024**2,
        "max_receipt_bytes": 4 * 1024**2,
        "max_rss_bytes": 512 * 1024**2,
        "max_child_seconds": 3_600,
        "input_policy": "terminal-valid frozen PHC receipts plus pinned Burnside orbit NPZs",
        "opens_brec_object_array": False,
        "rebuilds_line_tower": False,
        "evaluates_phc_circuits": False,
        "side_execution": "strictly sequential fresh spawn children",
        "rss_monitor": "parent recursive live process-tree watchdog",
        "whole_job_rss_boundary_bytes": 1024**3,
    }


def _line_adjacency(endpoints: np.ndarray) -> np.ndarray:
    output = np.zeros((len(endpoints), len(endpoints)), dtype=np.uint64)
    for left in range(len(endpoints)):
        for right in range(left + 1, len(endpoints)):
            if set(map(int, endpoints[left])) & set(map(int, endpoints[right])):
                output[left, right] = output[right, left] = 1
    return output


def _edge_graph(identifier: str = "base_edge") -> RootedGraphInput:
    edges = ((0, 1),)
    bags = ((0, 1),)
    tree_edges: tuple[tuple[int, int], ...] = ()
    return RootedGraphInput(
        identifier=identifier,
        vertices=2,
        edges=edges,
        root=1,
        bags=bags,
        tree_edges=tree_edges,
        graph_sha256=canonical_sha256(edges),
        decomposition_sha256=canonical_sha256({"bags": bags, "tree_edges": tree_edges}),
    )


def test_canonical_tag_census_and_every_explicit_certificate() -> None:
    assert [len(rooted_tree_shapes(order)) for order in range(1, 8)] == [
        1,
        1,
        2,
        4,
        9,
        20,
        48,
    ]
    tags = build_right_root_tag_bank()
    assert len(tags) == 108
    assert sum(tag.cyclomatic_number == 0 for tag in tags) == 84
    assert sum(tag.cyclomatic_number == 1 for tag in tags) == 24
    assert {tag.family for tag in tags} == {
        "rooted_path",
        "rooted_star",
        "rooted_tree",
        "rooted_unicyclic",
    }
    assert max(tag.graph.vertices for tag in tags) == 8
    assert len({tag.identifier for tag in tags}) == len(tags)
    assert len({tag.graph.graph_sha256 for tag in tags}) == len(tags)
    for tag in tags:
        validate_rooted_graph(tag.graph)
        assert max(map(len, tag.graph.bags)) <= 3
    record = right_root_tag_bank_record()
    assert record["counts"] == {"tree": 84, "unicyclic": 24, "total": 108}
    assert record["bank_sha256"] == (
        "3930f92efbff7397579b1cffec16b986c926493407fcafa4401ff1663b47a0dd"
    )


def test_endpoint_native_block_matvec_is_literal_line_adjacency() -> None:
    # H=K4, so the six rows are the vertices of L(H).
    endpoints = np.asarray(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)), dtype=np.int64)
    values = np.asarray(
        ((1, 7, 4), (2, 8, 9), (3, 2, 5), (4, 3, 6), (5, 1, 7), (6, 4, 8)),
        dtype=np.uint64,
    )
    adjacency = _line_adjacency(endpoints)
    expected = adjacency @ values % np.uint64(101)
    observed = incidence_line_matvec(endpoints, values, 101, root_vertices=4)
    assert np.array_equal(observed, expected)
    assert np.array_equal(
        incidence_line_matvec(endpoints, values[:, 0], 101, root_vertices=4),
        expected[:, 0],
    )


def test_source_only_audit_runs_all_literal_controls() -> None:
    report = audit()
    assert report["source_only"] is True
    assert report["scope"]["evaluates_pair354"] is False
    assert report["small_graph_control"] == {
        "root_graph": "K3",
        "line_graph": "K3",
        "point_orbits": 3,
        "tags_checked": 108,
        "root_images_per_tag": 3,
        "literal_rooted_hom_counts_checked": 324,
        "right_root_product_identity_checked": True,
        "all_equal": True,
    }


def test_production_preflight_counts_and_resource_refusal() -> None:
    plan = preflight_right_root_tags(19_926, 400_110, 1_061, base_candidates=32)
    assert plan.admitted
    assert (plan.tree_tags, plan.unicyclic_tags, plan.tags) == (84, 24, 108)
    assert plan.combined_candidates == 3_456
    assert (plan.invariant_q_scalar_matvecs, plan.cycle_q_scalar_matvecs) == (37, 3_183)
    assert (plan.q_scalar_matvecs, plan.q_block_matvecs) == (3_220, 408)
    assert plan.endpoint_column_updates == 2_576_708_400
    assert plan.cycle_dot_multiplications == 1_273_550_130
    assert plan.incidence_phase_bytes == 56_683_648
    assert plan.cycle_dot_phase_bytes == 76_821_120
    assert plan.other_retained_bytes == 10_835_584
    assert plan.active_numeric_bytes == 87_656_704
    assert plan.tag_receipt_bytes_per_side == 916_704
    assert plan.residue_receipt_bytes == 55_296

    refused = preflight_right_root_tags(
        19_926,
        400_110,
        1_061,
        base_candidates=32,
        limits=RightRootTagLimits(max_tags=107),
    )
    assert not refused.admitted
    assert refused.rejection_reasons == ("108 tags exceed cap 107",)


def test_combination_is_tag_major_and_exact_modulo_prime() -> None:
    base = np.asarray(((1, 2, 3), (4, 5, 6)), dtype=np.uint64)
    tags = np.asarray(((7, 8, 9), (10, 11, 12)), dtype=np.uint64)
    weights = np.asarray((2, 3, 4), dtype=np.uint64)
    observed = combine_tagged_contributions(base, tags, weights, 101)
    expected = []
    for tag in tags:
        for row in base:
            expected.append(sum(map(int, weights * tag * row)) % 101)
    assert observed.tolist() == expected


def test_first_mismatch_reconstructs_explicit_width_two_witness() -> None:
    base = _edge_graph()
    validate_rooted_graph(base)
    problem = SimpleNamespace(closure=SimpleNamespace(rooted_graphs=(base,)))
    plan = preflight_right_root_tags(3, 3, 3, base_candidates=1)
    residues = np.zeros((2, plan.tags, 1), dtype=np.uint64)
    residues[1, 0, 0] = 1
    comparison = _comparison(problem, residues, plan)
    witness = comparison["first_positive_witness"]
    assert comparison["separated"] is True
    assert witness["priority"] == witness["tag_priority"] == witness["phc_priority"] == 0
    certificate = witness["explicit_one_point_union"]
    assert certificate["finite_simple_connected"] is True
    assert certificate["treewidth_upper_bound"] == 2
    assert certificate["tree_decomposition"]["width"] <= 2


def test_preflight_cache_binds_source_config_input_and_mode() -> None:
    plan = preflight_right_root_tags(3, 3, 3, base_candidates=1)
    settings = {"mode": "preflight", "max_rss_bytes": 1024**3, "synthetic": True}
    source = {"files": {"synthetic.py": "digest"}, "sha256": "source"}
    input_binding = {"input_sha256": "input", "synthetic": True}
    document = {
        "schema": "ilg-tower-brec-pair354-right-root-tag-evaluation-v1",
        "status": "ok",
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "input": input_binding,
        "config_sha256": "config",
        "preflight": plan.to_dict(),
        "resource_envelope": {
            "launch_peak_rss_bytes": 0,
            "active_numeric_bytes": plan.active_numeric_bytes,
            "projected_peak_rss_bytes": plan.active_numeric_bytes,
            "max_rss_bytes": 1024**3,
            "admitted": True,
            "execution": None,
            "semantics": "synthetic admitted envelope",
        },
        "tag_receipts": None,
        "tag_artifacts": None,
        "residue_receipt": None,
        "residue_artifact": None,
        "comparison": None,
        "exactness": {
            "line_adjacency": "X=B^T B-2I on the audited L3 endpoint carrier",
            "trees": "shared exact rooted-tree messages modulo the declared prime",
            "cycles": "diag(X^3), diag(X^4), and diag(X^5) by shared batched recurrences",
            "attachment": ("pointwise rooted product followed by exact orbit-size weighting"),
            "positive": "an unequal residue is a rigorous integer hom-count witness",
            "equal": "equal residues are inconclusive",
            "hashes": "physical/provenance binding only; never equality decisions",
        },
        "side_runtime": None,
        "runtime": _runtime_context(),
    }
    document["content_sha256"] = content_sha256(document)
    assert _cached_result_valid(
        document,
        settings=settings,
        input_binding=input_binding,
        source=source,
        config_sha256="config",
        problem=object(),  # unused in preflight mode
        plan=plan,
    )
    forged = deepcopy(document)
    forged["input"]["input_sha256"] = "forged"
    forged["content_sha256"] = content_sha256(forged)
    assert not _cached_result_valid(
        forged,
        settings=settings,
        input_binding=input_binding,
        source=source,
        config_sha256="config",
        problem=object(),
        plan=plan,
    )


def test_side_runtime_binds_physical_tag_digest_residue_slice_and_resource(
    tmp_path: Path,
) -> None:
    plan = preflight_right_root_tags(3, 3, 3, base_candidates=1)
    settings = {
        "mode": "evaluate",
        "max_rss_bytes": 100_000_000,
        "max_child_seconds": 60,
    }
    source = {"files": {"synthetic.py": "digest"}, "sha256": "source"}
    input_binding = {"input_sha256": "input", "synthetic": True}
    config_sha256 = canonical_sha256({"settings": settings, "input": input_binding})
    request = {
        "schema": "ilg-tower-brec-pair354-right-root-tag-side-request-v1",
        "run_nonce": "0" * 32,
        "side": "left",
        "bank_result_path": "/synthetic/bank.json",
        "tag_artifact_path": "/synthetic/tags.json",
        "settings": settings,
        "source": source,
        "source_sha256": source["sha256"],
        "input": input_binding,
        "input_sha256": input_binding["input_sha256"],
        "config_sha256": config_sha256,
        "plan": plan.to_dict(),
        "plan_sha256": canonical_sha256(plan.to_dict()),
        "tag_bank_sha256": "tag-bank",
        "orbit_npz_file_sha256": "orbit",
        "parent_launch_peak_rss_bytes": 100,
    }
    request["request_sha256"] = _request_sha256(request)
    _validate_side_request(request, rehash_inputs=False)

    tags = np.arange(plan.tags * plan.point_orbits, dtype="<u8").reshape(
        plan.tags, plan.point_orbits
    )
    tag_digest = hashlib.sha256(tags.tobytes(order="C")).hexdigest()
    tag_path = tmp_path / f"{tag_digest}.u64"
    tag_path.write_bytes(tags.tobytes(order="C"))
    tag_receipt = {
        "path": str(tag_path),
        "file_sha256": tag_digest,
        "bytes": tags.nbytes,
    }
    residues = np.arange(2 * plan.tags, dtype="<u8").reshape(2, plan.tags, 1)
    aggregate_digest = hashlib.sha256(residues.tobytes(order="C")).hexdigest()
    residue_receipt = {
        "path": str(tmp_path / f"{aggregate_digest}.u64"),
        "file_sha256": aggregate_digest,
        "bytes": residues.nbytes,
    }
    Path(residue_receipt["path"]).write_bytes(residues.tobytes(order="C"))
    residue_digest = hashlib.sha256(residues[0].tobytes(order="C")).hexdigest()
    pid = os.getpid()
    runtime = _runtime_context()
    worker = {
        "schema": "ilg-tower-brec-pair354-right-root-tag-side-worker-v1",
        "status": "ok",
        "side": "left",
        "run_nonce": request["run_nonce"],
        "request_sha256": request["request_sha256"],
        "source_sha256": source["sha256"],
        "input_sha256": input_binding["input_sha256"],
        "config_sha256": config_sha256,
        "plan_sha256": request["plan_sha256"],
        "tag_bank_sha256": request["tag_bank_sha256"],
        "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
        "tag_output": {
            "dtype": "<u8",
            "shape": [plan.tags, plan.point_orbits],
            "bytes": tags.nbytes,
            "file_sha256": tag_digest,
        },
        "residue_output": {
            "dtype": "<u8",
            "shape": [plan.tags, plan.base_candidates],
            "bytes": residues[0].nbytes,
            "file_sha256": residue_digest,
        },
        "kernel": {
            "side": "left",
            "elapsed_seconds": 1.0,
            "peak_rss_bytes": 900,
            "tag_values_sha256": tag_digest,
            "residues_sha256": residue_digest,
        },
        "elapsed_seconds": 2.0,
        "resource": {
            "worker_pid": pid,
            "worker_process_group_id": pid,
            "worker_peak_rss_bytes": 1_000,
            "declared_rss_cap_bytes": settings["max_rss_bytes"],
            "worker_below_declared_cap": True,
        },
        "runtime": runtime,
    }
    worker["content_sha256"] = content_sha256(worker)
    monitor = {
        "monitor": "parent recursive live process-tree RSS watchdog",
        "strict_sequential_side": True,
        "fresh_spawn_child": True,
        "worker_pid": pid,
        "worker_process_group_id": pid,
        "parent_launch_peak_rss_bytes": 100,
        "maximum_parent_peak_rss_bytes": 200,
        "maximum_live_child_tree_rss_bytes": 300,
        "maximum_live_combined_rss_bytes": 400,
        "worker_reported_peak_rss_bytes": 1_000,
        "conservative_child_tree_peak_rss_bytes": 1_000,
        "conservative_parent_plus_child_peak_rss_bytes": 1_200,
        "declared_child_rss_cap_bytes": settings["max_rss_bytes"],
        "whole_job_rss_boundary_bytes": 1024**3,
        "child_below_declared_cap": True,
        "parent_plus_child_below_one_gib": True,
        "timeout_seconds": settings["max_child_seconds"],
        "elapsed_seconds": 2.1,
    }
    monitor["content_sha256"] = content_sha256(monitor)
    side_runtime = _side_runtime_record(
        "left",
        0,
        request,
        worker,
        monitor,
        tag_receipt,
        residue_receipt,
        residues[0],
    )
    arguments = {
        "side": "left",
        "side_index": 0,
        "settings": settings,
        "source": source,
        "input_binding": input_binding,
        "config_sha256": config_sha256,
        "plan": plan,
        "tag_receipt": tag_receipt,
        "residue_receipt": residue_receipt,
        "residue_slice": residues[0],
    }
    assert _valid_side_runtime(side_runtime, **arguments)

    forged = deepcopy(side_runtime)
    forged["residue_slice"]["file_sha256"] = "forged"
    forged["content_sha256"] = content_sha256(forged)
    assert not _valid_side_runtime(forged, **arguments)
    forged = deepcopy(side_runtime)
    forged["peak_rss_bytes"] = settings["max_rss_bytes"]
    forged["content_sha256"] = content_sha256(forged)
    assert not _valid_side_runtime(forged, **arguments)


def test_spawned_process_tree_termination_always_joins() -> None:
    process = mp.get_context("spawn").Process(target=_sleep_worker)
    process.start()
    _terminate_process_tree(process)
    assert not process.is_alive()
    assert process.exitcode is not None


def test_recursive_watchdog_timeout_kills_and_joins_spawned_child() -> None:
    process = mp.get_context("spawn").Process(target=_sleep_worker)
    process.start()
    started = time.monotonic()
    with pytest.raises(Pair354RightRootTagEvaluationError, match="timed out"):
        _watch_spawned_process(
            process,
            process_group_id=process.pid,
            parent_launch_peak_rss_bytes=0,
            child_rss_cap_bytes=512 * 1024**2,
            timeout_seconds=0.2,
            started=started,
        )
    assert not process.is_alive()
    assert process.exitcode is not None


@pytest.mark.skipif(
    not Path(DEFAULT_BANK_RESULT).is_file() or not Path(DEFAULT_TAG_BANK).is_file(),
    reason="production artifacts are unavailable",
)
def test_production_input_is_terminal_valid_and_byte_identical() -> None:
    problem = _load_production_input(DEFAULT_BANK_RESULT, DEFAULT_TAG_BANK)
    left = problem.closure.side("left")
    right = problem.closure.side("right")
    assert left.contribution_shape == right.contribution_shape == (32, 1_061)
    assert left.contribution_file_sha256 == right.contribution_file_sha256
    assert np.array_equal(left.orbit_weights, right.orbit_weights)
    assert problem.phc_result_document["comparison"]["separated"] is False
    assert problem.carrier_overlap["shared_edges"] == 396_526
    assert problem.carrier_overlap["left_only_edges"] == 3_584
    assert problem.carrier_overlap["right_only_edges"] == 3_584
    assert problem.carrier_overlap["vertices_incident_to_any_side_only_edge"] == 1_760
    assert problem.carrier_overlap["degree_vectors_pointwise_equal"] is True
    assert problem.carrier_overlap["orbit_label_mismatches"] == 6_106

    settings = _production_settings()
    plan = _preflight(problem, settings)
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    assert "experiments/brec/common.py" in source["files"]
    input_binding = problem.binding()
    config_sha256 = canonical_sha256({"settings": settings, "input": input_binding})
    request = _side_request(
        problem,
        "left",
        settings,
        source,
        input_binding,
        config_sha256,
        plan,
        bank_result=DEFAULT_BANK_RESULT,
        tag_artifact=DEFAULT_TAG_BANK,
    )
    rehashed_problem, rehashed_plan = _validate_side_request(
        request,
        rehash_inputs=True,
    )
    assert rehashed_problem is not None and rehashed_problem.binding() == input_binding
    assert rehashed_plan is not None and rehashed_plan.to_dict() == plan.to_dict()

    forged = deepcopy(request)
    forged["source"]["files"]["experiments/brec/common.py"] = "0" * 64
    forged["source"]["sha256"] = canonical_sha256(forged["source"]["files"])
    forged["source_sha256"] = forged["source"]["sha256"]
    forged["request_sha256"] = _request_sha256(forged)
    with pytest.raises(Pair354RightRootTagEvaluationError):
        _validate_side_request(forged, rehash_inputs=True)


def test_production_loader_rejects_non_audit_tag_artifact(tmp_path: Path) -> None:
    forged = tmp_path / "forged.json"
    forged.write_text("{}\n", encoding="utf-8")
    with pytest.raises(Pair354RightRootTagEvaluationError):
        _load_production_input(DEFAULT_BANK_RESULT, forged)
