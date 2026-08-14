from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.audit_pair354_beta9_candidate import final_candidate_hom_count
from experiments.brec.audit_pair354_full_aut_burnside import (
    ORBIT_NPZ_SCHEMA,
    _array_sha256,
    _partition_sha256,
    _write_orbit_npz,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    SIDE_SCHEMA as BURNSIDE_SIDE_SCHEMA,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    SOURCE_PATHS as BURNSIDE_SOURCE_PATHS,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256
from experiments.brec.evaluate_pair354_q4_full_aut import (
    ABSOLUTE_RSS_CAP_BYTES,
    DEFAULT_BURNSIDE_TOP,
    PINNED_BURNSIDE_TOP_CONTENT_SHA256,
    PINNED_ORBIT_BINDINGS,
    REPO_ROOT,
    SCHEMA,
    SIDE_SCHEMA,
    SOURCE_PATHS,
    Pair354Q4EvaluationError,
    RSSWatchdog,
    _atomic_side_failure,
    _cached_result_valid,
    _exactness_record,
    _minimum_depth_claim,
    _parser,
    _q4_candidate_certificate,
    _terminal_sides_valid,
    _valid_side_output,
    _worker_entry,
    exact_residue_comparison,
    promote_contribution_receipt,
    promote_side_receipt,
    run_fresh_side,
    validate_burnside_input,
    validate_pinned_production_input,
    validate_r3_lower_bound,
)


def _with_digest(document: dict[str, object]) -> dict[str, object]:
    document["content_sha256"] = content_sha256(document)
    return document


def _synthetic_burnside_contract(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    labels = np.asarray([0, 1, 0], dtype="<u4")
    representatives = np.asarray([0, 1], dtype="<u4")
    sizes = np.asarray([2, 1], dtype="<u8")
    endpoints = np.asarray([(0, 1), (0, 2), (1, 2)], dtype="<u4")
    actions = np.asarray([[2, 1, 0]], dtype="<u2")
    burnside_source = source_manifest(BURNSIDE_SOURCE_PATHS, root=REPO_ROOT)
    burnside_settings = {
        "pair_index": 354,
        "depth": 4,
        "mode": "execute",
        "parent_loads_brec_object_array": False,
        "fresh_process_per_side": True,
    }
    burnside_config = canonical_sha256(burnside_settings)
    manifest_content = "a" * 64
    npz_paths: dict[str, Path] = {}
    side_documents: dict[str, dict[str, object]] = {}
    promoted: dict[str, dict[str, object]] = {}
    for side in ("left", "right"):
        nonce = f"{side}-nonce"
        metadata = {
            "schema": ORBIT_NPZ_SCHEMA,
            "side": side,
            "run_nonce": nonce,
            "config_sha256": burnside_config,
            "source_sha256": burnside_source["sha256"],
            "manifest_content_sha256": manifest_content,
            "canonical_certificate_sha256": ("b" if side == "left" else "c") * 64,
            "coordinate_mapping_sha256": ("d" if side == "left" else "e") * 64,
            "group_order": 18_432,
            "target_depth": 4,
            "target_order": 3,
            "orbit_count": 2,
            "normalized_generators": 1,
            "coordinate_sha256": ("1" if side == "left" else "2") * 64,
            "target_graph_sha256": ("3" if side == "left" else "4") * 64,
            "partition_sha256": _partition_sha256(labels, representatives, sizes),
            "l3_order": 3,
            "l3_generator_action_sha256": "5" * 64,
            "l3_generator_actions_array_sha256": _array_sha256(actions),
            "l4_vertex_endpoints_sha256": _array_sha256(endpoints),
            "coordinate_contract": "synthetic test coordinate contract",
        }
        npz_path = tmp_path / f"{side}.npz"
        descriptor = _write_orbit_npz(
            npz_path,
            metadata=metadata,
            labels=labels,
            representatives=representatives,
            sizes=sizes,
            l4_vertex_endpoints=endpoints,
            l3_generator_actions=actions,
        )
        npz_paths[side] = npz_path
        side_documents[side] = _with_digest(
            {
                "schema": BURNSIDE_SIDE_SCHEMA,
                "status": "ok",
                "side": side,
                "run_nonce": nonce,
                "config_sha256": burnside_config,
                "source_sha256": burnside_source["sha256"],
                "manifest_file_sha256": "9" * 64,
                "manifest_content_sha256": manifest_content,
                "result": {
                    "full_automorphism_action": {
                        "group_order": 18_432,
                        "point_orbits": 2,
                        "direct_point_orbits": 2,
                    },
                    "full_automorphism_orbit_artifact": descriptor,
                },
            }
        )
        promoted[side] = {
            "path": str(npz_path.resolve()),
            "file_sha256": descriptor["file_sha256"],
            "bytes": descriptor["bytes"],
        }
    top = _with_digest(
        {
            "schema": "ilg-tower-brec-pair354-full-aut-burnside-v1",
            "status": "ok",
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "manifest_file_sha256": "9" * 64,
            "manifest_content_sha256": manifest_content,
            "source": burnside_source,
            "source_sha256": burnside_source["sha256"],
            "settings": burnside_settings,
            "config_sha256": burnside_config,
            "sides": side_documents,
            "orbit_artifacts": promoted,
            "controls": {
                "complete": True,
                "same_L4_size": True,
                "expected_L4_size_both_sides": True,
                "expected_root_size_both_sides": True,
                "full_automorphism_group_order_both_sides": True,
                "cycle_group_order_both_sides": True,
                "full_target_point_orbits_directly_checked_both_sides": True,
                "full_point_partition_exported_both_sides": True,
                "cycle_target_point_orbits_both_sides": True,
                "cycle_target_pair_orbits_both_sides": True,
            },
        }
    )
    top_path = tmp_path / "burnside.json"
    atomic_write_json(top_path, top)
    return top_path, npz_paths


def _worker_request(
    top_path: Path,
    npz_paths: dict[str, Path],
    *,
    side: str,
    mode: str,
    local_diagnostic: bool,
) -> dict[str, object]:
    burnside = validate_burnside_input(
        top_path,
        left_npz=npz_paths["left"],
        right_npz=npz_paths["right"],
        expected_l3_order=3,
        expected_l4_order=3,
    )
    settings = {
        "mode": mode,
        "backend": "numpy",
        "workers": 1,
        "batch_size": 4,
        "modulus": 101,
        "max_rss_bytes": 896 * 1024**2,
        "rss_headroom_bytes": 32 * 1024**2,
        "max_payload_bytes": 1024**3,
        "max_q_matvecs": 1_000_000,
        "max_scanned_edge_records": 1_000_000_000,
        "max_edge_column_updates": 1_000_000_000,
        "edge_chunk_size": 1_024,
        "blocks_per_worker_wave": 1,
        "local_diagnostic": local_diagnostic,
        "local_ball_vertex_cap": 10,
        "max_ball_representatives": 100,
        "max_ball_incidence_visits": 1_000_000,
        "max_ball_payload_bytes": 1024**3,
        "timeout_seconds": 30,
    }
    candidate = _q4_candidate_certificate()
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    bindings = {
        "burnside_top": {
            "path": str(burnside.path),
            "file_sha256": burnside.file_sha256,
            "content_sha256": burnside.document["content_sha256"],
            "source_sha256": burnside.document["source_sha256"],
            "config_sha256": burnside.document["config_sha256"],
            "dataset_sha256": burnside.document["dataset_sha256"],
        },
        "orbit_npzs": {name: burnside.side(name).binding() for name in ("left", "right")},
        "candidate": candidate,
        "r3_lower_bound": None,
    }
    config = {"settings": settings, "bindings": bindings}
    return {
        "side": side,
        "run_nonce": f"q4-{side}-nonce",
        "settings": settings,
        "config": config,
        "config_sha256": canonical_sha256(config),
        "source_sha256": source["sha256"],
        "candidate_sha256": canonical_sha256(candidate),
        "burnside_top_path": str(top_path.resolve()),
        "burnside_top_file_sha256": burnside.file_sha256,
        "left_npz_path": str(npz_paths["left"].resolve()),
        "right_npz_path": str(npz_paths["right"].resolve()),
        "orbit_npz_file_sha256": burnside.side(side).descriptor["file_sha256"],
        "contribution_output_path": str((top_path.parent / f"{side}-contributions.u64").resolve()),
        "expected_l3_order": 3,
        "expected_l4_order": 3,
    }


def _terminal_top_from_workers(
    tmp_path: Path,
    *,
    mode: str,
    local_diagnostic: bool = True,
) -> tuple[dict[str, object], dict[str, object]]:
    top_path, npz_paths = _synthetic_burnside_contract(tmp_path)
    requests = {
        side: _worker_request(
            top_path,
            npz_paths,
            side=side,
            mode=mode,
            local_diagnostic=local_diagnostic,
        )
        for side in ("left", "right")
    }
    sides: dict[str, object] = {}
    side_receipts: dict[str, object] = {}
    contribution_receipts: dict[str, object] = {}
    for side, request in requests.items():
        path = tmp_path / f"cached-{side}.json"
        _worker_entry(request, str(path))
        sides[side] = json.loads(path.read_text(encoding="utf-8"))
        side_receipts[side] = promote_side_receipt(
            path,
            sides[side],
            artifact_dir=tmp_path / "side-receipts",
        )
        if mode == "evaluate":
            contribution_receipts[side] = promote_contribution_receipt(
                Path(request["contribution_output_path"]),
                sides[side]["result"]["contribution_artifact"],
                artifact_dir=tmp_path / "contribution-receipts",
            )
    request = requests["left"]
    settings = request["settings"]
    bindings = request["config"]["bindings"]
    candidate = bindings["candidate"]
    comparison = (
        exact_residue_comparison(
            sides["left"],
            sides["right"],
            modulus=settings["modulus"],
            candidate=candidate,
        )
        if mode == "evaluate"
        else None
    )
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    document = _with_digest(
        {
            "schema": SCHEMA,
            "status": "ok",
            "source": source,
            "source_sha256": source["sha256"],
            "settings": settings,
            "bindings": bindings,
            "config_sha256": request["config_sha256"],
            "candidate_sha256": request["candidate_sha256"],
            "sides": sides,
            "side_receipts": side_receipts,
            "contribution_receipts": contribution_receipts,
            "comparison": comparison,
            "minimum_depth_claim": _minimum_depth_claim(comparison, None),
            "exactness": _exactness_record(),
            "runtime": runtime_metadata(),
        }
    )
    return document, request


def _fresh_terminal_valid(document: dict[str, object], request: dict[str, object]) -> bool:
    return _terminal_sides_valid(
        document["sides"],
        settings=request["settings"],
        bindings=request["config"]["bindings"],
        config_sha256=request["config_sha256"],
        source_sha256=request["source_sha256"],
        candidate_sha256=request["candidate_sha256"],
        contribution_receipts=document["contribution_receipts"],
    )


def test_burnside_top_and_npzs_are_fully_validated_without_rebuilding(tmp_path: Path) -> None:
    top_path, npz_paths = _synthetic_burnside_contract(tmp_path)
    bound = validate_burnside_input(
        top_path,
        left_npz=npz_paths["left"],
        right_npz=npz_paths["right"],
        expected_l3_order=3,
        expected_l4_order=3,
    )
    assert bound.document["status"] == "ok"
    assert bound.side("left").metadata["orbit_count"] == 2
    assert bound.side("right").metadata["target_order"] == 3
    with pytest.raises(Pair354Q4EvaluationError, match="top file is not the pinned"):
        validate_pinned_production_input(bound)

    npz_paths["right"].write_bytes(npz_paths["right"].read_bytes() + b"changed")
    with pytest.raises(Pair354Q4EvaluationError, match="right NPZ digest"):
        validate_burnside_input(
            top_path,
            left_npz=npz_paths["left"],
            right_npz=npz_paths["right"],
            expected_l3_order=3,
            expected_l4_order=3,
        )


def test_current_full_aut_artifacts_match_the_frozen_production_bindings() -> None:
    burnside = validate_burnside_input(
        REPO_ROOT / DEFAULT_BURNSIDE_TOP,
        validate_npz_payloads=False,
    )
    validate_pinned_production_input(burnside)
    assert burnside.document["content_sha256"] == PINNED_BURNSIDE_TOP_CONTENT_SHA256
    assert {side: burnside.side(side).descriptor["file_sha256"] for side in ("left", "right")} == {
        side: record["file_sha256"] for side, record in PINNED_ORBIT_BINDINGS.items()
    }


def test_worker_preflight_chooses_local_only_from_uncensored_profile(tmp_path: Path) -> None:
    top_path, npz_paths = _synthetic_burnside_contract(tmp_path)
    request = _worker_request(
        top_path,
        npz_paths,
        side="left",
        mode="preflight",
        local_diagnostic=True,
    )
    output = tmp_path / "side.json"
    _worker_entry(request, str(output))
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["content_sha256"] == content_sha256(document)
    assert document["status"] == "ok"
    assert document["result"]["route"] == "radius-six-local"
    assert document["result"]["evaluated"] is False
    profile = document["result"]["local_diagnostic"]["profile"]
    assert profile["censored_orbits"] == 0


def test_fresh_child_exact_evaluation_matches_dense_q4_reference(tmp_path: Path) -> None:
    top_path, npz_paths = _synthetic_burnside_contract(tmp_path)
    request = _worker_request(
        top_path,
        npz_paths,
        side="left",
        mode="evaluate",
        local_diagnostic=True,
    )
    document = run_fresh_side(
        request,
        output_path=tmp_path / "fresh-side.json",
        timeout_seconds=30,
    )
    assert document["status"] == "ok"
    assert document["result"]["evaluated"] is True
    assert document["result"]["residue"] == final_candidate_hom_count(
        nx.cycle_graph(3),
        modulus=101,
    )


def test_parent_timeout_style_failure_is_atomic_and_fully_bound(tmp_path: Path) -> None:
    top_path, npz_paths = _synthetic_burnside_contract(tmp_path)
    request = _worker_request(
        top_path,
        npz_paths,
        side="right",
        mode="preflight",
        local_diagnostic=False,
    )
    path = tmp_path / "timeout.json"
    record = _atomic_side_failure(
        path,
        request,
        status="timeout",
        error="synthetic timeout",
    )
    assert record["content_sha256"] == content_sha256(record)
    assert record["burnside_top_file_sha256"] == request["burnside_top_file_sha256"]
    assert record["orbit_npz_file_sha256"] == request["orbit_npz_file_sha256"]


def test_residue_witness_is_explicit_and_independent_of_r3_record() -> None:
    candidate = _q4_candidate_certificate()
    left = {"result": {"residue": 7}}
    right = {"result": {"residue": 11}}
    witness = exact_residue_comparison(left, right, modulus=101, candidate=candidate)
    assert witness["separated"] is True
    assert witness["left_residue"] == 7
    assert witness["right_residue"] == 11
    assert witness["modulus"] == 101
    assert witness["witness_graph_edge_list_sha256"] == (
        "fef82206b1f09f41d5d6290235eb4f3b8ecca105c440b627542287f68bfbd034"
    )
    assert "r3" not in witness


def test_terminal_cache_revalidates_complete_live_bindings_and_semantics(tmp_path: Path) -> None:
    document, request = _terminal_top_from_workers(tmp_path, mode="preflight")
    settings = request["settings"]
    bindings = request["config"]["bindings"]
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    validation = {
        "settings": settings,
        "bindings": bindings,
        "config_sha256": request["config_sha256"],
        "source": source,
        "candidate_sha256": request["candidate_sha256"],
    }
    assert _cached_result_valid(document, **validation)

    for forged in (
        {},
        {**deepcopy(document), "status": "error"},
        {**deepcopy(document), "comparison": {"separated": True}},
    ):
        forged["content_sha256"] = content_sha256(forged)
        assert not _cached_result_valid(forged, **validation)

    missing_side = deepcopy(document)
    del missing_side["sides"]["right"]
    missing_side["content_sha256"] = content_sha256(missing_side)
    assert not _cached_result_valid(missing_side, **validation)

    truncated = deepcopy(document)
    del truncated["exactness"]
    truncated["content_sha256"] = content_sha256(truncated)
    assert not _cached_result_valid(truncated, **validation)

    rebound_side = deepcopy(document)
    rebound_side["sides"]["right"]["orbit_npz_file_sha256"] = "f" * 64
    rebound_side["sides"]["right"]["content_sha256"] = content_sha256(
        rebound_side["sides"]["right"]
    )
    rebound_side["content_sha256"] = content_sha256(rebound_side)
    assert not _cached_result_valid(rebound_side, **validation)


def test_rehashed_evaluation_cache_cannot_hide_a_residue_forgery(tmp_path: Path) -> None:
    document, request = _terminal_top_from_workers(tmp_path, mode="evaluate")
    validation = {
        "settings": request["settings"],
        "bindings": request["config"]["bindings"],
        "config_sha256": request["config_sha256"],
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "candidate_sha256": request["candidate_sha256"],
    }
    assert _cached_result_valid(document, **validation)

    forged = deepcopy(document)
    right = forged["sides"]["right"]
    changed = (right["result"]["residue"] + 1) % request["settings"]["modulus"]
    right["result"]["residue"] = changed
    right["result"]["result"]["value"] = changed
    right["result"]["result"]["contribution_sha256"] = "e" * 64
    right["content_sha256"] = content_sha256(right)
    forged["comparison"] = exact_residue_comparison(
        forged["sides"]["left"],
        forged["sides"]["right"],
        modulus=request["settings"]["modulus"],
        candidate=request["config"]["bindings"]["candidate"],
    )
    forged["minimum_depth_claim"] = _minimum_depth_claim(forged["comparison"], None)
    forged["content_sha256"] = content_sha256(forged)
    assert not _cached_result_valid(forged, **validation)


@pytest.mark.parametrize("mutation", ["missing", "truncated", "forged"])
def test_cache_rejects_missing_truncated_or_forged_physical_side_receipt(
    tmp_path: Path,
    mutation: str,
) -> None:
    document, request = _terminal_top_from_workers(tmp_path, mode="preflight")
    validation = {
        "settings": request["settings"],
        "bindings": request["config"]["bindings"],
        "config_sha256": request["config_sha256"],
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "candidate_sha256": request["candidate_sha256"],
    }
    receipt_path = Path(document["side_receipts"]["left"]["path"])
    if mutation == "missing":
        receipt_path.unlink()
    elif mutation == "truncated":
        receipt_path.write_text("{", encoding="utf-8")
    else:
        forged = json.loads(receipt_path.read_text(encoding="utf-8"))
        forged["status"] = "error"
        forged["content_sha256"] = content_sha256(forged)
        receipt_path.write_text(json.dumps(forged), encoding="utf-8")
    assert not _cached_result_valid(document, **validation)


@pytest.mark.parametrize("mutation", ["missing", "truncated", "changed-vector"])
def test_terminal_validation_rejects_missing_or_forged_contribution_vector(
    tmp_path: Path,
    mutation: str,
) -> None:
    document, request = _terminal_top_from_workers(tmp_path, mode="evaluate")
    path = Path(document["contribution_receipts"]["left"]["path"])
    if mutation == "missing":
        path.unlink()
    elif mutation == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    else:
        payload = bytearray(path.read_bytes())
        payload[0] ^= 1
        path.write_bytes(payload)
    assert not _fresh_terminal_valid(document, request)


def test_status_ok_fresh_child_must_pass_full_terminal_semantics(tmp_path: Path) -> None:
    document, request = _terminal_top_from_workers(tmp_path, mode="evaluate")
    assert _fresh_terminal_valid(document, request)
    variants: list[dict[str, object]] = []

    for mutate in (
        lambda side: side["result"].__setitem__(
            "elapsed_seconds", request["settings"]["timeout_seconds"] + 1
        ),
        lambda side: side["result"].__setitem__(
            "peak_rss_bytes", request["settings"]["max_rss_bytes"]
        ),
        lambda side: side.__setitem__("runtime", {}),
        lambda side: side["result"]["root"].__setitem__("endpoints_sha256", "f" * 64),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__(
            "fallback_orbits", 1
        ),
        lambda side: side["result"]["local_diagnostic"]["profile"]["evidence"][
            "size_lower_bounds"
        ].__setitem__(0, 4),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__(
            "estimated_peak_payload_bytes", -1
        ),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__(
            "censored_orbits", 1
        ),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__("local_orbits", 1),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__(
            "local_weighted_points", 1
        ),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__(
            "recommended_backend", "invalid"
        ),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__(
            "profile_sha256", "f" * 64
        ),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__(
            "elapsed_seconds", -1.0
        ),
        lambda side: side["result"]["local_diagnostic"]["profile"].__setitem__(
            "peak_rss_bytes", request["settings"]["max_rss_bytes"]
        ),
        lambda side: side["result"]["result"].__setitem__("elapsed_seconds", -1.0),
        lambda side: side["result"]["result"].__setitem__(
            "peak_rss_bytes", request["settings"]["max_rss_bytes"]
        ),
        lambda side: side["result"]["result"].__setitem__("local_adjacency_matvecs", 1),
        lambda side: side["result"]["contribution_artifact"].__setitem__("length", 1),
        lambda side: side["result"]["contribution_artifact"].__setitem__(
            "candidate_sha256", "f" * 64
        ),
        lambda side: side["result"]["result"].__setitem__("contribution_sha256", "f" * 64),
    ):
        forged = deepcopy(document)
        mutate(forged["sides"]["left"])
        forged["sides"]["left"]["content_sha256"] = content_sha256(forged["sides"]["left"])
        variants.append(forged)

    for forged in variants:
        assert forged["sides"]["left"]["status"] == "ok"
        assert _valid_side_output(forged["sides"]["left"], request)
        assert not _fresh_terminal_valid(forged, request)


def test_global_terminal_evidence_recomputes_preflight_and_work_identities(tmp_path: Path) -> None:
    document, request = _terminal_top_from_workers(
        tmp_path,
        mode="evaluate",
        local_diagnostic=False,
    )
    assert document["sides"]["left"]["result"]["route"] == "batched-global"
    assert _fresh_terminal_valid(document, request)

    variants: list[dict[str, object]] = []
    for mutate in (
        lambda side: side["result"]["result"].pop("q_block_matvecs"),
        lambda side: side["result"]["result"].__setitem__("column_batches", 99),
        lambda side: side["result"]["result"].__setitem__("q_block_matvecs", 99),
        lambda side: side["result"]["global_preflight"].__setitem__(
            "scalar_equivalent_q_matvecs", request["settings"]["max_q_matvecs"] + 1
        ),
        lambda side: side["result"]["global_preflight"].__setitem__(
            "estimated_peak_payload_bytes", request["settings"]["max_payload_bytes"] + 1
        ),
        lambda side: side["result"]["global_preflight"].__setitem__(
            "scanned_edge_records", request["settings"]["max_scanned_edge_records"] + 1
        ),
        lambda side: side["result"]["global_preflight"].__setitem__(
            "edge_column_updates", request["settings"]["max_edge_column_updates"] + 1
        ),
        lambda side: side["result"]["global_preflight"].__setitem__(
            "estimated_launch_rss_bytes", request["settings"]["max_rss_bytes"] + 1
        ),
        lambda side: side["result"]["global_preflight"].__setitem__(
            "rejection_reasons", ["forged"]
        ),
        lambda side: side["result"]["global_preflight"].__setitem__("admitted", False),
    ):
        forged = deepcopy(document)
        mutate(forged["sides"]["left"])
        forged["sides"]["left"]["content_sha256"] = content_sha256(forged["sides"]["left"])
        variants.append(forged)
    for forged in variants:
        assert _valid_side_output(forged["sides"]["left"], request)
        assert not _fresh_terminal_valid(forged, request)


def test_optional_r3_lower_bound_is_exact_stable_and_content_bound(tmp_path: Path) -> None:
    source = REPO_ROOT / "results/brec_exact_aligned_stability_pair354_r3/pair_000354.json"
    bound = validate_r3_lower_bound(source)
    assert bound["status"] == "exact_nonseparation"
    assert bound["stable"] is True
    assert bound["depth"] == 3

    mutations = (
        lambda value: value["result"]["comparison"].__setitem__("stable", False),
        lambda value: value["result"]["left_root"].__setitem__("endpoints_sha256", "f" * 64),
        lambda value: value["result"]["plans"]["left"].__setitem__("automorphism_group_order", 1),
        lambda value: value["result"]["preflight"].__setitem__("exact_sort_scratch_bytes", 0),
        lambda value: value["result"]["candidate_colors"].__setitem__(
            "checkpoint_content_sha256", "e" * 64
        ),
        lambda value: value["result"]["comparison"].__setitem__("signature_chain_sha256", "d" * 64),
        lambda value: value.pop("exactness"),
        lambda value: value.__setitem__("unrecognized", True),
    )
    for index, mutate in enumerate(mutations):
        changed = json.loads(source.read_text(encoding="utf-8"))
        mutate(changed)
        changed["content_sha256"] = content_sha256(changed)
        path = tmp_path / f"changed-r3-{index}.json"
        path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(Pair354Q4EvaluationError, match="pinned file digest"):
            validate_r3_lower_bound(path)


def test_cli_defaults_to_preflight_and_runner_has_no_dataset_or_tower_path(tmp_path: Path) -> None:
    defaults = _parser().parse_args([])
    evaluate = _parser().parse_args(["--evaluate"])
    assert defaults.evaluate is False
    assert evaluate.evaluate is True
    assert defaults.max_rss_mb == 896
    RSSWatchdog(
        cap_bytes=ABSOLUTE_RSS_CAP_BYTES,
        emergency_path=tmp_path / "accepted-cap.json",
        request={},
    )
    with pytest.raises(Pair354Q4EvaluationError, match="at most"):
        RSSWatchdog(
            cap_bytes=ABSOLUTE_RSS_CAP_BYTES + 1,
            emergency_path=tmp_path / "emergency.json",
            request={},
        )
    source = (REPO_ROOT / "experiments/brec/evaluate_pair354_q4_full_aut.py").read_text()
    assert "load_brec_artifact" not in source
    assert "iterated_line_graph" not in source
    assert "line_graph_once" not in source
    assert "allow_pickle=False" in source


def test_evaluation_schema_is_pinned() -> None:
    assert SCHEMA == "ilg-tower-brec-pair354-q4-full-aut-evaluation-v2"
    assert SIDE_SCHEMA == "ilg-tower-brec-pair354-q4-full-aut-side-v2"
