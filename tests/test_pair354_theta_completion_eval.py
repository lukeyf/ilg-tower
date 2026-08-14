from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import experiments.brec.evaluate_pair354_theta_completion_bank as theta_eval
from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.benchmarks.benchmark_line_hom_bank_native import (
    circulant_root,
    preflight_native_bank,
    synthetic_orbits,
)
from experiments.benchmarks.line_hom_cycle_reroot import preflight_six_cycle_roots
from experiments.brec.audit_pair354_theta_completion_bank import (
    audit,
    build_bank,
    build_cycle_neighbor_core_bank,
)
from experiments.brec.evaluate_pair354_theta_completion_bank import (
    CONTRIBUTION_SCHEMA,
    REPO_ROOT,
    SCHEMA,
    SIDE_REQUEST_SCHEMA,
    SIDE_SCHEMA,
    SOURCE_PATHS,
    WHOLE_JOB_RSS_BOUNDARY_BYTES,
    ThetaCompletionEvaluationError,
    _backend_profile,
    _bank_certificate,
    _cached_valid,
    _comparison_record,
    _compiler_binding,
    _controls_record,
    _exactness_record,
    _launch_envelope,
    _launch_isolated,
    _load_contribution_artifact,
    _native_limits,
    _physical_contribution_digests,
    _prepare_native_build,
    _process_group_members,
    _promote,
    _recomputed_side_values,
    _reroot_limits,
    _resource_admission_record,
    _terminal_valid,
    _valid_launch_envelope,
    _valid_native_build_binding,
    _valid_native_build_request,
    _valid_resource_record,
    _valid_result_contribution_digests,
    _valid_runtime,
    _write_contributions,
)


def _settings(*, mode: str = "evaluate") -> dict[str, object]:
    return {
        "pair_index": 354,
        "depth": 4,
        "mode": mode,
        "modulus": 524_287,
        "candidates": 164,
        "backend": "native-m19",
        "batch_size": 8,
        "workers": 4,
        "compiler": _compiler_binding("clang++"),
        "series_group_size": 4,
        "max_series_recurrences": 20,
        "max_rss_bytes": 700 * 1024**2,
        "timeout_seconds": 30,
        "parent_loads_brec_object_array": False,
        "rebuilds_graph_or_line_tower": False,
        "sequential_sides": True,
        "fresh_child_per_side": True,
        "maximum_live_side_children": 1,
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
    }


def _sleeping_descendant_worker(output_path: str, handshake: object | None = None) -> None:
    os.setsid()
    if handshake is not None:
        handshake.send({"pid": os.getpid(), "process_group_id": os.getpgrp()})
        handshake.close()
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=False,
    )
    Path(output_path).write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "process_group_id": os.getpgrp(),
                "child_pid": child.pid,
            }
        ),
        encoding="utf-8",
    )
    time.sleep(60)


def test_completion_bank_certificate_requires_live_persisted_audit(tmp_path: Path) -> None:
    assert {
        "experiments/benchmarks/benchmark_line_hom_bank_native.py",
        "experiments/benchmarks/line_hom_bank_native.cpp",
        "experiments/benchmarks/line_hom_cycle_reroot.py",
        "experiments/brec/common.py",
        "experiments/brec/audit_cfi_backbones.py",
        "experiments/brec/audit_cfi_cycle_wht.py",
        "experiments/brec/audit_orbital_depth.py",
        "experiments/brec/audit_streamed_orbital_depth.py",
        "src/ilg_tower/burnside.py",
        "src/ilg_tower/line_hom_local.py",
    }.issubset(SOURCE_PATHS)
    report = audit()
    artifact = tmp_path / "bank.json"
    artifact.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")

    full, core, certificate = _bank_certificate(artifact)
    assert len(full.candidates) == len(core.candidates) == 164
    assert certificate["full_bank_sha256"] == full.bank_sha256
    assert certificate["core_bank_sha256"] == core.bank_sha256
    assert certificate["content_sha256"] == content_sha256(certificate)

    changed = json.loads(artifact.read_text(encoding="utf-8"))
    changed["scope"] = "tampered"
    artifact.write_text(json.dumps(changed), encoding="utf-8")
    try:
        _bank_certificate(artifact)
    except RuntimeError as error:
        assert "does not match" in str(error)
    else:  # pragma: no cover
        raise AssertionError("tampered structural audit was admitted")


def test_default_relative_output_main_runs_actual_production_preflight(
    tmp_path: Path,
) -> None:
    burnside_path = (
        theta_eval.DEFAULT_BURNSIDE_TOP
        if theta_eval.DEFAULT_BURNSIDE_TOP.is_absolute()
        else REPO_ROOT / theta_eval.DEFAULT_BURNSIDE_TOP
    ).resolve()
    bank_path = (
        theta_eval.DEFAULT_BANK_ARTIFACT
        if theta_eval.DEFAULT_BANK_ARTIFACT.is_absolute()
        else REPO_ROOT / theta_eval.DEFAULT_BANK_ARTIFACT
    ).resolve()
    assert burnside_path.is_file() and bank_path.is_file()

    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((str(REPO_ROOT), str(REPO_ROOT / "src")))
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.brec.evaluate_pair354_theta_completion_bank",
            "--burnside-top",
            str(burnside_path),
            "--bank-artifact",
            str(bank_path),
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=400,
    )
    assert "pair_000354.json" in completed.stdout

    top_path = (
        tmp_path
        / theta_eval.DEFAULT_OUTPUT_DIR
        / "preflight"
        / f"pair_{theta_eval.PAIR_INDEX:06d}.json"
    )
    top = json.loads(top_path.read_text(encoding="utf-8"))
    assert top["status"] == "ok"
    assert top["settings"]["mode"] == "preflight"
    assert top["content_sha256"] == content_sha256(top)
    for side in ("left", "right"):
        request = top["requests"][side]
        assert Path(request["contribution_output_path"]).is_absolute()
        assert top["sides"][side]["status"] == "ok"
        reroot_plan = top["sides"][side]["result"]["reroot_preflight"]
        assert reroot_plan["maximum_line_degree_at_representative"] == 98
        assert reroot_plan["source_payload_bytes"] == 8_706_704
        assert reroot_plan["carrier_retained_bytes"] == 9_841_760
        assert reroot_plan["evaluator_vector_bytes"] == 27_712_800
        assert reroot_plan["output_payload_bytes"] == 1_392_032
        assert reroot_plan["estimated_payload_bytes"] == 47_653_296
        assert not _process_group_members(top["sides"][side]["resource"]["process_group_id"])


def test_completion_contribution_artifact_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(354)
    shape = (164, 9)
    arrays = [rng.integers(0, 524_287, size=shape, dtype=np.uint32) for _ in range(3)]
    request = {
        "side": "left",
        "config_sha256": "11" * 32,
        "source_sha256": "22" * 32,
        "orbit_npz_file_sha256": "33" * 32,
        "core_bank_sha256": "44" * 32,
        "full_bank_sha256": "55" * 32,
    }
    target = tmp_path / "contributions.npz"
    receipt = _write_contributions(
        target,
        request=request,
        core=arrays[0],
        attachment=arrays[1],
        neighbor=arrays[2],
    )
    receipt.update(_promote(target, tmp_path / "artifacts"))

    assert receipt["schema"] == CONTRIBUTION_SCHEMA
    assert receipt["shape"] == [164, 9]
    assert receipt["dtype"] == "<u4"
    with np.load(receipt["path"], allow_pickle=False) as loaded:
        assert str(loaded["schema"][0]) == CONTRIBUTION_SCHEMA
        np.testing.assert_array_equal(loaded["core"], arrays[0])
        np.testing.assert_array_equal(loaded["attachment"], arrays[1])
        np.testing.assert_array_equal(loaded["cycle_neighbor"], arrays[2])
    loaded = _load_contribution_artifact(receipt, request=request, point_orbits=shape[1])
    np.testing.assert_array_equal(loaded["core"], arrays[0])

    for field, forged_value in (
        ("bytes", receipt["bytes"] + 1),
        ("path", str(tmp_path / "missing.npz")),
        ("file_sha256", "00" * 32),
    ):
        forged = copy.deepcopy(receipt)
        forged[field] = forged_value
        with pytest.raises(ThetaCompletionEvaluationError):
            _load_contribution_artifact(forged, request=request, point_orbits=shape[1])

    with np.load(receipt["path"], allow_pickle=False) as archive:
        payload = {key: np.asarray(archive[key]).copy() for key in archive.files}
    mutations = {
        "extra_member": lambda item: item.__setitem__("unexpected", np.asarray([1])),
        "missing_member": lambda item: item.pop("schema"),
        "metadata": lambda item: item.__setitem__("config_sha256", np.asarray(["ff" * 32])),
        "stored_digest": lambda item: item.__setitem__("core_sha256", np.asarray(["ff" * 32])),
        "raw_array": lambda item: item["core"].__setitem__(
            (0, 0), (int(item["core"][0, 0]) + 1) % 524_287
        ),
    }
    for label, mutate in mutations.items():
        forged_payload = {key: value.copy() for key, value in payload.items()}
        mutate(forged_payload)
        forged_path = tmp_path / f"{label}.npz"
        np.savez_compressed(forged_path, **forged_payload)
        forged = copy.deepcopy(receipt)
        forged.update(_promote(forged_path, tmp_path / f"{label}-artifacts"))
        with pytest.raises(ThetaCompletionEvaluationError):
            _load_contribution_artifact(forged, request=request, point_orbits=shape[1])


def test_physical_contributions_recompute_values_and_root_invariant() -> None:
    rng = np.random.default_rng(355)
    root = circulant_root(5, 2)
    orbits = synthetic_orbits(root, 3)
    attachment = rng.integers(0, 524_287, size=(164, orbits.orbit_count), dtype=np.uint32)
    arrays = {
        "core": rng.integers(0, 524_287, size=(164, orbits.orbit_count), dtype=np.uint32),
        "attachment": attachment,
        "cycle_neighbor": attachment.copy(),
    }
    weights = np.asarray([2, 3, 5], dtype="<u8")
    expected = [
        int(item)
        for item in (np.sum(attachment.astype(np.uint64) * weights[None, :], axis=1) % 524_287)
    ]
    result = {"root_sum_invariant": True, "values": expected}
    assert _recomputed_side_values(result, arrays, weights) == expected

    forged = copy.deepcopy(result)
    forged["values"][0] = (forged["values"][0] + 1) % 524_287
    with pytest.raises(ThetaCompletionEvaluationError):
        _recomputed_side_values(forged, arrays, weights)
    forged = copy.deepcopy(result)
    forged["root_sum_invariant"] = False
    with pytest.raises(ThetaCompletionEvaluationError):
        _recomputed_side_values(forged, arrays, weights)
    bad_arrays = {key: value.copy() for key, value in arrays.items()}
    bad_arrays["cycle_neighbor"][0, 0] = (int(bad_arrays["cycle_neighbor"][0, 0]) + 1) % 524_287
    with pytest.raises(ThetaCompletionEvaluationError):
        _recomputed_side_values(result, bad_arrays, weights)

    full_bank = build_bank()[0]
    digests = _physical_contribution_digests(
        arrays,
        core_bank=build_cycle_neighbor_core_bank(),
        point_orbits=orbits,
        full_bank_sha256=full_bank.bank_sha256,
    )
    digest_result = {
        "core": {"contribution_sha256": digests["core"]},
        "six_cycle_closures": {
            "attachment_contribution_sha256": digests["attachment"],
            "cycle_neighbor_contribution_sha256": digests["cycle_neighbor"],
        },
    }
    assert _valid_result_contribution_digests(digest_result, digests)
    for container, field in (
        ("core", "contribution_sha256"),
        ("six_cycle_closures", "attachment_contribution_sha256"),
        ("six_cycle_closures", "cycle_neighbor_contribution_sha256"),
    ):
        forged = copy.deepcopy(digest_result)
        forged[container][field] = "ab" * 32
        assert not _valid_result_contribution_digests(forged, digests)


def test_native_build_isolated_promoted_cached_and_hostile_bound(tmp_path: Path) -> None:
    settings = _settings()
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    profile = _backend_profile(settings, source)
    binding = _prepare_native_build(
        output_dir=tmp_path,
        settings=settings,
        source=source,
        profile=profile,
        config_sha256="67" * 32,
        rerun=False,
    )
    assert _valid_native_build_binding(binding, settings=settings, source=source, profile=profile)
    assert (
        binding["document"]["resource"]["worker_pid"]
        == binding["document"]["resource"]["process_group_id"]
    )
    assert not _process_group_members(binding["document"]["resource"]["process_group_id"])
    assert binding["document"]["launch_envelope"]["strictly_below_one_gib"] is True
    native_request_arguments = {
        "settings": settings,
        "source": source,
        "profile": profile,
        "recipe": binding["build_recipe"],
    }
    assert _valid_native_build_request(binding["request"], **native_request_arguments)
    for field, forged_value in (
        ("run_nonce", "z" * 32),
        ("run_nonce", "AB" * 16),
        ("config_sha256", "z" * 64),
        ("parent_launch_peak_rss_bytes", -1),
        ("parent_launch_peak_rss_bytes", 1.5),
    ):
        forged_request = copy.deepcopy(binding["request"])
        forged_request[field] = forged_value
        assert not _valid_native_build_request(forged_request, **native_request_arguments)

    cached = _prepare_native_build(
        output_dir=tmp_path,
        settings=settings,
        source=source,
        profile=profile,
        config_sha256="67" * 32,
        rerun=False,
    )
    assert cached == binding

    bad_profile = copy.deepcopy(profile)
    bad_profile["native_cpp"]["file_sha256"] = "00" * 32
    assert not _valid_native_build_binding(
        binding, settings=settings, source=source, profile=bad_profile
    )
    bad_source = copy.deepcopy(source)
    bad_source["sha256"] = "11" * 32
    assert not _valid_native_build_binding(
        binding, settings=settings, source=bad_source, profile=profile
    )
    bad_output = copy.deepcopy(binding)
    bad_output["document"]["kernel_self_test"]["passed"] = False
    bad_output["document"]["content_sha256"] = content_sha256(bad_output["document"])
    forged_document = tmp_path / "forged-native-build.json"
    atomic_write_json(forged_document, bad_output["document"])
    bad_output["document"] = json.loads(forged_document.read_text(encoding="utf-8"))
    bad_output["document_receipt"] = _promote(
        forged_document, tmp_path / "forged-native-build-receipts"
    )
    bad_output["content_sha256"] = content_sha256(bad_output)
    assert not _valid_native_build_binding(
        bad_output, settings=settings, source=source, profile=profile
    )

    bad_runtime = copy.deepcopy(binding)
    bad_runtime["document"]["runtime"]["pid"] = 0
    bad_runtime["document"]["content_sha256"] = content_sha256(bad_runtime["document"])
    forged_runtime_document = tmp_path / "forged-native-build-runtime.json"
    atomic_write_json(forged_runtime_document, bad_runtime["document"])
    bad_runtime["document"] = json.loads(forged_runtime_document.read_text(encoding="utf-8"))
    bad_runtime["document_receipt"] = _promote(
        forged_runtime_document, tmp_path / "forged-native-build-runtime-receipts"
    )
    bad_runtime["content_sha256"] = content_sha256(bad_runtime)
    assert not _valid_native_build_binding(
        bad_runtime, settings=settings, source=source, profile=profile
    )

    bad_envelope_binding = copy.deepcopy(binding)
    understated_build_resource = dict(bad_envelope_binding["document"]["resource"])
    understated_build_resource["conservative_tree_peak_rss_bytes"] = 1
    bad_envelope_binding["document"]["launch_envelope"] = _launch_envelope(
        request=bad_envelope_binding["request"],
        resource_record=understated_build_resource,
        observed_tree_peak=1,
        observed_parent_peak=bad_envelope_binding["request"]["parent_launch_peak_rss_bytes"],
    )
    bad_envelope_binding["document"]["content_sha256"] = content_sha256(
        bad_envelope_binding["document"]
    )
    forged_envelope_document = tmp_path / "forged-native-build-envelope.json"
    atomic_write_json(forged_envelope_document, bad_envelope_binding["document"])
    bad_envelope_binding["document"] = json.loads(
        forged_envelope_document.read_text(encoding="utf-8")
    )
    bad_envelope_binding["document_receipt"] = _promote(
        forged_envelope_document, tmp_path / "forged-native-build-envelope-receipts"
    )
    bad_envelope_binding["content_sha256"] = content_sha256(bad_envelope_binding)
    assert not _valid_native_build_binding(
        bad_envelope_binding, settings=settings, source=source, profile=profile
    )

    for field, forged_value in (
        ("bytes", binding["binary_receipt"]["bytes"] + 1),
        ("path", str(tmp_path / "missing.native")),
        ("file_sha256", "00" * 32),
    ):
        forged = copy.deepcopy(binding)
        forged["binary_receipt"][field] = forged_value
        forged["content_sha256"] = content_sha256(forged)
        assert not _valid_native_build_binding(
            forged, settings=settings, source=source, profile=profile
        )


def test_timeout_kills_entire_isolated_process_group(tmp_path: Path) -> None:
    marker = tmp_path / "processes.json"
    request = {
        "settings": _settings(),
        "config_sha256": "89" * 32,
    }
    with pytest.raises(ThetaCompletionEvaluationError, match="timeout"):
        _launch_isolated(
            target=_sleeping_descendant_worker,
            target_args=(str(marker),),
            request=request,
            name="theta-timeout-probe",
            timeout_seconds=1,
        )
    record = json.loads(marker.read_text(encoding="utf-8"))
    assert not _process_group_members(record["process_group_id"])


def test_resource_and_launch_envelopes_fail_closed() -> None:
    request = {
        "settings": _settings(mode="preflight"),
        "parent_launch_peak_rss_bytes": 64 * 1024**2,
    }
    resource = {
        "monitor": "recursive live process-tree RSS plus conservative child peak",
        "role": "side",
        "worker_pid": 12345,
        "process_group_id": 12345,
        "parent_launch_peak_rss_bytes": request["parent_launch_peak_rss_bytes"],
        "worker_peak_rss_bytes": 80 * 1024**2,
        "maximum_live_descendant_rss_bytes": 10 * 1024**2,
        "rusage_children_peak_rss_bytes": 12 * 1024**2,
        "maximum_live_tree_rss_bytes": 90 * 1024**2,
        "conservative_tree_peak_rss_bytes": 92 * 1024**2,
        "declared_rss_cap_bytes": request["settings"]["max_rss_bytes"],
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "tree_below_declared_cap": True,
        "parent_plus_tree_below_one_gib": True,
    }
    assert _valid_resource_record(resource, request=request, role="side")
    envelope = _launch_envelope(
        request=request,
        resource_record=resource,
        observed_tree_peak=91 * 1024**2,
        observed_parent_peak=65 * 1024**2,
    )
    assert _valid_launch_envelope(envelope, request, resource)

    bad_resource = dict(resource)
    bad_resource["conservative_tree_peak_rss_bytes"] += 1
    assert not _valid_resource_record(bad_resource, request=request, role="side")
    for field in ("worker_pid", "process_group_id"):
        bad_resource = dict(resource)
        bad_resource[field] = 0
        assert not _valid_resource_record(bad_resource, request=request, role="side")
    bad_resource = dict(resource)
    bad_resource["maximum_live_tree_rss_bytes"] = 89 * 1024**2
    assert not _valid_resource_record(bad_resource, request=request, role="side")
    bad_envelope = dict(envelope)
    bad_envelope["strictly_below_one_gib"] = False
    bad_envelope["content_sha256"] = content_sha256(bad_envelope)
    assert not _valid_launch_envelope(bad_envelope, request, resource)
    bad_envelope = dict(envelope)
    bad_envelope["parent_observed_child_tree_peak_rss_bytes"] = -1
    bad_envelope["content_sha256"] = content_sha256(bad_envelope)
    assert not _valid_launch_envelope(bad_envelope, request, resource)

    understated_resource = dict(resource)
    understated_resource["conservative_tree_peak_rss_bytes"] = 1
    understated_envelope = _launch_envelope(
        request=request,
        resource_record=understated_resource,
        observed_tree_peak=1,
        observed_parent_peak=request["parent_launch_peak_rss_bytes"],
    )
    assert understated_envelope["child_conservative_peak_rss_bytes"] == 1
    assert not _valid_launch_envelope(understated_envelope, request, resource)

    runtime = runtime_metadata()
    assert _valid_runtime(runtime, expected_pid=runtime["pid"])
    runtime["pid"] = 0
    assert not _valid_runtime(runtime)


def _preflight_terminal_fixture(
    tmp_path: Path,
) -> tuple[dict[str, object], dict[str, object], str]:
    settings = _settings(mode="preflight")
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    profile = _backend_profile(settings, source)
    full_bank = build_bank()[0]
    core_bank = build_cycle_neighbor_core_bank()
    root = circulant_root(12, 2)
    orbits = synthetic_orbits(root, root.edge_count)
    observed = 64 * 1024**2
    core_plan = preflight_native_bank(
        root,
        orbits,
        core_bank,
        batch_size=8,
        workers=4,
        limits=_native_limits(settings),
        observed_peak_rss_bytes=observed,
    ).to_dict()
    reroot_plan = preflight_six_cycle_roots(
        root,
        orbits,
        np.zeros((164, orbits.orbit_count), dtype=np.uint32),
        binding_sha256=full_bank.bank_sha256,
        batch_size=8,
        workers=4,
        limits=_reroot_limits(settings),
        observed_peak_rss_bytes=observed,
    ).to_dict()
    certificate = {
        "schema": "synthetic-theta-bank-certificate-v1",
        "full_bank_sha256": full_bank.bank_sha256,
        "core_bank_sha256": core_bank.bank_sha256,
    }
    certificate["content_sha256"] = content_sha256(certificate)
    burnside_binding = {
        "path": str((tmp_path / "burnside.json").resolve()),
        "file_sha256": "10" * 32,
        "content_sha256": "11" * 32,
    }
    bank_path = (tmp_path / "bank.json").resolve()
    orbit_paths = {side: str((tmp_path / f"{side}.npz").resolve()) for side in ("left", "right")}
    orbit_hashes = {"left": "21" * 32, "right": "22" * 32}
    context = {
        "burnside_binding": burnside_binding,
        "burnside_top_path": burnside_binding["path"],
        "orbit_paths": orbit_paths,
        "orbit_file_sha256": orbit_hashes,
        "bank_artifact_path": str(bank_path),
        "bank_certificate": certificate,
        "full_bank_sha256": full_bank.bank_sha256,
        "core_bank_sha256": core_bank.bank_sha256,
        "core_bank": core_bank,
        "sides": {
            side: {
                "core_plan": core_plan,
                "reroot_plan": reroot_plan,
                "orbit_sizes": np.asarray(orbits.sizes, dtype="<u8"),
                "point_orbits": orbits,
            }
            for side in ("left", "right")
        },
    }
    config = {
        "schema": SCHEMA,
        "source_sha256": source["sha256"],
        "burnside": burnside_binding,
        "bank_certificate_sha256": certificate["content_sha256"],
        "backend_profile_sha256": profile["content_sha256"],
        "settings": settings,
    }
    config_sha256 = canonical_sha256(config)
    requests = {}
    sides = {}
    receipts = {}
    envelopes = {}
    for side_index, side in enumerate(("left", "right")):
        request = {
            "schema": SIDE_REQUEST_SCHEMA,
            "side": side,
            "run_nonce": f"{side_index + 1:032x}",
            "settings": settings,
            "config_sha256": config_sha256,
            "source": source,
            "source_sha256": source["sha256"],
            "backend_profile": profile,
            "native_build": None,
            "burnside_top_path": burnside_binding["path"],
            "left_npz_path": orbit_paths["left"],
            "right_npz_path": orbit_paths["right"],
            "orbit_npz_file_sha256": orbit_hashes[side],
            "bank_artifact_path": str(bank_path),
            "bank_certificate": certificate,
            "full_bank_sha256": full_bank.bank_sha256,
            "core_bank_sha256": core_bank.bank_sha256,
            "contribution_output_path": str((tmp_path / f"{side}-worker.npz").resolve()),
            "parent_launch_peak_rss_bytes": observed,
        }
        request["content_sha256"] = content_sha256(request)
        worker_peak = 80 * 1024**2
        pid = 23_456 + side_index
        resource = {
            "monitor": "recursive live process-tree RSS plus conservative child peak",
            "role": "side",
            "worker_pid": pid,
            "process_group_id": pid,
            "parent_launch_peak_rss_bytes": observed,
            "worker_peak_rss_bytes": worker_peak,
            "maximum_live_descendant_rss_bytes": 0,
            "rusage_children_peak_rss_bytes": 0,
            "maximum_live_tree_rss_bytes": worker_peak,
            "conservative_tree_peak_rss_bytes": worker_peak,
            "declared_rss_cap_bytes": settings["max_rss_bytes"],
            "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
            "tree_below_declared_cap": True,
            "parent_plus_tree_below_one_gib": True,
        }
        envelope = _launch_envelope(
            request=request,
            resource_record=resource,
            observed_tree_peak=worker_peak,
            observed_parent_peak=observed,
        )
        runtime = runtime_metadata()
        runtime["pid"] = pid
        document = {
            "schema": SIDE_SCHEMA,
            "status": "ok",
            "side": side,
            "run_nonce": request["run_nonce"],
            "config_sha256": config_sha256,
            "source_sha256": source["sha256"],
            "full_bank_sha256": full_bank.bank_sha256,
            "core_bank_sha256": core_bank.bank_sha256,
            "orbit_npz_file_sha256": orbit_hashes[side],
            "elapsed_seconds": 1.0,
            "peak_rss_bytes": 96 * 1024**2,
            "resource": resource,
            "launch_envelope": envelope,
            "result": {
                "mode": "preflight",
                "core_preflight": core_plan,
                "reroot_preflight": reroot_plan,
                "resource_admission": _resource_admission_record(core_plan, reroot_plan, request),
            },
            "runtime": runtime,
        }
        document["content_sha256"] = content_sha256(document)
        source_path = tmp_path / f"fresh-{side}.json"
        atomic_write_json(source_path, document)
        sides[side] = json.loads(source_path.read_text(encoding="utf-8"))
        receipts[side] = _promote(source_path, tmp_path / "side_receipts")
        requests[side] = request
        envelopes[side] = envelope
    top = {
        "schema": SCHEMA,
        "status": "ok",
        "config_sha256": config_sha256,
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "burnside": burnside_binding,
        "bank_certificate": certificate,
        "backend_profile": profile,
        "native_build": None,
        "requests": requests,
        "sides": sides,
        "side_receipts": receipts,
        "launch_envelopes": envelopes,
        "controls": _controls_record("preflight", sides, None),
        "comparison": _comparison_record("preflight"),
        "exactness": _exactness_record("preflight"),
        "runtime": runtime_metadata(),
    }
    top["content_sha256"] = content_sha256(top)
    assert _terminal_valid(top, config_sha256=config_sha256, context=context)
    return top, context, config_sha256


def _reseal_side(
    top: dict[str, object],
    side: str,
    directory: Path,
    label: str,
) -> None:
    document = top["sides"][side]
    document["content_sha256"] = content_sha256(document)
    path = directory / f"{label}-{side}.json"
    atomic_write_json(path, document)
    top["sides"][side] = json.loads(path.read_text(encoding="utf-8"))
    top["side_receipts"][side] = _promote(path, directory / "mutated_side_receipts")
    top["launch_envelopes"][side] = top["sides"][side]["launch_envelope"]
    top["content_sha256"] = content_sha256(top)


def test_terminal_cache_rejects_full_coherently_rehashed_mutation_corpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    top, context, config_sha256 = _preflight_terminal_fixture(tmp_path)
    monkeypatch.setattr(theta_eval, "_resolve_terminal_context", lambda _value: context)
    top_path = tmp_path / "top.json"
    atomic_write_json(top_path, top)
    assert _cached_valid(top_path, config_sha256)

    def rejected(forged: dict[str, object], label: str) -> None:
        forged["content_sha256"] = content_sha256(forged)
        assert not _terminal_valid(forged, config_sha256=config_sha256, context=context), label
        candidate = tmp_path / f"{label}.json"
        atomic_write_json(candidate, forged)
        assert not _cached_valid(candidate, config_sha256), label

    for label, mutate in (
        ("extra_top_field", lambda item: item.__setitem__("unexpected", True)),
        ("empty_sides", lambda item: item.__setitem__("sides", {})),
        ("missing_side", lambda item: item["requests"].pop("right")),
        ("extra_side", lambda item: item["side_receipts"].__setitem__("extra", {})),
        (
            "top_source",
            lambda item: item.__setitem__("source_sha256", "00" * 32),
        ),
        (
            "comparison_mismatch",
            lambda item: item["comparison"].__setitem__("mismatch_count", 1),
        ),
        (
            "comparison_witness",
            lambda item: item["comparison"].__setitem__("first_positive_witness", 0),
        ),
        (
            "controls",
            lambda item: item["controls"].__setitem__("sequential_sides", False),
        ),
    ):
        forged = copy.deepcopy(top)
        mutate(forged)
        rejected(forged, label)

    for field, forged_value in (
        ("bytes", top["side_receipts"]["left"]["bytes"] + 1),
        ("path", str((tmp_path / "missing-side.json").resolve())),
        ("file_sha256", "00" * 32),
    ):
        forged = copy.deepcopy(top)
        forged["side_receipts"]["left"][field] = forged_value
        rejected(forged, f"receipt_{field}")

    side_mutations = {
        "side_mode": lambda item: item["result"].__setitem__("mode", "evaluate"),
        "side_plan": lambda item: item["result"]["core_preflight"].__setitem__(
            "q_scalar_matvecs", item["result"]["core_preflight"]["q_scalar_matvecs"] + 1
        ),
        "side_admission": lambda item: item["result"]["resource_admission"].__setitem__(
            "fused_previously_missing_bytes",
            item["result"]["resource_admission"]["fused_previously_missing_bytes"] + 1,
        ),
        "side_bank": lambda item: item.__setitem__("full_bank_sha256", "00" * 32),
        "side_orbit": lambda item: item.__setitem__("orbit_npz_file_sha256", "00" * 32),
        "side_source": lambda item: item.__setitem__("source_sha256", "00" * 32),
        "side_resource": lambda item: item["resource"].__setitem__(
            "conservative_tree_peak_rss_bytes",
            item["resource"]["conservative_tree_peak_rss_bytes"] + 1,
        ),
        "side_worker_pid_zero": lambda item: item["resource"].__setitem__("worker_pid", 0),
        "side_group_zero": lambda item: item["resource"].__setitem__("process_group_id", 0),
        "side_inconsistent_tree": lambda item: item["resource"].__setitem__(
            "maximum_live_tree_rss_bytes",
            item["resource"]["worker_peak_rss_bytes"] - 1,
        ),
    }
    for label, mutate in side_mutations.items():
        forged = copy.deepcopy(top)
        mutate(forged["sides"]["left"])
        _reseal_side(forged, "left", tmp_path, label)
        rejected(forged, label)

    forged = copy.deepcopy(top)
    envelope = forged["sides"]["left"]["launch_envelope"]
    envelope["strictly_below_one_gib"] = False
    envelope["content_sha256"] = content_sha256(envelope)
    _reseal_side(forged, "left", tmp_path, "side_envelope")
    rejected(forged, "side_envelope")

    forged = copy.deepcopy(top)
    envelope = forged["sides"]["left"]["launch_envelope"]
    envelope["parent_observed_child_tree_peak_rss_bytes"] = -1
    envelope["content_sha256"] = content_sha256(envelope)
    _reseal_side(forged, "left", tmp_path, "side_negative_observation")
    rejected(forged, "side_negative_observation")

    forged = copy.deepcopy(top)
    request = forged["requests"]["left"]
    actual_resource = forged["sides"]["left"]["resource"]
    understated_resource = dict(actual_resource)
    understated_resource["conservative_tree_peak_rss_bytes"] = 1
    forged["sides"]["left"]["launch_envelope"] = _launch_envelope(
        request=request,
        resource_record=understated_resource,
        observed_tree_peak=1,
        observed_parent_peak=request["parent_launch_peak_rss_bytes"],
    )
    _reseal_side(forged, "left", tmp_path, "side_envelope_resource_mismatch")
    rejected(forged, "side_envelope_resource_mismatch")

    for label, field in (
        ("request_bank", "full_bank_sha256"),
        ("request_orbit", "orbit_npz_file_sha256"),
        ("request_source", "source_sha256"),
    ):
        forged = copy.deepcopy(top)
        forged["requests"]["left"][field] = "00" * 32
        forged["requests"]["left"]["content_sha256"] = content_sha256(forged["requests"]["left"])
        rejected(forged, label)

    left_path = Path(top["side_receipts"]["left"]["path"])
    left_path.write_text(left_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert not _cached_valid(top_path, config_sha256)
