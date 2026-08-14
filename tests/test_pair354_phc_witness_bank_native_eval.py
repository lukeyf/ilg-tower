from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from experiments._provenance import (
    canonical_sha256,
    content_sha256,
    file_sha256,
    source_manifest,
)
from experiments.benchmarks import benchmark_line_hom_bank_native as native
from experiments.brec import evaluate_pair354_phc_witness_bank as runner
from experiments.brec.audit_pair354_phc_witness_bank import build_bank
from ilg_tower.line_hom_bank import _contribution_digest


def _sleeping_process_group(handshake: Any) -> None:
    os.setsid()
    descendant = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
    )
    handshake.send(
        {
            "process_group_id": os.getpgrp(),
            "descendant_pid": descendant.pid,
        }
    )
    handshake.close()
    time.sleep(60)


def _native_settings(**overrides: object) -> dict[str, object]:
    settings: dict[str, object] = {
        "pair_index": 354,
        "depth": 4,
        "mode": "preflight",
        "candidate_count": 32,
        "backend": runner.NATIVE_BACKEND,
        "batch_size": 8,
        "workers": 4,
        "compiler": "compiler-stub",
        "modulus": native.MODULUS,
        "series_group_size": 4,
        "max_series_recurrences": 32,
        "edge_chunk_size": 262_144,
        "max_rss_bytes": 896 * 1024**2,
        "rss_headroom_bytes": 96 * 1024**2,
        "max_payload_bytes": 704 * 1024**2,
        "max_q_scalar_matvecs": 2_000_000,
        "max_edge_column_updates": 200_000_000_000,
        "max_candidate_row_updates": 100_000_000_000,
        "timeout_seconds": 21_600,
        "parent_loads_brec_object_array": False,
        "rebuilds_graph_or_line_tower": False,
        "fresh_child_per_side": True,
        "sequential_sides": True,
    }
    settings.update(overrides)
    return settings


def _compiler_binding(compiler: object) -> dict[str, object]:
    executable = Path(sys.executable).resolve()
    record: dict[str, object] = {
        "compiler_requested": compiler,
        "compiler_path": str(executable),
        "compiler_sha256": file_sha256(executable),
        "compiler_version": "compiler-free-test-binding",
        "flags": list(native.NATIVE_COMPILE_FLAGS),
    }
    record["binding_sha256"] = canonical_sha256(record)
    return record


def _profile(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, dict[str, object], dict[str, Any]]:
    monkeypatch.setattr(runner, "_native_compiler_binding", _compiler_binding)
    bank = build_bank()[0]
    settings = _native_settings()
    return bank, settings, runner._backend_profile(settings, bank)


def _compiled_native_binding_worker(output_directory: str) -> None:
    """Build the synthetic integration fixture with a fresh process high-water mark."""

    temporary = Path(output_directory)
    destination = temporary / "bundle.json"
    try:
        bank = build_bank()[0]
        settings = _native_settings(
            compiler="clang++",
            mode="evaluate",
            max_rss_bytes=768 * 1024**2,
            timeout_seconds=120,
        )
        source = source_manifest(runner.SOURCE_PATHS, root=runner.REPO_ROOT)
        profile = runner._backend_profile(settings, bank)
        request = {
            "run_nonce": "7" * 32,
            "settings": settings,
            "source": source,
            "source_sha256": source["sha256"],
            "backend_profile": profile,
            "build_recipe": runner._native_build_recipe(settings, source, profile),
            "parent_launch_peak_rss_bytes": 0,
        }
        worker_document = temporary / "worker.json"
        worker_binary = temporary / "worker.native"
        (
            document,
            observed_tree_peak,
            observed_parent_peak,
        ) = runner._run_fresh_native_build(
            request,
            output_path=worker_document,
            binary_path=worker_binary,
            timeout_seconds=120,
        )
        binary_receipt = runner._promote_file(worker_binary, temporary / "binaries")
        if not runner._valid_native_build_document(
            document,
            request=request,
            binary_receipt=binary_receipt,
        ):
            raise AssertionError("fresh native build document failed validation")
        document_receipt = runner._promote_file(worker_document, temporary / "documents")
        binding = runner._native_build_binding(
            request=request,
            document=document,
            document_receipt=document_receipt,
            binary_receipt=binary_receipt,
            parent_observed_tree_peak_rss_bytes=observed_tree_peak,
            parent_observed_peak_rss_bytes=observed_parent_peak,
        )
        if not runner._valid_native_build_binding(
            binding,
            settings=settings,
            source=source,
            backend_profile=profile,
        ):
            raise AssertionError("fresh native build binding failed validation")
        payload: dict[str, Any] = {
            "status": "ok",
            "settings": settings,
            "source": source,
            "profile": profile,
            "request": request,
            "document": document,
            "binary_receipt": binary_receipt,
            "binding": binding,
        }
    except Exception as error:  # noqa: BLE001 - durable spawned-test failure
        payload = {
            "status": "error",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
    runner.atomic_write_json(destination, payload)


def _resign_profile(profile: dict[str, Any]) -> None:
    profile["content_sha256"] = content_sha256(profile)


def _resign_compiler(profile: dict[str, Any]) -> None:
    compiler = profile["compiler"]
    compiler["binding_sha256"] = canonical_sha256(
        {key: value for key, value in compiler.items() if key != "binding_sha256"}
    )
    _resign_profile(profile)


def _fake_build_receipt(profile: dict[str, Any], payload: bytes) -> dict[str, Any]:
    source = profile["native_cpp"]
    compiler = profile["compiler"]
    record: dict[str, Any] = {
        "schema": native.NATIVE_BUILD_SCHEMA,
        "source_name": native.SOURCE.name,
        "source_bytes": source["bytes"],
        "source_sha256": source["file_sha256"],
        "verified_source_sha256": source["file_sha256"],
        "compiler_requested": compiler["compiler_requested"],
        "compiler_path": compiler["compiler_path"],
        "compiler_sha256": compiler["compiler_sha256"],
        "compiler_version": compiler["compiler_version"],
        "flags": list(compiler["flags"]),
        "binary_bytes": len(payload),
        "binary_sha256": sha256(payload).hexdigest(),
    }
    record["binding_sha256"] = canonical_sha256(record)
    return native.NativeBuildReceipt(**(record | {"flags": tuple(record["flags"])})).to_dict()


def _resign_build_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    record = {key: value for key, value in receipt.items() if key != "binding_sha256"}
    record["binding_sha256"] = canonical_sha256(record)
    return native.NativeBuildReceipt(**(record | {"flags": tuple(record["flags"])})).to_dict()


def test_native_profile_pins_bank_sources_compiler_flags_and_production_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bank, settings, profile = _profile(monkeypatch)

    assert bank.bank_sha256 == runner.PRODUCTION_BANK_SHA256
    assert profile["bank_sha256"] == runner.PRODUCTION_BANK_SHA256
    assert profile["profile"] == runner.NATIVE_PROFILE_NAME
    assert profile["production"] is True
    assert profile["modulus"] == 524_287
    assert profile["batch_size"] == 8
    assert profile["workers"] == 4
    assert profile["series_group_size"] == 4
    assert profile["max_series_recurrences"] == 32
    assert profile["max_native_columns"] == native.MAX_NATIVE_COLUMNS == 64
    assert profile["native_wrapper"] == {
        "path": str(runner.NATIVE_WRAPPER_PATH.resolve()),
        "bytes": runner.NATIVE_WRAPPER_PATH.stat().st_size,
        "file_sha256": runner.AUDITED_NATIVE_WRAPPER_SHA256,
    }
    assert profile["native_cpp"] == {
        "path": str(native.SOURCE.resolve()),
        "bytes": native.SOURCE.stat().st_size,
        "file_sha256": runner.AUDITED_NATIVE_CPP_SHA256,
    }
    assert profile["compiler"]["flags"] == list(native.NATIVE_COMPILE_FLAGS)
    assert file_sha256(runner.NATIVE_WRAPPER_PATH) == runner.AUDITED_NATIVE_WRAPPER_SHA256
    assert file_sha256(native.SOURCE) == runner.AUDITED_NATIVE_CPP_SHA256
    assert "experiments/benchmarks/benchmark_line_hom_bank_native.py" in runner.SOURCE_PATHS
    assert "experiments/benchmarks/line_hom_bank_native.cpp" in runner.SOURCE_PATHS
    assert runner._valid_backend_profile(profile, settings=settings, bank=bank)
    assert runner._valid_backend_profile_without_subprocess(profile, settings=settings, bank=bank)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("candidate_count", 31),
        ("modulus", 524_286),
        ("batch_size", 4),
        ("workers", 2),
        ("series_group_size", 3),
        ("max_series_recurrences", 31),
    ],
)
def test_native_profile_rejects_every_relaxed_production_parameter(
    monkeypatch: pytest.MonkeyPatch, key: str, value: int
) -> None:
    bank, settings, _ = _profile(monkeypatch)
    settings[key] = value
    with pytest.raises(runner.Pair354PHCEvaluationError, match="parameters changed"):
        runner._backend_profile(settings, bank)


@pytest.mark.parametrize(
    ("section", "key", "value", "resign_nested"),
    [
        (None, "profile", "native-m19-forged", False),
        (None, "modulus", 524_286, False),
        (None, "batch_size", 4, False),
        (None, "workers", 2, False),
        (None, "series_group_size", 3, False),
        (None, "max_series_recurrences", 31, False),
        (None, "max_native_columns", 63, False),
        (None, "bank_sha256", "0" * 64, False),
        ("native_wrapper", "path", "/forged/wrapper.py", False),
        ("native_wrapper", "bytes", 1, False),
        ("native_wrapper", "file_sha256", "0" * 64, False),
        ("native_cpp", "path", "/forged/native.cpp", False),
        ("native_cpp", "bytes", 1, False),
        ("native_cpp", "file_sha256", "0" * 64, False),
        ("compiler", "compiler_requested", "forged++", True),
        ("compiler", "compiler_version", "forged compiler", True),
        ("compiler", "flags", ["-O0"], True),
        ("process_tree_monitor", "psutil_version", "0-forged", False),
    ],
)
def test_resigned_native_profile_mutations_are_rejected_without_compilation(
    monkeypatch: pytest.MonkeyPatch,
    section: str | None,
    key: str,
    value: object,
    resign_nested: bool,
) -> None:
    bank, settings, profile = _profile(monkeypatch)
    forged = copy.deepcopy(profile)
    target = forged if section is None else forged[section]
    target[key] = value
    if resign_nested:
        _resign_compiler(forged)
    else:
        _resign_profile(forged)

    assert forged["content_sha256"] == content_sha256(forged)
    assert not runner._valid_backend_profile(forged, settings=settings, bank=bank)
    worker_valid = runner._valid_backend_profile_without_subprocess(
        forged, settings=settings, bank=bank
    )
    # The isolated side deliberately does not launch ``compiler --version``.
    # It can validate that the version text is content-bound, but only the
    # parent-side validator can compare that text with a fresh subprocess.
    assert worker_valid is (section == "compiler" and key == "compiler_version")


def test_fake_native_build_receipt_is_fully_bound_to_admitted_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, profile = _profile(monkeypatch)
    receipt = _fake_build_receipt(profile, b"compiler-free-native-binary-fixture")

    assert runner._native_build_receipt_from_dict(receipt).to_dict() == receipt
    assert runner._valid_native_build_receipt(receipt, profile=profile)

    mutations = (
        {"source_name": "forged.cpp"},
        {"source_bytes": receipt["source_bytes"] + 1},
        {"source_sha256": "0" * 64, "verified_source_sha256": "0" * 64},
        {"compiler_requested": "forged++"},
        {"compiler_version": "forged compiler"},
        {"flags": ["-O0"]},
    )
    for changes in mutations:
        forged = copy.deepcopy(receipt)
        forged.update(changes)
        forged = _resign_build_receipt(forged)
        assert forged["binding_sha256"] == canonical_sha256(
            {key: value for key, value in forged.items() if key != "binding_sha256"}
        )
        assert not runner._valid_native_build_receipt(forged, profile=profile)

    stale_binding = copy.deepcopy(receipt)
    stale_binding["binary_bytes"] += 1
    assert not runner._valid_native_build_receipt(stale_binding, profile=profile)


def test_native_binary_descriptor_and_promoted_receipt_reject_all_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, settings, profile = _profile(monkeypatch)
    payload = b"compiler-free-native-binary-fixture"
    build_receipt = _fake_build_receipt(profile, payload)
    digest = sha256(payload).hexdigest()
    binary_path = tmp_path / f"{digest}.native"
    binary_path.write_bytes(payload)
    source = {"sha256": "2" * 64}
    request = {
        "run_nonce": "1" * 32,
        "source_sha256": source["sha256"],
        "backend_profile": profile,
        "build_recipe": runner._native_build_recipe(settings, source, profile),
    }
    descriptor = runner._native_build_binary_descriptor(
        binary_path,
        request=request,
        build_receipt=build_receipt,
    )
    promoted = {
        "path": str(binary_path),
        "file_sha256": digest,
        "bytes": len(payload),
    }
    assert runner._valid_native_build_binary(
        descriptor,
        promoted,
        request=request,
        build_receipt=build_receipt,
    )

    descriptor_mutations = {
        "schema": "forged-schema",
        "run_nonce": "3" * 32,
        "source_sha256": "3" * 64,
        "backend_profile_sha256": "3" * 64,
        "build_recipe_sha256": "3" * 64,
        "native_build_sha256": "3" * 64,
        "representation": "forged representation",
        "bytes": len(payload) + 1,
        "file_sha256": "3" * 64,
    }
    for key, value in descriptor_mutations.items():
        forged = copy.deepcopy(descriptor)
        forged[key] = value
        forged["content_sha256"] = content_sha256(forged)
        assert not runner._valid_native_build_binary(
            forged,
            promoted,
            request=request,
            build_receipt=build_receipt,
        )

    for key, value in {
        "path": str(tmp_path / "wrong-name.native"),
        "file_sha256": "4" * 64,
        "bytes": len(payload) + 1,
    }.items():
        forged = copy.deepcopy(promoted)
        forged[key] = value
        assert not runner._valid_native_build_binary(
            descriptor,
            forged,
            request=request,
            build_receipt=build_receipt,
        )

    binary_path.write_bytes(payload + b"drift")
    assert not runner._valid_native_build_binary(
        descriptor,
        promoted,
        request=request,
        build_receipt=build_receipt,
    )


@pytest.fixture(scope="module")
def compiled_native_binding(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Compile only the tiny audited synthetic probe; never open BREC inputs."""

    temporary = tmp_path_factory.mktemp("pair354-native-build")
    context = mp.get_context("spawn")
    process = context.Process(
        target=_compiled_native_binding_worker,
        args=(str(temporary),),
        name="pair354-native-test-harness",
    )
    process.start()
    process.join(timeout=180)
    if process.is_alive():
        runner._terminate_process_tree(process)
        raise AssertionError("isolated native test harness timed out")
    bundle_path = temporary / "bundle.json"
    assert process.exitcode == 0 and bundle_path.is_file()
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert bundle["status"] == "ok", bundle.get("traceback", bundle)
    bundle["bank"] = build_bank()[0]
    assert runner._valid_native_build_binding(
        bundle["binding"],
        settings=bundle["settings"],
        source=bundle["source"],
        backend_profile=bundle["profile"],
    )
    return bundle


def test_promoted_native_binary_loads_without_invoking_a_compiler(
    compiled_native_binding: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_init(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("side loader attempted to compile")

    monkeypatch.setattr(runner.CompiledNativeBank, "__init__", forbidden_init)
    with runner._LoadedNativeBank(compiled_native_binding["binding"]) as loaded:
        probe = runner._native_build_self_test(
            loaded,
            max_rss_bytes=compiled_native_binding["settings"]["max_rss_bytes"],
        )
    assert probe == compiled_native_binding["document"]["kernel_self_test"]
    assert probe == runner._expected_native_self_test()


def test_native_build_document_and_binding_reject_hostile_resource_evidence(
    compiled_native_binding: dict[str, Any],
) -> None:
    request = compiled_native_binding["request"]
    binary_receipt = compiled_native_binding["binary_receipt"]
    document = compiled_native_binding["document"]

    for key, value in document["resource"].items():
        forged = copy.deepcopy(document)
        if isinstance(value, bool):
            forged["resource"][key] = not value
        elif isinstance(value, str):
            forged["resource"][key] = f"{value}-forged"
        elif key in {
            "build_worker_peak_rss_bytes",
            "maximum_live_descendant_rss_bytes",
            "rusage_children_peak_rss_bytes",
            "maximum_live_tree_rss_bytes",
            "conservative_build_tree_peak_rss_bytes",
        }:
            forged["resource"][key] = int(request["settings"]["max_rss_bytes"])
        else:
            forged["resource"][key] = int(value) + 1
        forged["content_sha256"] = content_sha256(forged)
        assert not runner._valid_native_build_document(
            forged,
            request=request,
            binary_receipt=binary_receipt,
        ), key

    forged = copy.deepcopy(document)
    forged["elapsed_seconds"] = -1.0
    forged["content_sha256"] = content_sha256(forged)
    assert not runner._valid_native_build_document(
        forged,
        request=request,
        binary_receipt=binary_receipt,
    )

    for key, value in document["runtime"].items():
        forged = copy.deepcopy(document)
        forged["runtime"][key] = int(value) + 1 if key == "pid" else f"{value}-forged"
        forged["content_sha256"] = content_sha256(forged)
        assert not runner._valid_native_build_document(
            forged,
            request=request,
            binary_receipt=binary_receipt,
        ), key

    binding = compiled_native_binding["binding"]
    for key, value in {
        "parent_observed_tree_peak_rss_bytes": (
            binding["conservative_build_tree_peak_rss_bytes"] + 1
        ),
        "parent_observed_peak_rss_bytes": 0,
        "conservative_build_tree_peak_rss_bytes": (
            binding["conservative_build_tree_peak_rss_bytes"] + 1
        ),
    }.items():
        forged_binding = copy.deepcopy(binding)
        forged_binding[key] = value
        forged_binding["content_sha256"] = content_sha256(forged_binding)
        assert not runner._valid_native_build_binding(
            forged_binding,
            settings=compiled_native_binding["settings"],
            source=compiled_native_binding["source"],
            backend_profile=compiled_native_binding["profile"],
        )


def _native_terminal_case(
    tmp_path: Path,
    compiled_native_binding: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[str, Any], dict[str, Any], Any, Any, dict[str, Any]]:
    root = native.circulant_root(17, 4)
    point_orbits = native.synthetic_orbits(root, 7)
    bank = compiled_native_binding["bank"]
    settings = compiled_native_binding["settings"]
    source = compiled_native_binding["source"]
    profile = compiled_native_binding["profile"]
    binding = compiled_native_binding["binding"]
    certificate = {"root_gluing_semantics_sha256": "9" * 64}
    request = {
        "side": "left",
        "run_nonce": "8" * 32,
        "settings": settings,
        "config_sha256": "6" * 64,
        "source": source,
        "source_sha256": source["sha256"],
        "backend_profile": profile,
        "native_build": binding,
        "bank_sha256": bank.bank_sha256,
        "bank_certificate": certificate,
        "candidate_identifiers": [candidate.identifier for candidate in bank.candidates],
        "orbit_npz_file_sha256": "a" * 64,
    }
    orbit = runner.OrbitInput(
        "left",
        tmp_path / "synthetic-orbit.npz",
        {"file_sha256": "a" * 64, "bytes": 1},
        {
            "orbit_count": point_orbits.orbit_count,
            "l3_order": root.order,
            "target_order": root.edge_count,
        },
    )
    monkeypatch.setattr(runner, "_load_orbit_problem", lambda _orbit: (root, point_orbits))
    preflight = native.preflight_native_bank(
        root,
        point_orbits,
        bank,
        batch_size=8,
        workers=4,
        limits=runner._native_limits(settings),
    )
    with runner._LoadedNativeBank(binding) as loaded:
        evaluated = native.evaluate_native_bank(
            root,
            point_orbits,
            bank,
            compiled=loaded,
            batch_size=8,
            workers=4,
            limits=runner._native_limits(settings),
        )
    canonical, values, digest, normalized = runner._canonicalize_native_result(
        evaluated,
        bank=bank,
        point_orbits=point_orbits,
        build_receipt=binding["document"]["build_receipt"],
    )
    raw_path = tmp_path / "native-contributions.u64"
    descriptor = runner._write_contributions(raw_path, canonical, request, digest)
    contribution_receipt = runner._promote_file(raw_path, tmp_path / "contributions")
    side = {
        "schema": runner.SIDE_SCHEMA,
        "status": "ok",
        "side": "left",
        "run_nonce": request["run_nonce"],
        "config_sha256": request["config_sha256"],
        "source_sha256": source["sha256"],
        "bank_sha256": bank.bank_sha256,
        "burnside_top_file_sha256": "b" * 64,
        "orbit_npz_file_sha256": "a" * 64,
        "result": {
            "mode": "evaluate",
            "preflight": preflight.to_dict(),
            "candidate_identifiers": request["candidate_identifiers"],
            "native_build_receipt": binding["document"]["build_receipt"],
            "native_build_binding_sha256": binding["content_sha256"],
            "backend_profile_sha256": profile["content_sha256"],
            "native_kernel_self_test": binding["document"]["kernel_self_test"],
            "values": values,
            "result": normalized,
            "contribution_artifact": descriptor,
        },
        "elapsed_seconds": float(evaluated.elapsed_seconds) + 1.0,
        "peak_rss_bytes": max(
            int(evaluated.peak_rss_bytes),
            int(preflight.observed_peak_rss_bytes),
        ),
        "runtime": runner.runtime_metadata(),
    }
    side["content_sha256"] = content_sha256(side)
    request["burnside_top_file_sha256"] = "b" * 64
    return side, request, bank, orbit, contribution_receipt


def test_native_terminal_reloads_canonical_u8_and_rejects_rehashed_forgeries(
    tmp_path: Path,
    compiled_native_binding: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    side, request, bank, orbit, contribution_receipt = _native_terminal_case(
        tmp_path,
        compiled_native_binding,
        monkeypatch,
    )
    assert runner._valid_side(
        side,
        request,
        bank=bank,
        orbit=orbit,
        contribution_receipt=contribution_receipt,
    )

    mutations = (
        ("native_build_receipt", "binding_sha256", "0" * 64),
        ("native_kernel_self_test", "passed", False),
    )
    for section, key, value in mutations:
        forged = copy.deepcopy(side)
        forged["result"][section][key] = value
        if (
            isinstance(forged["result"][section], dict)
            and "content_sha256" in forged["result"][section]
        ):
            forged["result"][section]["content_sha256"] = content_sha256(forged["result"][section])
        forged["content_sha256"] = content_sha256(forged)
        assert not runner._valid_side(
            forged,
            request,
            bank=bank,
            orbit=orbit,
            contribution_receipt=contribution_receipt,
        )

    for section in ("native_source_contributions", "canonicalization"):
        forged = copy.deepcopy(side)
        nested_section = forged["result"]["result"][section]
        key = "file_sha256" if section == "native_source_contributions" else "round_trip_equal"
        nested_section[key] = "0" * 64 if key == "file_sha256" else False
        nested_section["content_sha256"] = content_sha256(nested_section)
        forged["content_sha256"] = content_sha256(forged)
        assert not runner._valid_side(
            forged,
            request,
            bank=bank,
            orbit=orbit,
            contribution_receipt=contribution_receipt,
        )

    forged_request = copy.deepcopy(request)
    del forged_request["backend_profile"]
    assert not runner._valid_side(
        side,
        forged_request,
        bank=bank,
        orbit=orbit,
        contribution_receipt=contribution_receipt,
    )

    binary_path = Path(request["native_build"]["binary_receipt"]["path"])
    original = binary_path.read_bytes()
    try:
        binary_path.write_bytes(original + b"drift")
        assert not runner._valid_side(
            side,
            request,
            bank=bank,
            orbit=orbit,
            contribution_receipt=contribution_receipt,
        )
    finally:
        binary_path.write_bytes(original)


def test_process_group_timeout_cleanup_kills_and_joins_every_descendant() -> None:
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_sleeping_process_group, args=(writer,))
    process.start()
    writer.close()
    assert reader.poll(10)
    handshake = reader.recv()
    reader.close()
    try:
        assert handshake["process_group_id"] == process.pid
        assert runner._process_group_members(process.pid)
        runner._terminate_process_tree(process, process_group_id=process.pid)
        assert not process.is_alive()
        assert not runner._process_group_members(process.pid)
    finally:
        if process.is_alive():
            runner._terminate_process_tree(process, process_group_id=process.pid)


def _canonical_case() -> tuple[Any, Any, Any, dict[str, Any]]:
    root = native.circulant_root(17, 4)
    point_orbits = native.synthetic_orbits(root, 7)
    bank = native.synthetic_bank()
    contributions = (
        np.arange(len(bank.candidates) * point_orbits.orbit_count, dtype="<u4")
        .reshape(len(bank.candidates), point_orbits.orbit_count)
        .copy(order="C")
    )
    totals = np.zeros(len(bank.candidates), dtype=np.uint64)
    for index, size in enumerate(point_orbits.sizes):
        totals += contributions[:, index].astype(np.uint64) * int(size)
        totals %= native.MODULUS
    plan = native.preflight_native_bank(
        root,
        point_orbits,
        bank,
        batch_size=8,
        workers=4,
        limits=native.NativeBankLimits(
            max_q_scalar_matvecs=1_000_000,
            max_edge_column_updates=10_000_000_000,
            max_candidate_row_updates=10_000_000_000,
            max_estimated_payload_bytes=128 * 1024**2,
            max_rss_bytes=896 * 1024**2,
            rss_headroom_bytes=1,
        ),
        observed_peak_rss_bytes=0,
    )
    build_receipt = {"binding_sha256": "5" * 64}
    result = SimpleNamespace(
        values=np.asarray(totals, dtype="<u4"),
        contributions=contributions,
        contribution_sha256="ignored-noncanonical-native-digest",
        elapsed_seconds=1.25,
        peak_rss_bytes=1234,
        plan=plan,
        native_build_sha256=build_receipt["binding_sha256"],
    )
    return result, bank, point_orbits, build_receipt


def test_native_u4_output_is_normalized_to_canonical_u8_totals_and_core_digest() -> None:
    result, bank, point_orbits, build_receipt = _canonical_case()
    canonical, totals, digest, normalized = runner._canonicalize_native_result(
        result,
        bank=bank,
        point_orbits=point_orbits,
        build_receipt=build_receipt,
    )

    assert canonical.dtype.str == "<u8"
    assert canonical.flags.c_contiguous
    np.testing.assert_array_equal(canonical, result.contributions.astype("<u8"))
    assert totals == [int(value) for value in result.values]
    assert digest == _contribution_digest(bank, point_orbits, canonical, native.MODULUS)
    assert digest != result.contribution_sha256
    assert normalized["contribution_sha256"] == digest
    assert normalized["native_source_dtype"] == "<u4"
    assert normalized["canonical_receipt_dtype"] == "<u8"
    assert normalized["native_build_sha256"] == build_receipt["binding_sha256"]
    assert normalized["batch_size"] == 8
    assert normalized["workers"] == 4


@pytest.mark.parametrize(
    "mutation",
    [
        "contribution_dtype",
        "total_dtype",
        "fortran_layout",
        "contribution_shape",
        "total_shape",
        "unreduced_contribution",
        "unreduced_total",
        "wrong_total",
        "wrong_build",
    ],
)
def test_native_output_hostile_mutations_fail_before_canonical_receipt(
    mutation: str,
) -> None:
    result, bank, point_orbits, build_receipt = _canonical_case()
    forged = copy.copy(result)
    if mutation == "contribution_dtype":
        forged.contributions = result.contributions.astype("<u8")
    elif mutation == "total_dtype":
        forged.values = result.values.astype("<u8")
    elif mutation == "fortran_layout":
        forged.contributions = np.asfortranarray(result.contributions)
    elif mutation == "contribution_shape":
        forged.contributions = result.contributions[:, :-1]
    elif mutation == "total_shape":
        forged.values = result.values.reshape(-1, 1)
    elif mutation == "unreduced_contribution":
        forged.contributions = result.contributions.copy()
        forged.contributions[0, 0] = native.MODULUS
    elif mutation == "unreduced_total":
        forged.values = result.values.copy()
        forged.values[0] = native.MODULUS
    elif mutation == "wrong_total":
        forged.values = result.values.copy()
        forged.values[0] = (int(forged.values[0]) + 1) % native.MODULUS
    elif mutation == "wrong_build":
        forged.native_build_sha256 = "6" * 64
    else:  # pragma: no cover - exhaustive parametrization guard
        raise AssertionError(mutation)

    with pytest.raises(runner.Pair354PHCEvaluationError):
        runner._canonicalize_native_result(
            forged,
            bank=bank,
            point_orbits=point_orbits,
            build_receipt=build_receipt,
        )


@pytest.fixture(scope="module")
def pair_shaped_problem() -> tuple[Any, Any, Any]:
    root = native.pair_shaped_synthetic_root()
    point_orbits = native.synthetic_orbits(root, native.PAIR_SHAPED_ORBITS)
    return root, point_orbits, build_bank()[0]


def _pair_plan(
    pair_shaped_problem: tuple[Any, Any, Any], **setting_overrides: object
) -> tuple[dict[str, object], Any]:
    root, point_orbits, bank = pair_shaped_problem
    settings = _native_settings(**setting_overrides)
    plan = native.preflight_native_bank(
        root,
        point_orbits,
        bank,
        batch_size=int(settings["batch_size"]),
        workers=int(settings["workers"]),
        limits=runner._native_limits(settings),
        observed_peak_rss_bytes=0,
    )
    return settings, plan


def test_pair_shaped_native_plan_has_exact_audited_work_and_memory_counts(
    pair_shaped_problem: tuple[Any, Any, Any],
) -> None:
    settings, plan = _pair_plan(pair_shaped_problem)
    observed = plan.to_dict()
    expected = {
        "vertices": 19_926,
        "edges": 400_110,
        "max_degree": 42,
        "point_orbits": 1_061,
        "candidates": 32,
        "circuit_nodes": 48,
        "series_recurrences": 32,
        "batch_size": 8,
        "workers": 4,
        "column_batches": 133,
        "q_block_calls": 4_655,
        "q_scalar_matvecs": 103_978,
        "incidence_block_calls": 1_330,
        "transpose_block_calls": 1_995,
        "max_series_group_width": 4,
        "max_native_columns": 32,
        "edge_column_updates": 165_137_000_190,
        "candidate_row_updates": 13_584_534_720,
        "peak_live_edge_planes": 33,
        "peak_live_vertex_planes": 12,
        "source_payload_bytes": 8_010_688,
        "carrier_retained_bytes": 9_841_760,
        "carrier_build_peak_extra_bytes": 16_163_808,
        "evaluator_vector_bytes": 430_167_744,
        "contribution_payload_bytes": 135_808,
        "estimated_payload_bytes": 448_156_000,
        "observed_peak_rss_bytes": 0,
        "estimated_launch_rss_bytes": 548_819_296,
        "kernel_width_safe": True,
        "arithmetic_safe": True,
        "work_safe": True,
        "memory_safe": True,
        "admitted": True,
        "rejection_reasons": [],
        "bank_sha256": runner.PRODUCTION_BANK_SHA256,
    }
    assert observed == expected
    root, point_orbits, bank = pair_shaped_problem
    assert runner._valid_native_resource_preflight(
        observed,
        root=root,
        point_orbits=point_orbits,
        bank=bank,
        settings=settings,
    )


def test_every_native_plan_field_is_terminally_recomputed(
    pair_shaped_problem: tuple[Any, Any, Any],
) -> None:
    settings, plan = _pair_plan(pair_shaped_problem)
    root, point_orbits, bank = pair_shaped_problem
    for key, value in plan.to_dict().items():
        forged = copy.deepcopy(plan.to_dict())
        if isinstance(value, bool):
            forged[key] = not value
        elif isinstance(value, list):
            forged[key] = [*value, "forged"]
        elif isinstance(value, str):
            forged[key] = f"{value}-forged"
        elif key == "observed_peak_rss_bytes":
            forged[key] = settings["max_rss_bytes"]
        else:
            forged[key] = int(value) + 1
        assert not runner._valid_native_resource_preflight(
            forged,
            root=root,
            point_orbits=point_orbits,
            bank=bank,
            settings=settings,
        ), key


@pytest.mark.parametrize(
    ("setting", "plan_field"),
    [
        ("max_q_scalar_matvecs", "q_scalar_matvecs"),
        ("max_edge_column_updates", "edge_column_updates"),
        ("max_candidate_row_updates", "candidate_row_updates"),
        ("max_payload_bytes", "estimated_payload_bytes"),
    ],
)
def test_pair_shaped_native_work_and_payload_caps_accept_equality_but_not_one_less(
    pair_shaped_problem: tuple[Any, Any, Any], setting: str, plan_field: str
) -> None:
    _, baseline = _pair_plan(pair_shaped_problem)
    boundary = int(getattr(baseline, plan_field))
    _, admitted = _pair_plan(pair_shaped_problem, **{setting: boundary})
    _, refused = _pair_plan(pair_shaped_problem, **{setting: boundary - 1})

    assert admitted.admitted is True
    assert refused.admitted is False
    if setting == "max_payload_bytes":
        assert refused.memory_safe is False
    else:
        assert refused.work_safe is False


def test_production_native_rss_gate_is_strict_at_pair_shaped_boundary(
    pair_shaped_problem: tuple[Any, Any, Any],
) -> None:
    _, baseline = _pair_plan(pair_shaped_problem)
    boundary = baseline.estimated_launch_rss_bytes
    equal_settings, equal = _pair_plan(pair_shaped_problem, max_rss_bytes=boundary)
    above_settings, above = _pair_plan(pair_shaped_problem, max_rss_bytes=boundary + 1)
    root, point_orbits, bank = pair_shaped_problem

    # The reusable planner admits equality; production deliberately requires
    # strictly less than the cap so the persisted plan cannot sit on the kill line.
    assert equal.admitted is True
    assert not runner._valid_native_resource_preflight(
        equal.to_dict(),
        root=root,
        point_orbits=point_orbits,
        bank=bank,
        settings=equal_settings,
    )
    assert above.admitted is True
    assert runner._valid_native_resource_preflight(
        above.to_dict(),
        root=root,
        point_orbits=point_orbits,
        bank=bank,
        settings=above_settings,
    )


def test_native_cli_defaults_are_the_pinned_production_kernel() -> None:
    parser = runner._parser()
    args = parser.parse_args([])
    runner._validate_cli(args, parser)
    assert (
        args.backend,
        args.candidate_count,
        args.modulus,
        args.batch_size,
        args.workers,
        args.series_group_size,
        args.max_series_recurrences,
    ) == (runner.NATIVE_BACKEND, 32, 524_287, 8, 4, 4, 32)
    assert args.max_rss_mb == 896
    assert args.rss_headroom_mb == 96
    assert args.max_payload_mb == 704


@pytest.mark.parametrize(
    "arguments",
    [
        ["--candidate-count", "31"],
        ["--modulus", "524286"],
        ["--batch-size", "4"],
        ["--workers", "2"],
        ["--series-group-size", "3"],
        ["--max-series-recurrences", "31"],
        ["--backend", "numpy", "--batch-size", "16"],
    ],
)
def test_native_cli_rejects_relaxed_kernel_and_oracle_batch_sixteen(
    arguments: list[str],
) -> None:
    parser = runner._parser()
    args = parser.parse_args(arguments)
    with pytest.raises(SystemExit):
        runner._validate_cli(args, parser)
