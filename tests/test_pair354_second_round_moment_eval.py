from __future__ import annotations

import copy
import shutil
from argparse import Namespace
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from experiments._provenance import atomic_write_json, canonical_sha256
from experiments.brec import evaluate_pair354_second_round_moments as runner


@pytest.fixture(scope="module")
def native_build(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, object]]:
    if shutil.which("clang++") is None or not hasattr(runner.os, "setsid"):
        pytest.skip("isolated native build requires clang++ and POSIX setsid")
    output = tmp_path_factory.mktemp("pair2-build")
    source = runner.source_manifest(runner.SOURCE_PATHS, root=runner.REPO_ROOT)
    binding = runner._build_native(
        source=source,
        compiler="clang++",
        output_dir=output,
        timeout_seconds=30,
        max_rss_bytes=512 * 1024**2,
    )
    yield binding


def _arguments(**overrides: object) -> Namespace:
    values: dict[str, object] = {
        "mode": "preflight",
        "workers": 4,
        "native_memory_bytes": 256 * 1024**2,
        "native_max_rss_bytes": 384 * 1024**2,
        "job_max_rss_bytes": 512 * 1024**2,
        "max_representative_row_states": 1_000_000,
        "max_nested_deviation_updates": 10_000_000,
        "max_radius_four_targets": 1_000_000,
        "timeout_seconds": 30,
        "compiler": "clang++",
    }
    values.update(overrides)
    return Namespace(**values)


def _pair_plan(
    *,
    config_sha256: str,
    endpoint_sha256: str = "ab" * 32,
    orbit_sha256: str = "cd" * 32,
    workers: int = 4,
) -> dict[str, object]:
    shared = runner.EXPECTED_SHARED_PAYLOAD_BASE_BYTES + 56 * workers
    peak = (
        runner.EXPECTED_INPUT_PAYLOAD_BYTES
        + shared
        + runner.EXPECTED_PER_WORKER_PAYLOAD_BYTES * workers
    )
    return {
        "schema": "ilg-line-pair-second-moment-native-plan-v1",
        "ordered_pair_states": runner.EXPECTED_LINE_VERTICES**2,
        "representative_row_states": (runner.EXPECTED_LINE_VERTICES * runner.EXPECTED_POINT_ORBITS),
        "representative_deviation_entries": runner.EXPECTED_REPRESENTATIVE_DEVIATIONS,
        "weighted_deviation_entries": runner.EXPECTED_WEIGHTED_DEVIATIONS,
        "nested_deviation_updates": runner.EXPECTED_NESTED_DEVIATION_UPDATES,
        "weighted_nested_deviation_updates": (runner.EXPECTED_WEIGHTED_NESTED_DEVIATION_UPDATES),
        "radius_four_target_evaluations": runner.EXPECTED_RADIUS_FOUR_TARGETS,
        "weighted_radius_four_targets": runner.EXPECTED_WEIGHTED_RADIUS_FOUR_TARGETS,
        "line_degree_classes": runner.EXPECTED_LINE_DEGREE_CLASSES,
        "max_deviation_support": runner.EXPECTED_MAX_DEVIATION_SUPPORT,
        "max_radius_four_ball": runner.EXPECTED_MAX_RADIUS_FOUR_BALL,
        "input_payload_bytes": runner.EXPECTED_INPUT_PAYLOAD_BYTES,
        "shared_working_payload_bytes": shared,
        "per_worker_payload_bytes": runner.EXPECTED_PER_WORKER_PAYLOAD_BYTES,
        "estimated_peak_payload_bytes": peak,
        "root_vertices": runner.EXPECTED_ROOT_VERTICES,
        "line_vertices": runner.EXPECTED_LINE_VERTICES,
        "point_orbits": runner.EXPECTED_POINT_ORBITS,
        "endpoint_sha256": endpoint_sha256,
        "orbit_sha256": orbit_sha256,
        "config_sha256": config_sha256,
    }


def _point_orbits() -> SimpleNamespace:
    sizes = np.ones(runner.EXPECTED_POINT_ORBITS, dtype=np.uint64)
    sizes[0] = runner.EXPECTED_LINE_VERTICES - runner.EXPECTED_POINT_ORBITS + 1
    return SimpleNamespace(
        representatives=np.arange(runner.EXPECTED_POINT_ORBITS, dtype=np.uint32),
        sizes=sizes,
    )


def _promote_raw(
    output_root: Path,
    document: dict[str, object],
    *,
    name: str,
) -> dict[str, object]:
    worker = output_root / ".workers" / f"{name}.moments.json"
    atomic_write_json(worker, document)
    receipt = runner._promote_file(worker, output_root / "raw_moment_receipts")
    receipt["content_sha256"] = runner._load_json(worker)["content_sha256"]
    return receipt


def _raw_document() -> tuple[dict[str, object], SimpleNamespace, str, dict[str, object]]:
    native_config_sha256 = "12" * 32
    point_orbits = _point_orbits()
    rows = [
        [
            (orbit * 101 + moment * 17 + 3) % runner.MODULUS
            for moment in range(len(runner.MOMENT_ORDERS))
        ]
        for orbit in range(runner.EXPECTED_POINT_ORBITS)
    ]
    moments = [
        sum(int(weight) * rows[orbit][moment] for orbit, weight in enumerate(point_orbits.sizes))
        % runner.MODULUS
        for moment in range(len(runner.MOMENT_ORDERS))
    ]
    representatives = [int(value) for value in point_orbits.representatives]
    evidence_sha256 = runner.representative_moment_evidence_sha256(
        representatives,
        rows,
    )
    plan = _pair_plan(config_sha256=native_config_sha256)
    arithmetic = {
        "line_vertices": runner.EXPECTED_LINE_VERTICES,
        "moduli": [runner.MODULUS],
        "moment_orders": list(runner.MOMENT_ORDERS),
        "token_map_version": runner.TOKEN_MAP_VERSION,
        "native_config_sha256": native_config_sha256,
        "moments": moments,
        "moment_sha256": canonical_sha256(
            {
                "schema": "ilg-pair-second-public-moments-v3",
                "line_vertices": runner.EXPECTED_LINE_VERTICES,
                "moduli": [runner.MODULUS],
                "moment_orders": list(runner.MOMENT_ORDERS),
                "token_map_version": runner.TOKEN_MAP_VERSION,
                "config_sha256": native_config_sha256,
                "moments": moments,
                "evaluated_representatives": runner.EXPECTED_POINT_ORBITS,
                "representative_evidence_sha256": evidence_sha256,
            }
        ),
        "evaluated_representatives": runner.EXPECTED_POINT_ORBITS,
        "nested_deviation_updates": runner.EXPECTED_NESTED_DEVIATION_UPDATES,
        "representative_count": runner.EXPECTED_POINT_ORBITS,
        "representative_ids": representatives,
        "representative_moments": rows,
        "representative_evidence_sha256": evidence_sha256,
    }
    input_binding = {"file_sha256": "34" * 32}
    document: dict[str, object] = {
        "schema": runner.RAW_SCHEMA,
        "status": "ok",
        "side": "left",
        "source_sha256": "56" * 32,
        "config_sha256": "78" * 32,
        "input_binding": input_binding,
        "native_build_sha256": "9a" * 32,
        "arithmetic": arithmetic,
        "plan": plan,
    }
    return document, point_orbits, native_config_sha256, input_binding


def _side_fixture(
    output_root: Path,
    *,
    name: str,
    mutate: object | None = None,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    native_config_sha256 = "de" * 32
    endpoint_sha256 = "ab" * 32
    orbit_sha256 = "cd" * 32
    settings = {
        "mode": "preflight",
        "workers": 4,
        "native_memory_bytes": 256 * 1024**2,
        "native_max_rss_bytes": 384 * 1024**2,
        "max_representative_row_states": 1_000_000_000,
        "max_nested_deviation_updates": 10_000_000_000,
        "max_radius_four_targets": 250_000_000,
        "timeout_seconds": 30,
    }
    request = {"config": {"settings": settings}, "fixture": "strict-side-v1"}
    plan = _pair_plan(
        config_sha256=native_config_sha256,
        endpoint_sha256=endpoint_sha256,
        orbit_sha256=orbit_sha256,
    )
    input_binding = {"file_sha256": "34" * 32}
    document: dict[str, object] = {
        "schema": runner.SIDE_SCHEMA,
        "status": "ok",
        "side": "left",
        "source_sha256": "56" * 32,
        "config_sha256": "78" * 32,
        "request_sha256": canonical_sha256(request),
        "input_binding": input_binding,
        "native_build_sha256": "9a" * 32,
        "result": {"plan": plan, "plan_sha256": canonical_sha256(plan)},
        "runtime": {
            "python": "3.12",
            "implementation": "CPython",
            "platform": "test",
            "machine": "test",
            "hostname": "test",
            "pid": 31415,
        },
        "execution": {
            "monitor": "parent plus recursive live child RSS; strict less-than cap",
            "max_rss_bytes": 512 * 1024**2,
            "peak_child_tree_rss_bytes": 100_000,
            "peak_parent_plus_child_rss_bytes": 200_000,
            "samples": 3,
            "timeout_seconds": 30,
            "elapsed_seconds": 1.0,
            "setsid": True,
            "pgid": 31415,
            "no_live_descendants": True,
        },
    }
    if mutate is not None:
        assert callable(mutate)
        mutate(document)
    worker = output_root / ".workers" / f"{name}.final.json"
    atomic_write_json(worker, document)
    receipt = runner._promote_file(worker, output_root / "side_receipts")
    arguments: dict[str, object] = {
        "side": "left",
        "request": request,
        "source_sha256": "56" * 32,
        "config_sha256": "78" * 32,
        "input_binding": input_binding,
        "native_build_sha256": "9a" * 32,
        "native_config_sha256_value": native_config_sha256,
        "native_input": SimpleNamespace(
            endpoint_sha256=endpoint_sha256,
            orbit_sha256=orbit_sha256,
        ),
        "max_rss_bytes": 512 * 1024**2,
        "output_root": output_root,
    }
    return runner._load_json(worker), receipt, arguments


def test_default_mode_and_strict_sub_gib_gate() -> None:
    assert runner._parser().parse_args([]).mode == "preflight"
    settings = runner._settings(_arguments())
    assert settings["moduli"] == [524_287]
    assert settings["moment_orders"] == [1, 2, 3, 4]
    assert settings["strictly_sequential_sides"] is True
    assert settings["parent_loads_brec_object_array"] is False

    with pytest.raises(runner.Pair354SecondRoundError, match="below 1 GiB"):
        runner._settings(_arguments(job_max_rss_bytes=1024**3))
    with pytest.raises(runner.Pair354SecondRoundError, match="timeout"):
        runner._settings(_arguments(timeout_seconds=0))
    with pytest.raises(runner.Pair354SecondRoundError, match="compiler"):
        runner._settings(_arguments(compiler=""))


def test_source_binding_includes_transitive_brec_metadata_dependency() -> None:
    dependency = "experiments/brec/common.py"
    assert dependency in runner.SOURCE_PATHS
    complete = runner.source_manifest(runner.SOURCE_PATHS, root=runner.REPO_ROOT)
    omitted = runner.source_manifest(
        tuple(path for path in runner.SOURCE_PATHS if path != dependency),
        root=runner.REPO_ROOT,
    )
    assert complete["sha256"] != omitted["sha256"]
    assert complete["files"][dependency] == runner.file_sha256(runner.REPO_ROOT / dependency)


def test_isolated_build_receipt_private_reload_and_self_test(
    native_build: dict[str, object],
) -> None:
    source = runner.source_manifest(runner.SOURCE_PATHS, root=runner.REPO_ROOT)
    receipt = runner._validate_build_binding(
        native_build,
        source=source,
        compiler="clang++",
        job_max_rss_bytes=512 * 1024**2,
        timeout_seconds=30,
    )
    assert receipt.binary_sha256 == native_build["binary_receipt"]["file_sha256"]
    execution = native_build["execution"]
    assert execution["setsid"] is True
    assert execution["no_live_descendants"] is True
    assert execution["peak_parent_plus_child_rss_bytes"] < 512 * 1024**2

    with runner._private_native(native_build) as compiled:
        observed = runner.native_self_test(compiled)
    assert runner._valid_self_test(observed)


def test_build_binding_rejects_tampered_promoted_binary(
    native_build: dict[str, object],
    tmp_path: Path,
) -> None:
    source = runner.source_manifest(runner.SOURCE_PATHS, root=runner.REPO_ROOT)
    hostile = dict(native_build)
    binary = dict(native_build["binary_receipt"])
    copied = tmp_path / "hostile.dylib"
    shutil.copyfile(binary["path"], copied)
    with copied.open("ab") as handle:
        handle.write(b"hostile-cache-byte")
    binary["path"] = str(copied)
    binary["bytes"] = copied.stat().st_size
    hostile["binary_receipt"] = binary
    with pytest.raises(runner.Pair354SecondRoundError, match="promotion|digest"):
        runner._validate_build_binding(
            hostile,
            source=source,
            compiler="clang++",
            job_max_rss_bytes=512 * 1024**2,
            timeout_seconds=30,
        )


def test_raw_moment_receipt_is_recomputed_not_trusted(tmp_path: Path) -> None:
    document, point_orbits, native_config_sha256, input_binding = _raw_document()
    plan_sha256 = canonical_sha256(document["plan"])
    receipt = _promote_raw(tmp_path, document, name="valid")
    runner._validate_raw_receipt(
        receipt,
        side="left",
        source_sha256="56" * 32,
        config_sha256="78" * 32,
        input_binding=input_binding,
        build_sha256="9a" * 32,
        plan_sha256=plan_sha256,
        native_config_sha256_value=native_config_sha256,
        point_orbits=point_orbits,
        output_root=tmp_path,
    )

    for field, value, message in (
        ("suffix", ".json", "suffix"),
        ("bytes", int(receipt["bytes"]) + 1, "size"),
        (
            "path",
            str(tmp_path / "elsewhere" / Path(str(receipt["path"])).name),
            "directory",
        ),
    ):
        hostile_promotion = dict(receipt)
        hostile_promotion[field] = value
        with pytest.raises(runner.Pair354SecondRoundError, match=message):
            runner._validate_raw_receipt(
                hostile_promotion,
                side="left",
                source_sha256="56" * 32,
                config_sha256="78" * 32,
                input_binding=input_binding,
                build_sha256="9a" * 32,
                plan_sha256=plan_sha256,
                native_config_sha256_value=native_config_sha256,
                point_orbits=point_orbits,
                output_root=tmp_path,
            )

    # Rehashing the aggregate, its public digest, the raw content, and the
    # promoted file is insufficient: pinned per-representative rows determine
    # the aggregate independently through the exact orbit weights.
    hostile = copy.deepcopy(document)
    hostile["arithmetic"]["moments"][0] ^= 1
    arithmetic = hostile["arithmetic"]
    arithmetic["moment_sha256"] = canonical_sha256(
        {
            "schema": "ilg-pair-second-public-moments-v3",
            "line_vertices": runner.EXPECTED_LINE_VERTICES,
            "moduli": [runner.MODULUS],
            "moment_orders": list(runner.MOMENT_ORDERS),
            "token_map_version": runner.TOKEN_MAP_VERSION,
            "config_sha256": native_config_sha256,
            "moments": arithmetic["moments"],
            "evaluated_representatives": runner.EXPECTED_POINT_ORBITS,
            "representative_evidence_sha256": arithmetic["representative_evidence_sha256"],
        }
    )
    hostile_receipt = _promote_raw(tmp_path, hostile, name="coherent-forgery")
    with pytest.raises(runner.Pair354SecondRoundError, match="aggregate moments"):
        runner._validate_raw_receipt(
            hostile_receipt,
            side="left",
            source_sha256="56" * 32,
            config_sha256="78" * 32,
            input_binding=input_binding,
            build_sha256="9a" * 32,
            plan_sha256=plan_sha256,
            native_config_sha256_value=native_config_sha256,
            point_orbits=point_orbits,
            output_root=tmp_path,
        )


def test_execution_receipt_is_strict_and_finite() -> None:
    receipt: dict[str, object] = {
        "monitor": "parent plus recursive live child RSS; strict less-than cap",
        "max_rss_bytes": 1_000_000,
        "peak_child_tree_rss_bytes": 200_000,
        "peak_parent_plus_child_rss_bytes": 300_000,
        "samples": 2,
        "timeout_seconds": 30,
        "elapsed_seconds": 0.5,
        "setsid": True,
        "pgid": 123,
        "no_live_descendants": True,
    }
    runner._validate_execution(receipt, max_rss_bytes=1_000_000)

    for mutation in (
        lambda value: value.update(elapsed_seconds="0.5"),
        lambda value: value.update(elapsed_seconds=float("nan")),
        lambda value: value.update(peak_child_tree_rss_bytes=400_000),
        lambda value: value.update(unexpected=True),
    ):
        hostile = dict(receipt)
        mutation(hostile)
        with pytest.raises(runner.Pair354SecondRoundError, match="execution"):
            runner._validate_execution(hostile, max_rss_bytes=1_000_000)


def test_side_document_requires_exact_schema_runtime_and_content_address(
    tmp_path: Path,
) -> None:
    document, receipt, arguments = _side_fixture(tmp_path, name="valid")
    runner._validate_side_document(document, receipt, **arguments)

    extra_document, extra_receipt, extra_arguments = _side_fixture(
        tmp_path,
        name="extra-result",
        mutate=lambda value: value["result"].update(unexpected=True),
    )
    with pytest.raises(runner.Pair354SecondRoundError, match="result.*keys"):
        runner._validate_side_document(extra_document, extra_receipt, **extra_arguments)

    hostile_receipt = dict(receipt)
    hostile_receipt["suffix"] = ".evil"
    with pytest.raises(runner.Pair354SecondRoundError, match="suffix"):
        runner._validate_side_document(document, hostile_receipt, **arguments)

    hostile_size = dict(receipt)
    hostile_size["bytes"] = int(hostile_size["bytes"]) + 1
    with pytest.raises(runner.Pair354SecondRoundError, match="size"):
        runner._validate_side_document(document, hostile_size, **arguments)

    pid_document, pid_receipt, pid_arguments = _side_fixture(
        tmp_path,
        name="wrong-pid",
        mutate=lambda value: value["runtime"].update(pid=27182),
    )
    with pytest.raises(runner.Pair354SecondRoundError, match="identity"):
        runner._validate_side_document(pid_document, pid_receipt, **pid_arguments)


def test_terminal_envelope_rejects_extra_keys_and_invalid_runtime() -> None:
    document = {key: None for key in runner.TOP_KEYS}
    document.update(
        schema=runner.SCHEMA,
        runtime={
            "python": "3.12",
            "implementation": "CPython",
            "platform": "test",
            "machine": "test",
            "hostname": "test",
            "pid": 123,
        },
    )
    document["content_sha256"] = runner.content_sha256(document)
    runner._validate_terminal_envelope(document, label="test terminal")

    extra = dict(document, unexpected=True)
    extra["content_sha256"] = runner.content_sha256(extra)
    with pytest.raises(runner.Pair354SecondRoundError, match="keys"):
        runner._validate_terminal_envelope(extra, label="test terminal")

    invalid_runtime = copy.deepcopy(document)
    invalid_runtime["runtime"]["pid"] = "123"
    invalid_runtime["content_sha256"] = runner.content_sha256(invalid_runtime)
    with pytest.raises(runner.Pair354SecondRoundError, match="runtime"):
        runner._validate_terminal_envelope(invalid_runtime, label="test terminal")


def test_build_binding_rejects_extra_keys_and_non_numeric_runtime(
    native_build: dict[str, object],
) -> None:
    source = runner.source_manifest(runner.SOURCE_PATHS, root=runner.REPO_ROOT)
    extra = dict(native_build)
    extra["unexpected"] = True
    with pytest.raises(runner.Pair354SecondRoundError, match="keys"):
        runner._validate_build_binding(
            extra,
            source=source,
            compiler="clang++",
            job_max_rss_bytes=512 * 1024**2,
            timeout_seconds=30,
        )

    non_numeric = copy.deepcopy(native_build)
    non_numeric["execution"]["elapsed_seconds"] = "1.0"
    with pytest.raises(runner.Pair354SecondRoundError, match="execution"):
        runner._validate_build_binding(
            non_numeric,
            source=source,
            compiler="clang++",
            job_max_rss_bytes=512 * 1024**2,
            timeout_seconds=30,
        )


def _assert_not_live(pid: int) -> None:
    with suppress(psutil.NoSuchProcess):
        assert psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


@pytest.mark.skipif(
    not hasattr(runner.os, "setsid") or not hasattr(runner.os, "fork"),
    reason="process-group lifecycle regression requires POSIX setsid/fork",
)
@pytest.mark.parametrize(
    ("target", "message", "handshake_timeout", "timeout_seconds", "max_rss_bytes"),
    (
        ("_test_nonzero_descendant", "exited 7", 2.0, 3, 512 * 1024**2),
        ("_test_no_handshake_descendant", "did not establish", 0.2, 3, 512 * 1024**2),
        ("_test_timeout_descendant", "exceeded", 2.0, 1, 512 * 1024**2),
        ("_test_timeout_descendant", "strict cap", 2.0, 3, 1),
    ),
)
def test_isolated_abnormal_paths_leave_no_live_descendants(
    tmp_path: Path,
    target: str,
    message: str,
    handshake_timeout: float,
    timeout_seconds: int,
    max_rss_bytes: int,
) -> None:
    output = tmp_path / f"{target}.json"
    with pytest.raises(runner.Pair354SecondRoundError, match=message):
        runner._run_isolated(
            target,
            {"output_schema": "ilg-pair2-lifecycle-probe-v1"},
            output_path=output,
            timeout_seconds=timeout_seconds,
            max_rss_bytes=max_rss_bytes,
            _handshake_timeout_seconds=handshake_timeout,
        )
    descendant_pid = int(runner._load_json(output)["descendant_pid"])
    _assert_not_live(descendant_pid)


def test_equal_public_moments_are_never_promoted_to_equality() -> None:
    descriptor = {
        "line_vertices": runner.EXPECTED_LINE_VERTICES,
        "moduli": [runner.MODULUS],
        "moment_orders": list(runner.MOMENT_ORDERS),
        "token_map_version": runner.TOKEN_MAP_VERSION,
        "native_config_sha256": "ab" * 32,
        "evaluated_representatives": runner.EXPECTED_POINT_ORBITS,
        "moments": [4, 3, 2, 1],
    }
    comparison = runner._comparison(
        {"arithmetic": dict(descriptor)},
        {"arithmetic": dict(descriptor)},
    )
    assert comparison["separated"] is False
    assert comparison["conclusion"] == "equal-public-moments-inconclusive"
    assert comparison["equal_moments_claim_literal_equality"] is False
