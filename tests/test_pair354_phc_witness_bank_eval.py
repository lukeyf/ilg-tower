from __future__ import annotations

import copy
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
)
from experiments.brec.audit_pair354_phc_witness_bank import audit, build_bank
from experiments.brec.evaluate_pair354_phc_witness_bank import (
    CONTRIBUTION_REPRESENTATION,
    CONTRIBUTION_SCHEMA,
    SIDE_SCHEMA,
    WHOLE_JOB_RSS_BOUNDARY_BYTES,
    BurnsideInput,
    OrbitInput,
    Pair354PHCEvaluationError,
    _backend_profile,
    _bank_certificate,
    _cached_result_valid,
    _comparison,
    _exactness_record,
    _limits,
    _parser,
    _promote_file,
    _resource_envelope_record,
    _run_fresh_side,
    _side_result,
    _valid_live_inputs,
    _valid_request,
    _valid_resource_envelope,
    _valid_resource_preflight,
    _valid_side,
    _valid_side_receipt,
    _validate_cli,
    _validate_contribution_receipt,
    _write_contributions,
)
from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_hom_bank import (
    LineHomBankLimits,
    evaluate_line_hom_bank,
    preflight_line_hom_bank,
)
from ilg_tower.line_hom_column import _endpoint_digest
from ilg_tower.line_pair_round import LinePointOrbits


def _problem() -> tuple[IndexedGraph, LinePointOrbits]:
    graph = nx.cycle_graph(5)
    endpoints = np.asarray(
        tuple(sorted(tuple(sorted(edge)) for edge in graph.edges())),
        dtype=np.int64,
    )
    root = IndexedGraph(len(graph), endpoints)
    count = root.edge_count
    orbits = LinePointOrbits(
        root_order=root.order,
        line_order=count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=np.arange(count, dtype=np.uint32),
        representatives=np.arange(count, dtype=np.int64),
        sizes=np.ones(count, dtype=np.int64),
    )
    return root, orbits


def _settings() -> dict[str, object]:
    return {
        "pair_index": 354,
        "depth": 4,
        "mode": "evaluate",
        "candidate_count": 2,
        "backend": "numpy",
        "batch_size": 2,
        "workers": 4,
        "compiler": "clang++",
        "modulus": 101,
        "series_group_size": 4,
        "max_series_recurrences": 32,
        "edge_chunk_size": 1024,
        "max_rss_bytes": 768 * 1024**2,
        "rss_headroom_bytes": 1,
        "max_payload_bytes": 256 * 1024**2,
        "max_q_scalar_matvecs": 1_000_000,
        "max_edge_column_updates": 1_000_000_000,
        "max_candidate_row_updates": 1_000_000_000,
        "timeout_seconds": 60,
        "parent_loads_brec_object_array": False,
        "rebuilds_graph_or_line_tower": False,
        "fresh_child_per_side": True,
        "sequential_sides": True,
    }


def _orbit(path: Path, orbits: LinePointOrbits) -> OrbitInput:
    return OrbitInput(
        side="left",
        path=path,
        descriptor={"file_sha256": "a" * 64, "bytes": 1},
        metadata={
            "orbit_count": orbits.orbit_count,
            "l3_order": orbits.root_order,
            "target_order": orbits.line_order,
        },
    )


def _runtime(pid: int = 7) -> dict[str, object]:
    return {
        "python": "3.test",
        "implementation": "CPython",
        "platform": "test",
        "machine": "test",
        "hostname": "test",
        "pid": pid,
    }


def _source() -> dict[str, object]:
    files = {"x.py": "1" * 64}
    return {"files": files, "sha256": canonical_sha256(files)}


def _terminal_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    object, dict[str, object], dict[str, object], OrbitInput, dict[str, object], dict[str, object]
]:
    root, point_orbits = _problem()
    bank = build_bank()[0].prefix(2)
    settings = _settings()
    backend_profile = _backend_profile(settings, bank)
    result = evaluate_line_hom_bank(
        root,
        point_orbits,
        bank,
        modulus=101,
        backend="numpy",
        batch_size=2,
        limits=_limits(settings),
    )
    source = _source()
    request: dict[str, object] = {
        "side": "left",
        "run_nonce": "1" * 32,
        "settings": settings,
        "config_sha256": "2" * 64,
        "source": source,
        "source_sha256": source["sha256"],
        "backend_profile": backend_profile,
        "native_build": None,
        "bank_sha256": bank.bank_sha256,
        "bank_certificate": {"root_gluing_semantics_sha256": "4" * 64},
        "orbit_npz_file_sha256": "a" * 64,
        "candidate_identifiers": list(result.candidate_identifiers),
        "burnside_top_file_sha256": "b" * 64,
    }
    raw_path = tmp_path / "contributions.u64"
    descriptor = _write_contributions(
        raw_path,
        result.orbit_contributions,
        request,
        result.contribution_sha256,
    )
    receipt = _promote_file(raw_path, tmp_path / "promoted_contributions")
    orbit = _orbit(tmp_path / "fake.npz", point_orbits)
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._load_orbit_problem",
        lambda _orbit_input: (root, point_orbits),
    )
    values = [int(value) for value in result.values]
    side_peak = max(
        int(result.peak_rss_bytes),
        int(result.preflight.observed_process_peak_rss_bytes),
    )
    side: dict[str, object] = {
        "schema": SIDE_SCHEMA,
        "status": "ok",
        "side": "left",
        "run_nonce": request["run_nonce"],
        "config_sha256": request["config_sha256"],
        "source_sha256": request["source_sha256"],
        "bank_sha256": bank.bank_sha256,
        "burnside_top_file_sha256": "b" * 64,
        "orbit_npz_file_sha256": "a" * 64,
        "result": {
            "mode": "evaluate",
            "preflight": result.preflight.to_dict(),
            "candidate_identifiers": list(result.candidate_identifiers),
            "values": values,
            "result": result.to_dict(),
            "contribution_artifact": descriptor,
        },
        "elapsed_seconds": float(result.elapsed_seconds) + 1.0,
        "peak_rss_bytes": side_peak,
        "runtime": _runtime(),
    }
    side["content_sha256"] = content_sha256(side)
    return bank, settings, request, orbit, side, receipt


def test_bank_artifact_must_match_the_live_structural_audit(tmp_path: Path) -> None:
    path = tmp_path / "bank.json"
    atomic_write_json(path, audit())
    bank, certificate = _bank_certificate(path, 12)
    assert len(bank.candidates) == 12
    assert certificate["evaluated_bank_sha256"] == bank.bank_sha256
    assert certificate["full_candidates"] == 32

    document = json.loads(path.read_text(encoding="utf-8"))
    document["bank"]["candidates"] = 31
    atomic_write_json(path, document)
    try:
        _bank_certificate(path, 12)
    except Exception as error:  # exact class is intentionally runner-private
        assert "live structural audit" in str(error)
    else:  # pragma: no cover - fail-closed assertion
        raise AssertionError("mutated bank artifact was accepted")

    atomic_write_json(path, audit())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["source_sha256"] = "f" * 64
    atomic_write_json(path, document)
    with pytest.raises(Exception, match="live structural audit"):
        _bank_certificate(path, 12)


def test_terminal_validation_recomputes_every_weighted_candidate_residue(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    root, point_orbits = _problem()
    bank = build_bank()[0].prefix(2)
    settings = _settings()
    backend_profile = _backend_profile(settings, bank)
    result = evaluate_line_hom_bank(
        root,
        point_orbits,
        bank,
        modulus=101,
        backend="numpy",
        batch_size=2,
        limits=_limits(settings),
    )
    source = _source()
    request = {
        "side": "left",
        "run_nonce": "1" * 32,
        "settings": settings,
        "config_sha256": "2" * 64,
        "source": source,
        "source_sha256": source["sha256"],
        "backend_profile": backend_profile,
        "native_build": None,
        "bank_sha256": bank.bank_sha256,
        "bank_certificate": {"root_gluing_semantics_sha256": "4" * 64},
        "orbit_npz_file_sha256": "a" * 64,
        "candidate_identifiers": list(result.candidate_identifiers),
    }
    raw_path = tmp_path / "contributions.u64"
    descriptor = _write_contributions(
        raw_path,
        result.orbit_contributions,
        request,
        result.contribution_sha256,
    )
    assert descriptor["schema"] == CONTRIBUTION_SCHEMA
    assert descriptor["representation"] == CONTRIBUTION_REPRESENTATION
    assert descriptor["content_sha256"] == content_sha256(descriptor)
    receipt = _promote_file(raw_path, tmp_path / "promoted_contributions")
    orbit = _orbit(tmp_path / "fake.npz", point_orbits)
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._load_orbit_problem",
        lambda _orbit_input: (root, point_orbits),
    )
    values = [int(value) for value in result.values]
    assert _validate_contribution_receipt(
        descriptor,
        receipt,
        request=request,
        bank=bank,
        orbit=orbit,
        expected_values=values,
    )
    forged_values = list(values)
    forged_values[0] = (forged_values[0] + 1) % 101
    assert not _validate_contribution_receipt(
        descriptor,
        receipt,
        request=request,
        bank=bank,
        orbit=orbit,
        expected_values=forged_values,
    )

    side = {
        "schema": SIDE_SCHEMA,
        "status": "ok",
        "side": "left",
        "run_nonce": request["run_nonce"],
        "config_sha256": request["config_sha256"],
        "source_sha256": request["source_sha256"],
        "bank_sha256": bank.bank_sha256,
        "burnside_top_file_sha256": "b" * 64,
        "orbit_npz_file_sha256": "a" * 64,
        "result": {
            "mode": "evaluate",
            "preflight": result.preflight.to_dict(),
            "candidate_identifiers": list(result.candidate_identifiers),
            "values": values,
            "result": result.to_dict(),
            "contribution_artifact": descriptor,
        },
        "elapsed_seconds": float(result.elapsed_seconds) + 1.0,
        "peak_rss_bytes": max(
            int(result.peak_rss_bytes),
            int(result.preflight.observed_process_peak_rss_bytes),
        ),
        "runtime": _runtime(),
    }
    side["content_sha256"] = content_sha256(side)
    request["burnside_top_file_sha256"] = "b" * 64
    assert _valid_side(
        side,
        request,
        bank=bank,
        orbit=orbit,
        contribution_receipt=receipt,
    )
    side["result"]["values"][0] = (side["result"]["values"][0] + 1) % 101
    side["content_sha256"] = content_sha256(side)
    assert not _valid_side(
        side,
        request,
        bank=bank,
        orbit=orbit,
        contribution_receipt=receipt,
    )
    truncated = json.loads(json.dumps(side))
    del truncated["result"]["preflight"]
    truncated["content_sha256"] = content_sha256(truncated)
    assert not _valid_side(
        truncated,
        request,
        bank=bank,
        orbit=orbit,
        contribution_receipt=receipt,
    )

    promoted_path = Path(receipt["path"])
    payload = bytearray(promoted_path.read_bytes())
    payload[0] ^= 1
    promoted_path.write_bytes(payload)
    assert not _validate_contribution_receipt(
        descriptor,
        receipt,
        request=request,
        bank=bank,
        orbit=orbit,
        expected_values=values,
    )


def test_descriptor_representation_content_and_rehashed_residue_forgery_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bank, _settings_value, request, orbit, side, receipt = _terminal_case(tmp_path, monkeypatch)
    result = side["result"]
    assert isinstance(result, dict)
    descriptor = result["contribution_artifact"]
    values = result["values"]
    assert isinstance(descriptor, dict) and isinstance(values, list)
    assert _validate_contribution_receipt(
        descriptor,
        receipt,
        request=request,
        bank=bank,
        orbit=orbit,
        expected_values=values,
    )

    forged = copy.deepcopy(descriptor)
    forged["representation"] = "candidate-major values"
    forged["content_sha256"] = content_sha256(forged)
    assert not _validate_contribution_receipt(
        forged,
        receipt,
        request=request,
        bank=bank,
        orbit=orbit,
        expected_values=values,
    )

    forged = copy.deepcopy(descriptor)
    forged["content_sha256"] = "f" * 64
    assert not _validate_contribution_receipt(
        forged,
        receipt,
        request=request,
        bank=bank,
        orbit=orbit,
        expected_values=values,
    )

    original_path = Path(receipt["path"])
    array = np.fromfile(original_path, dtype="<u8").reshape(tuple(descriptor["shape"])).copy()
    array[0, 0] = (array[0, 0] + 1) % int(request["settings"]["modulus"])
    forged_path = tmp_path / "rehashed-forgery.u64"
    forged_path.write_bytes(array.astype("<u8", copy=False).tobytes(order="C"))
    forged_receipt = _promote_file(forged_path, tmp_path / "forged")
    forged = copy.deepcopy(descriptor)
    forged["file_sha256"] = forged_receipt["file_sha256"]
    forged["bytes"] = forged_receipt["bytes"]
    forged["content_sha256"] = content_sha256(forged)
    assert not _validate_contribution_receipt(
        forged,
        forged_receipt,
        request=request,
        bank=bank,
        orbit=orbit,
        expected_values=values,
    )


def test_every_preflight_resource_field_is_recomputed_or_semantically_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bank, settings, _request, _orbit_value, side, _receipt = _terminal_case(tmp_path, monkeypatch)
    result = side["result"]
    assert isinstance(result, dict)
    preflight = result["preflight"]
    assert isinstance(preflight, dict)
    assert _valid_resource_preflight(preflight, preflight, settings)
    for key, value in preflight.items():
        forged = copy.deepcopy(preflight)
        if type(value) is bool:
            forged[key] = not value
        elif isinstance(value, list):
            forged[key] = [*value, "forged"] if key == "rejection_reasons" else [*value, 99]
        elif isinstance(value, str):
            forged[key] = ("f" * 64) if key == "bank_sha256" else f"{value}-forged"
        else:
            forged[key] = int(value) + 1
        assert not _valid_resource_preflight(forged, preflight, settings), key


def test_elapsed_peak_runtime_and_nested_resource_forgery_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bank, settings, request, orbit, side, receipt = _terminal_case(tmp_path, monkeypatch)
    assert _valid_side(
        side,
        request,
        bank=bank,
        orbit=orbit,
        contribution_receipt=receipt,
    )

    mutations = (
        lambda item: item.__setitem__("elapsed_seconds", -1),
        lambda item: item.__setitem__("peak_rss_bytes", settings["max_rss_bytes"]),
        lambda item: item["runtime"].__setitem__("pid", 0),
        lambda item: item["runtime"].pop("hostname"),
        lambda item: item["result"]["result"].__setitem__(
            "elapsed_seconds", item["elapsed_seconds"] + 1
        ),
        lambda item: item["result"]["result"].__setitem__(
            "peak_rss_bytes", item["peak_rss_bytes"] + 1
        ),
        lambda item: item["result"]["result"]["preflight"].__setitem__(
            "estimated_launch_rss_bytes",
            item["result"]["result"]["preflight"]["estimated_launch_rss_bytes"] + 1,
        ),
        lambda item: item["result"]["preflight"].__setitem__(
            "observed_process_peak_rss_bytes", item["peak_rss_bytes"] + 1
        ),
    )
    for mutate in mutations:
        forged = copy.deepcopy(side)
        mutate(forged)
        forged["content_sha256"] = content_sha256(forged)
        assert not _valid_side(
            forged,
            request,
            bank=bank,
            orbit=orbit,
            contribution_receipt=receipt,
        )


def test_promoted_side_receipt_and_live_request_are_strictly_bound(tmp_path: Path) -> None:
    side_path = tmp_path / "side.json"
    atomic_write_json(side_path, {"schema": SIDE_SCHEMA, "status": "ok"})
    embedded = json.loads(side_path.read_text(encoding="utf-8"))
    receipt = _promote_file(side_path, tmp_path / "promoted_sides")
    assert _valid_side_receipt(receipt, embedded)
    receipt["bytes"] += 1
    assert not _valid_side_receipt(receipt, embedded)
    receipt["bytes"] -= 1
    Path(receipt["path"]).write_text("drift", encoding="utf-8")
    assert not _valid_side_receipt(receipt, embedded)

    bank = build_bank()[0].prefix(2)
    settings = _settings()
    backend_profile = _backend_profile(settings, bank)
    orbit_path = tmp_path / "orbit.npz"
    orbit = OrbitInput(
        "left",
        orbit_path,
        {"file_sha256": "a" * 64, "bytes": 1},
        {"orbit_count": 5, "l3_order": 5, "target_order": 5},
    )
    right = OrbitInput(
        "right",
        tmp_path / "right.npz",
        {"file_sha256": "c" * 64, "bytes": 1},
        {"orbit_count": 5, "l3_order": 5, "target_order": 5},
    )
    burnside_path = tmp_path / "top.json"
    burnside = BurnsideInput(burnside_path, {}, "b" * 64, (orbit, right))
    certificate = {"evaluated_bank_sha256": bank.bank_sha256}
    source = _source()
    request = {
        "side": "left",
        "run_nonce": "1" * 32,
        "settings": settings,
        "config_sha256": "2" * 64,
        "source": source,
        "source_sha256": source["sha256"],
        "backend_profile": backend_profile,
        "native_build": None,
        "bank_sha256": bank.bank_sha256,
        "bank_certificate": certificate,
        "candidate_identifiers": [candidate.identifier for candidate in bank.candidates],
        "bank_artifact_path": str((tmp_path / "bank.json").resolve()),
        "burnside_top_path": str(burnside_path.resolve()),
        "burnside_top_file_sha256": "b" * 64,
        "left_npz_path": str(orbit.path.resolve()),
        "right_npz_path": str(right.path.resolve()),
        "orbit_npz_file_sha256": "a" * 64,
        "contribution_output_path": str((tmp_path / "out.u64").resolve()),
    }
    assert _valid_request(
        request,
        side="left",
        settings=settings,
        config_sha256="2" * 64,
        source=source,
        bank=bank,
        bank_certificate=certificate,
        backend_profile=backend_profile,
        native_build=None,
        bank_artifact_path=tmp_path / "bank.json",
        burnside=burnside,
    )
    request["orbit_npz_file_sha256"] = "d" * 64
    assert not _valid_request(
        request,
        side="left",
        settings=settings,
        config_sha256="2" * 64,
        source=source,
        bank=bank,
        bank_certificate=certificate,
        backend_profile=backend_profile,
        native_build=None,
        bank_artifact_path=tmp_path / "bank.json",
        burnside=burnside,
    )
    request["orbit_npz_file_sha256"] = "a" * 64
    request["source_sha256"] = "d" * 64
    assert not _valid_request(
        request,
        side="left",
        settings=settings,
        config_sha256="2" * 64,
        source=source,
        bank=bank,
        bank_certificate=certificate,
        backend_profile=backend_profile,
        native_build=None,
        bank_artifact_path=tmp_path / "bank.json",
        burnside=burnside,
    )
    request["source_sha256"] = source["sha256"]
    request["candidate_identifiers"][0] = "forged-candidate"
    assert not _valid_request(
        request,
        side="left",
        settings=settings,
        config_sha256="2" * 64,
        source=source,
        bank=bank,
        bank_certificate=certificate,
        backend_profile=backend_profile,
        native_build=None,
        bank_artifact_path=tmp_path / "bank.json",
        burnside=burnside,
    )


def test_child_recomputes_the_current_source_manifest_before_opening_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    request = {
        "source": source,
        "source_sha256": source["sha256"],
        "settings": {},
    }

    class Watchdog:
        def update(self, _stage: str) -> None:
            pass

    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank.source_manifest",
        lambda *_args, **_kwargs: {"files": {}, "sha256": "f" * 64},
    )
    with pytest.raises(Pair354PHCEvaluationError, match="worker source manifest changed"):
        _side_result(request, Watchdog())


def test_timeout_escalates_to_kill_and_requires_confirmed_child_death(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class Process:
        exitcode = None

        def __init__(self, *, kill_succeeds: bool) -> None:
            self.alive = True
            self.kill_succeeds = kill_succeeds

        def start(self) -> None:
            events.append("start")

        def is_alive(self) -> bool:
            return self.alive

        def join(self, timeout: float | None = None) -> None:
            events.append(f"join:{timeout}")

        def terminate(self) -> None:
            events.append("terminate")

        def kill(self) -> None:
            events.append("kill")
            if self.kill_succeeds:
                self.alive = False

    class Context:
        def __init__(self, *, kill_succeeds: bool) -> None:
            self.process = Process(kill_succeeds=kill_succeeds)

        def Process(self, **_kwargs: object) -> Process:  # noqa: N802 - multiprocessing API
            return self.process

    request = {
        "side": "left",
        "run_nonce": "1" * 32,
        "settings": {"max_rss_bytes": 768 * 1024**2},
        "config_sha256": "2" * 64,
        "source_sha256": "3" * 64,
        "bank_sha256": "4" * 64,
        "burnside_top_file_sha256": "5" * 64,
        "orbit_npz_file_sha256": "6" * 64,
    }
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._peak_rss_bytes",
        lambda: 1,
    )
    context = Context(kill_succeeds=True)
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank.mp.get_context",
        lambda _method: context,
    )
    document = _run_fresh_side(request, tmp_path / "worker.json", 0)
    assert document["status"] == "timeout"
    assert events == ["start", "terminate", "join:10", "kill", "join:5"]

    events.clear()
    context = Context(kill_succeeds=False)
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank.mp.get_context",
        lambda _method: context,
    )
    with pytest.raises(Pair354PHCEvaluationError, match="remained live"):
        _run_fresh_side(request, tmp_path / "unkillable.json", 0)


def test_fresh_worker_launch_enforces_strict_parent_plus_child_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child_cap = 768 * 1024**2
    request = {"settings": {"max_rss_bytes": child_cap}, "side": "left"}
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._peak_rss_bytes",
        lambda: WHOLE_JOB_RSS_BOUNDARY_BYTES - child_cap,
    )
    with pytest.raises(Pair354PHCEvaluationError, match="strict one-GiB"):
        _run_fresh_side(request, tmp_path / "never-started.json", 1)


def test_abnormal_worker_exit_cannot_reuse_a_written_success_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "worker.json"
    output.write_text('{"status":"ok"}', encoding="utf-8")

    class Process:
        exitcode = 9

        def start(self) -> None:
            pass

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float | None = None) -> None:
            pass

    class Context:
        def Process(self, **_kwargs: object) -> Process:  # noqa: N802 - multiprocessing API
            return Process()

    request = {
        "side": "left",
        "run_nonce": "1" * 32,
        "settings": {"max_rss_bytes": 768 * 1024**2},
        "config_sha256": "2" * 64,
        "source_sha256": "3" * 64,
        "bank_sha256": "4" * 64,
        "burnside_top_file_sha256": "5" * 64,
        "orbit_npz_file_sha256": "6" * 64,
    }
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._peak_rss_bytes",
        lambda: 1,
    )
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank.mp.get_context",
        lambda _method: Context(),
    )
    assert _run_fresh_side(request, output, 1)["status"] == "worker_failed"


def test_resource_envelope_recomputes_every_persisted_field() -> None:
    settings = {"max_rss_bytes": 896 * 1024**2}
    sides = {"left": {"peak_rss_bytes": 100}, "right": {"peak_rss_bytes": 200}}
    envelope = _resource_envelope_record(sides, settings=settings, parent_peak_rss_bytes=300)
    assert _valid_resource_envelope(envelope, sides=sides, settings=settings)
    for key, value in envelope.items():
        forged = copy.deepcopy(envelope)
        if type(value) is bool:
            forged[key] = not value
        elif isinstance(value, dict):
            forged[key]["left"] += 1
        elif isinstance(value, str):
            forged[key] = f"{value}-forged"
        else:
            forged[key] = int(value) + 1
        assert not _valid_resource_envelope(forged, sides=sides, settings=settings), key

    boundary = _resource_envelope_record(
        sides,
        settings=settings,
        parent_peak_rss_bytes=WHOLE_JOB_RSS_BOUNDARY_BYTES - 200,
    )
    assert boundary["whole_job_envelope_passed"] is False
    assert not _valid_resource_envelope(boundary, sides=sides, settings=settings)


def test_cached_input_validation_detects_external_file_drift(tmp_path: Path) -> None:
    top_path = tmp_path / "top.json"
    bank_path = tmp_path / "bank.json"
    left_path = tmp_path / "left.npz"
    right_path = tmp_path / "right.npz"
    atomic_write_json(top_path, {"kind": "top"})
    atomic_write_json(bank_path, {"kind": "bank"})
    left_path.write_bytes(b"left")
    right_path.write_bytes(b"right")
    top_document = json.loads(top_path.read_text(encoding="utf-8"))
    bank_document = json.loads(bank_path.read_text(encoding="utf-8"))
    bindings = {
        "burnside_top": {
            "path": str(top_path),
            "file_sha256": file_sha256(top_path),
            "content_sha256": top_document["content_sha256"],
        },
        "orbit_npzs": {
            "left": {
                "path": str(left_path),
                "file_sha256": file_sha256(left_path),
                "bytes": left_path.stat().st_size,
            },
            "right": {
                "path": str(right_path),
                "file_sha256": file_sha256(right_path),
                "bytes": right_path.stat().st_size,
            },
        },
        "bank": {
            "path": str(bank_path),
            "file_sha256": file_sha256(bank_path),
            "content_sha256": bank_document["content_sha256"],
        },
    }
    assert _valid_live_inputs(bindings)
    for path in (top_path, left_path, right_path, bank_path):
        original = path.read_bytes()
        path.write_bytes(original + b"drift")
        assert not _valid_live_inputs(bindings)
        path.write_bytes(original)
        assert _valid_live_inputs(bindings)


def test_cached_comparison_is_recomputed_and_forged_positive_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bank = build_bank()[0].prefix(2)
    settings = _settings()
    settings["mode"] = "evaluate"
    source = _source()
    backend_profile = _backend_profile(settings, bank)
    bindings = {
        "burnside_top": {},
        "orbit_npzs": {},
        "bank": {},
        "backend_profile": backend_profile,
        "native_build": None,
    }
    config_sha256 = canonical_sha256({"settings": settings, "bindings": bindings})
    bank_certificate = {"evaluated_bank_sha256": bank.bank_sha256}
    orbit = OrbitInput(
        "left",
        tmp_path / "left.npz",
        {"file_sha256": "a" * 64, "bytes": 1},
        {"orbit_count": 5, "l3_order": 5, "target_order": 5},
    )
    right_orbit = OrbitInput(
        "right",
        tmp_path / "right.npz",
        {"file_sha256": "b" * 64, "bytes": 1},
        {"orbit_count": 5, "l3_order": 5, "target_order": 5},
    )
    burnside = BurnsideInput(tmp_path / "top.json", {}, "c" * 64, (orbit, right_orbit))
    sides = {
        "left": {"result": {"values": [10, 20]}},
        "right": {"result": {"values": [10, 21]}},
    }
    requests = {"left": {}, "right": {}}
    expected_comparison = _comparison(sides["left"], sides["right"], bank, 101)
    document = {
        "schema": "ilg-tower-brec-pair354-phc-bank-evaluation-v1",
        "status": "ok",
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "bindings": bindings,
        "config_sha256": config_sha256,
        "bank_sha256": bank.bank_sha256,
        "requests": requests,
        "sides": sides,
        "side_receipts": {"left": {}, "right": {}},
        "contribution_receipts": {"left": {}, "right": {}},
        "comparison": expected_comparison,
        "exactness": _exactness_record(),
        "resource_envelope": {},
        "runtime": _runtime(),
    }
    document["content_sha256"] = content_sha256(document)
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._valid_request",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._valid_side_receipt",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._valid_side",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._valid_live_inputs",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        "experiments.brec.evaluate_pair354_phc_witness_bank._valid_resource_envelope",
        lambda *_args, **_kwargs: True,
    )
    arguments = {
        "settings": settings,
        "bindings": bindings,
        "config_sha256": config_sha256,
        "source": source,
        "bank": bank,
        "bank_certificate": bank_certificate,
        "bank_artifact_path": tmp_path / "bank.json",
        "burnside": burnside,
    }
    assert _cached_result_valid(document, **arguments)
    forged = json.loads(json.dumps(document))
    forged["comparison"]["mismatches"] = []
    forged["comparison"]["separated"] = False
    forged["comparison"]["first_positive_witness"] = None
    forged["comparison"]["claim"] = "no-positive-witness-in-bank-at-prime"
    forged["content_sha256"] = content_sha256(forged)
    assert not _cached_result_valid(forged, **arguments)

    forged = json.loads(json.dumps(document))
    forged["source_sha256"] = "f" * 64
    forged["content_sha256"] = content_sha256(forged)
    assert not _cached_result_valid(forged, **arguments)

    forged = json.loads(json.dumps(document))
    forged["runtime"]["pid"] = 0
    forged["content_sha256"] = content_sha256(forged)
    assert not _cached_result_valid(forged, **arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--max-rss-mb", "961"],
        ["--candidate-count", "33"],
        ["--max-payload-mb", "0"],
        ["--max-edge-column-updates", "0"],
    ],
)
def test_production_cli_rejects_oversized_or_missing_resource_envelopes(
    arguments: list[str],
) -> None:
    parser = _parser()
    parsed = parser.parse_args(arguments)
    with pytest.raises(SystemExit):
        _validate_cli(parsed, parser)


def test_pair_sized_synthetic_preflight_fits_the_896_mib_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This has pair 354's exact L3/L4 carrier dimensions and a comparable
    # bounded degree, but is a generated circulant control: no BREC or audited
    # pair artifact is opened.
    vertices = 19_926
    pieces: list[np.ndarray] = []
    for offset in range(1, 21):
        left = np.arange(vertices, dtype=np.int64)
        right = (left + offset) % vertices
        pieces.append(np.sort(np.column_stack((left, right)), axis=1))
    extra = np.arange(1_590, dtype=np.int64)
    pieces.append(np.column_stack((extra, extra + 21)))
    root = IndexedGraph(vertices, np.concatenate(pieces))
    assert root.edge_count == 400_110
    orbit_count = 1_061
    labels = np.arange(root.edge_count, dtype=np.uint32) % orbit_count
    point_orbits = LinePointOrbits(
        root_order=root.order,
        line_order=root.edge_count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=labels,
        representatives=np.arange(orbit_count, dtype=np.int64),
        sizes=np.bincount(labels, minlength=orbit_count).astype(np.int64),
    )
    # ``ru_maxrss`` is process-lifetime state.  Pin only this synthetic
    # estimator input so unrelated earlier pytest allocations cannot change
    # the deterministic pair-shaped admission regression.  Production still
    # samples the live process high-water mark.
    monkeypatch.setattr("ilg_tower.line_hom_bank._peak_rss_bytes", lambda: 0)
    plan = preflight_line_hom_bank(
        root,
        point_orbits,
        build_bank()[0],
        modulus=524_287,
        backend="scipy",
        batch_size=2,
        limits=LineHomBankLimits(max_edge_column_updates=200_000_000_000),
    )
    assert plan.admitted is True
    assert plan.q_scalar_matvecs == 103_978
    assert plan.edge_column_updates == 169_806_684_000
    assert plan.candidate_row_updates == 13_584_534_720
    assert plan.estimated_peak_payload_bytes == 605_296_332
    assert plan.estimated_launch_rss_bytes < 896 * 1024**2
