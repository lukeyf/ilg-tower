from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiments._provenance import (
    canonical_sha256,
    content_sha256,
    file_sha256,
    runtime_metadata,
)
from experiments.brec.evaluate_pair354_first_round_full_aut import (
    ABSOLUTE_RSS_CAP_BYTES,
    DEFAULT_MAX_ORBIT_ROW_EVALUATIONS,
    EXPECTED_POINT_ORBITS,
    EXPECTED_ROW_EVALUATIONS,
    HISTOGRAM_DESCRIPTOR_SCHEMA,
    HISTOGRAM_RECEIPT_SCHEMA,
    PINNED_CANDIDATE_SHA256,
    SCHEMA,
    SIDE_SCHEMA,
    Pair354FirstRoundError,
    RSSWatchdog,
    _cached_result_valid,
    _exactness_record,
    _histogram_descriptor,
    _pair_round_candidate_certificate,
    _parser,
    _resource_admission,
    _resource_envelope_record,
    _terminal_sides_valid,
    _validate_cli,
    exact_literal_comparison,
    promote_histogram_receipt,
    promote_side_receipt,
)
from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_pair_round import (
    HISTOGRAM_COLUMNS,
    LinePairRoundLimits,
    LinePointOrbits,
    _endpoint_digest,
    line_pair_round_histogram,
    load_line_pair_round_histogram,
    preflight_line_pair_round,
)


def _with_digest(document: dict[str, object]) -> dict[str, object]:
    document["content_sha256"] = content_sha256(document)
    return document


def _graph(order: int, edges: list[tuple[int, int]]) -> IndexedGraph:
    return IndexedGraph(order, np.asarray(sorted(edges), dtype=np.int64).reshape((-1, 2)))


def _identity_orbits(root: IndexedGraph) -> LinePointOrbits:
    count = root.edge_count
    return LinePointOrbits(
        root_order=root.order,
        line_order=count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=np.arange(count, dtype="<u4"),
        representatives=np.arange(count, dtype="<u4"),
        sizes=np.ones(count, dtype="<u4"),
    )


def _naive_literal_records(root: IndexedGraph) -> np.ndarray:
    endpoints = [tuple(int(value) for value in edge) for edge in root.endpoints]
    neighborhoods = [
        {
            other
            for other, other_edge in enumerate(endpoints)
            if edge_id != other and len(set(edge) & set(other_edge)) == 1
        }
        for edge_id, edge in enumerate(endpoints)
    ]
    counts: Counter[tuple[int, int, int, int]] = Counter()
    for left in range(len(endpoints)):
        for right in range(len(endpoints)):
            atomic = 0 if left == right else (1 if right in neighborhoods[left] else 2)
            counts[
                (
                    atomic,
                    len(neighborhoods[left]),
                    len(neighborhoods[right]),
                    len(neighborhoods[left] & neighborhoods[right]),
                )
            ] += 1
    return np.asarray(
        [(*signature, multiplicity) for signature, multiplicity in sorted(counts.items())],
        dtype="<u8",
    ).reshape((-1, 5))


@pytest.mark.parametrize("seed", range(24))
def test_random_small_orbit_route_matches_literal_first_round_oracle(seed: int) -> None:
    rng = np.random.default_rng(seed)
    order = int(rng.integers(2, 9))
    edges = [
        (left, right)
        for left in range(order)
        for right in range(left + 1, order)
        if rng.random() < 0.38
    ]
    root = _graph(order, edges)
    histogram = line_pair_round_histogram(
        root,
        point_orbits=_identity_orbits(root),
        limits=LinePairRoundLimits(memory_bytes=8 * 1024**2, disk_bytes=8 * 1024**2),
    )
    assert histogram.route == "orbits"
    assert histogram.cross_records == 0
    assert np.array_equal(histogram.records, _naive_literal_records(root))
    assert int(histogram.records[:, 4].sum(dtype=np.uint64)) == root.edge_count**2


def test_literal_comparison_uses_joint_signatures_not_colour_ids() -> None:
    left_root = _graph(4, [(0, 1), (1, 2), (2, 3), (0, 3)])
    right_root = _graph(5, [(0, 1), (0, 2), (0, 3), (0, 4)])
    left = line_pair_round_histogram(left_root, point_orbits=_identity_orbits(left_root))
    right = line_pair_round_histogram(right_root, point_orbits=_identity_orbits(right_root))
    comparison = exact_literal_comparison(
        left,
        right,
        candidate_sha256=PINNED_CANDIDATE_SHA256,
    )
    assert comparison["distinguished"] is True
    assert comparison["uses_local_colour_identifiers"] is False
    difference = comparison["first_literal_difference"]
    assert set(difference["left"]) == {"signature", "multiplicity"}
    assert set(difference["left"]["signature"]) == set(HISTOGRAM_COLUMNS[:4])


def _write_orbit_input(path: Path, root: IndexedGraph) -> dict[str, object]:
    count = root.edge_count
    labels = np.arange(count, dtype="<u4")
    representatives = labels.copy()
    sizes = np.ones(count, dtype="<u4")
    np.savez(
        path,
        l4_vertex_endpoints_in_L3=np.asarray(root.endpoints, dtype="<u4"),
        l4_orbit_labels=labels,
        l4_orbit_representatives=representatives,
        l4_orbit_sizes=sizes,
    )
    return {
        "side": path.stem,
        "path": str(path.resolve()),
        "file_sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "partition_sha256": canonical_sha256([int(value) for value in labels]),
        "coordinate_sha256": "1" * 64,
        "target_graph_sha256": "2" * 64,
        "l4_vertex_endpoints_sha256": "3" * 64,
        "orbit_count": count,
        "target_order": count,
        "l3_order": root.order,
    }


def _synthetic_terminal_cache(
    tmp_path: Path,
) -> tuple[dict[str, object], dict[str, object], dict[str, Path]]:
    roots = {
        "left": _graph(4, [(0, 1), (1, 2), (2, 3), (0, 3)]),
        "right": _graph(5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
    }
    orbit_bindings = {
        side: _write_orbit_input(tmp_path / f"{side}.npz", roots[side])
        for side in ("left", "right")
    }
    top_payload = _with_digest({"schema": "synthetic-burnside"})
    top_path = tmp_path / "burnside.json"
    top_path.write_text(json.dumps(top_payload, sort_keys=True), encoding="utf-8")
    candidate = _pair_round_candidate_certificate()
    settings = {
        "pair_index": 354,
        "depth": 4,
        "round": 1,
        "mode": "evaluate",
        "side_execution": "sequential",
        "maximum_live_side_children": 1,
        "max_rss_bytes": 512 * 1024**2,
        "rss_headroom_bytes": 0,
        "max_payload_bytes": 32 * 1024**2,
        "max_artifact_disk_bytes": 32 * 1024**2,
        "max_orbit_row_evaluations": 10_000,
        "target_chunk_records": 8,
        "timeout_seconds": 30,
        "expected_point_orbits": 4,
        "expected_row_evaluations": 16,
        "parent_loads_brec_object_array": False,
        "rebuilds_graph_or_line_tower": False,
        "fresh_child_per_side": True,
        "side_children_may_run_concurrently": False,
    }
    bindings = {
        "burnside_top": {
            "path": str(top_path.resolve()),
            "file_sha256": file_sha256(top_path),
            "content_sha256": top_payload["content_sha256"],
            "source_sha256": "4" * 64,
            "config_sha256": "5" * 64,
            "dataset_sha256": "6" * 64,
        },
        "orbit_npzs": orbit_bindings,
        "candidate": candidate,
    }
    config = {"settings": settings, "bindings": bindings}
    config_sha256 = canonical_sha256(config)
    source = {"files": {}, "sha256": canonical_sha256({})}
    candidate_sha256 = canonical_sha256(candidate)
    sides: dict[str, dict[str, object]] = {}
    side_receipts: dict[str, dict[str, object]] = {}
    histogram_receipts: dict[str, dict[str, object]] = {}
    physical: dict[str, Path] = {"top": top_path}
    histograms = {}
    for side_index, side in enumerate(("left", "right")):
        root = roots[side]
        orbits = _identity_orbits(root)
        limits = LinePairRoundLimits(
            memory_bytes=settings["max_payload_bytes"],
            disk_bytes=settings["max_artifact_disk_bytes"],
            update_chunk_records=settings["target_chunk_records"],
            event_buffer_records=settings["target_chunk_records"],
            max_orbit_row_evaluations=settings["max_orbit_row_evaluations"],
        )
        plan = preflight_line_pair_round(root, limits=limits, point_orbits=orbits).to_dict()
        histogram = line_pair_round_histogram(root, limits=limits, point_orbits=orbits)
        histograms[side] = histogram
        nonce = f"{side_index + 1:032x}"
        request = {
            "side": side,
            "run_nonce": nonce,
            "config_sha256": config_sha256,
            "source_sha256": source["sha256"],
            "candidate_sha256": candidate_sha256,
            "burnside_top_file_sha256": bindings["burnside_top"]["file_sha256"],
            "orbit_npz_file_sha256": orbit_bindings[side]["file_sha256"],
        }
        histogram_worker = tmp_path / f"worker-{side}.npz"
        histogram.save(histogram_worker)
        descriptor = _histogram_descriptor(histogram_worker, histogram, request=request)
        histogram_receipts[side] = promote_histogram_receipt(
            histogram_worker,
            descriptor,
            artifact_dir=tmp_path / "histograms",
        )
        result = {
            "mode": "evaluate",
            "route": "orbits",
            "admitted": True,
            "evaluated": True,
            "orbit_input": orbit_bindings[side],
            "root": {
                "vertices": root.order,
                "edges": root.edge_count,
                "endpoints_sha256": _endpoint_digest(root),
            },
            "point_orbits": orbits.orbit_count,
            "preflight": plan,
            "resource_admission": _resource_admission(
                plan,
                settings,
                observed_rss_bytes=1,
            ),
            "histogram_artifact": descriptor,
            "elapsed_seconds": 0.01,
            "peak_rss_bytes": 1,
        }
        side_document = _with_digest(
            {
                "schema": SIDE_SCHEMA,
                "status": "ok",
                "side": side,
                "run_nonce": nonce,
                "config_sha256": config_sha256,
                "source_sha256": source["sha256"],
                "candidate_sha256": candidate_sha256,
                "burnside_top_file_sha256": bindings["burnside_top"]["file_sha256"],
                "orbit_npz_file_sha256": orbit_bindings[side]["file_sha256"],
                "result": result,
                "runtime": runtime_metadata(),
            }
        )
        worker_side = tmp_path / f"worker-{side}.json"
        worker_side.write_text(json.dumps(side_document, sort_keys=True), encoding="utf-8")
        side_receipts[side] = promote_side_receipt(
            worker_side,
            side_document,
            artifact_dir=tmp_path / "side-receipts",
        )
        sides[side] = side_document
        physical[f"orbit-{side}"] = Path(orbit_bindings[side]["path"])
        physical[f"histogram-{side}"] = Path(histogram_receipts[side]["path"])
        physical[f"side-{side}"] = Path(side_receipts[side]["path"])
    resource_envelope = _resource_envelope_record(
        sides,
        settings=settings,
        parent_peak_rss_bytes=1,
    )
    report = _with_digest(
        {
            "schema": SCHEMA,
            "status": "ok",
            "source": source,
            "source_sha256": source["sha256"],
            "settings": settings,
            "bindings": bindings,
            "config_sha256": config_sha256,
            "candidate_sha256": candidate_sha256,
            "sides": sides,
            "side_receipts": side_receipts,
            "histogram_receipts": histogram_receipts,
            "comparison": exact_literal_comparison(
                histograms["left"],
                histograms["right"],
                candidate_sha256=candidate_sha256,
            ),
            "exactness": _exactness_record(),
            "resource_envelope": resource_envelope,
            "runtime": runtime_metadata(),
        }
    )
    validation = {
        "settings": settings,
        "bindings": bindings,
        "config_sha256": config_sha256,
        "source": source,
        "candidate_sha256": candidate_sha256,
    }
    return report, validation, physical


def test_terminal_cache_reopens_all_content_addressed_evidence(tmp_path: Path) -> None:
    report, validation, _ = _synthetic_terminal_cache(tmp_path)
    assert _cached_result_valid(report, **validation)
    valid, histograms = _terminal_sides_valid(
        report["sides"],
        side_receipts=report["side_receipts"],
        histogram_receipts=report["histogram_receipts"],
        settings=validation["settings"],
        bindings=validation["bindings"],
        config_sha256=validation["config_sha256"],
        source_sha256=validation["source"]["sha256"],
        candidate_sha256=validation["candidate_sha256"],
    )
    assert valid
    assert set(histograms) == {"left", "right"}
    assert report["comparison"]["distinguished"] is True


@pytest.mark.parametrize(
    "target",
    ["histogram-left", "side-right", "orbit-left", "top"],
)
def test_cache_rejects_missing_or_changed_live_input_and_receipt(
    tmp_path: Path,
    target: str,
) -> None:
    report, validation, physical = _synthetic_terminal_cache(tmp_path)
    physical[target].write_bytes(physical[target].read_bytes() + b"forged")
    assert not _cached_result_valid(report, **validation)


def test_rehashed_top_cannot_forge_comparison_source_or_candidate(tmp_path: Path) -> None:
    report, validation, _ = _synthetic_terminal_cache(tmp_path)
    for mutation in ("comparison", "source", "candidate"):
        forged = deepcopy(report)
        forged_validation = deepcopy(validation)
        if mutation == "comparison":
            forged["comparison"]["distinguished"] = False
        elif mutation == "source":
            forged_source = {"files": {"forged.py": "f" * 64}, "sha256": "e" * 64}
            forged["source"] = forged_source
            forged["source_sha256"] = forged_source["sha256"]
            forged_validation["source"] = forged_source
        else:
            forged_candidate = deepcopy(forged["bindings"]["candidate"])
            forged_candidate["round"] = 2
            forged["bindings"]["candidate"] = forged_candidate
            forged_validation["bindings"] = forged["bindings"]
            forged_validation["candidate_sha256"] = canonical_sha256(forged_candidate)
            forged["candidate_sha256"] = forged_validation["candidate_sha256"]
            forged_validation["config_sha256"] = canonical_sha256(
                {"settings": forged["settings"], "bindings": forged["bindings"]}
            )
            forged["config_sha256"] = forged_validation["config_sha256"]
        forged["content_sha256"] = content_sha256(forged)
        assert not _cached_result_valid(forged, **forged_validation)


def test_cli_defaults_to_safe_preflight_sequential_policy_and_strict_cap(
    tmp_path: Path,
) -> None:
    parser = _parser()
    defaults = parser.parse_args([])
    assert defaults.evaluate is False
    assert defaults.max_rss_mb == 896
    assert defaults.max_orbit_row_evaluations == DEFAULT_MAX_ORBIT_ROW_EVALUATIONS
    assert EXPECTED_POINT_ORBITS == 1_061
    assert EXPECTED_ROW_EVALUATIONS == 424_516_710
    _validate_cli(defaults, parser)
    RSSWatchdog(
        cap_bytes=ABSOLUTE_RSS_CAP_BYTES,
        emergency_path=tmp_path / "accepted.json",
        request={},
    )
    with pytest.raises(Pair354FirstRoundError, match="at most"):
        RSSWatchdog(
            cap_bytes=ABSOLUTE_RSS_CAP_BYTES + 1,
            emergency_path=tmp_path / "rejected.json",
            request={},
        )
    with pytest.raises(SystemExit):
        unsafe = parser.parse_args(["--max-rss-mb", "961"])
        _validate_cli(unsafe, parser)


def test_histogram_artifact_schema_and_candidate_are_frozen(tmp_path: Path) -> None:
    assert canonical_sha256(_pair_round_candidate_certificate()) == PINNED_CANDIDATE_SHA256
    assert SCHEMA == "ilg-tower-brec-pair354-first-pair-round-full-aut-v1"
    assert SIDE_SCHEMA == "ilg-tower-brec-pair354-first-pair-round-side-v1"
    assert HISTOGRAM_DESCRIPTOR_SCHEMA.endswith("histogram-v1")
    assert HISTOGRAM_RECEIPT_SCHEMA.endswith("npz-receipt-v1")
    root = _graph(3, [(0, 1), (1, 2)])
    histogram = line_pair_round_histogram(root, point_orbits=_identity_orbits(root))
    path = tmp_path / "histogram.npz"
    histogram.save(path)
    assert load_line_pair_round_histogram(path).digest == histogram.digest
