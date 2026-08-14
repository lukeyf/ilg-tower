from __future__ import annotations

import copy
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from experiments._provenance import canonical_sha256, content_sha256
from experiments.brec.audit_cfi_backbones import (
    decode_graph6,
    standard_cfi_with_coordinates,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    ABSOLUTE_RSS_CAP_BYTES,
    DEFAULT_MANIFEST,
    DEFAULT_RSS_CAP_BYTES,
    FULL_AUT_ORDER,
    ORBIT_NPZ_SCHEMA,
    REPO_ROOT,
    ROOT_EDGES,
    ROOT_ORDER,
    SCHEMA,
    SIDE_SCHEMA,
    TARGET_EDGES,
    TARGET_ORDER,
    Pair354BurnsideError,
    RSSWatchdog,
    _array_sha256,
    _binding_record,
    _cached_result_valid,
    _combined_controls,
    _full_automorphism_generators,
    _load_backbone_manifest,
    _orbit_artifact_matches_result,
    _parser,
    _partition_sha256,
    _validate_coordinate_mapping,
    _validate_orbit_npz,
    _write_orbit_npz,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256


def test_live_pair354_manifest_binds_fresh_standard_mates() -> None:
    _, entry = _load_backbone_manifest(REPO_ROOT / DEFAULT_MANIFEST)
    base = decode_graph6(entry["base_graph6"])
    for side in ("left", "right"):
        graph, coordinates, base_edges = standard_cfi_with_coordinates(
            base,
            twisted=side == "right",
        )
        binding = _binding_record(graph, coordinates, base_edges, entry, side=side)
        assert binding["pinned_brec_side"] == side
        assert binding["adjacency_verified_coordinate_mapping"] is True


def test_coordinate_mapping_validation_rejects_a_changed_inverse() -> None:
    _, entry = _load_backbone_manifest(REPO_ROOT / DEFAULT_MANIFEST)
    mapping = copy.deepcopy(entry["coordinate_bijections"]["generated_even_to_brec_left"])
    _validate_coordinate_mapping(mapping, order=136)
    mapping["dataset_to_generated"][0], mapping["dataset_to_generated"][1] = (
        mapping["dataset_to_generated"][1],
        mapping["dataset_to_generated"][0],
    )
    with pytest.raises(Pair354BurnsideError, match="mutual inverses"):
        _validate_coordinate_mapping(mapping, order=136)


def test_small_full_automorphism_generators_are_exact() -> None:
    generators, order = _full_automorphism_generators(nx.cycle_graph(3))
    assert order == 6
    assert generators
    assert all(np.array_equal(np.sort(generator), np.arange(3)) for generator in generators)


def test_orbit_npz_round_trip_is_content_and_coordinate_bound(tmp_path: Path) -> None:
    path = tmp_path / "orbits.npz"
    labels = np.asarray([0, 1, 0], dtype="<u4")
    representatives = np.asarray([0, 1], dtype="<u4")
    sizes = np.asarray([2, 1], dtype="<u8")
    endpoints = np.asarray([(0, 1), (0, 2), (1, 2)], dtype="<u4")
    actions = np.asarray([[2, 1, 0]], dtype="<u2")
    metadata = {
        "schema": ORBIT_NPZ_SCHEMA,
        "target_order": 3,
        "orbit_count": 2,
        "l3_order": 3,
        "normalized_generators": 1,
        "partition_sha256": _partition_sha256(labels, representatives, sizes),
        "l4_vertex_endpoints_sha256": _array_sha256(endpoints),
        "l3_generator_actions_array_sha256": _array_sha256(actions),
    }

    artifact = _write_orbit_npz(
        path,
        metadata=metadata,
        labels=labels,
        representatives=representatives,
        sizes=sizes,
        l4_vertex_endpoints=endpoints,
        l3_generator_actions=actions,
    )
    _validate_orbit_npz(path, artifact)
    assert artifact["bytes"] == path.stat().st_size
    assert len(artifact["file_sha256"]) == 64

    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(Pair354BurnsideError, match="digest"):
        _validate_orbit_npz(path, artifact)


def test_orbit_npz_rejects_schema_partition_and_merged_orbit_forgeries(
    tmp_path: Path,
) -> None:
    endpoints = np.asarray([(0, 1), (0, 2), (1, 2)], dtype="<u4")
    actions = np.asarray([[2, 1, 0]], dtype="<u2")

    def write_partition(
        name: str,
        labels: np.ndarray,
        representatives: np.ndarray,
        sizes: np.ndarray,
    ) -> tuple[Path, dict[str, object]]:
        path = tmp_path / name
        metadata = {
            "schema": ORBIT_NPZ_SCHEMA,
            "target_order": 3,
            "orbit_count": len(representatives),
            "l3_order": 3,
            "normalized_generators": 1,
            "partition_sha256": _partition_sha256(labels, representatives, sizes),
            "l4_vertex_endpoints_sha256": _array_sha256(endpoints),
            "l3_generator_actions_array_sha256": _array_sha256(actions),
        }
        artifact = _write_orbit_npz(
            path,
            metadata=metadata,
            labels=labels,
            representatives=representatives,
            sizes=sizes,
            l4_vertex_endpoints=endpoints,
            l3_generator_actions=actions,
        )
        return path, artifact

    valid_path, valid = write_partition(
        "valid.npz",
        np.asarray([0, 1, 0], dtype="<u4"),
        np.asarray([0, 1], dtype="<u4"),
        np.asarray([2, 1], dtype="<u8"),
    )
    wrong_schema = dict(valid)
    wrong_schema["schema"] = "forged"
    with pytest.raises(Pair354BurnsideError, match="schema"):
        _validate_orbit_npz(valid_path, wrong_schema)

    wrong_partition = copy.deepcopy(valid)
    wrong_partition["metadata"]["partition_sha256"] = "0" * 64
    wrong_partition_path = tmp_path / "wrong-partition.npz"
    wrong_partition = _write_orbit_npz(
        wrong_partition_path,
        metadata=wrong_partition["metadata"],
        labels=np.asarray([0, 1, 0], dtype="<u4"),
        representatives=np.asarray([0, 1], dtype="<u4"),
        sizes=np.asarray([2, 1], dtype="<u8"),
        l4_vertex_endpoints=endpoints,
        l3_generator_actions=actions,
    )
    with pytest.raises(Pair354BurnsideError, match="partition digest"):
        _validate_orbit_npz(wrong_partition_path, wrong_partition)

    merged_path, merged = write_partition(
        "merged.npz",
        np.asarray([0, 0, 0], dtype="<u4"),
        np.asarray([0], dtype="<u4"),
        np.asarray([3], dtype="<u8"),
    )
    with pytest.raises(Pair354BurnsideError, match="generator reachability"):
        _validate_orbit_npz(merged_path, merged)


def test_small_valid_npz_cannot_bind_to_declared_pair354_side(tmp_path: Path) -> None:
    path = tmp_path / "small-valid.npz"
    labels = np.asarray([0, 1, 0], dtype="<u4")
    representatives = np.asarray([0, 1], dtype="<u4")
    sizes = np.asarray([2, 1], dtype="<u8")
    endpoints = np.asarray([(0, 1), (0, 2), (1, 2)], dtype="<u4")
    actions = np.asarray([[2, 1, 0]], dtype="<u2")
    metadata = {
        "schema": ORBIT_NPZ_SCHEMA,
        "side": "left",
        "run_nonce": "nonce",
        "config_sha256": "c" * 64,
        "source_sha256": "s" * 64,
        "manifest_content_sha256": "m" * 64,
        "canonical_certificate_sha256": "certificate",
        "coordinate_mapping_sha256": "mapping",
        "group_order": FULL_AUT_ORDER,
        "target_depth": 1,
        "target_order": 3,
        "carrier_orders": [3, 3],
        "orbit_count": 2,
        "normalized_generators": 1,
        "coordinate_sha256": "coordinate",
        "target_graph_sha256": "target",
        "partition_sha256": _partition_sha256(labels, representatives, sizes),
        "l3_order": 3,
        "l4_vertex_endpoints_sha256": _array_sha256(endpoints),
        "l3_generator_actions_array_sha256": _array_sha256(actions),
    }
    artifact = _write_orbit_npz(
        path,
        metadata=metadata,
        labels=labels,
        representatives=representatives,
        sizes=sizes,
        l4_vertex_endpoints=endpoints,
        l3_generator_actions=actions,
    )
    _validate_orbit_npz(path, artifact)

    carrier_orders = [ROOT_ORDER, 378, 1_974, 19_926, TARGET_ORDER]
    result = {
        "binding": {
            "canonical_certificate_sha256": "certificate",
            "coordinate_mapping_sha256": "mapping",
        },
        "root": {"vertices": ROOT_ORDER, "edges": ROOT_EDGES},
        "levels_through_L3": [
            {"depth": 0, "vertices": ROOT_ORDER, "edges": 378},
            {"depth": 1, "vertices": 378, "edges": 1_974},
            {"depth": 2, "vertices": 1_974, "edges": 19_926},
            {"depth": 3, "vertices": 19_926, "edges": TARGET_ORDER},
        ],
        "compact_L4": {
            "vertices": TARGET_ORDER,
            "edges": TARGET_EDGES,
            "preflight": {"vertices": TARGET_ORDER, "edges": TARGET_EDGES},
        },
        "full_automorphism_action": {
            "group_order": FULL_AUT_ORDER,
            "target_depth": 4,
            "target_order": TARGET_ORDER,
            "carrier_orders": carrier_orders,
            "preflight": {
                "target_depth": 4,
                "target_order": TARGET_ORDER,
                "carrier_orders": carrier_orders,
            },
            "point_orbits": 2,
            "direct_point_orbits": 2,
            "point_orbits_by_depth": [1, 1, 1, 1, 2],
            "direct_point_orbits_by_depth": [1, 1, 1, 1, 2],
            "normalized_generators": 1,
            "coordinate_sha256": "coordinate",
            "target_graph_sha256": "target",
        },
    }
    assert not _orbit_artifact_matches_result(
        path,
        artifact,
        result,
        side="left",
        run_nonce="nonce",
        config_sha256="c" * 64,
        source_sha256="s" * 64,
        manifest_content_sha256="m" * 64,
    )


def test_combined_controls_require_exact_execute_controls() -> None:
    def side_record() -> dict[str, object]:
        return {
            "status": "ok",
            "result": {
                "root": {"vertices": ROOT_ORDER, "edges": ROOT_EDGES},
                "compact_L4": {"vertices": TARGET_ORDER, "edges": TARGET_EDGES},
                "full_automorphism_action": {
                    "group_order": FULL_AUT_ORDER,
                    "point_orbits": 700,
                    "direct_point_orbits": 700,
                },
                "full_automorphism_orbit_artifact": {"metadata": {"orbit_count": 700}},
                "cycle_A_action": {
                    "group_order": 512,
                    "point_orbits": 25_470,
                    "pair_orbits": 3_533_454_834,
                },
            },
        }

    sides = {"left": side_record(), "right": side_record()}
    controls = _combined_controls(sides, mode="execute")
    assert controls["complete"] is True
    assert all(value is not False for value in controls.values())
    sides["right"]["result"]["full_automorphism_action"]["direct_point_orbits"] = 701
    assert (
        _combined_controls(sides, mode="execute")[
            "full_target_point_orbits_directly_checked_both_sides"
        ]
        is False
    )


def test_cache_reuse_rejects_error_terminal_and_stale_control_forgeries() -> None:
    settings = {"mode": "preflight"}
    config_digest = canonical_sha256(settings)
    source = {"files": {"source.py": "a" * 64}}
    source["sha256"] = canonical_sha256(source["files"])
    manifest_file_digest = "b" * 64
    manifest_content_digest = "c" * 64
    manifest_entry = {
        "canonical_certificate_sha256": {
            "brec_left": "left-certificate",
            "brec_right": "right-certificate",
        },
        "coordinate_bijections": {
            "generated_even_to_brec_left": {"mapping_sha256": "left-mapping"},
            "generated_odd_to_brec_right": {"mapping_sha256": "right-mapping"},
        },
    }

    def side_document(side: str) -> dict[str, object]:
        result = {
            "status": "preflight",
            "side": side,
            "binding": {
                "pinned_brec_side": side,
                "generated_parity": "even" if side == "left" else "odd",
                "adjacency_verified_coordinate_mapping": True,
                "canonical_certificate_sha256": f"{side}-certificate",
                "coordinate_mapping_name": (
                    "generated_even_to_brec_left"
                    if side == "left"
                    else "generated_odd_to_brec_right"
                ),
                "coordinate_mapping_sha256": f"{side}-mapping",
            },
            "root": {"vertices": ROOT_ORDER, "edges": ROOT_EDGES},
            "compact_L4": {"vertices": TARGET_ORDER, "edges": TARGET_EDGES},
            "full_automorphism_action": {"group_order": FULL_AUT_ORDER},
            "full_automorphism_orbit_artifact": None,
            "cycle_A_action": {"group_order": 512},
        }
        record = {
            "schema": SIDE_SCHEMA,
            "status": "preflight",
            "side": side,
            "run_nonce": f"nonce-{side}",
            "config_sha256": config_digest,
            "source_sha256": source["sha256"],
            "manifest_file_sha256": manifest_file_digest,
            "manifest_content_sha256": manifest_content_digest,
            "result": result,
        }
        record["content_sha256"] = content_sha256(record)
        return record

    sides = {"left": side_document("left"), "right": side_document("right")}
    document = {
        "schema": SCHEMA,
        "status": "preflight",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "settings": settings,
        "config_sha256": config_digest,
        "source": source,
        "source_sha256": source["sha256"],
        "manifest_file_sha256": manifest_file_digest,
        "manifest_content_sha256": manifest_content_digest,
        "sides": sides,
        "controls": _combined_controls(sides, mode="preflight"),
        "orbit_artifacts": {},
    }
    document["content_sha256"] = content_sha256(document)

    arguments = {
        "settings": settings,
        "config_sha256": config_digest,
        "source": source,
        "manifest_file_sha256": manifest_file_digest,
        "manifest_content_sha256": manifest_content_digest,
        "manifest_entry": manifest_entry,
    }
    assert _cached_result_valid(document, **arguments)

    error_forgery = copy.deepcopy(document)
    error_forgery["status"] = "error"
    error_forgery["content_sha256"] = content_sha256(error_forgery)
    assert not _cached_result_valid(error_forgery, **arguments)

    stale_controls = copy.deepcopy(document)
    stale_controls["sides"]["right"]["result"]["full_automorphism_action"]["group_order"] = 1
    stale_controls["sides"]["right"]["content_sha256"] = content_sha256(
        stale_controls["sides"]["right"]
    )
    stale_controls["content_sha256"] = content_sha256(stale_controls)
    assert not _cached_result_valid(stale_controls, **arguments)


def test_cli_defaults_to_preflight_and_enforces_sub_700_mib_watchdog(tmp_path: Path) -> None:
    defaults = _parser().parse_args([])
    execute = _parser().parse_args(["--execute"])
    assert defaults.execute is False
    assert execute.execute is True
    assert DEFAULT_RSS_CAP_BYTES < ABSOLUTE_RSS_CAP_BYTES
    with pytest.raises(Pair354BurnsideError, match="below"):
        RSSWatchdog(
            cap_bytes=ABSOLUTE_RSS_CAP_BYTES,
            emergency_path=tmp_path / "emergency.json",
            config_sha256="c" * 64,
            source_sha256="s" * 64,
            run_nonce="nonce",
            side="left",
        )


def test_runner_source_does_not_load_the_brec_object_array() -> None:
    source = (REPO_ROOT / "experiments/brec/audit_pair354_full_aut_burnside.py").read_text()
    assert "load_brec_artifact" not in source
    assert "np.load(" in source  # Only the small, allow_pickle=False orbit NPZ validator.
    assert "allow_pickle=False" in source
