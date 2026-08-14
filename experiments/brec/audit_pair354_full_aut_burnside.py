"""Source-bound full-automorphism Burnside metadata for pair 354 at L4.

This runner never performs WL refinement and never materializes an ordered-
pair relation.  It regenerates the standard CFI mates from the tiny pinned
base, binds them to the official BREC sides through the audited backbone
manifest, builds only through the L3 endpoint graph plus compact L4 upper
CSR, and records exact tuple-orbit metadata for the induced L4 actions.

The default mode is resource preflight.  Exact group enumeration requires the
explicit ``--execute`` flag.  Each mate runs in a fresh spawned interpreter
under a hard RSS watchdog; the parent never loads the BREC NumPy object array.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import resource
import sys
import tempfile
import threading
import time
import traceback
import uuid
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pynauty

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.audit_cfi_backbones import SCHEMA as BACKBONE_SCHEMA
from experiments.brec.audit_cfi_backbones import (
    _canonical_certificate_sha256,
    decode_graph6,
    standard_cfi_with_coordinates,
)
from experiments.brec.audit_cfi_cycle_wht import (
    cycle_basis_masks,
    root_cycle_permutation,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256
from ilg_tower.burnside import (
    BurnsideLimits,
    line_action_burnside_moments,
    line_action_point_orbits,
    preflight_line_action_burnside,
)
from ilg_tower.graphs import (
    LineGraphLimits,
    index_graph,
    iterated_line_graph,
    line_graph_once_compact,
    preflight_compact_line_graph,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
DEPTH = 4
ROOT_ORDER = 136
ROOT_EDGES = 378
TARGET_ORDER = 400_110
TARGET_EDGES = 16_107_534
FULL_AUT_ORDER = 18_432
CYCLE_BETA = 9
CYCLE_ORDER = 1 << CYCLE_BETA
CYCLE_TARGET_POINT_ORBITS = 25_470
CYCLE_TARGET_PAIR_ORBITS = 3_533_454_834
PINNED_BACKBONE_CONTENT_SHA256 = "c795e4b34a20045a9f20b9acaa19ea8ff9000e86059cc3ff84305c5cf8fbda43"
SCHEMA = "ilg-tower-brec-pair354-full-aut-burnside-v1"
SIDE_SCHEMA = "ilg-tower-brec-pair354-full-aut-burnside-side-v1"
ORBIT_NPZ_SCHEMA = "ilg-tower-brec-pair354-full-aut-orbits-v1"
DEFAULT_MANIFEST = Path("results/brec_cfi_backbone_manifest.json")
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_full_aut_burnside")
ABSOLUTE_RSS_CAP_BYTES = 700 * 1024 * 1024
DEFAULT_RSS_CAP_BYTES = 640 * 1024 * 1024
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_cfi_cycle_wht.py",
    "experiments/brec/audit_pair354_full_aut_burnside.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/burnside.py",
)


class Pair354BurnsideError(RuntimeError):
    """A binding, resource, worker, or exact-control check failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354BurnsideError(message)


def _peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


@dataclass
class RSSWatchdog:
    """Terminate a side worker immediately when peak RSS reaches its hard cap."""

    cap_bytes: int
    emergency_path: Path
    config_sha256: str
    source_sha256: str
    run_nonce: str
    side: str

    def __post_init__(self) -> None:
        if not 0 < self.cap_bytes < ABSOLUTE_RSS_CAP_BYTES:
            raise Pair354BurnsideError(
                f"RSS cap must be positive and below {ABSOLUTE_RSS_CAP_BYTES:,} bytes"
            )
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stage = "starting"
        self._thread = threading.Thread(target=self._monitor, daemon=True)

    def update(self, stage: str) -> None:
        with self._lock:
            self._stage = stage

    def check(self) -> None:
        observed = _peak_rss_bytes()
        if observed >= self.cap_bytes:
            raise Pair354BurnsideError(f"peak RSS {observed:,} reached hard cap {self.cap_bytes:,}")

    def _monitor(self) -> None:
        while not self._stop.wait(0.05):
            observed = _peak_rss_bytes()
            if observed < self.cap_bytes:
                continue
            with self._lock:
                stage = self._stage
            with suppress(Exception):
                atomic_write_json(
                    self.emergency_path,
                    {
                        "schema": SIDE_SCHEMA,
                        "status": "rss_watchdog_terminated",
                        "side": self.side,
                        "run_nonce": self.run_nonce,
                        "config_sha256": self.config_sha256,
                        "source_sha256": self.source_sha256,
                        "stage": stage,
                        "observed_peak_rss_bytes": observed,
                        "rss_cap_bytes": self.cap_bytes,
                    },
                )
            os._exit(97)

    def __enter__(self) -> RSSWatchdog:
        self.check()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


def _validate_coordinate_mapping(record: dict[str, Any], *, order: int) -> None:
    _require(record.get("adjacency_verified") is True, "coordinate mapping is not verified")
    generated_to_dataset = record.get("generated_to_dataset")
    dataset_to_generated = record.get("dataset_to_generated")
    _require(
        isinstance(generated_to_dataset, list)
        and isinstance(dataset_to_generated, list)
        and len(generated_to_dataset) == len(dataset_to_generated) == order,
        "coordinate mapping has the wrong order",
    )
    _require(
        sorted(generated_to_dataset) == sorted(dataset_to_generated) == list(range(order)),
        "coordinate mapping is not a pair of permutations",
    )
    _require(
        all(
            dataset_to_generated[dataset] == generated
            for generated, dataset in enumerate(generated_to_dataset)
        ),
        "coordinate mapping permutations are not mutual inverses",
    )
    encoded = json.dumps(
        {
            "dataset_to_generated": dataset_to_generated,
            "generated_to_dataset": generated_to_dataset,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    _require(
        sha256(encoded).hexdigest() == record.get("mapping_sha256"),
        "coordinate mapping digest is invalid",
    )


def _load_backbone_manifest(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    _require(document.get("schema") == BACKBONE_SCHEMA, "backbone schema mismatch")
    _require(
        document.get("content_sha256") == content_sha256(document),
        "backbone content digest is invalid",
    )
    _require(
        document.get("content_sha256") == PINNED_BACKBONE_CONTENT_SHA256,
        "backbone content digest is not the pinned audited manifest",
    )
    _require(
        document.get("dataset_sha256") == BREC_ARTIFACT_SHA256,
        "backbone dataset digest mismatch",
    )
    source = document.get("source")
    _require(isinstance(source, dict), "backbone source manifest is missing")
    _require(source.get("sha256") == document.get("source_sha256"), "backbone source mismatch")
    files = source.get("files")
    _require(isinstance(files, dict), "backbone source files are missing")
    for relative, expected in files.items():
        _require(
            file_sha256(REPO_ROOT / relative) == expected,
            f"backbone source file changed: {relative}",
        )
    entries = document.get("result", {}).get("entries", [])
    entry = next((item for item in entries if item.get("index") == PAIR_INDEX), None)
    _require(isinstance(entry, dict), "backbone manifest omits pair 354")
    _require(entry.get("exact_isomorphism_checked") is True, "pair binding is not exact")
    _require(
        entry.get("exact_isomorphism_matrix")
        == {
            "generated_even_to_brec_left": True,
            "generated_even_to_brec_right": False,
            "generated_odd_to_brec_left": False,
            "generated_odd_to_brec_right": True,
        },
        "pair 354 parity orientation changed",
    )
    return document, entry


def _full_automorphism_generators(graph: Any) -> tuple[tuple[np.ndarray, ...], int]:
    order = int(graph.number_of_nodes())
    _require(set(graph.nodes()) == set(range(order)), "generated mate is not integer indexed")
    result = pynauty.autgrp(
        pynauty.Graph(
            order,
            adjacency_dict={
                vertex: sorted(int(value) for value in graph[vertex]) for vertex in graph
            },
        )
    )
    raw_generators, size_base, size_exponent, _, _ = result
    group_order = int(round(size_base)) * 10 ** int(size_exponent)
    generators = tuple(np.asarray(value, dtype=np.int32) for value in raw_generators)
    return generators, group_order


def _array_sha256(array: np.ndarray) -> str:
    digest = sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(repr(array.shape).encode("ascii"))
    if array.nbytes:
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def _update_array_digest(digest: Any, array: np.ndarray) -> None:
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(len(array.shape).to_bytes(2, "little"))
    for dimension in array.shape:
        digest.update(int(dimension).to_bytes(8, "little"))
    if array.nbytes:
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))


def _partition_sha256(
    labels: np.ndarray,
    representatives: np.ndarray,
    sizes: np.ndarray,
) -> str:
    digest = sha256(b"ilg-tower-line-action-point-orbits-v1\0")
    for array in (labels, representatives, sizes):
        _update_array_digest(digest, array)
    return digest.hexdigest()


def _canonical_labels_from_actions(
    actions: list[np.ndarray],
    *,
    target_order: int,
) -> np.ndarray:
    labels = np.empty(target_order, dtype="<u4")
    visited = np.zeros(target_order, dtype=np.bool_)
    queue = np.empty(target_order, dtype="<u4")
    orbit = 0
    for seed in range(target_order):
        if visited[seed]:
            continue
        visited[seed] = True
        labels[seed] = orbit
        queue[0] = seed
        read = 0
        write = 1
        while read < write:
            vertex = int(queue[read])
            read += 1
            for action in actions:
                image = int(action[vertex])
                if visited[image]:
                    continue
                visited[image] = True
                labels[image] = orbit
                queue[write] = image
                write += 1
        orbit += 1
    labels.flags.writeable = False
    return labels


def _atomic_write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        except Exception:
            with suppress(OSError):
                temporary.unlink()
            raise
    temporary.replace(path)


def _write_orbit_npz(
    path: Path,
    *,
    metadata: dict[str, Any],
    labels: np.ndarray,
    representatives: np.ndarray,
    sizes: np.ndarray,
    l4_vertex_endpoints: np.ndarray,
    l3_generator_actions: np.ndarray,
) -> dict[str, Any]:
    encoded = json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    _atomic_write_npz(
        path,
        {
            "metadata_utf8": np.frombuffer(encoded, dtype=np.uint8),
            "l4_orbit_labels": labels,
            "l4_orbit_representatives": representatives,
            "l4_orbit_sizes": sizes,
            "l4_vertex_endpoints_in_L3": l4_vertex_endpoints,
            "l3_full_generator_actions": l3_generator_actions,
        },
    )
    return {
        "schema": ORBIT_NPZ_SCHEMA,
        "file_sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "metadata": metadata,
    }


def _validate_orbit_npz(path: Path, artifact: dict[str, Any]) -> None:
    _require(artifact.get("schema") == ORBIT_NPZ_SCHEMA, "orbit artifact schema changed")
    _require(path.is_file(), "orbit NPZ artifact is missing")
    _require(file_sha256(path) == artifact.get("file_sha256"), "orbit NPZ digest changed")
    _require(path.stat().st_size == artifact.get("bytes"), "orbit NPZ size changed")
    metadata = artifact.get("metadata")
    _require(isinstance(metadata, dict), "orbit NPZ metadata is missing")
    _require(metadata.get("schema") == ORBIT_NPZ_SCHEMA, "orbit metadata schema changed")
    expected_arrays = {
        "metadata_utf8",
        "l4_orbit_labels",
        "l4_orbit_representatives",
        "l4_orbit_sizes",
        "l4_vertex_endpoints_in_L3",
        "l3_full_generator_actions",
    }
    with np.load(path, allow_pickle=False) as archive:
        _require(set(archive.files) == expected_arrays, "orbit NPZ members changed")
        decoded = bytes(archive["metadata_utf8"]).decode("utf-8")
        _require(json.loads(decoded) == metadata, "orbit NPZ embedded metadata changed")
        labels = archive["l4_orbit_labels"]
        representatives = archive["l4_orbit_representatives"]
        sizes = archive["l4_orbit_sizes"]
        endpoints = archive["l4_vertex_endpoints_in_L3"]
        actions = archive["l3_full_generator_actions"]
        target_order = int(metadata["target_order"])
        orbit_count = int(metadata["orbit_count"])
        l3_order = int(metadata["l3_order"])
        normalized_generators = int(metadata["normalized_generators"])
        _require(0 <= target_order <= 500_000, "orbit target order exceeds its hard cap")
        _require(0 <= orbit_count <= target_order, "orbit count is invalid")
        _require(0 <= l3_order <= 500_000, "L3 carrier order exceeds its hard cap")
        _require(0 <= normalized_generators <= 128, "generator count exceeds its hard cap")
        _require(
            normalized_generators * target_order <= 64_000_000,
            "lifted validation action entries exceed their hard cap",
        )
        _require(labels.shape == (target_order,), "orbit label shape changed")
        _require(representatives.shape == sizes.shape == (orbit_count,), "orbit table changed")
        _require(endpoints.shape == (target_order, 2), "L4 endpoint shape changed")
        _require(labels.dtype == np.dtype("<u4"), "orbit label dtype changed")
        _require(representatives.dtype == np.dtype("<u4"), "orbit rep dtype changed")
        _require(sizes.dtype == np.dtype("<u8"), "orbit size dtype changed")
        _require(endpoints.dtype == np.dtype("<u4"), "L4 endpoint dtype changed")
        _require(actions.dtype == np.dtype("<u2"), "L3 action dtype changed")
        _require(
            actions.shape == (normalized_generators, l3_order),
            "L3 generator action shape changed",
        )
        _require(
            _partition_sha256(labels, representatives, sizes) == metadata.get("partition_sha256"),
            "orbit partition digest changed",
        )
        _require(
            _array_sha256(endpoints) == metadata["l4_vertex_endpoints_sha256"],
            "L4 endpoint digest changed",
        )
        _require(
            _array_sha256(actions) == metadata["l3_generator_actions_array_sha256"],
            "L3 generator action digest changed",
        )
        _require(
            int(sizes.sum(dtype=np.uint64)) == target_order,
            "orbit sizes do not cover L4",
        )
        endpoint_codes = endpoints[:, 0].astype(np.uint64)
        endpoint_codes *= np.uint64(l3_order)
        endpoint_codes += endpoints[:, 1]
        if target_order:
            _require(np.all(endpoints[:, 0] < endpoints[:, 1]), "L4 endpoints are not ordered")
            _require(int(endpoints.max()) < l3_order, "an L4 endpoint lies outside L3")
            _require(
                np.all(endpoint_codes[1:] > endpoint_codes[:-1]),
                "L4 endpoints are not in canonical order",
            )
            _require(int(labels.max()) + 1 == orbit_count, "orbit labels are not dense")
            _require(
                np.array_equal(labels[representatives], np.arange(orbit_count)),
                "orbit representatives do not bind labels",
            )
            _require(
                np.array_equal(np.bincount(labels), sizes),
                "orbit sizes disagree with labels",
            )
            minima = np.full(orbit_count, target_order, dtype=np.uint64)
            np.minimum.at(
                minima,
                labels,
                np.arange(target_order, dtype=np.uint64),
            )
            _require(
                np.array_equal(minima, representatives),
                "orbit representatives are not least carrier vertices",
            )
        lifted_actions: list[np.ndarray] = []
        for action in actions:
            _require(
                np.array_equal(np.sort(action), np.arange(l3_order)),
                "an exported L3 action is not a permutation",
            )
            mapped = action[endpoints]
            mapped.sort(axis=1)
            mapped_codes = mapped[:, 0].astype(np.uint64)
            mapped_codes *= np.uint64(l3_order)
            mapped_codes += mapped[:, 1]
            lifted = np.searchsorted(endpoint_codes, mapped_codes)
            _require(
                np.all(lifted < target_order)
                and np.array_equal(endpoint_codes[lifted], mapped_codes),
                "an exported L3 action does not preserve the L3 edge set",
            )
            _require(
                np.array_equal(labels[lifted], labels),
                "an exported generator crosses L4 orbit labels",
            )
            lifted = lifted.astype("<u4", copy=False)
            lifted.flags.writeable = False
            lifted_actions.append(lifted)
        reachable_labels = _canonical_labels_from_actions(
            lifted_actions,
            target_order=target_order,
        )
        _require(
            np.array_equal(reachable_labels, labels),
            "orbit labels do not equal exact generator reachability",
        )


def _orbit_artifact_matches_result(
    path: Path,
    artifact: dict[str, Any],
    result: dict[str, Any],
    *,
    side: str,
    run_nonce: str,
    config_sha256: str,
    source_sha256: str,
    manifest_content_sha256: str,
) -> bool:
    """Cross-bind one validated NPZ to every relevant side-result coordinate."""

    try:
        _validate_orbit_npz(path, artifact)
        metadata = artifact["metadata"]
        binding = result["binding"]
        root = result["root"]
        levels = result["levels_through_L3"]
        compact = result["compact_L4"]
        full = result["full_automorphism_action"]
        if (
            side not in {"left", "right"}
            or not isinstance(levels, list)
            or len(levels) != DEPTH
            or any(not isinstance(level, dict) for level in levels)
            or [level["depth"] for level in levels] != list(range(DEPTH))
            or (root["vertices"], root["edges"]) != (ROOT_ORDER, ROOT_EDGES)
            or (levels[0]["vertices"], levels[0]["edges"]) != (root["vertices"], root["edges"])
        ):
            return False
        for depth in range(1, DEPTH):
            if levels[depth]["vertices"] != levels[depth - 1]["edges"]:
                return False
        carrier_orders = (levels[0]["vertices"], *(level["edges"] for level in levels))
        if (
            carrier_orders[-1] != TARGET_ORDER
            or levels[-1]["vertices"] != carrier_orders[-2]
            or (compact["vertices"], compact["edges"]) != (TARGET_ORDER, TARGET_EDGES)
            or compact["vertices"] != carrier_orders[-1]
            or compact["preflight"]["vertices"] != compact["vertices"]
            or compact["preflight"]["edges"] != compact["edges"]
            or full["group_order"] != FULL_AUT_ORDER
            or full["target_depth"] != DEPTH
            or full["target_order"] != TARGET_ORDER
            or tuple(full["carrier_orders"]) != carrier_orders
            or tuple(full["preflight"]["carrier_orders"]) != carrier_orders
            or full["preflight"]["target_depth"] != DEPTH
            or full["preflight"]["target_order"] != TARGET_ORDER
            or full["point_orbits"] != full["direct_point_orbits"]
            or full["point_orbits_by_depth"][-1] != full["point_orbits"]
            or full["direct_point_orbits_by_depth"][-1] != full["direct_point_orbits"]
        ):
            return False
        return bool(
            metadata.get("side") == side
            and metadata.get("run_nonce") == run_nonce
            and metadata.get("config_sha256") == config_sha256
            and metadata.get("source_sha256") == source_sha256
            and metadata.get("manifest_content_sha256") == manifest_content_sha256
            and metadata.get("canonical_certificate_sha256")
            == binding["canonical_certificate_sha256"]
            and metadata.get("coordinate_mapping_sha256") == binding["coordinate_mapping_sha256"]
            and metadata.get("group_order") == full["group_order"]
            and metadata.get("target_depth") == full["target_depth"] == DEPTH
            and metadata.get("target_order")
            == full["target_order"]
            == compact["vertices"]
            == TARGET_ORDER
            and tuple(metadata.get("carrier_orders", ())) == carrier_orders
            and metadata.get("orbit_count") == full["point_orbits"] == full["direct_point_orbits"]
            and metadata.get("normalized_generators") == full["normalized_generators"]
            and metadata.get("coordinate_sha256") == full["coordinate_sha256"]
            and metadata.get("target_graph_sha256") == full["target_graph_sha256"]
            and metadata.get("l3_order") == levels[-1]["vertices"] == carrier_orders[-2]
        )
    except (IndexError, KeyError, OSError, TypeError, ValueError, Pair354BurnsideError):
        return False


def _binding_record(
    graph: Any,
    coordinates: list[dict[str, Any]],
    base_edges: tuple[tuple[int, int], ...],
    entry: dict[str, Any],
    *,
    side: str,
) -> dict[str, Any]:
    twisted = side == "right"
    generated_name = "generated_odd" if twisted else "generated_even"
    brec_name = "brec_right" if twisted else "brec_left"
    mapping_name = "generated_odd_to_brec_right" if twisted else "generated_even_to_brec_left"
    _require(
        coordinates == entry["coordinate_system"]["generated_vertex_coordinates"],
        "generated coordinate system differs from the pinned manifest",
    )
    _require(
        [list(edge) for edge in base_edges] == entry["coordinate_system"]["base_edges_by_index"],
        "generated base-edge order differs from the pinned manifest",
    )
    certificate = _canonical_certificate_sha256(graph)
    certificates = entry["canonical_certificate_sha256"]
    _require(
        certificate == certificates[generated_name] == certificates[brec_name],
        "generated mate is not canonically bound to its pinned BREC side",
    )
    mapping = entry["coordinate_bijections"][mapping_name]
    _validate_coordinate_mapping(mapping, order=graph.number_of_nodes())
    return {
        "generated_parity": "odd" if twisted else "even",
        "pinned_brec_side": side,
        "canonical_certificate_sha256": certificate,
        "coordinate_mapping_name": mapping_name,
        "coordinate_mapping_sha256": mapping["mapping_sha256"],
        "adjacency_verified_coordinate_mapping": True,
    }


def _burnside_limits(settings: dict[str, Any]) -> BurnsideLimits:
    return BurnsideLimits(
        max_group_order=int(settings["max_group_order"]),
        max_generators=int(settings["max_generators"]),
        max_tower_depth=DEPTH,
        max_target_order=int(settings["max_target_vertices"]),
        max_estimated_peak_payload_bytes=int(settings["max_burnside_payload_bytes"]),
        max_lifted_action_entries=int(settings["max_lifted_action_entries"]),
    )


def _evaluate_side(request: dict[str, Any], watchdog: RSSWatchdog) -> dict[str, Any]:
    started = time.perf_counter()
    settings = request["settings"]
    side = request["side"]
    _require(side in {"left", "right"}, "unknown pair side")
    _require(
        request["config_sha256"] == canonical_sha256(settings),
        "worker configuration digest is invalid",
    )
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(source["sha256"] == request["source_sha256"], "worker source digest changed")
    manifest_path = Path(request["manifest_path"])
    _require(
        file_sha256(manifest_path) == request["manifest_file_sha256"],
        "backbone manifest file changed before worker launch",
    )
    manifest, entry = _load_backbone_manifest(manifest_path)
    _require(
        manifest["content_sha256"] == request["manifest_content_sha256"],
        "backbone manifest content changed before worker launch",
    )

    watchdog.update("generate-standard-cfi-mate")
    base = decode_graph6(entry["base_graph6"])
    generated, coordinates, base_edges = standard_cfi_with_coordinates(
        base,
        twisted=side == "right",
    )
    binding = _binding_record(generated, coordinates, base_edges, entry, side=side)
    _require(
        (generated.number_of_nodes(), generated.number_of_edges()) == (ROOT_ORDER, ROOT_EDGES),
        "generated pair 354 root has unexpected size",
    )

    watchdog.update("compile-root-actions")
    full_generators, full_group_order = _full_automorphism_generators(generated)
    _require(full_group_order == FULL_AUT_ORDER, "pair 354 full automorphism order changed")
    basis_masks = cycle_basis_masks(base.number_of_nodes(), base_edges)
    _require(len(basis_masks) == CYCLE_BETA, "pair 354 cycle dimension changed")
    cycle_generators = tuple(
        root_cycle_permutation(coordinates, base_edges, mask) for mask in basis_masks
    )
    root = index_graph(generated.edges(), nodes=range(generated.number_of_nodes()))
    root_record = {
        "vertices": root.order,
        "edges": root.edge_count,
        "endpoints_sha256": _array_sha256(root.endpoints),
    }
    del generated, base
    gc.collect()
    watchdog.check()

    watchdog.update("build-through-L3")
    tower_limits = LineGraphLimits(
        max_vertices=int(settings["max_tower_vertices"]),
        max_edges=int(settings["max_tower_edges"]),
    )
    levels = iterated_line_graph(root, DEPTH - 1, limits=tower_limits)
    level_records = [level.stats.to_dict() for level in levels]
    compact_limits = LineGraphLimits(
        max_vertices=int(settings["max_target_vertices"]),
        max_edges=int(settings["max_target_edges"]),
    )
    compact_preflight = preflight_compact_line_graph(
        levels[-1].graph,
        limits=compact_limits,
    )
    _require(
        compact_preflight.estimated_peak_payload_bytes
        <= int(settings["max_compact_build_payload_bytes"]),
        "compact L4 construction exceeds its payload cap",
    )
    watchdog.update("build-compact-L4")
    target = line_graph_once_compact(
        levels[-1].graph,
        limits=compact_limits,
        max_estimated_peak_payload_bytes=int(settings["max_compact_build_payload_bytes"]),
    )
    watchdog.check()

    core_limits = _burnside_limits(settings)
    mode = settings["mode"]
    orbit_artifact: dict[str, Any] | None = None
    if mode == "preflight":
        watchdog.update("preflight-full-automorphism-action")
        full_result: dict[str, Any] = {
            "group_order": full_group_order,
            "input_generators": len(full_generators),
            "preflight": preflight_line_action_burnside(
                full_generators,
                levels,
                target_graph=target,
                expected_group_order=full_group_order,
                limits=core_limits,
            ).to_dict(),
        }
        watchdog.update("preflight-cycle-action")
        cycle_result: dict[str, Any] = {
            "group_order": CYCLE_ORDER,
            "input_generators": len(cycle_generators),
            "preflight": preflight_line_action_burnside(
                cycle_generators,
                levels,
                target_graph=target,
                expected_group_order=CYCLE_ORDER,
                limits=core_limits,
            ).to_dict(),
        }
        status = "preflight"
    elif mode == "execute":
        watchdog.update("execute-full-automorphism-burnside")
        full = line_action_burnside_moments(
            full_generators,
            levels,
            target_graph=target,
            expected_group_order=full_group_order,
            limits=core_limits,
        )
        full_result = full.to_dict()
        watchdog.check()
        watchdog.update("execute-cycle-burnside-control")
        cycle = line_action_burnside_moments(
            cycle_generators,
            levels,
            target_graph=target,
            expected_group_order=CYCLE_ORDER,
            limits=core_limits,
        )
        _require(
            cycle.point_orbits == CYCLE_TARGET_POINT_ORBITS,
            "cycle-A L4 point-orbit control changed",
        )
        _require(
            cycle.pair_orbits == CYCLE_TARGET_PAIR_ORBITS,
            "cycle-A L4 ordered-pair-orbit control changed",
        )
        cycle_result = cycle.to_dict()
        watchdog.update("export-full-automorphism-point-orbits")
        point_orbits = line_action_point_orbits(
            full_generators,
            levels,
            target_graph=target,
            expected_group_order=full_group_order,
            action_depths=(DEPTH - 1,),
            limits=core_limits,
        )
        _require(
            point_orbits.orbit_count == full.point_orbits,
            "exported point orbits disagree with full-group Burnside",
        )
        _require(
            point_orbits.coordinate_sha256 == full.coordinate_sha256,
            "exported point-orbit coordinates disagree with Burnside",
        )
        _require(
            point_orbits.target_graph_sha256 == full.target_graph_sha256,
            "exported point-orbit target digest disagrees with Burnside",
        )
        _require(
            len(point_orbits.generator_actions) == 1
            and point_orbits.generator_actions[0].depth == DEPTH - 1,
            "L3 generator action export is incomplete",
        )
        action_record = point_orbits.generator_actions[0]
        l4_endpoints = np.asarray(levels[-1].graph.endpoints, dtype="<u4")
        _require(
            l4_endpoints.shape == (point_orbits.target_order, 2),
            "L3 endpoints do not coordinate the L4 carrier",
        )
        orbit_metadata = {
            "schema": ORBIT_NPZ_SCHEMA,
            "side": side,
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "manifest_content_sha256": request["manifest_content_sha256"],
            "canonical_certificate_sha256": binding["canonical_certificate_sha256"],
            "coordinate_mapping_sha256": binding["coordinate_mapping_sha256"],
            "group_order": full.group_order,
            "target_depth": point_orbits.target_depth,
            "target_order": point_orbits.target_order,
            "carrier_orders": list(full.carrier_orders),
            "orbit_count": point_orbits.orbit_count,
            "normalized_generators": point_orbits.normalized_generators,
            "coordinate_sha256": point_orbits.coordinate_sha256,
            "target_graph_sha256": point_orbits.target_graph_sha256,
            "partition_sha256": point_orbits.partition_sha256,
            "l3_order": action_record.carrier_order,
            "l3_generator_action_sha256": action_record.action_sha256,
            "l3_generator_actions_array_sha256": _array_sha256(action_record.actions),
            "l4_vertex_endpoints_sha256": _array_sha256(l4_endpoints),
            "coordinate_contract": (
                "L4 vertex i is L3 edge l4_vertex_endpoints_in_L3[i]; each exported "
                "L3 generator action lifts canonically by mapping and sorting that pair"
            ),
        }
        orbit_artifact = _write_orbit_npz(
            Path(request["orbit_output_path"]),
            metadata=orbit_metadata,
            labels=point_orbits.labels,
            representatives=point_orbits.representatives,
            sizes=point_orbits.sizes,
            l4_vertex_endpoints=l4_endpoints,
            l3_generator_actions=action_record.actions,
        )
        _validate_orbit_npz(Path(request["orbit_output_path"]), orbit_artifact)
        watchdog.check()
        status = "ok"
    else:
        raise Pair354BurnsideError("unknown worker mode")

    watchdog.update("finalize-side-record")
    watchdog.check()
    return {
        "status": status,
        "side": side,
        "binding": binding,
        "root": root_record,
        "levels_through_L3": level_records,
        "compact_L4": {
            "vertices": target.order,
            "edges": target.edge_count,
            "payload_bytes": target.payload_bytes,
            "preflight": {
                "vertices": compact_preflight.vertices,
                "edges": compact_preflight.edges,
                "index_bytes": compact_preflight.index_bytes,
                "retained_bytes": compact_preflight.retained_bytes,
                "estimated_peak_payload_bytes": (compact_preflight.estimated_peak_payload_bytes),
            },
        },
        "full_automorphism_action": full_result,
        "full_automorphism_orbit_artifact": orbit_artifact,
        "cycle_A_action": cycle_result,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_rss_bytes": _peak_rss_bytes(),
        "runtime": runtime_metadata(),
    }


def _worker_entry(request: dict[str, Any], output_path: str) -> None:
    destination = Path(output_path)
    try:
        watchdog = RSSWatchdog(
            cap_bytes=int(request["settings"]["max_rss_bytes"]),
            emergency_path=destination,
            config_sha256=request["config_sha256"],
            source_sha256=request["source_sha256"],
            run_nonce=request["run_nonce"],
            side=request["side"],
        )
        with watchdog:
            result = _evaluate_side(request, watchdog)
        record = {
            "schema": SIDE_SCHEMA,
            "status": result["status"],
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "manifest_file_sha256": request["manifest_file_sha256"],
            "manifest_content_sha256": request["manifest_content_sha256"],
            "result": result,
        }
    except Exception as exc:
        record = {
            "schema": SIDE_SCHEMA,
            "status": "error",
            "side": request.get("side"),
            "run_nonce": request.get("run_nonce"),
            "config_sha256": request.get("config_sha256"),
            "source_sha256": request.get("source_sha256"),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "peak_rss_bytes": _peak_rss_bytes(),
            "runtime": runtime_metadata(),
        }
    atomic_write_json(destination, record)


def _valid_side_record(document: dict[str, Any], request: dict[str, Any]) -> bool:
    expected_status = "ok" if request["settings"]["mode"] == "execute" else "preflight"
    bound = bool(
        document.get("schema") == SIDE_SCHEMA
        and document.get("content_sha256") == content_sha256(document)
        and document.get("side") == request["side"]
        and document.get("run_nonce") == request["run_nonce"]
        and document.get("config_sha256") == request["config_sha256"]
        and document.get("source_sha256") == request["source_sha256"]
    )
    status = document.get("status")
    if not bound:
        return False
    if status != expected_status:
        return status in {"error", "rss_watchdog_terminated"}
    if (
        document.get("manifest_file_sha256") != request["manifest_file_sha256"]
        or document.get("manifest_content_sha256") != request["manifest_content_sha256"]
    ):
        return False
    result = document.get("result")
    if (
        not isinstance(result, dict)
        or result.get("status") != expected_status
        or result.get("side") != request["side"]
    ):
        return False
    if expected_status != "ok":
        return result.get("full_automorphism_orbit_artifact") is None
    artifact = document.get("result", {}).get("full_automorphism_orbit_artifact")
    if not isinstance(artifact, dict):
        return False
    return _orbit_artifact_matches_result(
        Path(request["orbit_output_path"]),
        artifact,
        result,
        side=request["side"],
        run_nonce=request["run_nonce"],
        config_sha256=request["config_sha256"],
        source_sha256=request["source_sha256"],
        manifest_content_sha256=request["manifest_content_sha256"],
    )


def _run_fresh_side(
    request: dict[str, Any],
    *,
    worker_path: Path,
    max_child_seconds: int,
) -> dict[str, Any]:
    context = mp.get_context("spawn")
    process = context.Process(
        target=_worker_entry,
        args=(request, str(worker_path)),
        name=f"pair354-burnside-{request['side']}",
    )
    process.start()
    deadline = time.monotonic() + max_child_seconds
    while process.is_alive() and time.monotonic() < deadline:
        process.join(timeout=0.5)
    if process.is_alive():
        process.terminate()
        process.join(timeout=10)
        return {
            "schema": SIDE_SCHEMA,
            "status": "timeout",
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "error": f"fresh side worker exceeded {max_child_seconds:,} seconds",
        }
    if not worker_path.is_file():
        return {
            "schema": SIDE_SCHEMA,
            "status": "worker_exit",
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "error": f"worker exited {process.exitcode} without an artifact",
        }
    try:
        document = json.loads(worker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "schema": SIDE_SCHEMA,
            "status": "invalid_worker_artifact",
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "error": f"{type(exc).__name__}: {exc}",
        }
    if not _valid_side_record(document, request):
        return {
            "schema": SIDE_SCHEMA,
            "status": "invalid_worker_artifact",
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "error": "worker artifact failed its source/config/content binding",
        }
    return document


def _promote_orbit_npz(
    worker_path: Path,
    artifact: dict[str, Any],
    *,
    artifact_dir: Path,
) -> dict[str, Any]:
    expected = str(artifact["file_sha256"])
    _require(file_sha256(worker_path) == expected, "worker orbit NPZ changed before promotion")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    destination = artifact_dir / f"{expected}.npz"
    if destination.is_file():
        _require(file_sha256(destination) == expected, "content-addressed NPZ is corrupted")
        worker_path.unlink()
    else:
        worker_path.replace(destination)
    return {
        "path": str(destination.resolve()),
        "file_sha256": expected,
        "bytes": destination.stat().st_size,
    }


def _controls_pass(controls: dict[str, Any]) -> bool:
    return controls.get("complete") is True and all(
        value is True for key, value in controls.items() if key != "L4_sizes"
    )


def _cached_result_valid(
    document: dict[str, Any],
    *,
    settings: dict[str, Any],
    config_sha256: str,
    source: dict[str, Any],
    manifest_file_sha256: str,
    manifest_content_sha256: str,
    manifest_entry: dict[str, Any],
) -> bool:
    """Fail-closed validation for a terminal cached pair result."""

    try:
        mode = str(settings["mode"])
        expected_status = "ok" if mode == "execute" else "preflight"
        if (
            document.get("schema") != SCHEMA
            or document.get("content_sha256") != content_sha256(document)
            or document.get("status") != expected_status
            or document.get("dataset_sha256") != BREC_ARTIFACT_SHA256
            or document.get("settings") != settings
            or canonical_sha256(document["settings"]) != config_sha256
            or document.get("config_sha256") != config_sha256
            or document.get("source") != source
            or source.get("sha256") != canonical_sha256(source["files"])
            or document.get("source_sha256") != source["sha256"]
            or document.get("manifest_file_sha256") != manifest_file_sha256
            or document.get("manifest_content_sha256") != manifest_content_sha256
        ):
            return False
        sides = document.get("sides")
        if not isinstance(sides, dict) or set(sides) != {"left", "right"}:
            return False
        expected_side_status = "ok" if mode == "execute" else "preflight"
        for side, side_document in sides.items():
            if (
                not isinstance(side_document, dict)
                or side_document.get("schema") != SIDE_SCHEMA
                or side_document.get("content_sha256") != content_sha256(side_document)
                or side_document.get("status") != expected_side_status
                or side_document.get("side") != side
                or side_document.get("config_sha256") != config_sha256
                or side_document.get("source_sha256") != source["sha256"]
                or side_document.get("manifest_file_sha256") != manifest_file_sha256
                or side_document.get("manifest_content_sha256") != manifest_content_sha256
            ):
                return False
            result = side_document.get("result")
            if (
                not isinstance(result, dict)
                or result.get("status") != expected_side_status
                or result.get("side") != side
            ):
                return False
            binding = result.get("binding")
            certificate_name = "brec_left" if side == "left" else "brec_right"
            mapping_name = (
                "generated_even_to_brec_left" if side == "left" else "generated_odd_to_brec_right"
            )
            if (
                not isinstance(binding, dict)
                or binding.get("pinned_brec_side") != side
                or binding.get("generated_parity") != ("even" if side == "left" else "odd")
                or binding.get("adjacency_verified_coordinate_mapping") is not True
                or binding.get("canonical_certificate_sha256")
                != manifest_entry["canonical_certificate_sha256"][certificate_name]
                or binding.get("coordinate_mapping_name") != mapping_name
                or binding.get("coordinate_mapping_sha256")
                != manifest_entry["coordinate_bijections"][mapping_name]["mapping_sha256"]
            ):
                return False
            if mode != "execute" and result.get("full_automorphism_orbit_artifact") is not None:
                return False

        recomputed_controls = _combined_controls(sides, mode=mode)
        if document.get("controls") != recomputed_controls or not _controls_pass(
            recomputed_controls
        ):
            return False

        promoted = document.get("orbit_artifacts")
        if mode != "execute":
            return promoted == {}
        if not isinstance(promoted, dict) or set(promoted) != {"left", "right"}:
            return False
        for side in ("left", "right"):
            location = promoted[side]
            side_artifact = sides[side]["result"].get("full_automorphism_orbit_artifact")
            if not isinstance(location, dict) or not isinstance(side_artifact, dict):
                return False
            if location.get("file_sha256") != side_artifact.get("file_sha256") or location.get(
                "bytes"
            ) != side_artifact.get("bytes"):
                return False
            if not _orbit_artifact_matches_result(
                Path(str(location.get("path", ""))),
                side_artifact,
                sides[side]["result"],
                side=side,
                run_nonce=sides[side]["run_nonce"],
                config_sha256=config_sha256,
                source_sha256=source["sha256"],
                manifest_content_sha256=manifest_content_sha256,
            ):
                return False
        return True
    except (KeyError, OSError, TypeError, ValueError, Pair354BurnsideError):
        return False


def _combined_controls(side_documents: dict[str, dict[str, Any]], *, mode: str) -> dict[str, Any]:
    expected_status = "ok" if mode == "execute" else "preflight"
    if set(side_documents) != {"left", "right"} or any(
        document.get("status") != expected_status for document in side_documents.values()
    ):
        return {"complete": False}
    sides = {side: document["result"] for side, document in side_documents.items()}
    target_sizes = {
        side: (record["compact_L4"]["vertices"], record["compact_L4"]["edges"])
        for side, record in sides.items()
    }
    controls: dict[str, Any] = {
        "complete": True,
        "same_L4_size": target_sizes["left"] == target_sizes["right"],
        "expected_L4_size_both_sides": all(
            value == (TARGET_ORDER, TARGET_EDGES) for value in target_sizes.values()
        ),
        "expected_root_size_both_sides": all(
            (record["root"]["vertices"], record["root"]["edges"]) == (ROOT_ORDER, ROOT_EDGES)
            for record in sides.values()
        ),
        "L4_sizes": {side: list(value) for side, value in target_sizes.items()},
        "full_automorphism_group_order_both_sides": all(
            record["full_automorphism_action"]["group_order"] == FULL_AUT_ORDER
            for record in sides.values()
        ),
        "cycle_group_order_both_sides": all(
            record["cycle_A_action"]["group_order"] == CYCLE_ORDER for record in sides.values()
        ),
    }
    if mode == "execute":
        controls.update(
            {
                "full_target_point_orbits_directly_checked_both_sides": all(
                    record["full_automorphism_action"]["point_orbits"]
                    == record["full_automorphism_action"]["direct_point_orbits"]
                    for record in sides.values()
                ),
                "full_point_partition_exported_both_sides": all(
                    record["full_automorphism_orbit_artifact"]["metadata"]["orbit_count"]
                    == record["full_automorphism_action"]["point_orbits"]
                    for record in sides.values()
                ),
                "cycle_target_point_orbits_both_sides": all(
                    record["cycle_A_action"]["point_orbits"] == CYCLE_TARGET_POINT_ORBITS
                    for record in sides.values()
                ),
                "cycle_target_pair_orbits_both_sides": all(
                    record["cycle_A_action"]["pair_orbits"] == CYCLE_TARGET_PAIR_ORBITS
                    for record in sides.values()
                ),
            }
        )
    return controls


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--max-rss-mb", type=int, default=DEFAULT_RSS_CAP_BYTES // 1024**2)
    parser.add_argument("--max-burnside-payload-mb", type=int, default=256)
    parser.add_argument("--max-compact-build-payload-mb", type=int, default=256)
    parser.add_argument("--max-group-order", type=int, default=20_000)
    parser.add_argument("--max-generators", type=int, default=128)
    parser.add_argument("--max-tower-vertices", type=int, default=500_000)
    parser.add_argument("--max-tower-edges", type=int, default=2_000_000)
    parser.add_argument("--max-target-vertices", type=int, default=500_000)
    parser.add_argument("--max-target-edges", type=int, default=20_000_000)
    parser.add_argument("--max-lifted-action-entries", type=int, default=2_000_000_000)
    parser.add_argument("--max-child-seconds", type=int, default=14_400)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    positive_values = (
        args.max_rss_mb,
        args.max_burnside_payload_mb,
        args.max_compact_build_payload_mb,
        args.max_group_order,
        args.max_generators,
        args.max_tower_vertices,
        args.max_tower_edges,
        args.max_target_vertices,
        args.max_target_edges,
        args.max_lifted_action_entries,
        args.max_child_seconds,
    )
    if any(value < 1 for value in positive_values):
        parser.error("all resource caps must be positive")
    if args.max_rss_mb * 1024**2 >= ABSOLUTE_RSS_CAP_BYTES:
        parser.error("--max-rss-mb must stay strictly below 700 MiB")
    if args.max_group_order < FULL_AUT_ORDER:
        parser.error(f"--max-group-order must admit the known order {FULL_AUT_ORDER:,}")
    if args.max_target_vertices < TARGET_ORDER:
        parser.error("--max-target-vertices must admit the known L4 carrier")

    manifest, manifest_entry = _load_backbone_manifest(args.manifest)
    manifest_file_digest = file_sha256(args.manifest)
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    settings = {
        "pair_index": PAIR_INDEX,
        "depth": DEPTH,
        "mode": "execute" if args.execute else "preflight",
        "root_source": "fresh standard CFI mates bound through pinned backbone manifest",
        "parent_loads_brec_object_array": False,
        "fresh_process_per_side": True,
        "max_rss_bytes": args.max_rss_mb * 1024**2,
        "max_burnside_payload_bytes": args.max_burnside_payload_mb * 1024**2,
        "max_compact_build_payload_bytes": (args.max_compact_build_payload_mb * 1024**2),
        "max_group_order": args.max_group_order,
        "max_generators": args.max_generators,
        "max_tower_vertices": args.max_tower_vertices,
        "max_tower_edges": args.max_tower_edges,
        "max_target_vertices": args.max_target_vertices,
        "max_target_edges": args.max_target_edges,
        "max_lifted_action_entries": args.max_lifted_action_entries,
        "max_child_seconds": args.max_child_seconds,
    }
    config_sha256 = canonical_sha256(settings)
    destination = args.output_dir / settings["mode"] / f"pair_{PAIR_INDEX:06d}.json"
    if destination.is_file() and not args.rerun:
        try:
            cached = json.loads(destination.read_text(encoding="utf-8"))
            if _cached_result_valid(
                cached,
                settings=settings,
                config_sha256=config_sha256,
                source=source,
                manifest_file_sha256=manifest_file_digest,
                manifest_content_sha256=manifest["content_sha256"],
                manifest_entry=manifest_entry,
            ):
                print(json.dumps({"status": "cached", "path": str(destination)}, sort_keys=True))
                return
        except (OSError, ValueError):
            pass

    worker_dir = args.output_dir / ".workers" / config_sha256
    side_documents: dict[str, dict[str, Any]] = {}
    orbit_artifacts: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        run_nonce = uuid.uuid4().hex
        orbit_worker_path = worker_dir / f"{side}-{run_nonce}.orbits.npz"
        request = {
            "side": side,
            "run_nonce": run_nonce,
            "settings": settings,
            "config_sha256": config_sha256,
            "source_sha256": source["sha256"],
            "manifest_path": str(args.manifest.resolve()),
            "manifest_file_sha256": manifest_file_digest,
            "manifest_content_sha256": manifest["content_sha256"],
            "orbit_output_path": str(orbit_worker_path.resolve()),
        }
        side_documents[side] = _run_fresh_side(
            request,
            worker_path=worker_dir / f"{side}.json",
            max_child_seconds=args.max_child_seconds,
        )
        if side_documents[side].get("status") == "ok":
            artifact = side_documents[side]["result"]["full_automorphism_orbit_artifact"]
            orbit_artifacts[side] = _promote_orbit_npz(
                orbit_worker_path,
                artifact,
                artifact_dir=args.output_dir / "artifacts",
            )

    controls = _combined_controls(side_documents, mode=settings["mode"])
    succeeded = controls.get("complete") and all(value is not False for value in controls.values())
    status = ("ok" if args.execute else "preflight") if succeeded else "error"
    atomic_write_json(
        destination,
        {
            "schema": SCHEMA,
            "status": status,
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "manifest_path": str(args.manifest),
            "manifest_file_sha256": manifest_file_digest,
            "manifest_content_sha256": manifest["content_sha256"],
            "manifest_source_sha256": manifest["source_sha256"],
            "source": source,
            "source_sha256": source["sha256"],
            "settings": settings,
            "config_sha256": config_sha256,
            "sides": side_documents,
            "orbit_artifacts": orbit_artifacts,
            "controls": controls,
            "exactness": {
                "claim": (
                    "exact Burnside tuple-orbit metadata for induced full-Aut and "
                    "cycle-A actions on L4"
                ),
                "root_binding": (
                    "fresh standard CFI mates have the pinned canonical certificates "
                    "and adjacency-verified coordinate bijections to BREC pair 354"
                ),
                "parent_dataset_access": "the BREC NumPy object array is never loaded",
                "line_carrier": "endpoint-native through L3; exact compact upper-CSR L4",
                "pair_orbits": "Burnside fix^2; exact ordered-pair orbit count",
                "triple_orbits": (
                    "Burnside fix^3; not sum of Fourier multiplicity cubes and not "
                    "matrix-product work"
                ),
                "cross_orbits": (
                    "exact mixed-carrier invariant-space dimensions; not product work"
                ),
                "wl_claim": "none: no refinement or graph-separation decision is performed",
                "hashes": "provenance and content binding only; never equality decisions",
            },
            "runtime": runtime_metadata(),
        },
    )
    print(json.dumps({"status": status, "path": str(destination)}, sort_keys=True))
    if status == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
