#!/usr/bin/env python3
"""Exact native backend and synthetic benchmark for second-round screens.

The scalar implementation in :mod:`ilg_tower.line_pair_second_round` remains
the collision-free oracle.  This module compiles a private C++20 shared
library, validates its public token ABI, and exposes shape-checked preflight
and evaluation wrappers for either the first public channel or all three
fused channels.  Every run also returns the complete ``p=524287`` histogram;
all active channels retain moments ``1,2,3,4``.

The pair-shaped benchmark uses an explicit 19,926-vertex, 400,110-edge
disjoint union of cliques with a genuine 1,061-block automorphism-orbit
partition.  It never reads BREC or a BREC-derived artifact.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ilg_tower.graphs import IndexedGraph, index_graph
from ilg_tower.line_pair_round import LinePointOrbits, line_point_orbits_from_automorphisms
from ilg_tower.line_pair_second_round import (
    public_signature_token,
    second_signature_fingerprint,
    sparse_second_round_moments,
    sparse_second_round_signature,
)

MODULI = (524_287, 131_071, 65_521)
MODULUS = MODULI[0]
MOMENT_ORDERS = (1, 2, 3, 4)
TOKEN_MAP_VERSION = 1
THIRD_SCREEN_TOKEN_DOMAIN = 4
JOINT_HISTOGRAM_SKETCH_LANES = 3
SOURCE = Path(__file__).with_name("line_pair_second_moment_native.cpp")
HEADER = Path(__file__).with_name("line_pair_second_moment_native_api.hpp")
NATIVE_BUILD_SCHEMA = "ilg-line-pair-second-moment-native-build-v2"
NATIVE_CONFIG_SCHEMA = "ilg-line-pair-second-moment-native-config-v2"
NATIVE_PLAN_SCHEMA = "ilg-line-pair-second-moment-native-plan-v2"
NATIVE_COMPILE_FLAGS = (
    "-std=c++20",
    "-O3",
    "-DNDEBUG",
    "-fPIC",
    "-shared",
    "-pthread",
)
PAIR_SHAPED_ROOT_VERTICES = 19_926
PAIR_SHAPED_LINE_VERTICES = 400_110
PAIR_SHAPED_POINT_ORBITS = 1_061
_VOID = ctypes.c_void_p


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return _sha256_bytes(payload.encode("ascii"))


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _validate_digest(name: str, value: object) -> None:
    try:
        if not isinstance(value, str) or len(value) != 64 or len(bytes.fromhex(value)) != 32:
            raise ValueError
    except ValueError as error:
        raise ValueError(f"{name} must be a SHA-256 digest") from error


class NativeSecondMomentError(RuntimeError):
    """A native build, input, arithmetic, or resource invariant failed."""


@dataclass(frozen=True, slots=True)
class NativeBuildReceipt:
    schema: str
    source_name: str
    source_bytes: int
    source_sha256: str
    header_name: str
    header_bytes: int
    header_sha256: str
    verified_source_sha256: str
    verified_header_sha256: str
    compiler_requested: str
    compiler_path: str
    compiler_sha256: str
    compiler_version: str
    flags: tuple[str, ...]
    binary_bytes: int
    binary_sha256: str
    binding_sha256: str

    def __post_init__(self) -> None:
        if self.schema != NATIVE_BUILD_SCHEMA:
            raise ValueError("native build schema changed")
        for name in (
            "source_sha256",
            "header_sha256",
            "verified_source_sha256",
            "verified_header_sha256",
            "compiler_sha256",
            "binary_sha256",
            "binding_sha256",
        ):
            _validate_digest(name, getattr(self, name))
        if (
            self.source_sha256 != self.verified_source_sha256
            or self.header_sha256 != self.verified_header_sha256
        ):
            raise ValueError("private native sources differ from captured bytes")
        if self.source_bytes < 1 or self.header_bytes < 1 or self.binary_bytes < 1:
            raise ValueError("native build files must be nonempty")
        if not Path(self.compiler_path).is_absolute() or not self.compiler_version:
            raise ValueError("compiler identity is incomplete")
        if self.binding_sha256 != _canonical_sha256(self._binding_record()):
            raise ValueError("native build binding digest is inconsistent")

    def _binding_record(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_name": self.source_name,
            "source_bytes": self.source_bytes,
            "source_sha256": self.source_sha256,
            "header_name": self.header_name,
            "header_bytes": self.header_bytes,
            "header_sha256": self.header_sha256,
            "verified_source_sha256": self.verified_source_sha256,
            "verified_header_sha256": self.verified_header_sha256,
            "compiler_requested": self.compiler_requested,
            "compiler_path": self.compiler_path,
            "compiler_sha256": self.compiler_sha256,
            "compiler_version": self.compiler_version,
            "flags": list(self.flags),
            "binary_bytes": self.binary_bytes,
            "binary_sha256": self.binary_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return self._binding_record() | {"binding_sha256": self.binding_sha256}


@dataclass(frozen=True, slots=True)
class NativeSecondMomentLimits:
    memory_bytes: int = 704 * 1024**2
    max_representative_row_states: int = 1_000_000_000
    max_nested_deviation_updates: int = 10_000_000_000
    max_radius_four_targets: int = 250_000_000
    max_rss_bytes: int = 896 * 1024**2
    workers: int = 4
    channels: int = 1

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.memory_bytes >= self.max_rss_bytes:
            raise ValueError("numeric memory budget must be below the live RSS cap")
        if self.workers > 64:
            raise ValueError("workers must not exceed 64")
        if self.channels not in (1, len(MODULI)):
            raise ValueError("channels must select the first or all fixed channels")


class _CNativePlan(ctypes.Structure):
    _fields_ = [
        ("ordered_pair_states", ctypes.c_uint64),
        ("representative_row_states", ctypes.c_uint64),
        ("representative_deviation_entries", ctypes.c_uint64),
        ("weighted_deviation_entries", ctypes.c_uint64),
        ("nested_deviation_updates", ctypes.c_uint64),
        ("weighted_nested_deviation_updates", ctypes.c_uint64),
        ("radius_four_target_evaluations", ctypes.c_uint64),
        ("weighted_radius_four_targets", ctypes.c_uint64),
        ("line_degree_classes", ctypes.c_uint32),
        ("max_deviation_support", ctypes.c_uint32),
        ("max_radius_four_ball", ctypes.c_uint32),
        ("input_payload_bytes", ctypes.c_uint64),
        ("shared_working_payload_bytes", ctypes.c_uint64),
        ("per_worker_payload_bytes", ctypes.c_uint64),
        ("estimated_peak_payload_bytes", ctypes.c_uint64),
        ("root_vertices", ctypes.c_uint32),
        ("line_vertices", ctypes.c_uint64),
        ("point_orbits", ctypes.c_uint32),
        ("endpoint_sha256", ctypes.c_uint8 * 32),
        ("orbit_sha256", ctypes.c_uint8 * 32),
        ("config_sha256", ctypes.c_uint8 * 32),
    ]


@dataclass(frozen=True, slots=True)
class NativeSecondMomentPlan:
    ordered_pair_states: int
    representative_row_states: int
    representative_deviation_entries: int
    weighted_deviation_entries: int
    nested_deviation_updates: int
    weighted_nested_deviation_updates: int
    radius_four_target_evaluations: int
    weighted_radius_four_targets: int
    line_degree_classes: int
    max_deviation_support: int
    max_radius_four_ball: int
    input_payload_bytes: int
    shared_working_payload_bytes: int
    per_worker_payload_bytes: int
    estimated_peak_payload_bytes: int
    root_vertices: int
    line_vertices: int
    point_orbits: int
    endpoint_sha256: str
    orbit_sha256: str
    config_sha256: str

    @classmethod
    def from_ctypes(
        cls,
        value: _CNativePlan,
        *,
        problem: NativeInput,
        config_sha256: str,
    ) -> NativeSecondMomentPlan:
        numeric_names = tuple(name for name, _ in value._fields_[:15])
        native_endpoint_sha256 = bytes(value.endpoint_sha256).hex()
        native_orbit_sha256 = bytes(value.orbit_sha256).hex()
        native_config_sha256 = bytes(value.config_sha256).hex()
        if (
            int(value.root_vertices) != problem.root_vertices
            or int(value.line_vertices) != problem.line_vertices
            or int(value.point_orbits) != problem.point_orbits
            or native_endpoint_sha256 != problem.endpoint_sha256
            or native_orbit_sha256 != problem.orbit_sha256
            or native_config_sha256 != config_sha256
        ):
            raise NativeSecondMomentError("native preflight returned a changed input binding")
        return cls(
            **{name: int(getattr(value, name)) for name in numeric_names},
            root_vertices=problem.root_vertices,
            line_vertices=problem.line_vertices,
            point_orbits=problem.point_orbits,
            endpoint_sha256=problem.endpoint_sha256,
            orbit_sha256=problem.orbit_sha256,
            config_sha256=config_sha256,
        )

    def __post_init__(self) -> None:
        for name in ("endpoint_sha256", "orbit_sha256", "config_sha256"):
            _validate_digest(name, getattr(self, name))
        if self.ordered_pair_states != self.line_vertices**2:
            raise ValueError("native plan carrier order is inconsistent")
        if self.representative_row_states != self.line_vertices * self.point_orbits:
            raise ValueError("native plan representative row count is inconsistent")

    @property
    def digest(self) -> str:
        return _canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {"schema": NATIVE_PLAN_SCHEMA, **asdict(self)}


@dataclass(frozen=True, slots=True)
class NativeSecondMomentResult:
    moments: tuple[int, ...]
    representative_ids: tuple[int, ...]
    representative_moments: tuple[tuple[int, ...], ...]
    first_channel_histogram: np.ndarray
    moduli: tuple[int, ...]
    plan: NativeSecondMomentPlan
    nested_deviation_updates: int
    evaluated_representatives: int
    first_color_palette: int
    evaluated_target_replacements: int
    elapsed_seconds: float
    peak_rss_bytes: int
    native_build_sha256: str
    config_sha256: str

    def __post_init__(self) -> None:
        _validate_digest("native_build_sha256", self.native_build_sha256)
        _validate_digest("config_sha256", self.config_sha256)
        if self.config_sha256 != self.plan.config_sha256:
            raise ValueError("native result and plan configurations differ")
        if self.evaluated_representatives != self.plan.point_orbits:
            raise ValueError("native result is not terminally complete")
        if self.nested_deviation_updates != self.plan.nested_deviation_updates:
            raise ValueError("native result update count differs from its plan")
        if self.moduli not in (MODULI[:1], MODULI):
            raise ValueError("native result moduli are not a fixed public prefix")
        if len(self.moments) != len(self.moduli) * len(MOMENT_ORDERS):
            raise ValueError("native result moment count changed")
        for channel, modulus in enumerate(self.moduli):
            row = self.moments[channel * len(MOMENT_ORDERS) : (channel + 1) * len(MOMENT_ORDERS)]
            if any(not 0 <= value < modulus for value in row):
                raise ValueError("native result contains an unreduced residue")
        if len(self.representative_ids) != self.plan.point_orbits:
            raise ValueError("native representative identifier count is incomplete")
        if len(set(self.representative_ids)) != self.plan.point_orbits:
            raise ValueError("native representative identifiers are not unique")
        if any(not 0 <= value < self.plan.line_vertices for value in self.representative_ids):
            raise ValueError("native representative identifier lies outside the carrier")
        if len(self.representative_moments) != self.plan.point_orbits:
            raise ValueError("native representative moment rows are incomplete")
        row_width = len(self.moduli) * len(MOMENT_ORDERS)
        for row in self.representative_moments:
            if len(row) != row_width:
                raise ValueError("native representative moment row is malformed")
            for channel, modulus in enumerate(self.moduli):
                values = row[channel * len(MOMENT_ORDERS) : (channel + 1) * len(MOMENT_ORDERS)]
                if any(not 0 <= value < modulus for value in values):
                    raise ValueError("native representative moment row is unreduced")
        if (
            not isinstance(self.first_channel_histogram, np.ndarray)
            or self.first_channel_histogram.dtype != np.dtype("<u8")
            or self.first_channel_histogram.shape != (MODULUS,)
            or not self.first_channel_histogram.flags.c_contiguous
            or self.first_channel_histogram.flags.writeable
            or sum(int(value) for value in self.first_channel_histogram)
            != self.plan.ordered_pair_states
        ):
            raise ValueError("native first-channel histogram is malformed")
        if (
            type(self.evaluated_target_replacements) is not int
            or not 0
            <= self.evaluated_target_replacements
            <= self.plan.radius_four_target_evaluations
        ):
            raise ValueError("native target replacement count is invalid")
        if (
            type(self.elapsed_seconds) not in (int, float)
            or isinstance(self.elapsed_seconds, bool)
            or not math.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds < 0
        ):
            raise ValueError("native elapsed time must be finite and nonnegative")
        if type(self.peak_rss_bytes) is not int or self.peak_rss_bytes < 0:
            raise ValueError("native peak RSS must be a nonnegative integer")

    @property
    def representative_evidence_sha256(self) -> str:
        return representative_moment_evidence_sha256(
            self.representative_ids,
            self.representative_moments,
        )

    @property
    def first_channel_histogram_sha256(self) -> str:
        return first_channel_histogram_sha256(
            self.first_channel_histogram,
            line_vertices=self.plan.line_vertices,
            endpoint_sha256=self.plan.endpoint_sha256,
            orbit_sha256=self.plan.orbit_sha256,
            config_sha256=self.config_sha256,
        )

    @property
    def digest(self) -> str:
        record = {
            "schema": "ilg-pair-second-public-moments-v4",
            "line_vertices": self.plan.line_vertices,
            "moduli": list(self.moduli),
            "moment_orders": list(MOMENT_ORDERS),
            "token_map_version": TOKEN_MAP_VERSION,
            "config_sha256": self.config_sha256,
            "moments": list(self.moments),
            "evaluated_representatives": self.evaluated_representatives,
            "representative_evidence_sha256": self.representative_evidence_sha256,
            "first_channel_histogram_sha256": self.first_channel_histogram_sha256,
        }
        return _canonical_sha256(record)

    def distinguished_from(self, other: NativeSecondMomentResult) -> bool:
        if not isinstance(other, NativeSecondMomentResult):
            raise TypeError("native moment results can only compare with each other")
        if self.plan.line_vertices != other.plan.line_vertices:
            return True
        descriptor = (
            self.moduli,
            MOMENT_ORDERS,
            TOKEN_MAP_VERSION,
            self.config_sha256,
        )
        other_descriptor = (
            other.moduli,
            MOMENT_ORDERS,
            TOKEN_MAP_VERSION,
            other.config_sha256,
        )
        if descriptor != other_descriptor:
            raise ValueError("native moment results have incomparable configurations")
        return self.moments != other.moments or not np.array_equal(
            self.first_channel_histogram,
            other.first_channel_histogram,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "moduli": list(self.moduli),
            "moment_orders": list(MOMENT_ORDERS),
            "token_map_version": TOKEN_MAP_VERSION,
            "config_sha256": self.config_sha256,
            "line_vertices": self.plan.line_vertices,
            "moments": list(self.moments),
            "moment_sha256": self.digest,
            "representative_evidence_sha256": self.representative_evidence_sha256,
            "representative_count": len(self.representative_ids),
            "first_channel_histogram_sha256": self.first_channel_histogram_sha256,
            "first_channel_histogram_bins": len(self.first_channel_histogram),
            "first_channel_histogram_total": int(self.first_channel_histogram.sum()),
            "nested_deviation_updates": self.nested_deviation_updates,
            "evaluated_representatives": self.evaluated_representatives,
            "first_color_palette": self.first_color_palette,
            "evaluated_target_replacements": self.evaluated_target_replacements,
            "elapsed_seconds": self.elapsed_seconds,
            "peak_rss_bytes": self.peak_rss_bytes,
            "native_build_sha256": self.native_build_sha256,
            "plan": self.plan.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class NativeContractedThirdResult:
    """A verified v2 result plus exact third-screen orbit-block evidence."""

    second_round: NativeSecondMomentResult
    orbit_blocks: np.ndarray
    joint_histogram_sketch: tuple[int, ...]

    def __post_init__(self) -> None:
        blocks = self.orbit_blocks
        orbit_count = self.second_round.plan.point_orbits
        expected_shape = (orbit_count, orbit_count, len(MODULI), len(MOMENT_ORDERS))
        if (
            not isinstance(blocks, np.ndarray)
            or blocks.dtype != np.dtype("<u4")
            or blocks.shape != expected_shape
            or not blocks.flags.c_contiguous
            or blocks.flags.writeable
        ):
            raise ValueError("native third-screen orbit blocks are malformed")
        for channel, modulus in enumerate(MODULI):
            if np.any(blocks[:, :, channel, :] >= modulus):
                raise ValueError("native third-screen orbit block is unreduced")
        if (
            len(self.joint_histogram_sketch) != JOINT_HISTOGRAM_SKETCH_LANES
            or any(not 0 <= value < 2**64 for value in self.joint_histogram_sketch)
        ):
            raise ValueError("native joint histogram sketch is malformed")

    @property
    def evidence_sha256(self) -> str:
        descriptor = np.asarray(
            [
                1,
                self.second_round.plan.line_vertices,
                self.second_round.plan.point_orbits,
                len(MODULI),
                len(MOMENT_ORDERS),
                THIRD_SCREEN_TOKEN_DOMAIN,
                *MODULI,
                *MOMENT_ORDERS,
            ],
            dtype="<u8",
        )
        digest = hashlib.sha256(b"ilg-pair2/contracted-third-orbit-blocks/v1\0")
        digest.update(descriptor.tobytes())
        digest.update(bytes.fromhex(self.second_round.plan.endpoint_sha256))
        digest.update(bytes.fromhex(self.second_round.plan.orbit_sha256))
        digest.update(memoryview(self.orbit_blocks).cast("B"))
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class NativeSelectedFingerprintResult:
    """A verified v2 result plus exact public fingerprints on chosen targets.

    The three residues are deterministic images of the literal second-round
    signature.  A weighted histogram mismatch is therefore a sound positive
    certificate, but an equal fingerprint histogram is never promoted to a
    literal-signature equality claim.
    """

    second_round: NativeSecondMomentResult
    selected_targets: np.ndarray
    fingerprints: np.ndarray

    def __post_init__(self) -> None:
        targets = self.selected_targets
        values = self.fingerprints
        orbit_count = self.second_round.plan.point_orbits
        if (
            not isinstance(targets, np.ndarray)
            or targets.dtype != np.dtype("<u4")
            or targets.ndim != 1
            or targets.size == 0
            or not targets.flags.c_contiguous
            or targets.flags.writeable
            or int(targets[-1]) >= self.second_round.plan.line_vertices
            or (targets.size > 1 and np.any(targets[1:] <= targets[:-1]))
        ):
            raise ValueError("native selected targets are malformed")
        expected_shape = (orbit_count, targets.size, len(MODULI))
        if (
            not isinstance(values, np.ndarray)
            or values.dtype != np.dtype("<u4")
            or values.shape != expected_shape
            or not values.flags.c_contiguous
            or values.flags.writeable
        ):
            raise ValueError("native selected fingerprints are malformed")
        for channel, modulus in enumerate(MODULI):
            if np.any(values[:, :, channel] >= modulus):
                raise ValueError("native selected fingerprint is unreduced")

    @property
    def evidence_sha256(self) -> str:
        descriptor = np.asarray(
            [
                1,
                self.second_round.plan.line_vertices,
                self.second_round.plan.point_orbits,
                self.selected_targets.size,
                len(MODULI),
                *MODULI,
            ],
            dtype="<u8",
        )
        digest = hashlib.sha256(b"ilg-pair2/selected-fingerprints/v1\0")
        digest.update(descriptor.tobytes())
        digest.update(bytes.fromhex(self.second_round.plan.endpoint_sha256))
        digest.update(bytes.fromhex(self.second_round.plan.orbit_sha256))
        digest.update(memoryview(self.selected_targets).cast("B"))
        digest.update(memoryview(self.fingerprints).cast("B"))
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class NativeInput:
    root_vertices: int
    endpoints: np.ndarray
    labels: np.ndarray
    representatives: np.ndarray
    weights: np.ndarray
    endpoint_sha256: str
    orbit_sha256: str
    orbit_artifact_sha256: str

    @property
    def line_vertices(self) -> int:
        return len(self.endpoints)

    @property
    def point_orbits(self) -> int:
        return len(self.representatives)

    def validate_bindings(self) -> None:
        endpoint_digest = hashlib.sha256(
            np.asarray([self.root_vertices, self.line_vertices], dtype="<u8").tobytes()
            + np.asarray(self.endpoints, dtype="<i8").tobytes(order="C")
        ).hexdigest()
        if endpoint_digest != self.endpoint_sha256:
            raise NativeSecondMomentError("native endpoint payload changed after validation")
        orbit_digest = hashlib.sha256(b"ilg-pair2/native-orbit-payload/v1\0")
        orbit_digest.update(
            np.asarray([self.root_vertices, self.line_vertices], dtype="<u8").tobytes()
        )
        orbit_digest.update(bytes.fromhex(self.endpoint_sha256))
        for array in (self.labels, self.representatives, self.weights):
            orbit_digest.update(array.dtype.str.encode("ascii"))
            orbit_digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
            orbit_digest.update(array.tobytes(order="C"))
        if orbit_digest.hexdigest() != self.orbit_sha256:
            raise NativeSecondMomentError("native orbit payload changed after validation")

    @classmethod
    def from_problem(cls, root: IndexedGraph, point_orbits: LinePointOrbits) -> NativeInput:
        if point_orbits.root_order != root.order or point_orbits.line_order != root.edge_count:
            raise ValueError("point orbits and endpoint table have different dimensions")
        if root.order > np.iinfo(np.uint32).max or root.edge_count > np.iinfo(np.uint32).max:
            raise NativeSecondMomentError("native v2 indices require uint32")
        endpoint_digest = hashlib.sha256(
            np.asarray([root.order, root.edge_count], dtype="<u8").tobytes()
            + np.asarray(root.endpoints, dtype="<i8").tobytes(order="C")
        ).hexdigest()
        if endpoint_digest != point_orbits.root_endpoints_sha256:
            raise ValueError("point orbits are not bound to this endpoint table")
        arrays = (
            np.ascontiguousarray(root.endpoints, dtype=np.uint32),
            np.ascontiguousarray(point_orbits.labels, dtype=np.uint32),
            np.ascontiguousarray(point_orbits.representatives, dtype=np.uint32),
            np.ascontiguousarray(point_orbits.sizes, dtype=np.uint64),
        )
        for array in arrays:
            array.flags.writeable = False
        native_orbit_digest = hashlib.sha256(b"ilg-pair2/native-orbit-payload/v1\0")
        native_orbit_digest.update(np.asarray([root.order, root.edge_count], dtype="<u8").tobytes())
        native_orbit_digest.update(bytes.fromhex(endpoint_digest))
        for array in arrays[1:]:
            native_orbit_digest.update(array.dtype.str.encode("ascii"))
            native_orbit_digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
            native_orbit_digest.update(array.tobytes(order="C"))
        return cls(
            root_vertices=root.order,
            endpoints=arrays[0],
            labels=arrays[1],
            representatives=arrays[2],
            weights=arrays[3],
            endpoint_sha256=endpoint_digest,
            orbit_sha256=native_orbit_digest.hexdigest(),
            orbit_artifact_sha256=point_orbits.digest,
        )


def native_config_record(limits: NativeSecondMomentLimits) -> dict[str, object]:
    """Return the complete public arithmetic/resource configuration binding."""

    return {
        "schema": NATIVE_CONFIG_SCHEMA,
        "moduli": list(MODULI[: limits.channels]),
        "moment_orders": list(MOMENT_ORDERS),
        "token_map_version": TOKEN_MAP_VERSION,
        "channels": limits.channels,
        "workers": limits.workers,
        "memory_bytes": limits.memory_bytes,
        "max_representative_row_states": limits.max_representative_row_states,
        "max_nested_deviation_updates": limits.max_nested_deviation_updates,
        "max_radius_four_targets": limits.max_radius_four_targets,
        "max_rss_bytes": limits.max_rss_bytes,
    }


def native_config_sha256(limits: NativeSecondMomentLimits) -> str:
    return _canonical_sha256(native_config_record(limits))


def _config_digest_array(limits: NativeSecondMomentLimits) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(native_config_sha256(limits)), dtype=np.uint8)


def _digest_array(value: str) -> np.ndarray:
    _validate_digest("native binding", value)
    return np.frombuffer(bytes.fromhex(value), dtype=np.uint8)


def _pointer(array: np.ndarray) -> ctypes.c_void_p:
    if not array.flags.c_contiguous:
        raise ValueError("native arrays must be contiguous")
    return array.ctypes.data_as(ctypes.c_void_p)


def representative_moment_evidence_sha256(
    representative_ids: object,
    representative_moments: object,
) -> str:
    """Hash canonical unweighted row moments and their representative order."""

    identifiers = np.asarray(representative_ids)
    rows = np.asarray(representative_moments)
    if (
        identifiers.ndim != 1
        or identifiers.dtype.kind not in {"i", "u"}
        or rows.ndim != 2
        or rows.shape[0] != len(identifiers)
        or rows.shape[1] not in (len(MOMENT_ORDERS), len(MODULI) * len(MOMENT_ORDERS))
        or rows.dtype.kind not in {"i", "u"}
    ):
        raise ValueError("representative moment evidence has invalid shape or dtype")
    if identifiers.dtype.kind == "i" and identifiers.size and int(identifiers.min()) < 0:
        raise ValueError("representative identifiers must be nonnegative")
    if rows.dtype.kind == "i" and rows.size and int(rows.min()) < 0:
        raise ValueError("representative moments must be nonnegative")
    identifiers_u32 = np.asarray(identifiers, dtype="<u4", order="C")
    rows_u32 = np.asarray(rows, dtype="<u4", order="C")
    if identifiers.size and not np.array_equal(identifiers, identifiers_u32):
        raise ValueError("representative identifier exceeds uint32")
    if rows.size and not np.array_equal(rows, rows_u32):
        raise ValueError("representative moment exceeds uint32")
    descriptor = np.asarray([len(identifiers_u32), rows_u32.shape[1]], dtype="<u8")
    digest = hashlib.sha256(b"ilg-pair2/representative-row-moments/v1\0")
    digest.update(descriptor.tobytes())
    digest.update(identifiers_u32.tobytes(order="C"))
    digest.update(rows_u32.tobytes(order="C"))
    return digest.hexdigest()


def first_channel_histogram_sha256(
    histogram: object,
    *,
    line_vertices: int,
    endpoint_sha256: str,
    orbit_sha256: str,
    config_sha256: str,
) -> str:
    """Hash the exact little-endian dense channel-one histogram and bindings."""

    for name, value in (
        ("endpoint_sha256", endpoint_sha256),
        ("orbit_sha256", orbit_sha256),
        ("config_sha256", config_sha256),
    ):
        _validate_digest(name, value)
    if type(line_vertices) is not int or not 0 <= line_vertices <= np.iinfo(np.uint32).max:
        raise ValueError("histogram carrier order is invalid")
    values = np.asarray(histogram)
    if values.shape != (MODULUS,) or values.dtype.kind != "u":
        raise ValueError("first-channel histogram has invalid shape or dtype")
    canonical = np.asarray(values, dtype="<u8", order="C")
    if not np.array_equal(values, canonical):
        raise ValueError("first-channel histogram count exceeds uint64")
    descriptor = np.asarray(
        [
            line_vertices,
            MODULUS,
            TOKEN_MAP_VERSION,
            1,
            2,
            3,
            len(canonical),
        ],
        dtype="<u8",
    )
    digest = hashlib.sha256(b"ilg-pair2/first-channel-dense-histogram/v1\0")
    digest.update(descriptor.tobytes())
    digest.update(bytes.fromhex(endpoint_sha256))
    digest.update(bytes.fromhex(orbit_sha256))
    digest.update(bytes.fromhex(config_sha256))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def configure_native_library(library: ctypes.CDLL) -> None:
    library.ilg_pair2_abi_version.restype = ctypes.c_uint32
    library.ilg_pair2_modulus.restype = ctypes.c_uint32
    library.ilg_pair2_last_error.restype = ctypes.c_char_p
    library.ilg_pair2_public_token.argtypes = [
        _VOID,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    library.ilg_pair2_public_token.restype = ctypes.c_uint32
    library.ilg_pair2_public_joint_token.argtypes = [
        _VOID,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    library.ilg_pair2_public_joint_token.restype = ctypes.c_uint32
    common = [
        ctypes.c_uint32,
        _VOID,
        ctypes.c_uint64,
        _VOID,
        _VOID,
        _VOID,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        _VOID,
        _VOID,
        _VOID,
    ]
    library.ilg_pair2_preflight.argtypes = [*common, ctypes.POINTER(_CNativePlan)]
    library.ilg_pair2_preflight.restype = ctypes.c_int
    library.ilg_pair2_evaluate.argtypes = [
        *common,
        ctypes.POINTER(_CNativePlan),
        _VOID,
        _VOID,
        _VOID,
        _VOID,
        _VOID,
    ]
    library.ilg_pair2_evaluate.restype = ctypes.c_int
    library.ilg_pair2_evaluate_third_blocks.argtypes = [
        *common,
        ctypes.POINTER(_CNativePlan),
        _VOID,
        _VOID,
        _VOID,
        _VOID,
        _VOID,
        _VOID,
        ctypes.c_uint64,
        _VOID,
        ctypes.c_uint32,
    ]
    library.ilg_pair2_evaluate_third_blocks.restype = ctypes.c_int
    library.ilg_pair2_evaluate_selected_fingerprints.argtypes = [
        *common,
        ctypes.POINTER(_CNativePlan),
        _VOID,
        _VOID,
        _VOID,
        _VOID,
        _VOID,
        _VOID,
        ctypes.c_uint32,
        _VOID,
        ctypes.c_uint64,
    ]
    library.ilg_pair2_evaluate_selected_fingerprints.restype = ctypes.c_int
    if library.ilg_pair2_abi_version() != 2 or library.ilg_pair2_modulus() != MODULUS:
        raise NativeSecondMomentError("native ABI or modulus changed")


class CompiledNativeSecondMoment:
    """Private verified native compilation and loaded shared library."""

    def __init__(self, compiler: str = "clang++") -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="ilg_pair2_native_")
        try:
            self.library_path, self.build_receipt = self._compile_verified(compiler)
            self.library = ctypes.CDLL(str(self.library_path))
            configure_native_library(self.library)
            if _sha256_bytes(self.library_path.read_bytes()) != self.build_receipt.binary_sha256:
                raise NativeSecondMomentError("loaded native binary changed")
        except BaseException:
            self._temporary.cleanup()
            raise

    def _compile_verified(self, compiler: str) -> tuple[Path, NativeBuildReceipt]:
        if not isinstance(compiler, str) or not compiler or "\0" in compiler:
            raise ValueError("compiler must be a nonempty executable name")
        resolved = shutil.which(compiler)
        if resolved is None:
            raise FileNotFoundError(f"compiler was not found: {compiler}")
        compiler_path = Path(resolved).resolve(strict=True)
        compiler_sha256 = _sha256_bytes(compiler_path.read_bytes())
        version_run = subprocess.run(
            [str(compiler_path), "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
        compiler_version = (version_run.stdout + version_run.stderr).strip()
        if not compiler_version:
            raise NativeSecondMomentError("compiler returned no version")

        source_bytes = SOURCE.read_bytes()
        header_bytes = HEADER.read_bytes()
        temporary = Path(self._temporary.name)
        verified_source = temporary / SOURCE.name
        verified_header = temporary / HEADER.name
        verified_source.write_bytes(source_bytes)
        verified_header.write_bytes(header_bytes)
        if (
            verified_source.read_bytes() != source_bytes
            or verified_header.read_bytes() != header_bytes
        ):
            raise NativeSecondMomentError("private source verification failed")
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        candidate = temporary / f"candidate_pair2{suffix}"
        verified_binary = temporary / f"verified_pair2{suffix}"
        subprocess.run(
            [
                str(compiler_path),
                *NATIVE_COMPILE_FLAGS,
                str(verified_source),
                "-I",
                str(temporary),
                "-o",
                str(candidate),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if (
            verified_source.read_bytes() != source_bytes
            or verified_header.read_bytes() != header_bytes
            or _sha256_bytes(compiler_path.read_bytes()) != compiler_sha256
        ):
            raise NativeSecondMomentError("build inputs changed during compilation")
        binary = candidate.read_bytes()
        if not binary:
            raise NativeSecondMomentError("compiler produced an empty binary")
        verified_binary.write_bytes(binary)
        if verified_binary.read_bytes() != binary:
            raise NativeSecondMomentError("private binary verification failed")
        record: dict[str, Any] = {
            "schema": NATIVE_BUILD_SCHEMA,
            "source_name": SOURCE.name,
            "source_bytes": len(source_bytes),
            "source_sha256": _sha256_bytes(source_bytes),
            "header_name": HEADER.name,
            "header_bytes": len(header_bytes),
            "header_sha256": _sha256_bytes(header_bytes),
            "verified_source_sha256": _sha256_bytes(verified_source.read_bytes()),
            "verified_header_sha256": _sha256_bytes(verified_header.read_bytes()),
            "compiler_requested": compiler,
            "compiler_path": str(compiler_path),
            "compiler_sha256": compiler_sha256,
            "compiler_version": compiler_version,
            "flags": NATIVE_COMPILE_FLAGS,
            "binary_bytes": len(binary),
            "binary_sha256": _sha256_bytes(binary),
        }
        receipt = NativeBuildReceipt(
            **record,
            binding_sha256=_canonical_sha256(record),
        )
        return verified_binary, receipt

    def close(self) -> None:
        self._temporary.cleanup()

    def __enter__(self) -> CompiledNativeSecondMoment:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _native_arguments(
    problem: NativeInput,
    limits: NativeSecondMomentLimits,
    endpoint_digest: np.ndarray,
    orbit_digest: np.ndarray,
    config_digest: np.ndarray,
) -> tuple[object, ...]:
    return (
        problem.root_vertices,
        _pointer(problem.endpoints),
        len(problem.endpoints),
        _pointer(problem.labels),
        _pointer(problem.representatives),
        _pointer(problem.weights),
        len(problem.representatives),
        limits.workers,
        limits.channels,
        limits.memory_bytes,
        limits.max_representative_row_states,
        limits.max_nested_deviation_updates,
        limits.max_radius_four_targets,
        _pointer(endpoint_digest),
        _pointer(orbit_digest),
        _pointer(config_digest),
    )


def _raise_native(library: ctypes.CDLL, operation: str, status: int) -> None:
    message = library.ilg_pair2_last_error()
    detail = message.decode("utf-8", errors="replace") if message else "no native detail"
    raise NativeSecondMomentError(f"{operation} failed with status {status}: {detail}")


def preflight_native_second_moments(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    compiled: CompiledNativeSecondMoment,
    limits: NativeSecondMomentLimits | None = None,
) -> NativeSecondMomentPlan:
    limits = limits or NativeSecondMomentLimits()
    problem = NativeInput.from_problem(root, point_orbits)
    problem.validate_bindings()
    endpoint_digest = _digest_array(problem.endpoint_sha256)
    orbit_digest = _digest_array(problem.orbit_sha256)
    config_digest = _config_digest_array(limits)
    config_sha256 = native_config_sha256(limits)
    plan = _CNativePlan()
    status = compiled.library.ilg_pair2_preflight(
        *_native_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest),
        ctypes.byref(plan),
    )
    if status:
        _raise_native(compiled.library, "native preflight", status)
    result = NativeSecondMomentPlan.from_ctypes(
        plan,
        problem=problem,
        config_sha256=config_sha256,
    )
    if result.estimated_peak_payload_bytes > limits.memory_bytes:
        raise NativeSecondMomentError("native preflight crossed its numeric memory cap")
    return result


def evaluate_native_second_moments(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    compiled: CompiledNativeSecondMoment,
    limits: NativeSecondMomentLimits | None = None,
    third_orbit_blocks: np.ndarray | None = None,
) -> NativeSecondMomentResult:
    limits = limits or NativeSecondMomentLimits()
    problem = NativeInput.from_problem(root, point_orbits)
    problem.validate_bindings()
    endpoint_digest = _digest_array(problem.endpoint_sha256)
    orbit_digest = _digest_array(problem.orbit_sha256)
    config_digest = _config_digest_array(limits)
    config_sha256 = native_config_sha256(limits)
    plan_raw = _CNativePlan()
    status = compiled.library.ilg_pair2_preflight(
        *_native_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest),
        ctypes.byref(plan_raw),
    )
    if status:
        _raise_native(compiled.library, "native preflight", status)
    plan = NativeSecondMomentPlan.from_ctypes(
        plan_raw,
        problem=problem,
        config_sha256=config_sha256,
    )
    if third_orbit_blocks is not None:
        expected_shape = (
            point_orbits.orbit_count,
            point_orbits.orbit_count,
            len(MODULI),
            len(MOMENT_ORDERS),
        )
        if limits.channels != len(MODULI):
            raise NativeSecondMomentError(
                "third-screen orbit blocks require all public channels"
            )
        if (
            not isinstance(third_orbit_blocks, np.ndarray)
            or third_orbit_blocks.dtype != np.dtype("<u4")
            or third_orbit_blocks.shape != expected_shape
            or not third_orbit_blocks.flags.c_contiguous
            or not third_orbit_blocks.flags.writeable
        ):
            raise NativeSecondMomentError(
                "third-screen output must be a writable contiguous little-endian uint32 array"
            )
        third_scratch_bytes = (
            limits.workers
            * point_orbits.orbit_count
            * (
                len(MODULI)
                * len(MOMENT_ORDERS)
                * (np.dtype("<u4").itemsize + np.dtype("<i8").itemsize)
                + len(MODULI) * np.dtype("<u8").itemsize
            )
            + limits.workers * JOINT_HISTOGRAM_SKETCH_LANES * np.dtype("<u8").itemsize
        )
        if (
            plan.estimated_peak_payload_bytes
            + third_orbit_blocks.nbytes
            + third_scratch_bytes
            + 2 * JOINT_HISTOGRAM_SKETCH_LANES * np.dtype("<u8").itemsize
            > limits.memory_bytes
        ):
            raise NativeSecondMomentError(
                "third-screen evidence crosses the numeric memory cap"
            )
    row_width = limits.channels * len(MOMENT_ORDERS)
    output = np.empty(row_width, dtype=np.uint32)
    native_histogram = np.empty(MODULUS, dtype=np.uint64)
    representative_ids = np.empty(point_orbits.orbit_count, dtype=np.uint32)
    representative_rows = np.empty((point_orbits.orbit_count, row_width), dtype=np.uint32)
    metrics = np.empty(4, dtype=np.uint64)
    started = perf_counter()
    arguments = (
        *_native_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest),
        ctypes.byref(plan_raw),
        _pointer(output),
        _pointer(native_histogram),
        _pointer(representative_ids),
        _pointer(representative_rows),
        _pointer(metrics),
    )
    if third_orbit_blocks is None:
        status = compiled.library.ilg_pair2_evaluate(*arguments)
    else:
        joint_histogram_sketch = np.empty(
            JOINT_HISTOGRAM_SKETCH_LANES,
            dtype=np.uint64,
        )
        status = compiled.library.ilg_pair2_evaluate_third_blocks(
            *arguments,
            _pointer(third_orbit_blocks),
            third_orbit_blocks.size,
            _pointer(joint_histogram_sketch),
            joint_histogram_sketch.size,
        )
    elapsed = perf_counter() - started
    if status:
        _raise_native(compiled.library, "native evaluation", status)
    moments = tuple(int(value) for value in output)
    active_moduli = MODULI[: limits.channels]
    for channel, modulus in enumerate(active_moduli):
        values = moments[channel * len(MOMENT_ORDERS) : (channel + 1) * len(MOMENT_ORDERS)]
        if any(not 0 <= value < modulus for value in values):
            raise NativeSecondMomentError("native output contains an unreduced residue")
    if int(metrics[0]) != plan.nested_deviation_updates:
        raise NativeSecondMomentError("native update receipt disagrees with preflight")
    if int(metrics[1]) != point_orbits.orbit_count:
        raise NativeSecondMomentError("native representative receipt is incomplete")
    expected_ids = np.asarray(point_orbits.representatives, dtype=np.uint32)
    if not np.array_equal(representative_ids, expected_ids):
        raise NativeSecondMomentError("native representative order differs from its orbit input")
    recomputed = tuple(
        sum(
            int(weight) * int(representative_rows[orbit, channel * 4 + moment])
            for orbit, weight in enumerate(point_orbits.sizes)
        )
        % modulus
        for channel, modulus in enumerate(active_moduli)
        for moment in range(len(MOMENT_ORDERS))
    )
    if recomputed != moments:
        raise NativeSecondMomentError("native aggregate differs from representative row moments")
    if sys.byteorder != "little":
        native_histogram.byteswap(inplace=True)
    first_channel_histogram = native_histogram.view("<u8")
    if sum(int(value) for value in first_channel_histogram) != plan.ordered_pair_states:
        raise NativeSecondMomentError("native histogram total differs from the carrier square")
    first_channel_histogram.flags.writeable = False
    peak_rss_bytes = _peak_rss_bytes()
    if peak_rss_bytes >= limits.max_rss_bytes:
        raise NativeSecondMomentError("native evaluation reached its live RSS cap")
    return NativeSecondMomentResult(
        moments=moments,  # type: ignore[arg-type]
        representative_ids=tuple(int(value) for value in representative_ids),
        representative_moments=tuple(
            tuple(int(value) for value in row) for row in representative_rows
        ),  # type: ignore[arg-type]
        first_channel_histogram=first_channel_histogram,
        moduli=active_moduli,
        plan=plan,
        nested_deviation_updates=int(metrics[0]),
        evaluated_representatives=int(metrics[1]),
        first_color_palette=int(metrics[2]),
        evaluated_target_replacements=int(metrics[3]),
        elapsed_seconds=elapsed,
        peak_rss_bytes=peak_rss_bytes,
        native_build_sha256=compiled.build_receipt.binding_sha256,
        config_sha256=config_sha256,
    )


def evaluate_native_contracted_third_blocks(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    compiled: CompiledNativeSecondMoment,
    limits: NativeSecondMomentLimits | None = None,
    output: np.ndarray | None = None,
) -> NativeContractedThirdResult:
    """Evaluate v2 once and emit exact point-orbit blocks for round-three screening.

    ``output`` may be a writable C-contiguous ``numpy.memmap``.  The kernel
    writes each outer-orbit row directly, so no native 54 MiB staging copy is
    needed for pair 354.
    """

    limits = limits or NativeSecondMomentLimits(channels=len(MODULI))
    if limits.channels != len(MODULI):
        raise ValueError("contracted third screening requires all public channels")
    shape = (
        point_orbits.orbit_count,
        point_orbits.orbit_count,
        len(MODULI),
        len(MOMENT_ORDERS),
    )
    block_bytes = math.prod(shape) * np.dtype("<u4").itemsize
    if output is not None and (
        not isinstance(output, np.ndarray)
        or output.dtype != np.dtype("<u4")
        or output.shape != shape
        or not output.flags.c_contiguous
        or not output.flags.writeable
    ):
        raise NativeSecondMomentError(
            "third-screen output must be a writable contiguous little-endian uint32 array"
        )
    problem = NativeInput.from_problem(root, point_orbits)
    problem.validate_bindings()
    endpoint_digest = _digest_array(problem.endpoint_sha256)
    orbit_digest = _digest_array(problem.orbit_sha256)
    config_digest = _config_digest_array(limits)
    config_sha256 = native_config_sha256(limits)
    plan_raw = _CNativePlan()
    status = compiled.library.ilg_pair2_preflight(
        *_native_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest),
        ctypes.byref(plan_raw),
    )
    if status:
        _raise_native(compiled.library, "native preflight", status)
    plan = NativeSecondMomentPlan.from_ctypes(
        plan_raw,
        problem=problem,
        config_sha256=config_sha256,
    )
    third_scratch_bytes = (
        limits.workers
        * point_orbits.orbit_count
        * (
            len(MODULI)
            * len(MOMENT_ORDERS)
            * (np.dtype("<u4").itemsize + np.dtype("<i8").itemsize)
            + len(MODULI) * np.dtype("<u8").itemsize
        )
        + limits.workers * JOINT_HISTOGRAM_SKETCH_LANES * np.dtype("<u8").itemsize
    )
    if (
        plan.estimated_peak_payload_bytes
        + block_bytes
        + third_scratch_bytes
        + 2 * JOINT_HISTOGRAM_SKETCH_LANES * np.dtype("<u8").itemsize
        > limits.memory_bytes
    ):
        raise NativeSecondMomentError("third-screen evidence crosses the numeric memory cap")
    # Allocate the quadratic block only after native preflight and the exact
    # caller-plus-worker numeric gate have both admitted it.
    blocks = np.empty(shape, dtype="<u4") if output is None else output
    assert isinstance(blocks, np.ndarray)
    # The private optional output is captured without widening the legacy v2
    # result surface.  It is populated by the same admitted native call.
    sketch = np.empty(JOINT_HISTOGRAM_SKETCH_LANES, dtype=np.uint64)

    # Reuse the standard wrapper's validation by giving it the same block;
    # its native call also returns the sketch, but that private array is not
    # exposed. Run the admitted C ABI directly here to avoid a second pass.
    row_width = len(MODULI) * len(MOMENT_ORDERS)
    moment_output = np.empty(row_width, dtype=np.uint32)
    native_histogram = np.empty(MODULUS, dtype=np.uint64)
    representative_ids = np.empty(point_orbits.orbit_count, dtype=np.uint32)
    representative_rows = np.empty((point_orbits.orbit_count, row_width), dtype=np.uint32)
    metrics = np.empty(4, dtype=np.uint64)
    started = perf_counter()
    status = compiled.library.ilg_pair2_evaluate_third_blocks(
        *_native_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest),
        ctypes.byref(plan_raw),
        _pointer(moment_output),
        _pointer(native_histogram),
        _pointer(representative_ids),
        _pointer(representative_rows),
        _pointer(metrics),
        _pointer(blocks),
        blocks.size,
        _pointer(sketch),
        sketch.size,
    )
    elapsed = perf_counter() - started
    if status:
        _raise_native(compiled.library, "native contracted-third evaluation", status)
    if not np.array_equal(
        representative_ids,
        np.asarray(point_orbits.representatives, dtype=np.uint32),
    ):
        raise NativeSecondMomentError("native representative order differs from its orbit input")
    active_moduli = MODULI
    moments = tuple(int(value) for value in moment_output)
    for channel, modulus in enumerate(active_moduli):
        values = moments[
            channel * len(MOMENT_ORDERS) : (channel + 1) * len(MOMENT_ORDERS)
        ]
        if any(not 0 <= value < modulus for value in values):
            raise NativeSecondMomentError("native output contains an unreduced residue")
    if int(metrics[0]) != plan.nested_deviation_updates:
        raise NativeSecondMomentError("native update receipt disagrees with preflight")
    if int(metrics[1]) != point_orbits.orbit_count:
        raise NativeSecondMomentError("native representative receipt is incomplete")
    if int(metrics[3]) > plan.radius_four_target_evaluations:
        raise NativeSecondMomentError(
            "native target replacement receipt exceeds its preflight bound"
        )
    recomputed = tuple(
        sum(
            int(weight) * int(representative_rows[orbit, channel * 4 + moment])
            for orbit, weight in enumerate(point_orbits.sizes)
        )
        % modulus
        for channel, modulus in enumerate(active_moduli)
        for moment in range(len(MOMENT_ORDERS))
    )
    if recomputed != moments:
        raise NativeSecondMomentError("native aggregate differs from representative row moments")
    if sys.byteorder != "little":
        native_histogram.byteswap(inplace=True)
    first_channel_histogram = native_histogram.view("<u8")
    if sum(int(value) for value in first_channel_histogram) != plan.ordered_pair_states:
        raise NativeSecondMomentError("native histogram total differs from the carrier square")
    first_channel_histogram.flags.writeable = False
    peak_rss_bytes = _peak_rss_bytes()
    if peak_rss_bytes >= limits.max_rss_bytes:
        raise NativeSecondMomentError("native evaluation reached its live RSS cap")
    second_round = NativeSecondMomentResult(
        moments=moments,  # type: ignore[arg-type]
        representative_ids=tuple(int(value) for value in representative_ids),
        representative_moments=tuple(
            tuple(int(value) for value in row) for row in representative_rows
        ),  # type: ignore[arg-type]
        first_channel_histogram=first_channel_histogram,
        moduli=active_moduli,
        plan=plan,
        nested_deviation_updates=int(metrics[0]),
        evaluated_representatives=int(metrics[1]),
        first_color_palette=int(metrics[2]),
        evaluated_target_replacements=int(metrics[3]),
        elapsed_seconds=elapsed,
        peak_rss_bytes=peak_rss_bytes,
        native_build_sha256=compiled.build_receipt.binding_sha256,
        config_sha256=config_sha256,
    )
    if isinstance(blocks, np.memmap):
        blocks.flush()
    blocks.flags.writeable = False
    return NativeContractedThirdResult(
        second_round=second_round,
        orbit_blocks=blocks,
        joint_histogram_sketch=tuple(int(value) for value in sketch),
    )


def evaluate_native_selected_fingerprints(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    selected_targets: object,
    *,
    compiled: CompiledNativeSecondMoment,
    limits: NativeSecondMomentLimits | None = None,
    output: np.ndarray | None = None,
) -> NativeSelectedFingerprintResult:
    """Evaluate exact public second-round fingerprints on selected columns.

    The full sparse second-round computation is shared across the requested
    columns; only ``point_orbits × selected_targets × 3`` residues are
    materialized.  Internal allocation occurs only after the ordinary native
    preflight and the exact extra-evidence memory gate have succeeded.
    """

    limits = limits or NativeSecondMomentLimits(channels=len(MODULI))
    if limits.channels != len(MODULI):
        raise ValueError("selected fingerprints require all public channels")
    if sys.byteorder != "little":
        raise NativeSecondMomentError(
            "selected-fingerprint mmap ABI requires a little-endian host"
        )
    candidate_targets = np.asarray(selected_targets)
    if (
        candidate_targets.ndim != 1
        or candidate_targets.size == 0
        or candidate_targets.dtype.kind not in "iu"
        or candidate_targets.size > np.iinfo(np.uint32).max
    ):
        raise ValueError("selected targets must be a nonempty integer vector")
    target_values = tuple(int(value) for value in candidate_targets)
    if (
        target_values[0] < 0
        or target_values[-1] >= root.edge_count
        or any(
            right <= left
            for left, right in zip(target_values, target_values[1:], strict=False)
        )
    ):
        raise ValueError(
            "selected targets must be strictly increasing carrier indices"
        )
    targets = np.array(target_values, dtype="<u4", order="C", copy=True)
    shape = (point_orbits.orbit_count, targets.size, len(MODULI))
    fingerprint_bytes = math.prod(shape) * np.dtype("<u4").itemsize
    evidence_bytes = fingerprint_bytes + targets.nbytes
    if output is not None and (
        not isinstance(output, np.ndarray)
        or output.dtype != np.dtype("<u4")
        or output.shape != shape
        or not output.flags.c_contiguous
        or not output.flags.writeable
    ):
        raise NativeSecondMomentError(
            "selected-fingerprint output must be a writable contiguous "
            "little-endian uint32 array"
        )

    problem = NativeInput.from_problem(root, point_orbits)
    problem.validate_bindings()
    endpoint_digest = _digest_array(problem.endpoint_sha256)
    orbit_digest = _digest_array(problem.orbit_sha256)
    config_digest = _config_digest_array(limits)
    config_sha256 = native_config_sha256(limits)
    plan_raw = _CNativePlan()
    status = compiled.library.ilg_pair2_preflight(
        *_native_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest),
        ctypes.byref(plan_raw),
    )
    if status:
        _raise_native(compiled.library, "native preflight", status)
    plan = NativeSecondMomentPlan.from_ctypes(
        plan_raw,
        problem=problem,
        config_sha256=config_sha256,
    )
    if (
        evidence_bytes > limits.memory_bytes
        or plan.estimated_peak_payload_bytes > limits.memory_bytes - evidence_bytes
    ):
        raise NativeSecondMomentError(
            "selected-fingerprint evidence crosses the numeric memory cap"
        )
    fingerprints = np.empty(shape, dtype="<u4") if output is None else output
    assert isinstance(fingerprints, np.ndarray)

    row_width = len(MODULI) * len(MOMENT_ORDERS)
    moment_output = np.empty(row_width, dtype=np.uint32)
    native_histogram = np.empty(MODULUS, dtype=np.uint64)
    representative_ids = np.empty(point_orbits.orbit_count, dtype=np.uint32)
    representative_rows = np.empty((point_orbits.orbit_count, row_width), dtype=np.uint32)
    metrics = np.empty(4, dtype=np.uint64)
    started = perf_counter()
    status = compiled.library.ilg_pair2_evaluate_selected_fingerprints(
        *_native_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest),
        ctypes.byref(plan_raw),
        _pointer(moment_output),
        _pointer(native_histogram),
        _pointer(representative_ids),
        _pointer(representative_rows),
        _pointer(metrics),
        _pointer(targets),
        targets.size,
        _pointer(fingerprints),
        fingerprints.size,
    )
    elapsed = perf_counter() - started
    if status:
        _raise_native(compiled.library, "native selected-fingerprint evaluation", status)
    if not np.array_equal(
        representative_ids,
        np.asarray(point_orbits.representatives, dtype=np.uint32),
    ):
        raise NativeSecondMomentError(
            "native representative order differs from its orbit input"
        )
    moments = tuple(int(value) for value in moment_output)
    for channel, modulus in enumerate(MODULI):
        values = moments[
            channel * len(MOMENT_ORDERS) : (channel + 1) * len(MOMENT_ORDERS)
        ]
        if any(not 0 <= value < modulus for value in values):
            raise NativeSecondMomentError("native output contains an unreduced residue")
    if int(metrics[0]) != plan.nested_deviation_updates:
        raise NativeSecondMomentError("native update receipt disagrees with preflight")
    if int(metrics[1]) != point_orbits.orbit_count:
        raise NativeSecondMomentError("native representative receipt is incomplete")
    if int(metrics[3]) > plan.radius_four_target_evaluations:
        raise NativeSecondMomentError(
            "native target replacement receipt exceeds its preflight bound"
        )
    recomputed = tuple(
        sum(
            int(weight) * int(representative_rows[orbit, channel * 4 + moment])
            for orbit, weight in enumerate(point_orbits.sizes)
        )
        % modulus
        for channel, modulus in enumerate(MODULI)
        for moment in range(len(MOMENT_ORDERS))
    )
    if recomputed != moments:
        raise NativeSecondMomentError(
            "native aggregate differs from representative row moments"
        )
    if sys.byteorder != "little":
        native_histogram.byteswap(inplace=True)
    first_channel_histogram = native_histogram.view("<u8")
    if sum(int(value) for value in first_channel_histogram) != plan.ordered_pair_states:
        raise NativeSecondMomentError(
            "native histogram total differs from the carrier square"
        )
    first_channel_histogram.flags.writeable = False
    peak_rss_bytes = _peak_rss_bytes()
    if peak_rss_bytes >= limits.max_rss_bytes:
        raise NativeSecondMomentError("native evaluation reached its live RSS cap")
    second_round = NativeSecondMomentResult(
        moments=moments,
        representative_ids=tuple(int(value) for value in representative_ids),
        representative_moments=tuple(
            tuple(int(value) for value in row) for row in representative_rows
        ),
        first_channel_histogram=first_channel_histogram,
        moduli=MODULI,
        plan=plan,
        nested_deviation_updates=int(metrics[0]),
        evaluated_representatives=int(metrics[1]),
        first_color_palette=int(metrics[2]),
        evaluated_target_replacements=int(metrics[3]),
        elapsed_seconds=elapsed,
        peak_rss_bytes=peak_rss_bytes,
        native_build_sha256=compiled.build_receipt.binding_sha256,
        config_sha256=config_sha256,
    )
    if isinstance(fingerprints, np.memmap):
        fingerprints.flush()
    targets.flags.writeable = False
    fingerprints.flags.writeable = False
    return NativeSelectedFingerprintResult(
        second_round=second_round,
        selected_targets=targets,
        fingerprints=fingerprints,
    )


def _scalar_first_channel_histogram(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
) -> np.ndarray:
    histogram = np.zeros(MODULUS, dtype="<u8")
    for representative, weight in zip(
        point_orbits.representatives,
        point_orbits.sizes,
        strict=True,
    ):
        for target in range(root.edge_count):
            fingerprint = second_signature_fingerprint(
                sparse_second_round_signature(root, int(representative), target),
                modulus=MODULUS,
                channel=0,
            )
            histogram[fingerprint] += int(weight)
    histogram.flags.writeable = False
    return histogram


def native_self_test(compiled: CompiledNativeSecondMoment) -> dict[str, object]:
    root = index_graph(
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)],
        nodes=range(5),
    )
    point_orbits = line_point_orbits_from_automorphisms(root, [])
    limits = NativeSecondMomentLimits(workers=2, channels=len(MODULI))
    native = evaluate_native_second_moments(
        root,
        point_orbits,
        compiled=compiled,
        limits=limits,
    )
    oracle = sparse_second_round_moments(
        root,
        point_orbits,
        moduli=MODULI,
        moment_orders=MOMENT_ORDERS,
    )
    expected = tuple(int(value) for row in oracle.values for value in row)
    if native.moments != expected:
        raise AssertionError("native deterministic self-test differs from scalar oracle")
    expected_histogram = _scalar_first_channel_histogram(root, point_orbits)
    if not np.array_equal(native.first_channel_histogram, expected_histogram):
        raise AssertionError("native dense histogram differs from scalar oracle")
    colors = ((0, 2, 2, 2), (1, 5, 4, 1), (2, 3, 5, 0))
    token_probe: list[list[list[int]]] = []
    for channel, modulus in enumerate(MODULI):
        channel_probe = []
        for color in colors:
            payload = np.asarray(color, dtype=np.uint32)
            row = []
            for domain in (1, 2, 3):
                observed = int(
                    compiled.library.ilg_pair2_public_token(_pointer(payload), channel, domain)
                )
                expected_token = public_signature_token(
                    color,
                    modulus=modulus,
                    channel=channel,
                    domain=domain,
                )
                if observed != expected_token:
                    raise AssertionError("native public token differs from scalar oracle")
                row.append(observed)
            channel_probe.append(row)
        token_probe.append(channel_probe)
    return {
        "root_vertices": root.order,
        "line_vertices": root.edge_count,
        "point_orbits": point_orbits.orbit_count,
        "workers": limits.workers,
        "moduli": list(MODULI),
        "moment_orders": list(MOMENT_ORDERS),
        "token_map_version": TOKEN_MAP_VERSION,
        "config_sha256": native.config_sha256,
        "moments": list(native.moments),
        "representative_ids": list(native.representative_ids),
        "representative_moments": [list(row) for row in native.representative_moments],
        "representative_evidence_sha256": native.representative_evidence_sha256,
        "first_channel_histogram_sha256": native.first_channel_histogram_sha256,
        "first_channel_histogram_nonzero_bins": int(
            np.count_nonzero(native.first_channel_histogram)
        ),
        "first_channel_histogram_total": int(native.first_channel_histogram.sum()),
        "token_probe": token_probe,
        "nested_deviation_updates": native.nested_deviation_updates,
        "evaluated_target_replacements": native.evaluated_target_replacements,
        "first_color_palette": native.first_color_palette,
        "passed": True,
    }


def differential_benchmark(
    compiled: CompiledNativeSecondMoment,
    *,
    trials: int = 20,
) -> dict[str, object]:
    rng = np.random.default_rng(20_260_814)
    cases = 0
    for root_order in range(2, 9):
        for _ in range(trials):
            root = index_graph(
                (
                    (left, right)
                    for left in range(root_order)
                    for right in range(left + 1, root_order)
                    if rng.random() < 0.42
                ),
                nodes=range(root_order),
            )
            point_orbits = line_point_orbits_from_automorphisms(root, [])
            limits = NativeSecondMomentLimits(workers=1, channels=len(MODULI))
            native = evaluate_native_second_moments(
                root,
                point_orbits,
                compiled=compiled,
                limits=limits,
            )
            oracle = sparse_second_round_moments(
                root,
                point_orbits,
                moduli=MODULI,
                moment_orders=MOMENT_ORDERS,
            )
            expected = tuple(int(value) for row in oracle.values for value in row)
            if native.moments != expected:
                raise AssertionError("randomized native/scalar differential failed")
            expected_histogram = _scalar_first_channel_histogram(root, point_orbits)
            if not np.array_equal(native.first_channel_histogram, expected_histogram):
                raise AssertionError("randomized native/scalar histogram differential failed")
            cases += 1
    return {"cases": cases, "exact_differential_match": True}


def pair_shaped_synthetic_problem() -> tuple[IndexedGraph, LinePointOrbits]:
    """Return exact pair dimensions with a genuine 1,061-orbit subgroup.

    The root is ``K2 + 3993 K3 + 5 K5 + 80 K99``.  Within every declared
    component block, symmetric groups act inside cliques and equal-sized
    components may be permuted.  Each label is therefore an actual edge orbit.
    """

    component_sizes = [2, *([3] * 3_993), *([5] * 5), *([99] * 80)]
    endpoints: list[tuple[int, int]] = []
    component_edge_ranges: list[tuple[int, int, int]] = []
    vertex_start = 0
    for size in component_sizes:
        edge_start = len(endpoints)
        endpoints.extend(
            (vertex_start + left, vertex_start + right)
            for left in range(size)
            for right in range(left + 1, size)
        )
        component_edge_ranges.append((size, edge_start, len(endpoints)))
        vertex_start += size
    root = IndexedGraph(vertex_start, np.asarray(endpoints, dtype=np.int64))
    if root.order != PAIR_SHAPED_ROOT_VERTICES or root.edge_count != PAIR_SHAPED_LINE_VERTICES:
        raise AssertionError("pair-shaped clique dimensions changed")

    labels = np.empty(root.edge_count, dtype=np.uint32)
    representatives: list[int] = []
    weights: list[int] = []
    orbit = 0

    def assign_block(ranges: list[tuple[int, int, int]]) -> None:
        nonlocal orbit
        representatives.append(ranges[0][1])
        weight = 0
        for _, start, stop in ranges:
            labels[start:stop] = orbit
            weight += stop - start
        weights.append(weight)
        orbit += 1

    assign_block(component_edge_ranges[:1])
    three_ranges = component_edge_ranges[1 : 1 + 3_993]
    for block in np.array_split(np.arange(len(three_ranges)), 979):
        assign_block([three_ranges[int(index)] for index in block])
    five_start = 1 + 3_993
    assign_block(component_edge_ranges[five_start : five_start + 5])
    for value in component_edge_ranges[five_start + 5 :]:
        assign_block([value])
    if orbit != PAIR_SHAPED_POINT_ORBITS:
        raise AssertionError("pair-shaped orbit count changed")
    point_orbits = LinePointOrbits(
        root_order=root.order,
        line_order=root.edge_count,
        root_endpoints_sha256=(
            hashlib.sha256(
                np.asarray([root.order, root.edge_count], dtype="<u8").tobytes()
                + np.asarray(root.endpoints, dtype="<i8").tobytes(order="C")
            ).hexdigest()
        ),
        labels=labels,
        representatives=np.asarray(representatives, dtype=np.uint32),
        sizes=np.asarray(weights, dtype=np.uint64),
    )
    return root, point_orbits


def pair_shaped_benchmark(
    compiled: CompiledNativeSecondMoment,
    *,
    workers: int = 4,
    channels: int = 1,
) -> dict[str, object]:
    root, point_orbits = pair_shaped_synthetic_problem()
    limits = NativeSecondMomentLimits(workers=workers, channels=channels)
    result = evaluate_native_second_moments(
        root,
        point_orbits,
        compiled=compiled,
        limits=limits,
    )
    updates_per_second = result.nested_deviation_updates / result.elapsed_seconds
    modular_updates_per_second = result.nested_deviation_updates * channels / result.elapsed_seconds
    nominal_row_targets = result.plan.representative_row_states
    orbit_baseline_targets = point_orbits.orbit_count**2
    effective_target_values = orbit_baseline_targets + result.evaluated_target_replacements
    measured_schedule_units = channels * (
        result.nested_deviation_updates
        + 5 * result.plan.radius_four_target_evaluations
        + 5 * orbit_baseline_targets
        + result.plan.representative_deviation_entries * result.plan.line_degree_classes
    )
    pair_schedule_units = channels * (
        3_469_155_678 + 5 * 69_240_429 + 5 * 1_061**2 + 1_809_046 * 27
    )
    return {
        "synthetic_only": True,
        "reads_brec": False,
        "automorphism_partition_is_exact": True,
        "root_vertices": root.order,
        "line_vertices": root.edge_count,
        "point_orbits": point_orbits.orbit_count,
        "workers": workers,
        "channels": channels,
        "measured_seconds": result.elapsed_seconds,
        "measured_nested_deviation_updates": result.nested_deviation_updates,
        "nested_deviation_updates_per_second": updates_per_second,
        "modular_lane_updates_per_second": modular_updates_per_second,
        "evaluated_target_replacements": result.evaluated_target_replacements,
        "orbit_baseline_target_values": orbit_baseline_targets,
        "effective_target_value_evaluations": effective_target_values,
        "nominal_full_row_target_states": nominal_row_targets,
        "target_value_scan_reduction_fraction": 1 - effective_target_values / nominal_row_targets,
        "measured_schedule_units": measured_schedule_units,
        "projected_pair354_schedule_units": pair_schedule_units,
        "projected_pair354_seconds_one_side": (
            result.elapsed_seconds * pair_schedule_units / measured_schedule_units
        ),
        "projection_method": (
            "linear projection by the native deterministic scheduler weights, using the exact "
            "pair nested/dense counts and conservative radius-four replacement bound; not a "
            "BREC runtime measurement"
        ),
        "moments": list(result.moments),
        "moment_sha256": result.digest,
        "representative_evidence_sha256": result.representative_evidence_sha256,
        "first_channel_histogram_sha256": result.first_channel_histogram_sha256,
        "first_channel_histogram_nonzero_bins": int(
            np.count_nonzero(result.first_channel_histogram)
        ),
        "first_channel_histogram_total": int(result.first_channel_histogram.sum()),
        "native_build_sha256": result.native_build_sha256,
        "peak_rss_bytes": result.peak_rss_bytes,
        "plan": result.plan.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--pair-shaped", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--channels", type=int, choices=(1, len(MODULI)), default=1)
    parser.add_argument("--differential-trials", type=int, default=4)
    args = parser.parse_args()
    with CompiledNativeSecondMoment(args.compiler) as compiled:
        result: dict[str, object] = {
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "machine": platform.machine(),
            },
            "native_build": compiled.build_receipt.to_dict(),
            "self_test": native_self_test(compiled),
            "differential": differential_benchmark(compiled, trials=args.differential_trials),
        }
        if args.pair_shaped:
            result["pair_shaped"] = pair_shaped_benchmark(
                compiled,
                workers=args.workers,
                channels=args.channels,
            )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
