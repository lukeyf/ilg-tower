#!/usr/bin/env python3
"""Exact native backend and synthetic benchmark for second-round moments.

The scalar implementation in :mod:`ilg_tower.line_pair_second_round` remains
the collision-free oracle.  This module compiles a private C++20 shared
library, validates its public token ABI, and exposes shape-checked preflight
and evaluation wrappers for the first public channel ``p=524287`` with
moments ``1,2,3,4``.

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
    sparse_second_round_moments,
)

MODULUS = 524_287
MOMENT_ORDERS = (1, 2, 3, 4)
TOKEN_MAP_VERSION = 1
SOURCE = Path(__file__).with_name("line_pair_second_moment_native.cpp")
HEADER = Path(__file__).with_name("line_pair_second_moment_native_api.hpp")
NATIVE_BUILD_SCHEMA = "ilg-line-pair-second-moment-native-build-v1"
NATIVE_CONFIG_SCHEMA = "ilg-line-pair-second-moment-native-config-v1"
NATIVE_PLAN_SCHEMA = "ilg-line-pair-second-moment-native-plan-v1"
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

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.memory_bytes >= self.max_rss_bytes:
            raise ValueError("numeric memory budget must be below the live RSS cap")
        if self.workers > 64:
            raise ValueError("workers must not exceed 64")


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
    moments: tuple[int, int, int, int]
    representative_ids: tuple[int, ...]
    representative_moments: tuple[tuple[int, int, int, int], ...]
    plan: NativeSecondMomentPlan
    nested_deviation_updates: int
    evaluated_representatives: int
    first_color_palette: int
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
        if len(self.moments) != len(MOMENT_ORDERS):
            raise ValueError("native result moment count changed")
        if any(not 0 <= value < MODULUS for value in self.moments):
            raise ValueError("native result contains an unreduced residue")
        if len(self.representative_ids) != self.plan.point_orbits:
            raise ValueError("native representative identifier count is incomplete")
        if len(set(self.representative_ids)) != self.plan.point_orbits:
            raise ValueError("native representative identifiers are not unique")
        if any(not 0 <= value < self.plan.line_vertices for value in self.representative_ids):
            raise ValueError("native representative identifier lies outside the carrier")
        if len(self.representative_moments) != self.plan.point_orbits:
            raise ValueError("native representative moment rows are incomplete")
        if any(
            len(row) != len(MOMENT_ORDERS) or any(not 0 <= value < MODULUS for value in row)
            for row in self.representative_moments
        ):
            raise ValueError("native representative moment row is malformed")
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
    def digest(self) -> str:
        record = {
            "schema": "ilg-pair-second-public-moments-v3",
            "line_vertices": self.plan.line_vertices,
            "moduli": [MODULUS],
            "moment_orders": list(MOMENT_ORDERS),
            "token_map_version": TOKEN_MAP_VERSION,
            "config_sha256": self.config_sha256,
            "moments": list(self.moments),
            "evaluated_representatives": self.evaluated_representatives,
            "representative_evidence_sha256": self.representative_evidence_sha256,
        }
        return _canonical_sha256(record)

    def distinguished_from(self, other: NativeSecondMomentResult) -> bool:
        if not isinstance(other, NativeSecondMomentResult):
            raise TypeError("native moment results can only compare with each other")
        if self.plan.line_vertices != other.plan.line_vertices:
            return True
        descriptor = (
            (MODULUS,),
            MOMENT_ORDERS,
            TOKEN_MAP_VERSION,
            self.config_sha256,
        )
        other_descriptor = (
            (MODULUS,),
            MOMENT_ORDERS,
            TOKEN_MAP_VERSION,
            other.config_sha256,
        )
        if descriptor != other_descriptor:
            raise ValueError("native moment results have incomparable configurations")
        return self.moments != other.moments

    def to_dict(self) -> dict[str, object]:
        return {
            "modulus": MODULUS,
            "moment_orders": list(MOMENT_ORDERS),
            "token_map_version": TOKEN_MAP_VERSION,
            "config_sha256": self.config_sha256,
            "line_vertices": self.plan.line_vertices,
            "moments": list(self.moments),
            "moment_sha256": self.digest,
            "representative_evidence_sha256": self.representative_evidence_sha256,
            "representative_count": len(self.representative_ids),
            "nested_deviation_updates": self.nested_deviation_updates,
            "evaluated_representatives": self.evaluated_representatives,
            "first_color_palette": self.first_color_palette,
            "elapsed_seconds": self.elapsed_seconds,
            "peak_rss_bytes": self.peak_rss_bytes,
            "native_build_sha256": self.native_build_sha256,
            "plan": self.plan.to_dict(),
        }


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
            raise NativeSecondMomentError("native v1 indices require uint32")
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
        "moduli": [MODULUS],
        "moment_orders": list(MOMENT_ORDERS),
        "token_map_version": TOKEN_MAP_VERSION,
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
        or rows.shape != (len(identifiers), len(MOMENT_ORDERS))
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
    descriptor = np.asarray([len(identifiers_u32), len(MOMENT_ORDERS)], dtype="<u8")
    digest = hashlib.sha256(b"ilg-pair2/representative-row-moments/v1\0")
    digest.update(descriptor.tobytes())
    digest.update(identifiers_u32.tobytes(order="C"))
    digest.update(rows_u32.tobytes(order="C"))
    return digest.hexdigest()


def configure_native_library(library: ctypes.CDLL) -> None:
    library.ilg_pair2_abi_version.restype = ctypes.c_uint32
    library.ilg_pair2_modulus.restype = ctypes.c_uint32
    library.ilg_pair2_last_error.restype = ctypes.c_char_p
    library.ilg_pair2_public_token.argtypes = [_VOID, ctypes.c_uint32]
    library.ilg_pair2_public_token.restype = ctypes.c_uint32
    common = [
        ctypes.c_uint32,
        _VOID,
        ctypes.c_uint64,
        _VOID,
        _VOID,
        _VOID,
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
    ]
    library.ilg_pair2_evaluate.restype = ctypes.c_int
    if library.ilg_pair2_abi_version() != 1 or library.ilg_pair2_modulus() != MODULUS:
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
    output = np.empty(4, dtype=np.uint32)
    representative_ids = np.empty(point_orbits.orbit_count, dtype=np.uint32)
    representative_rows = np.empty((point_orbits.orbit_count, len(MOMENT_ORDERS)), dtype=np.uint32)
    metrics = np.empty(3, dtype=np.uint64)
    started = perf_counter()
    status = compiled.library.ilg_pair2_evaluate(
        *_native_arguments(problem, limits, endpoint_digest, orbit_digest, config_digest),
        ctypes.byref(plan_raw),
        _pointer(output),
        _pointer(representative_ids),
        _pointer(representative_rows),
        _pointer(metrics),
    )
    elapsed = perf_counter() - started
    if status:
        _raise_native(compiled.library, "native evaluation", status)
    moments = tuple(int(value) for value in output)
    if any(not 0 <= value < MODULUS for value in moments):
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
            int(weight) * int(representative_rows[orbit, moment])
            for orbit, weight in enumerate(point_orbits.sizes)
        )
        % MODULUS
        for moment in range(len(MOMENT_ORDERS))
    )
    if recomputed != moments:
        raise NativeSecondMomentError("native aggregate differs from representative row moments")
    peak_rss_bytes = _peak_rss_bytes()
    if peak_rss_bytes >= limits.max_rss_bytes:
        raise NativeSecondMomentError("native evaluation reached its live RSS cap")
    return NativeSecondMomentResult(
        moments=moments,  # type: ignore[arg-type]
        representative_ids=tuple(int(value) for value in representative_ids),
        representative_moments=tuple(
            tuple(int(value) for value in row) for row in representative_rows
        ),  # type: ignore[arg-type]
        plan=plan,
        nested_deviation_updates=int(metrics[0]),
        evaluated_representatives=int(metrics[1]),
        first_color_palette=int(metrics[2]),
        elapsed_seconds=elapsed,
        peak_rss_bytes=peak_rss_bytes,
        native_build_sha256=compiled.build_receipt.binding_sha256,
        config_sha256=config_sha256,
    )


def native_self_test(compiled: CompiledNativeSecondMoment) -> dict[str, object]:
    root = index_graph(
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)],
        nodes=range(5),
    )
    point_orbits = line_point_orbits_from_automorphisms(root, [])
    limits = NativeSecondMomentLimits(workers=2)
    native = evaluate_native_second_moments(
        root,
        point_orbits,
        compiled=compiled,
        limits=limits,
    )
    oracle = sparse_second_round_moments(
        root,
        point_orbits,
        moduli=(MODULUS,),
        moment_orders=MOMENT_ORDERS,
    )
    expected = tuple(int(value) for value in oracle.values[0])
    if native.moments != expected:
        raise AssertionError("native deterministic self-test differs from scalar oracle")
    colors = ((0, 2, 2, 2), (1, 5, 4, 1), (2, 3, 5, 0))
    token_probe: list[list[int]] = []
    for color in colors:
        payload = np.asarray(color, dtype=np.uint32)
        row = []
        for domain in (1, 2, 3):
            observed = int(compiled.library.ilg_pair2_public_token(_pointer(payload), domain))
            expected_token = public_signature_token(
                color,
                modulus=MODULUS,
                channel=0,
                domain=domain,
            )
            if observed != expected_token:
                raise AssertionError("native public token differs from scalar oracle")
            row.append(observed)
        token_probe.append(row)
    return {
        "root_vertices": root.order,
        "line_vertices": root.edge_count,
        "point_orbits": point_orbits.orbit_count,
        "workers": limits.workers,
        "modulus": MODULUS,
        "moment_orders": list(MOMENT_ORDERS),
        "token_map_version": TOKEN_MAP_VERSION,
        "config_sha256": native.config_sha256,
        "moments": list(native.moments),
        "representative_ids": list(native.representative_ids),
        "representative_moments": [list(row) for row in native.representative_moments],
        "representative_evidence_sha256": native.representative_evidence_sha256,
        "token_probe": token_probe,
        "nested_deviation_updates": native.nested_deviation_updates,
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
            limits = NativeSecondMomentLimits(workers=1)
            native = evaluate_native_second_moments(
                root,
                point_orbits,
                compiled=compiled,
                limits=limits,
            )
            oracle = sparse_second_round_moments(
                root,
                point_orbits,
                moduli=(MODULUS,),
                moment_orders=MOMENT_ORDERS,
            )
            if native.moments != tuple(int(value) for value in oracle.values[0]):
                raise AssertionError("randomized native/scalar differential failed")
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
) -> dict[str, object]:
    root, point_orbits = pair_shaped_synthetic_problem()
    limits = NativeSecondMomentLimits(workers=workers)
    result = evaluate_native_second_moments(
        root,
        point_orbits,
        compiled=compiled,
        limits=limits,
    )
    updates_per_second = result.nested_deviation_updates / result.elapsed_seconds
    pair_corrections = 3_469_155_678
    pair_row_states = 424_516_710
    measured_row_states = result.plan.representative_row_states
    correction_seconds = pair_corrections / updates_per_second
    row_seconds = result.elapsed_seconds * pair_row_states / measured_row_states
    return {
        "synthetic_only": True,
        "reads_brec": False,
        "automorphism_partition_is_exact": True,
        "root_vertices": root.order,
        "line_vertices": root.edge_count,
        "point_orbits": point_orbits.orbit_count,
        "workers": workers,
        "measured_seconds": result.elapsed_seconds,
        "measured_nested_deviation_updates": result.nested_deviation_updates,
        "nested_deviation_updates_per_second": updates_per_second,
        "projected_pair354_seconds_one_side": max(correction_seconds, row_seconds),
        "projection_method": (
            "maximum of correction-throughput and row-state linear projections; "
            "not a BREC runtime measurement"
        ),
        "moments": list(result.moments),
        "moment_sha256": result.digest,
        "representative_evidence_sha256": result.representative_evidence_sha256,
        "native_build_sha256": result.native_build_sha256,
        "peak_rss_bytes": result.peak_rss_bytes,
        "plan": result.plan.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--pair-shaped", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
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
            result["pair_shaped"] = pair_shaped_benchmark(compiled, workers=args.workers)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
