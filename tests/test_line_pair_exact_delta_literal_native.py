from __future__ import annotations

import ctypes
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ilg_tower.graphs import IndexedGraph, index_graph
from ilg_tower.line_pair_exact_delta import encode_canonical_literal_second_key
from ilg_tower.line_pair_second_round import (
    PUBLIC_MOMENT_MODULI,
    second_signature_fingerprint,
    sparse_second_round_signature,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "experiments/benchmarks/line_pair_exact_delta_literal_native.cpp"

_U8P = ctypes.POINTER(ctypes.c_uint8)
_U32P = ctypes.POINTER(ctypes.c_uint32)
_U64P = ctypes.POINTER(ctypes.c_uint64)
_I64P = ctypes.POINTER(ctypes.c_int64)


class _NativeLiteral:
    def __init__(self, library: ctypes.CDLL) -> None:
        self.library = library
        library.ilg_pair2_last_error.argtypes = []
        library.ilg_pair2_last_error.restype = ctypes.c_char_p
        library.ilg_pair2_exact_literal_emit.argtypes = [
            ctypes.c_uint32,
            _U32P,
            ctypes.c_uint64,
            _U32P,
            ctypes.c_uint32,
            _U32P,
            _U64P,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            _U64P,
            _U8P,
            ctypes.c_uint64,
            _U64P,
            ctypes.c_uint64,
        ]
        library.ilg_pair2_exact_literal_emit.restype = ctypes.c_int
        library.ilg_pair2_exact_literal_compare.argtypes = [
            ctypes.c_uint32,
            _U32P,
            ctypes.c_uint32,
            _U32P,
            ctypes.c_uint64,
            _U32P,
            _U32P,
            _U64P,
            ctypes.c_uint32,
            _U32P,
            _U64P,
            _U64P,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            _U32P,
            _U8P,
            ctypes.c_uint64,
            _U64P,
            _I64P,
            _U64P,
            ctypes.c_uint64,
        ]
        library.ilg_pair2_exact_literal_compare.restype = ctypes.c_int

    def error(self) -> str:
        value = self.library.ilg_pair2_last_error()
        return "" if value is None else value.decode("utf-8")


@pytest.fixture(scope="module")
def native(tmp_path_factory: pytest.TempPathFactory) -> _NativeLiteral:
    compiler = shutil.which("clang++")
    if compiler is None:
        pytest.skip("clang++ is required for the isolated native control")
    output = tmp_path_factory.mktemp("exact_literal_native") / "literal.dylib"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-DNDEBUG",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Wconversion",
            "-Wsign-conversion",
            "-Werror",
            str(SOURCE),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return _NativeLiteral(ctypes.CDLL(str(output)))


def _joint_key(signature: object) -> int:
    residues = [
        second_signature_fingerprint(signature, modulus=modulus, channel=channel)
        for channel, modulus in enumerate(PUBLIC_MOMENT_MODULI)
    ]
    return (
        (residues[0] * PUBLIC_MOMENT_MODULI[1] + residues[1])
        * PUBLIC_MOMENT_MODULI[2]
        + residues[2]
    )


def _endpoints(root: IndexedGraph) -> np.ndarray:
    return np.asarray(root.endpoints, dtype=np.uint32, order="C").reshape(-1)


def _emit(
    native: _NativeLiteral,
    root: IndexedGraph,
    representatives: np.ndarray,
    references: np.ndarray,
    joints: np.ndarray,
) -> list[bytes]:
    endpoints = _endpoints(root)
    offsets = np.zeros(len(references) + 1, dtype=np.uint64)
    payload = np.zeros(16 * 1024**2, dtype=np.uint8)
    metrics = np.zeros(32, dtype=np.uint64)
    code = native.library.ilg_pair2_exact_literal_emit(
        root.order,
        endpoints.ctypes.data_as(_U32P),
        root.edge_count,
        representatives.ctypes.data_as(_U32P),
        len(representatives),
        references.ctypes.data_as(_U32P),
        joints.ctypes.data_as(_U64P),
        len(references),
        1_000_000,
        1_000_000,
        len(payload),
        offsets.ctypes.data_as(_U64P),
        payload.ctypes.data_as(_U8P),
        len(payload),
        metrics.ctypes.data_as(_U64P),
        len(metrics),
    )
    assert code == 0, native.error()
    assert metrics[0] == len(references)
    assert metrics[1] == offsets[-1]
    assert metrics[9] == 2
    return [
        bytes(payload[int(offsets[index]) : int(offsets[index + 1])])
        for index in range(len(references))
    ]


def _all_singleton_inputs(
    root: IndexedGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[bytes]]:
    count = root.edge_count
    representatives = np.arange(count, dtype=np.uint32)
    references = np.arange(count * count, dtype=np.uint32)
    signatures = [
        sparse_second_round_signature(root, int(reference // count), int(reference % count))
        for reference in references
    ]
    joints = np.asarray([_joint_key(signature) for signature in signatures], dtype=np.uint64)
    literal = [encode_canonical_literal_second_key(signature) for signature in signatures]
    return representatives, references, joints, literal


def _compare(
    native: _NativeLiteral,
    left: IndexedGraph,
    right: IndexedGraph,
    representatives: np.ndarray,
    references: np.ndarray,
    left_joints: np.ndarray,
    right_joints: np.ndarray,
    weights: np.ndarray,
    *,
    memory_cap: int = 256 * 1024**2,
    work_cap: int = 10_000_000,
) -> tuple[int, np.ndarray, bytes, int, str]:
    left_endpoints = _endpoints(left)
    right_endpoints = _endpoints(right)
    distinguished = np.zeros(1, dtype=np.uint32)
    witness = np.zeros(1_000_000, dtype=np.uint8)
    witness_size = np.zeros(1, dtype=np.uint64)
    witness_delta = np.zeros(1, dtype=np.int64)
    metrics = np.zeros(32, dtype=np.uint64)
    code = native.library.ilg_pair2_exact_literal_compare(
        left.order,
        left_endpoints.ctypes.data_as(_U32P),
        right.order,
        right_endpoints.ctypes.data_as(_U32P),
        left.edge_count,
        representatives.ctypes.data_as(_U32P),
        representatives.ctypes.data_as(_U32P),
        weights.ctypes.data_as(_U64P),
        len(representatives),
        references.ctypes.data_as(_U32P),
        left_joints.ctypes.data_as(_U64P),
        right_joints.ctypes.data_as(_U64P),
        len(references),
        4,
        1_000_000,
        1_000_000,
        64 * 1024**2,
        work_cap,
        memory_cap,
        distinguished.ctypes.data_as(_U32P),
        witness.ctypes.data_as(_U8P),
        len(witness),
        witness_size.ctypes.data_as(_U64P),
        witness_delta.ctypes.data_as(_I64P),
        metrics.ctypes.data_as(_U64P),
        len(metrics),
    )
    return (
        code,
        metrics,
        bytes(witness[: int(witness_size[0])]),
        int(witness_delta[0]),
        native.error(),
    )


def test_native_literal_bytes_match_scalar_codec_on_varied_graphs(
    native: _NativeLiteral,
) -> None:
    roots = [
        index_graph(
            [(0, 1), (0, 5), (1, 2), (2, 3), (3, 4), (4, 5)],
            nodes=range(6),
        ),
        index_graph(
            [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)],
            nodes=range(6),
        ),
        index_graph(
            [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5)],
            nodes=range(6),
        ),
    ]
    for root in roots:
        representatives, references, joints, expected = _all_singleton_inputs(root)
        assert _emit(native, root, representatives, references, joints) == expected


def test_native_literal_codec_retains_common_counts_above_255(
    native: _NativeLiteral,
) -> None:
    root = index_graph([(0, leaf) for leaf in range(1, 261)], nodes=range(261))
    representatives = np.asarray([0], dtype=np.uint32)
    references = np.asarray([0], dtype=np.uint32)
    signature = sparse_second_round_signature(root, 0, 0)
    assert signature[0][3] == 259
    joints = np.asarray([_joint_key(signature)], dtype=np.uint64)
    assert _emit(native, root, representatives, references, joints) == [
        encode_canonical_literal_second_key(signature)
    ]


def test_native_rejects_unvalidated_fingerprint_histogram_distinction(
    native: _NativeLiteral,
) -> None:
    left = index_graph(
        [(0, 1), (0, 5), (1, 2), (2, 3), (3, 4), (4, 5)],
        nodes=range(6),
    )
    right = index_graph(
        [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)],
        nodes=range(6),
    )
    representatives, references, left_joints, left_literal = _all_singleton_inputs(left)
    _, _, right_joints, right_literal = _all_singleton_inputs(right)
    expected = Counter(left_literal)
    expected.subtract(right_literal)
    expected = Counter({key: value for key, value in expected.items() if value})
    assert expected
    code, _, _, _, error = _compare(
        native,
        left,
        right,
        representatives,
        references,
        left_joints,
        right_joints,
        np.ones(len(representatives), dtype=np.uint64),
    )
    assert code != 0
    assert "public-fingerprint routes differ" in error


def test_native_rejects_histogram_preserving_forged_fingerprint_routing(
    native: _NativeLiteral,
) -> None:
    root = index_graph(
        [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5)],
        nodes=range(6),
    )
    representatives, references, joints, _ = _all_singleton_inputs(root)
    distinct = next(
        (left, right)
        for left in range(len(joints))
        for right in range(left + 1, len(joints))
        if joints[left] != joints[right]
    )
    forged = joints.copy()
    forged[list(distinct)] = forged[list(reversed(distinct))]
    assert Counter(map(int, forged)) == Counter(map(int, joints))

    code, _, _, _, error = _compare(
        native,
        root,
        root,
        representatives,
        references,
        joints,
        forged,
        np.ones(len(representatives), dtype=np.uint64),
    )
    assert code != 0
    assert "does not reproduce the supplied public joint fingerprint" in error


def test_native_literal_comparison_is_canonical_under_relabelling(
    native: _NativeLiteral,
) -> None:
    left = index_graph(
        [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5)],
        nodes=range(6),
    )
    permutation = {0: 5, 1: 2, 2: 4, 3: 0, 4: 3, 5: 1}
    right = index_graph(
        [(permutation[u], permutation[v]) for u, v in left.iter_edges()],
        nodes=range(6),
    )
    representatives, references, left_joints, left_literal = _all_singleton_inputs(left)
    _, _, right_joints, right_literal = _all_singleton_inputs(right)
    assert Counter(left_literal) == Counter(right_literal)
    code, metrics, witness, witness_delta, error = _compare(
        native,
        left,
        right,
        representatives,
        references,
        left_joints,
        right_joints,
        np.ones(len(representatives), dtype=np.uint64),
    )
    assert code == 0, error
    assert metrics[0] == 0
    assert metrics[8] == metrics[9] == len(references)
    assert metrics[28] == 1
    assert witness == b""
    assert witness_delta == 0


def test_native_literal_route_rejects_bad_fingerprint_and_preflights_caps(
    native: _NativeLiteral,
) -> None:
    root = index_graph(
        [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5)],
        nodes=range(6),
    )
    representatives, references, joints, _ = _all_singleton_inputs(root)
    forged = joints.copy()
    forged[0] ^= np.uint64(1)
    with pytest.raises(AssertionError, match="fingerprint"):
        _emit(native, root, representatives, references, forged)

    weights = np.ones(len(representatives), dtype=np.uint64)
    code, _, _, _, error = _compare(
        native,
        root,
        root,
        representatives,
        references,
        joints,
        joints,
        weights,
        work_cap=1,
    )
    assert code != 0
    assert "work crosses hard cap" in error

    code, _, _, _, error = _compare(
        native,
        root,
        root,
        representatives,
        references,
        joints,
        joints,
        weights,
        memory_cap=1,
    )
    assert code != 0
    assert "payload crosses memory cap" in error
