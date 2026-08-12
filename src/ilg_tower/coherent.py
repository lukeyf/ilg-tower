"""Exact adaptive pair-refinement kernels for paper 3-WL.

For a pair state ``(i, j)``, folklore 2-WL aggregates the multiset

``{(color(g, j), color(i, g)) : g in V}``.

The multiplicity of the message ``(a, b)`` is the matrix product entry

``N[a, b](i, j) = (B[b] @ A[a])[i, j]``,

where ``A[a][g, j]`` and ``B[b][i, g]`` are the indicator matrices of color
``a`` and color ``b``.  Consequently, the complete count table is a
collision-free encoding of the sorted message multiset.  This module exposes
both exact routes and an adaptive dispatcher whose decision uses only the
incoming number of colors.

The count route uses row chunks and reconstructs the final color row and
column from exact marginals, reducing the products from ``C**2`` to
``(C - 1)**2``.  Float64 GEMM is used only when every binary dot product has
length at most ``2**53``; all intermediate sums are then exactly representable
integers.  An exact uint64 accumulation fallback is available beyond that
guard (and can also be requested explicitly).
"""

from __future__ import annotations

import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

PairRoundBackend = Literal["adaptive", "count", "multiset"]
SelectedPairRoundBackend = Literal["count", "multiset"]
CountAccumulator = Literal["auto", "float64", "uint64"]
SelectedCountAccumulator = Literal["float64", "uint64"]

FLOAT64_EXACT_INTEGER_MAX = 2**53
UINT64_MAX = int(np.iinfo(np.uint64).max)
UINT32_MAX = int(np.iinfo(np.uint32).max)

# Conservative configurable default. Calibrate it for a target machine and
# carrier regime with ``experiments.scaling.run_coherent``.
DEFAULT_COUNT_COLOR_LIMIT = 8

# Bound the accumulator-sized output of one broadcasted count matmul.  This
# still batches several right-color planes when profitable without retaining
# the complete (C-1)^2 accumulator table on a large carrier.
_COUNT_PRODUCT_TILE_BYTES = 512 * 1024


class PairSignatureLimitError(RuntimeError):
    """The configured storage limit for unique exact signatures was exceeded."""


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class PairKernelConfig:
    """Configuration for one exact joint pair-refinement round.

    ``count_color_limit`` is deliberately a palette threshold rather than an
    output-sensitive heuristic: adaptive routing must be decided from the
    incoming partition.  ``row_chunk_size`` bounds count-route target rows and
    multiset-route target columns.  The default is conservative because the
    dense count route stores ``C**2`` counts for each state in one row chunk.
    """

    backend: PairRoundBackend = "adaptive"
    count_color_limit: int = DEFAULT_COUNT_COLOR_LIMIT
    row_chunk_size: int = 32
    accumulator: CountAccumulator = "auto"
    max_signature_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.backend not in {"adaptive", "count", "multiset"}:
            raise ValueError("backend must be 'adaptive', 'count', or 'multiset'")
        if self.accumulator not in {"auto", "float64", "uint64"}:
            raise ValueError("accumulator must be 'auto', 'float64', or 'uint64'")
        _require_int("count_color_limit", self.count_color_limit)
        _require_int("row_chunk_size", self.row_chunk_size, minimum=1)
        if self.max_signature_bytes is not None:
            _require_int("max_signature_bytes", self.max_signature_bytes)


@dataclass(frozen=True, slots=True)
class PairRoundResult:
    """The jointly colored result of one exact pair-refinement round."""

    colors: tuple[np.ndarray, np.ndarray]
    color_count: int
    backend: SelectedPairRoundBackend
    incoming_color_count: int
    accumulator: SelectedCountAccumulator | None
    row_chunk_size: int
    estimated_workspace_bytes: int
    route_reason: str
    unique_signature_bytes: int


def select_pair_backend(
    incoming_color_count: int,
    config: PairKernelConfig | None = None,
) -> SelectedPairRoundBackend:
    """Select a round backend using only the incoming palette size."""

    _require_int("incoming_color_count", incoming_color_count)
    config = config or PairKernelConfig()
    if config.backend == "adaptive":
        return "count" if incoming_color_count <= config.count_color_limit else "multiset"
    return config.backend


def choose_count_accumulator(
    max_order: int,
    requested: CountAccumulator = "auto",
) -> SelectedCountAccumulator:
    """Choose an accumulator without silently relying on rounded counts.

    A binary float64 dot product of length at most ``2**53`` has integral
    partial sums in the exactly representable range.  Above that limit,
    ``auto`` selects uint64.  Explicit float64 requests beyond the guard fail
    rather than weakening exactness.
    """

    _require_int("max_order", max_order)
    if requested not in {"auto", "float64", "uint64"}:
        raise ValueError("requested must be 'auto', 'float64', or 'uint64'")
    if max_order > UINT64_MAX:
        raise ValueError("an exact uint64 count cannot represent max_order")
    if requested == "float64":
        if max_order > FLOAT64_EXACT_INTEGER_MAX:
            raise ValueError("float64 count accumulation requires max_order <= 2**53")
        return "float64"
    if requested == "uint64":
        return "uint64"
    return "float64" if max_order <= FLOAT64_EXACT_INTEGER_MAX else "uint64"


def _validate_color_matrices(
    matrices: Sequence[np.ndarray],
    incoming_color_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(matrices) != 2:
        raise ValueError("joint pair refinement requires exactly two color matrices")
    validated: list[np.ndarray] = []
    for graph_index, value in enumerate(matrices):
        matrix = np.asarray(value)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"color matrix {graph_index} must be square")
        if matrix.dtype.kind not in {"i", "u"}:
            raise ValueError(f"color matrix {graph_index} must have an integer dtype")
        if matrix.size:
            if matrix.dtype.kind == "i" and int(matrix.min()) < 0:
                raise ValueError("colors must be nonnegative")
            if incoming_color_count == 0 or int(matrix.max()) >= incoming_color_count:
                raise ValueError("every color must be smaller than incoming_color_count")
        validated.append(matrix.astype(np.uint64, copy=False))
    return validated[0], validated[1]


def _checked_difference(total: np.ndarray, used: np.ndarray) -> np.ndarray:
    total = np.broadcast_to(total, used.shape)
    if np.any(used > total):
        raise ArithmeticError("count-table marginal reconstruction became negative")
    return total - used


def _count_dtype(max_order: int) -> np.dtype[np.unsignedinteger]:
    """Choose one joint count payload dtype for both compared graphs."""

    if max_order <= int(np.iinfo(np.uint8).max):
        return np.dtype("<u1")
    if max_order <= int(np.iinfo(np.uint16).max):
        return np.dtype("<u2")
    if max_order <= UINT32_MAX:
        return np.dtype("<u4")
    return np.dtype("<u8")


def _count_color_batch_size(
    order: int,
    reduced_colors: int,
    chunk_rows: int,
    accumulator_bytes: int,
) -> int:
    if reduced_colors == 0 or order == 0 or chunk_rows == 0:
        return 0
    bytes_per_right_color = reduced_colors * chunk_rows * order * accumulator_bytes
    return max(
        1,
        min(reduced_colors, _COUNT_PRODUCT_TILE_BYTES // bytes_per_right_color),
    )


def estimate_pair_workspace_bytes(
    orders: Sequence[int],
    incoming_color_count: int,
    *,
    backend: SelectedPairRoundBackend,
    row_chunk_size: int = 32,
    accumulator: CountAccumulator = "auto",
) -> int:
    """Conservatively estimate temporary numeric bytes for one pair round.

    Input/output colors, retained signature keys, and Python object overhead
    are excluded.  Graph streams are consumed sequentially, so this is the
    larger per-graph workspace rather than their sum.
    """

    _require_int("incoming_color_count", incoming_color_count)
    _require_int("row_chunk_size", row_chunk_size, minimum=1)
    if backend not in {"count", "multiset"}:
        raise ValueError("backend must be 'count' or 'multiset'")
    normalized_orders = tuple(_require_int("order", order) for order in orders)
    if not normalized_orders:
        return 0
    order = max(normalized_orders)
    if order == 0:
        return 0
    if backend == "multiset":
        if incoming_color_count**2 <= UINT64_MAX:
            packed_bytes = (
                np.dtype(np.uint32).itemsize
                if incoming_color_count**2 <= UINT32_MAX
                else np.dtype(np.uint64).itemsize
            )
            target_columns = min(order, row_chunk_size)
            # For one fixed target row the implementation builds and sorts a
            # [q,N] packed-message tile covering q target columns.  Reserve a
            # second tile for implementation-dependent sort workspace even
            # though NumPy's current in-place quicksort normally uses less.
            # Exact signature keys are accounted for separately.
            return 2 * target_columns * order * packed_bytes + 2 * order * packed_bytes
        # The astronomically large-palette route cannot pack a color pair in
        # uint64.  It deliberately retains the scalar lexicographic fallback,
        # whose numeric working set is two color vectors, a permutation, and a
        # two-column payload.
        return 32 * order

    selected_accumulator = choose_count_accumulator(order, accumulator)
    accumulator_bytes = np.dtype(
        np.float64 if selected_accumulator == "float64" else np.uint64
    ).itemsize
    count_bytes = _count_dtype(order).itemsize
    colors = incoming_color_count
    reduced = max(0, colors - 1)
    chunk_rows = min(order, row_chunk_size)
    color_batch_size = _count_color_batch_size(
        order,
        reduced,
        chunk_rows,
        accumulator_bytes,
    )
    plane_bytes = colors * order**2 * accumulator_bytes
    marginal_bytes = 2 * order * colors * np.dtype(np.uint64).itemsize
    count_chunk_bytes = chunk_rows * order * colors**2 * count_bytes
    stacked_left_bytes = reduced * chunk_rows * order * accumulator_bytes
    # Float verification may retain the GEMM output, rounded copy, and uint64
    # copy simultaneously. Keep the same factor for integer accumulation as a
    # conservative implementation-independent reserve.
    product_bytes = 3 * color_batch_size * reduced * chunk_rows * order * accumulator_bytes
    reconstruction_bytes = 4 * chunk_rows * order * np.dtype(np.uint64).itemsize
    return (
        plane_bytes
        + marginal_bytes
        + count_chunk_bytes
        + stacked_left_bytes
        + product_bytes
        + reconstruction_bytes
    )


def _integer_product(block: np.ndarray, right: np.ndarray, *, floating: bool) -> np.ndarray:
    product = block @ right
    if not floating:
        return product.astype(np.uint64, copy=False)

    if not np.all(np.isfinite(product)):
        raise ArithmeticError("float64 GEMM produced a non-finite count")
    rounded = np.rint(product)
    if not np.array_equal(product, rounded):
        raise ArithmeticError("float64 GEMM produced a non-integral count")
    return rounded.astype(np.uint64)


def _integer_sum(values: np.ndarray, *, axis: int, floating: bool) -> np.ndarray:
    counts = values.sum(axis=axis)
    if not floating:
        return counts.astype(np.uint64, copy=False)
    if not np.all(np.isfinite(counts)):
        raise ArithmeticError("float64 reduction produced a non-finite count")
    rounded = np.rint(counts)
    if not np.array_equal(counts, rounded):
        raise ArithmeticError("float64 reduction produced a non-integral count")
    return rounded.astype(np.uint64)


def _count_signature_chunks(
    colors: np.ndarray,
    incoming_color_count: int,
    *,
    row_chunk_size: int,
    accumulator: SelectedCountAccumulator,
    count_dtype: np.dtype[np.unsignedinteger],
) -> Iterator[tuple[int, bytes]]:
    """Yield flattened state indices and exact count-table signatures."""

    order = colors.shape[0]
    if order == 0:
        return

    color_count = incoming_color_count
    dtype = np.float64 if accumulator == "float64" else np.uint64
    floating = accumulator == "float64"
    palette = np.arange(color_count, dtype=np.uint64)
    planes = (colors[None, :, :] == palette[:, None, None]).astype(dtype, copy=False)

    # Reuse the persistent indicator planes instead of materializing another
    # C-by-n-by-n Boolean array just to obtain the marginals.
    row_marginals = _integer_sum(planes, axis=2, floating=floating).T
    column_marginals = _integer_sum(planes, axis=1, floating=floating).T

    reduced_colors = max(0, color_count - 1)
    for row_start in range(0, order, row_chunk_size):
        row_stop = min(order, row_start + row_chunk_size)
        chunk_rows = row_stop - row_start
        counts = np.empty(
            (chunk_rows, order, color_count, color_count),
            dtype=count_dtype,
        )

        if color_count == 1:
            counts[:, :, 0, 0] = order
        elif color_count > 1:
            # Stack all B_b row blocks into one tall left operand, then
            # broadcast it across tiles of A_a planes.  Each matmul call covers
            # every b and several a values while the output tile remains
            # bounded on large carriers.
            left = planes[:reduced_colors, row_start:row_stop, :]
            left = left.reshape(reduced_colors * chunk_rows, order)
            color_batch_size = _count_color_batch_size(
                order,
                reduced_colors,
                chunk_rows,
                np.dtype(dtype).itemsize,
            )
            for color_start in range(0, reduced_colors, color_batch_size):
                color_stop = min(reduced_colors, color_start + color_batch_size)
                if color_stop - color_start == 1:
                    # Keep a large-carrier singleton tile as a conventional
                    # 2-D GEMM; adding length-one batch axes only increases
                    # dispatcher and allocator overhead on common BLAS builds.
                    product = _integer_product(
                        left,
                        planes[color_start],
                        floating=floating,
                    )
                    product = product.reshape(reduced_colors, chunk_rows, order)
                    counts[:, :, color_start, :reduced_colors] = product.transpose(1, 2, 0)
                    continue
                else:
                    product = _integer_product(
                        left[None, :, :],
                        planes[color_start:color_stop],
                        floating=floating,
                    )
                # product is indexed by (a-in-tile, b, local_i, j).
                product = product.reshape(
                    color_stop - color_start,
                    reduced_colors,
                    chunk_rows,
                    order,
                )
                counts[:, :, color_start:color_stop, :reduced_colors] = product.transpose(
                    2, 3, 0, 1
                )

            last = reduced_colors
            for color_a in range(reduced_colors):
                used = counts[:, :, color_a, :reduced_colors].sum(axis=-1)
                total = column_marginals[:, color_a][None, :]
                counts[:, :, color_a, last] = _checked_difference(total, used)

            for color_b in range(reduced_colors):
                used = counts[:, :, :reduced_colors, color_b].sum(axis=-1)
                total = row_marginals[row_start:row_stop, color_b][:, None]
                counts[:, :, last, color_b] = _checked_difference(total, used)

            used = counts[:, :, :reduced_colors, last].sum(axis=-1)
            total = row_marginals[row_start:row_stop, last][:, None]
            counts[:, :, last, last] = _checked_difference(total, used)

        for local_i in range(chunk_rows):
            row = row_start + local_i
            for column in range(order):
                old_color = int(colors[row, column])
                table = counts[local_i, column]
                signature = struct.pack("<Q", old_color) + table.tobytes()
                yield row * order + column, signature


def _unpacked_multiset_signatures(
    colors: np.ndarray,
) -> Iterator[tuple[int, bytes]]:
    """Yield exact signatures when one color pair cannot fit in uint64."""

    order = colors.shape[0]
    for row in range(order):
        for column in range(order):
            first = colors[:, column]
            second = colors[row, :]
            permutation = np.lexsort((second, first))
            payload = np.empty((order, 2), dtype="<u8")
            payload[:, 0] = first[permutation]
            payload[:, 1] = second[permutation]
            signature = struct.pack("<Q", int(colors[row, column])) + payload.tobytes()
            yield row * order + column, signature


def _multiset_signature_chunks(
    colors: np.ndarray,
    incoming_color_count: int,
    *,
    row_chunk_size: int,
) -> Iterator[tuple[int, bytes]]:
    """Yield exact sorted-message signatures from vectorized row tiles.

    For each target row, broadcasting constructs ``q`` replacement multisets
    as one ``[q,N]`` tile and NumPy sorts them along the replacement axis in
    compiled code.  Grouping still uses the complete byte payload, so neither
    a digest nor a candidate hash can merge unequal signatures.

    If ``C**2`` does not fit in uint64, packing itself would be lossy.  That
    unreachable-under-normal-resource-limits case uses the explicit two-column
    lexicographic representation instead.
    """

    order = colors.shape[0]
    if order == 0:
        return
    if incoming_color_count**2 > UINT64_MAX:
        yield from _unpacked_multiset_signatures(colors)
        return

    payload_dtype = np.dtype("<u4" if incoming_color_count**2 <= UINT32_MAX else "<u8")
    for row in range(order):
        for column_start in range(0, order, row_chunk_size):
            column_stop = min(order, column_start + row_chunk_size)
            target_columns = column_stop - column_start
            messages = np.empty((target_columns, order), dtype=payload_dtype)
            # Axis convention is [local_j, g].  Every entry is
            # c(g,j) * C + c(i,g), an injective ordered-pair packing.
            np.multiply(
                colors[:, column_start:column_stop].T,
                incoming_color_count,
                out=messages,
                casting="unsafe",
            )
            np.add(
                messages,
                colors[row, None, :],
                out=messages,
                casting="unsafe",
            )
            messages.sort(axis=-1)

            for local_j in range(target_columns):
                column = column_start + local_j
                signature = (
                    struct.pack("<Q", int(colors[row, column])) + messages[local_j].tobytes()
                )
                yield row * order + column, signature


def _joint_canonicalize(
    matrices: tuple[np.ndarray, np.ndarray],
    signature_streams: Sequence[Iterator[tuple[int, bytes]]],
    *,
    max_signature_bytes: int | None,
) -> tuple[tuple[np.ndarray, np.ndarray], int, int]:
    namespace: dict[bytes, int] = {}
    outputs = tuple(np.empty(matrix.shape, dtype=np.uint64) for matrix in matrices)
    unique_signature_bytes = 0

    for output, stream in zip(outputs, signature_streams, strict=True):
        output_flat = output.reshape(-1)
        for state_index, signature in stream:
            assigned = namespace.get(signature)
            if assigned is None:
                assigned = len(namespace) + 1
                namespace[signature] = assigned
                unique_signature_bytes += len(signature)
                if max_signature_bytes is not None and unique_signature_bytes > max_signature_bytes:
                    raise PairSignatureLimitError(
                        "unique pair-round signatures need more than "
                        f"{max_signature_bytes / 2**20:.1f} MiB"
                    )
            output_flat[state_index] = assigned

    canonical = {namespace[signature]: color for color, signature in enumerate(sorted(namespace))}
    remap = np.empty(len(namespace) + 1, dtype=np.uint64)
    remap[0] = 0
    for provisional, color in canonical.items():
        remap[provisional] = color
    return (
        (remap[outputs[0]], remap[outputs[1]]),
        len(namespace),
        unique_signature_bytes,
    )


def refine_joint_pair_round(
    matrices: Sequence[np.ndarray],
    incoming_color_count: int,
    *,
    config: PairKernelConfig | None = None,
) -> PairRoundResult:
    """Refine two pair-color matrices exactly in one shared namespace.

    The returned color numbers are canonical within the selected encoding.
    Count and multiset encodings can choose different numbers, but induce the
    same partition.  No digest is used for a refinement decision: dictionary
    hashing is followed by full bytes equality, so collisions cannot merge
    unequal signatures.
    """

    _require_int("incoming_color_count", incoming_color_count)
    config = config or PairKernelConfig()
    validated = _validate_color_matrices(matrices, incoming_color_count)
    selected = select_pair_backend(incoming_color_count, config)

    accumulator: SelectedCountAccumulator | None = None
    if selected == "count":
        max_order = max(matrix.shape[0] for matrix in validated)
        accumulator = choose_count_accumulator(
            max_order,
            config.accumulator,
        )
        count_dtype = _count_dtype(max_order)
        streams = tuple(
            _count_signature_chunks(
                matrix,
                incoming_color_count,
                row_chunk_size=config.row_chunk_size,
                accumulator=accumulator,
                count_dtype=count_dtype,
            )
            for matrix in validated
        )
    else:
        streams = tuple(
            _multiset_signature_chunks(
                matrix,
                incoming_color_count,
                row_chunk_size=config.row_chunk_size,
            )
            for matrix in validated
        )

    colors, color_count, signature_bytes = _joint_canonicalize(
        validated,
        streams,
        max_signature_bytes=config.max_signature_bytes,
    )
    workspace_bytes = estimate_pair_workspace_bytes(
        tuple(matrix.shape[0] for matrix in validated),
        incoming_color_count,
        backend=selected,
        row_chunk_size=config.row_chunk_size,
        accumulator=config.accumulator,
    )
    return PairRoundResult(
        colors=colors,
        color_count=color_count,
        backend=selected,
        incoming_color_count=incoming_color_count,
        accumulator=accumulator,
        row_chunk_size=config.row_chunk_size,
        estimated_workspace_bytes=workspace_bytes,
        route_reason="palette" if config.backend == "adaptive" else "forced",
        unique_signature_bytes=signature_bytes,
    )


__all__ = [
    "CountAccumulator",
    "DEFAULT_COUNT_COLOR_LIMIT",
    "FLOAT64_EXACT_INTEGER_MAX",
    "PairKernelConfig",
    "PairRoundBackend",
    "PairRoundResult",
    "PairSignatureLimitError",
    "SelectedCountAccumulator",
    "SelectedPairRoundBackend",
    "choose_count_accumulator",
    "estimate_pair_workspace_bytes",
    "refine_joint_pair_round",
    "select_pair_backend",
]
