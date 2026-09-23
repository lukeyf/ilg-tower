"""Atomic relation encodings for pair-state neural backbones."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def _torch():
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "PyTorch is required for ilg_tower.neural; install `ilg-tower[neural]`."
        ) from exc
    return torch


def relation_codes_from_adjacency(adjacency: Tensor) -> Tensor:
    """Return ``0=same, 1=adjacent, 2=distinct-nonadjacent`` codes."""

    torch = _torch()
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    order = int(adjacency.shape[0])
    adjacent = adjacency.to(dtype=torch.bool)
    if not torch.equal(adjacent, adjacent.transpose(0, 1)):
        raise ValueError("adjacency must be symmetric")
    if bool(torch.diagonal(adjacent).any()):
        raise ValueError("loops are not supported")
    codes = torch.full(
        (order, order),
        2,
        dtype=torch.long,
        device=adjacency.device,
    )
    codes.masked_fill_(adjacent, 1)
    codes.fill_diagonal_(0)
    return codes


def relation_codes_from_endpoints(endpoint_rows: Tensor) -> Tensor:
    """Derive line-graph relations from ``[N,2]`` integer endpoint labels.

    Rows represent distinct loopless edges; either endpoint orientation is
    accepted. Floating labels must be indexed first, never truncated to ints.
    """

    torch = _torch()
    if endpoint_rows.ndim != 2 or endpoint_rows.shape[1] != 2:
        raise ValueError("endpoint_rows must have shape [N, 2]")
    if endpoint_rows.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("endpoint_rows must contain integer endpoint labels")
    endpoint_rows = endpoint_rows.to(dtype=torch.long)
    normalized = endpoint_rows.sort(dim=1).values
    if bool((normalized[:, 0] == normalized[:, 1]).any()):
        raise ValueError("loops are not supported")
    if len(torch.unique(normalized, dim=0)) != len(normalized):
        raise ValueError("duplicate edges are not allowed")
    left = endpoint_rows[:, None, :]
    right = endpoint_rows[None, :, :]
    incident = (left[..., :, None] == right[..., None, :]).any(dim=(-1, -2))
    order = int(endpoint_rows.shape[0])
    codes = (
        torch.where(
            incident,
            torch.ones((), dtype=torch.long, device=endpoint_rows.device),
            torch.full((), 2, dtype=torch.long, device=endpoint_rows.device),
        )
        .expand(order, order)
        .clone()
    )
    codes.fill_diagonal_(0)
    return codes


__all__ = ["relation_codes_from_adjacency", "relation_codes_from_endpoints"]
