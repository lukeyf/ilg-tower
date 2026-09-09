"""ILG augmentations and the unaugmented root graph encoder.

``connected`` returns ``[encoder(L^r(G)), |V(G)|]`` on nonempty connected
simple graphs. Root order distinguishes both the Whitney pair and short paths
that disappear under iteration. ``general`` returns
``[encoder_root(G), encoder_top(L^r(G))]`` on arbitrary finite simple graphs.
Neither mode needs the component ledger used by ``LineGraphAdapter``.
``root`` evaluates the unchanged encoder on ``G`` at depth zero, returning
its native embedding without concatenation or an extra order coordinate.

Stable expressivity statements concern a sufficiently expressive encoder
family, not every trained parameter setting, width, or layer count. Backends
are prepared separately by ``build_line_backend``. Their provenance receipts
prevent accidental graph/depth mixups; they are not mathematical certificates
for arbitrary externally modified tensors.
"""

from __future__ import annotations

from typing import Literal, Protocol

import torch
from torch import Tensor, nn

from ..graphs import IndexedGraph
from .matrix_backend import root_graph_digest


class PreparedLineBackend(Protocol):
    """Metadata shared by dense and compressed factory-built backends."""

    order: int
    depth: int | None
    root_digest: str | None


def _connected_nonempty(graph: IndexedGraph) -> bool:
    if graph.order == 0:
        return False
    if graph.edge_count < graph.order - 1:
        return False
    parent = list(range(graph.order))

    def find(vertex: int) -> int:
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    components = graph.order
    for left, right in graph.iter_edges():
        first, second = find(left), find(right)
        if first != second:
            parent[first] = second
            components -= 1
    return components == 1


def _embedding(value: Tensor) -> Tensor:
    if (
        not isinstance(value, Tensor)
        or value.ndim != 1
        or value.numel() == 0
        or not value.is_floating_point()
    ):
        raise ValueError("each encoder must return one nonempty floating graph vector")
    return value


def append_exact_root_order(embedding: Tensor, root_order: int) -> Tensor:
    """Append root order only when its integer value is exactly representable.

    The original Python integer remains available as ``root_graph.order``;
    this function never silently rounds graph metadata in a low precision
    model. The guard uses the dtype's consecutive exact-integer range.
    """

    _embedding(embedding)
    if type(root_order) is not int or root_order < 0:
        raise ValueError("root_order must be a nonnegative integer")
    if root_order > int(2 / torch.finfo(embedding.dtype).eps):
        raise ValueError("root order exceeds the output dtype's exact-integer range")
    order = embedding.new_tensor([root_order])
    return torch.cat((embedding, order))


class UniversalLineAdapter(nn.Module):
    """Evaluate one existing encoder at prescribed line depth.

    ``encoder(backend)`` must return a graph vector, including on an empty
    carrier. ``connected`` requires a nonempty connected root, including
    paths, triangles and claws. Its appended root order is exact metadata,
    not a learned input feature. ``general`` permits disconnected and empty
    roots and requires a depth-zero backend when ``depth > 0``.

    General mode shares the registered encoder by default. A separate
    ``root_encoder`` may be supplied at positive depth. At depth zero the
    common encoder runs once and its vector is concatenated with itself;
    a distinct root encoder is therefore rejected at that depth.
    ``root`` is the unaugmented baseline: it requires depth zero and returns
    the encoder's single native graph vector.

    All backends must carry factory provenance for this exact labelled root
    and depth. Move them and the encoders to the same device before calling.
    Preparation and graph/domain checks are nondifferentiable preprocessing;
    gradients flow through both neural branches and any shared parameters.
    """

    def __init__(
        self,
        encoder: nn.Module,
        depth: int,
        mode: Literal["connected", "general", "root"] = "connected",
        *,
        root_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch.nn.Module")
        if type(depth) is not int or depth < 0:
            raise ValueError("depth must be a nonnegative integer")
        if mode not in ("connected", "general", "root"):
            raise ValueError("mode must be 'connected', 'general' or 'root'")
        if mode == "root" and depth != 0:
            raise ValueError("root mode requires depth zero")
        if root_encoder is not None and not isinstance(root_encoder, nn.Module):
            raise TypeError("root_encoder must be a torch.nn.Module")
        if root_encoder is not None and mode != "general":
            raise ValueError("a separate root encoder is only used in general mode")
        if depth == 0 and root_encoder is not None and root_encoder is not encoder:
            raise ValueError("depth zero evaluates one shared encoder exactly once")
        self.encoder = encoder
        self.root_encoder = None if root_encoder is encoder else root_encoder
        self.depth = depth
        self.mode = mode

    @staticmethod
    def _validate_backend(
        backend: PreparedLineBackend,
        root_graph: IndexedGraph,
        root_digest: str,
        depth: int,
    ) -> None:
        if getattr(backend, "root_digest", None) != root_digest:
            raise ValueError("backend provenance does not match the supplied root graph")
        if getattr(backend, "depth", None) != depth:
            raise ValueError("backend line depth does not match the requested branch")
        order = getattr(backend, "order", None)
        if type(order) is not int or order < 0:
            raise ValueError("backend order must be a nonnegative integer")
        expected = root_graph.order if depth == 0 else root_graph.edge_count
        if depth <= 1 and order != expected:
            raise ValueError("backend order disagrees with the root at this line depth")

    def forward(
        self,
        root_graph: IndexedGraph,
        top_backend: PreparedLineBackend,
        root_backend: PreparedLineBackend | None = None,
    ) -> Tensor:
        if not isinstance(root_graph, IndexedGraph):
            raise TypeError("root_graph must be an IndexedGraph")
        if self.mode == "connected" and not _connected_nonempty(root_graph):
            raise ValueError("connected mode requires a nonempty connected root graph")
        digest = root_graph_digest(root_graph)
        self._validate_backend(top_backend, root_graph, digest, self.depth)
        if root_backend is not None:
            self._validate_backend(root_backend, root_graph, digest, 0)
        if self.mode == "general" and self.depth > 0 and root_backend is None:
            raise ValueError("general mode at positive depth needs a root backend")

        top_value = _embedding(self.encoder(top_backend))
        if self.mode == "root":
            return top_value
        if self.mode == "connected":
            return append_exact_root_order(top_value, root_graph.order)
        if self.depth == 0:
            return torch.cat((top_value, top_value))
        root_model = self.encoder if self.root_encoder is None else self.root_encoder
        root_value = _embedding(root_model(root_backend))
        if root_value.device != top_value.device or root_value.dtype != top_value.dtype:
            raise ValueError("root and top embeddings must have matching device and dtype")
        return torch.cat((root_value, top_value))


__all__ = ["UniversalLineAdapter", "append_exact_root_order"]
