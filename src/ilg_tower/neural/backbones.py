"""Paper-defined pair GNNs over interchangeable dense or orbital matrix operations.

PPGN++ follows Puny et al. (ICML 2023), Equation (10), with explicit
diagonal/off-diagonal MLPs. G2N2 follows Piquenot et al. (ICLR 2024),
Equations (3)--(4). Neither encoder adds higher-degree polynomial features.
See ``docs/BACKBONE_IMPLEMENTATIONS.md`` for source pins and guarantee scope.
"""

from __future__ import annotations

from typing import Literal, Protocol

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

Normalization = Literal["none", "layernorm"]
ReadoutLayers = Literal["all", "last"]


class MatrixBackend(Protocol):
    """The neural operations supplied by ``matrix_backend`` implementations.

    Pair and vertex states have a last feature axis. The leading axes may
    index individual pairs/vertices or symmetry orbits; reductions and products
    must supply the corresponding exact multiplicities.
    """

    order: int
    pair_state_count: int
    node_state_count: int

    def atomic_features(self, *, dtype: torch.dtype, device: torch.device) -> Tensor: ...

    def diagonal_mask(self, *, dtype: torch.dtype, device: torch.device) -> Tensor: ...

    def node_ones(self, channels: int, *, dtype: torch.dtype, device: torch.device) -> Tensor: ...

    def matmul(self, left: Tensor, right: Tensor) -> Tensor: ...

    def transpose(self, pairs: Tensor) -> Tensor: ...

    def diagonal(self, pairs: Tensor) -> Tensor: ...

    def diagonal_embed(self, nodes: Tensor) -> Tensor: ...

    def matvec(self, pairs: Tensor, nodes: Tensor) -> Tensor: ...

    def pair_pool(self, pairs: Tensor) -> Tensor: ...

    def node_pool(self, nodes: Tensor) -> Tensor: ...


def _positive(name: str, value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _normalizer(channels: int, normalization: Normalization) -> nn.Module:
    if normalization == "none":
        return nn.Identity()
    if normalization == "layernorm":
        return nn.LayerNorm(channels)
    raise ValueError("normalization must be 'none' or 'layernorm'")


def _mlp(in_channels: int, hidden_channels: int, out_channels: int) -> nn.Sequential:
    """One hidden layer, unrestricted final affine map, ReLU activation."""
    return nn.Sequential(
        nn.Linear(in_channels, hidden_channels),
        nn.ReLU(),
        nn.Linear(hidden_channels, out_channels),
    )


class DiagonalOffDiagonalMLP(nn.Module):
    """Two independent pointwise maps selected by the structural diagonal."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int) -> None:
        super().__init__()
        for name, value in (
            ("in_channels", in_channels),
            ("hidden_channels", hidden_channels),
            ("out_channels", out_channels),
        ):
            _positive(name, value)
        self.diagonal = _mlp(in_channels, hidden_channels, out_channels)
        self.off_diagonal = _mlp(in_channels, hidden_channels, out_channels)

    def forward(self, states: Tensor, diagonal_mask: Tensor) -> Tensor:
        # Both branches are evaluated independently of orbit or vertex indices.
        return torch.where(diagonal_mask.bool(), self.diagonal(states), self.off_diagonal(states))


class PPGNPlusPlusLayer(nn.Module):
    """Equation (10): transpose-aware products and separate diagonal MLPs."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        product_channels: int | None = None,
        mlp_hidden_dim: int | None = None,
        normalization: Normalization = "none",
    ) -> None:
        super().__init__()
        self.in_channels = _positive("in_channels", in_channels)
        self.out_channels = _positive("out_channels", out_channels)
        self.product_channels = _positive(
            "product_channels", out_channels if product_channels is None else product_channels
        )
        width = _positive(
            "mlp_hidden_dim", out_channels if mlp_hidden_dim is None else mlp_hidden_dim
        )
        self.left = DiagonalOffDiagonalMLP(2 * in_channels, width, self.product_channels)
        self.right = DiagonalOffDiagonalMLP(in_channels, width, self.product_channels)
        self.update = DiagonalOffDiagonalMLP(
            self.product_channels + in_channels, width, out_channels
        )
        self.normalization = normalization
        self.norm = _normalizer(out_channels, normalization)

    def forward(self, pairs: Tensor, backend: MatrixBackend) -> Tensor:
        if pairs.shape[-1] != self.in_channels:
            raise ValueError("pair feature dimension does not match layer input")
        diag = backend.diagonal_mask(dtype=pairs.dtype, device=pairs.device)
        left = self.left(torch.cat((pairs, backend.transpose(pairs)), dim=-1), diag)
        right = self.right(pairs, diag)
        product = backend.matmul(left, right)
        return self.norm(self.update(torch.cat((product, pairs), dim=-1), diag))


class G2N2Layer(nn.Module):
    """Equations (3)--(4), updating both memories from their old values.

    Product, Hadamard, diagonal and matrix-vector branch widths are independent.
    The linear branch maps have no bias; the selection MLPs include biases.
    """

    def __init__(
        self,
        pair_in_channels: int,
        node_in_channels: int,
        pair_out_channels: int,
        node_out_channels: int,
        *,
        product_channels: int | None = None,
        hadamard_channels: int | None = None,
        diagonal_channels: int | None = None,
        matvec_channels: int | None = None,
        mlp_hidden_dim: int | None = None,
        normalization: Normalization = "none",
    ) -> None:
        super().__init__()
        self.pair_in_channels = _positive("pair_in_channels", pair_in_channels)
        self.node_in_channels = _positive("node_in_channels", node_in_channels)
        self.pair_out_channels = _positive("pair_out_channels", pair_out_channels)
        self.node_out_channels = _positive("node_out_channels", node_out_channels)
        widths = {
            "product_channels": product_channels,
            "hadamard_channels": hadamard_channels,
            "diagonal_channels": diagonal_channels,
            "matvec_channels": matvec_channels,
        }
        for name, value in widths.items():
            default = node_out_channels if name == "matvec_channels" else pair_out_channels
            setattr(self, name, _positive(name, default if value is None else value))
        hidden = _positive(
            "mlp_hidden_dim",
            max(pair_out_channels, node_out_channels) if mlp_hidden_dim is None else mlp_hidden_dim,
        )
        self.product_left = nn.Linear(pair_in_channels, self.product_channels, bias=False)
        self.product_right = nn.Linear(pair_in_channels, self.product_channels, bias=False)
        self.hadamard_left = nn.Linear(pair_in_channels, self.hadamard_channels, bias=False)
        self.hadamard_right = nn.Linear(pair_in_channels, self.hadamard_channels, bias=False)
        self.diagonal_map = nn.Linear(node_in_channels, self.diagonal_channels, bias=False)
        self.matvec_pairs = nn.Linear(pair_in_channels, self.matvec_channels, bias=False)
        self.matvec_nodes = nn.Linear(node_in_channels, self.matvec_channels, bias=False)
        self.pair_update = _mlp(
            pair_in_channels
            + self.product_channels
            + self.hadamard_channels
            + self.diagonal_channels,
            hidden,
            pair_out_channels,
        )
        self.node_update = _mlp(node_in_channels + self.matvec_channels, hidden, node_out_channels)
        self.normalization = normalization
        self.pair_norm = _normalizer(pair_out_channels, normalization)
        self.node_norm = _normalizer(node_out_channels, normalization)

    def forward(
        self, pairs: Tensor, nodes: Tensor, backend: MatrixBackend
    ) -> tuple[Tensor, Tensor]:
        if pairs.shape[-1] != self.pair_in_channels:
            raise ValueError("pair feature dimension does not match layer input")
        if nodes.shape[-1] != self.node_in_channels:
            raise ValueError("node feature dimension does not match layer input")
        product = backend.matmul(self.product_left(pairs), self.product_right(pairs))
        hadamard = self.hadamard_left(pairs) * self.hadamard_right(pairs)
        diagonal = backend.diagonal_embed(self.diagonal_map(nodes))
        # Compute from old memories, including the old vertex-state skip input.
        vector = backend.matvec(self.matvec_pairs(pairs), self.matvec_nodes(nodes))
        next_pairs = self.pair_update(torch.cat((pairs, product, hadamard, diagonal), dim=-1))
        next_nodes = self.node_update(torch.cat((nodes, vector), dim=-1))
        return self.pair_norm(next_pairs), self.node_norm(next_nodes)


def _validate_encoder_options(
    layers: int, checkpoint_layers: bool, readout_layers: ReadoutLayers
) -> None:
    _positive("layers", layers)
    if type(checkpoint_layers) is not bool:
        raise ValueError("checkpoint_layers must be Boolean")
    if readout_layers not in {"all", "last"}:
        raise ValueError("readout_layers must be 'all' or 'last'")


def _pair_summary(pairs: Tensor, backend: MatrixBackend) -> Tensor:
    diag = backend.diagonal_mask(dtype=pairs.dtype, device=pairs.device)
    return torch.cat((backend.pair_pool(pairs * diag), backend.pair_pool(pairs * (1 - diag))))


class PPGNPlusPlusEncoder(nn.Module):
    """An invariant PPGN++ encoder; ``forward(backend)`` returns ``[output_dim]``.

    All-layer readout concatenates summaries of the initial relation tensor and
    every layer. No normalization is used by default. LayerNorm is an optional
    practical variant, not part of the cited family-level expressivity argument.
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        output_dim: int = 16,
        *,
        layers: int = 4,
        product_channels: int | None = None,
        mlp_hidden_dim: int | None = None,
        normalization: Normalization = "none",
        checkpoint_layers: bool = False,
        readout_layers: ReadoutLayers = "all",
    ) -> None:
        super().__init__()
        self.hidden_dim = _positive("hidden_dim", hidden_dim)
        self.output_dim = _positive("output_dim", output_dim)
        _validate_encoder_options(layers, checkpoint_layers, readout_layers)
        self.checkpoint_layers = checkpoint_layers
        self.readout_layers = readout_layers
        self.normalization = normalization
        self.layers = nn.ModuleList(
            PPGNPlusPlusLayer(
                3 if index == 0 else hidden_dim,
                hidden_dim,
                product_channels=product_channels,
                mlp_hidden_dim=mlp_hidden_dim,
                normalization=normalization,
            )
            for index in range(layers)
        )
        readout_dim = 2 * (3 + layers * hidden_dim) if readout_layers == "all" else 2 * hidden_dim
        self.head = _mlp(readout_dim, hidden_dim, output_dim)

    def forward(self, backend: MatrixBackend) -> Tensor:
        from .finite_line_backend import PreparedFiniteRoundBackend

        if isinstance(backend, PreparedFiniteRoundBackend):
            from .finite_round_executor import execute_finite_round

            return execute_finite_round(
                self,
                backend.plan,
                token_chunk_size=backend.token_chunk_size,
                joint_execution=backend.joint_execution,
                final_source=backend.final_source,
            )
        parameter = next(self.parameters())
        pairs = backend.atomic_features(dtype=parameter.dtype, device=parameter.device)
        summaries = [_pair_summary(pairs, backend)] if self.readout_layers == "all" else []
        for layer in self.layers:
            if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                pairs = checkpoint(layer, pairs, backend, use_reentrant=False)
            else:
                pairs = layer(pairs, backend)
            if self.readout_layers == "all":
                summaries.append(_pair_summary(pairs, backend))
        if self.readout_layers == "last":
            summaries.append(_pair_summary(pairs, backend))
        return self.head(torch.cat(summaries))


class G2N2Encoder(nn.Module):
    """G2N2 with vertex/pair memories and invariant weighted-sum readout.

    Initialization is ``C=(I,A), H=1``. All-layer readout retains summaries of
    both initial memories and every layer. The default is the unnormalized
    paper-defined architecture, not the different released-code update.
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        output_dim: int = 16,
        *,
        layers: int = 4,
        product_channels: int | None = None,
        hadamard_channels: int | None = None,
        diagonal_channels: int | None = None,
        matvec_channels: int | None = None,
        mlp_hidden_dim: int | None = None,
        normalization: Normalization = "none",
        checkpoint_layers: bool = False,
        readout_layers: ReadoutLayers = "all",
    ) -> None:
        super().__init__()
        self.hidden_dim = _positive("hidden_dim", hidden_dim)
        self.output_dim = _positive("output_dim", output_dim)
        _validate_encoder_options(layers, checkpoint_layers, readout_layers)
        self.checkpoint_layers = checkpoint_layers
        self.readout_layers = readout_layers
        self.normalization = normalization
        self.layers = nn.ModuleList(
            G2N2Layer(
                2 if index == 0 else hidden_dim,
                1 if index == 0 else hidden_dim,
                hidden_dim,
                hidden_dim,
                product_channels=product_channels,
                hadamard_channels=hadamard_channels,
                diagonal_channels=diagonal_channels,
                matvec_channels=matvec_channels,
                mlp_hidden_dim=mlp_hidden_dim,
                normalization=normalization,
            )
            for index in range(layers)
        )
        readout_dim = 5 + 3 * layers * hidden_dim if readout_layers == "all" else 3 * hidden_dim
        self.head = _mlp(readout_dim, hidden_dim, output_dim)

    def forward(self, backend: MatrixBackend) -> Tensor:
        from .finite_line_backend import PreparedFiniteRoundBackend

        if isinstance(backend, PreparedFiniteRoundBackend):
            from .finite_round_executor import execute_finite_round

            return execute_finite_round(
                self,
                backend.plan,
                token_chunk_size=backend.token_chunk_size,
                joint_execution=backend.joint_execution,
                final_source=backend.final_source,
            )
        parameter = next(self.parameters())
        pairs = backend.atomic_features(dtype=parameter.dtype, device=parameter.device)[..., :2]
        nodes = backend.node_ones(1, dtype=parameter.dtype, device=parameter.device)
        summaries = (
            [torch.cat((backend.node_pool(nodes), _pair_summary(pairs, backend)))]
            if self.readout_layers == "all"
            else []
        )
        for layer in self.layers:
            if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                pairs, nodes = checkpoint(layer, pairs, nodes, backend, use_reentrant=False)
            else:
                pairs, nodes = layer(pairs, nodes, backend)
            if self.readout_layers == "all":
                summaries.append(
                    torch.cat((backend.node_pool(nodes), _pair_summary(pairs, backend)))
                )
        if self.readout_layers == "last":
            summaries.append(torch.cat((backend.node_pool(nodes), _pair_summary(pairs, backend))))
        return self.head(torch.cat(summaries))


__all__ = [
    "DiagonalOffDiagonalMLP",
    "G2N2Encoder",
    "G2N2Layer",
    "MatrixBackend",
    "PPGNPlusPlusEncoder",
    "PPGNPlusPlusLayer",
]
