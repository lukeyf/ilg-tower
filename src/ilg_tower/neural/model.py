"""Optional cumulative neural baseline for ILG-depth experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .layers import MLP, BilinearPairLayer, FactoredJointPairLayer


def _require_positive_int(name: str, value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_nonnegative_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class LevelInput:
    """One line level supplied to :class:`CumulativeILG3Model`."""

    object_features: Tensor
    relation_codes: Tensor

    def validate(self, object_dim: int) -> None:
        _require_positive_int("object_dim", object_dim)
        if self.object_features.ndim != 2 or self.object_features.shape[1] != object_dim:
            raise ValueError(f"object_features must have shape [N,{object_dim}]")
        order = int(self.object_features.shape[0])
        if self.relation_codes.shape != (order, order):
            raise ValueError("relation_codes must have shape [N,N]")
        if self.relation_codes.dtype != torch.long:
            raise ValueError("relation_codes must use torch.long")
        if self.relation_codes.numel() and not bool(
            ((self.relation_codes >= 0) & (self.relation_codes <= 2)).all()
        ):
            raise ValueError("relation codes must lie in {0,1,2}")


class CumulativeILG3Model(nn.Module):
    """Optional pair-state baseline over levels zero through ``max_depth``.

    This class predates the ledger-plus-top endpoint executor and deliberately
    retains a learned readout at every supplied depth.  The stable paper-3
    endpoint theorem says those intermediate *exact distinguishing
    partitions* are redundant once the root loss ledger is protected; it does
    not identify finite-width learned features or their optimization behavior.
    Accordingly this model remains an exploratory cumulative baseline, not the
    theorem's primary algorithm.  Its pair backbone is shared across depth,
    while each depth has its own readout and position in the final
    concatenation.
    """

    def __init__(
        self,
        object_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        max_depth: int = 1,
        refinement_layers: int = 3,
        backend: str = "factored",
        relation_dim: int = 8,
        pair_chunk_size: int = 256,
        residual: bool = True,
        activation_name: str = "relu",
        activation_frequency: float = 1.0,
    ) -> None:
        super().__init__()
        _require_positive_int("object_dim", object_dim)
        _require_positive_int("hidden_dim", hidden_dim)
        _require_positive_int("output_dim", output_dim)
        _require_positive_int("refinement_layers", refinement_layers)
        _require_nonnegative_int("max_depth", max_depth)
        _require_positive_int("relation_dim", relation_dim)
        _require_positive_int("pair_chunk_size", pair_chunk_size)
        if type(residual) is not bool:
            raise ValueError("residual must be Boolean")
        if backend not in {"factored", "bilinear"}:
            raise ValueError("backend must be 'factored' or 'bilinear'")
        self.object_dim = object_dim
        self.hidden_dim = hidden_dim
        self.max_depth = max_depth
        self.backend = backend

        self.initial_relation_embedding = nn.Embedding(3, relation_dim)
        self.pair_initialization = MLP(
            2 * object_dim + relation_dim,
            hidden_dim,
            hidden_dim,
            activation_name=activation_name,
            activation_frequency=activation_frequency,
        )
        if backend == "factored":
            self.layers = nn.ModuleList(
                FactoredJointPairLayer(
                    hidden_dim,
                    object_dim,
                    relation_dim=relation_dim,
                    pair_chunk_size=pair_chunk_size,
                    residual=residual,
                    activation_name=activation_name,
                    activation_frequency=activation_frequency,
                )
                for _ in range(refinement_layers)
            )
        else:
            self.layers = nn.ModuleList(
                BilinearPairLayer(
                    hidden_dim,
                    residual=residual,
                    activation_name=activation_name,
                    activation_frequency=activation_frequency,
                )
                for _ in range(refinement_layers)
            )

        self.pair_readout = MLP(
            hidden_dim,
            hidden_dim,
            hidden_dim,
            activation_name=activation_name,
            activation_frequency=activation_frequency,
        )
        self.object_readout = MLP(
            object_dim,
            hidden_dim,
            hidden_dim,
            activation_name=activation_name,
            activation_frequency=activation_frequency,
        )
        self.depth_readouts = nn.ModuleList(
            MLP(
                2 * hidden_dim,
                hidden_dim,
                hidden_dim,
                activation_name=activation_name,
                activation_frequency=activation_frequency,
            )
            for _ in range(max_depth + 1)
        )
        self.graph_readout = MLP(
            (max_depth + 1) * hidden_dim,
            hidden_dim,
            output_dim,
            activation_name=activation_name,
            activation_frequency=activation_frequency,
        )

    def _initial_pair_states(self, level: LevelInput) -> Tensor:
        features = level.object_features
        order = int(features.shape[0])
        if order == 0:
            return features.new_empty((0, 0, self.hidden_dim))
        left = features[:, None, :].expand(order, order, self.object_dim)
        right = features[None, :, :].expand(order, order, self.object_dim)
        relations = self.initial_relation_embedding(level.relation_codes)
        return self.pair_initialization(torch.cat((left, right, relations), dim=-1))

    def encode_level(self, level: LevelInput, depth: int) -> Tensor:
        level.validate(self.object_dim)
        _require_nonnegative_int("depth", depth)
        if not 0 <= depth <= self.max_depth:
            raise ValueError("depth lies outside configured range")
        states = self._initial_pair_states(level)
        for layer in self.layers:
            if self.backend == "factored":
                states = layer(states, level.object_features, level.relation_codes)
            else:
                states = layer(states)
        if states.numel():
            pair_pool = self.pair_readout(states).sum(dim=(0, 1))
        else:
            pair_pool = level.object_features.new_zeros(self.hidden_dim)
        if level.object_features.numel():
            object_pool = self.object_readout(level.object_features).sum(dim=0)
        else:
            object_pool = level.object_features.new_zeros(self.hidden_dim)
        return self.depth_readouts[depth](torch.cat((pair_pool, object_pool), dim=-1))

    def forward(self, levels: list[LevelInput] | tuple[LevelInput, ...]) -> Tensor:
        """Encode an available cumulative prefix for the optional baseline.

        Supplying fewer than ``max_depth + 1`` levels is supported for
        budget-adaptive inference and zero-pads omitted positions. A complete
        prefix through depth ``r`` defines this baseline's
        multilevel architecture; it is not required by the stable exact
        ledger-plus-top decision algorithm.
        """

        if not levels:
            raise ValueError("at least the root level is required")
        if len(levels) > self.max_depth + 1:
            raise ValueError("more levels supplied than configured max_depth")
        encoded = [self.encode_level(level, depth) for depth, level in enumerate(levels)]
        prototype = encoded[0]
        encoded.extend(
            prototype.new_zeros(self.hidden_dim) for _ in range(self.max_depth + 1 - len(encoded))
        )
        return self.graph_readout(torch.cat(encoded, dim=-1))


__all__ = ["CumulativeILG3Model", "LevelInput"]
