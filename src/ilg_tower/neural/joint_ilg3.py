"""Trainable k=3 joint-message encoder for the universal line-depth adapter.

This reuses the existing unrestricted joint recurrence in ``layers.py``. It
does not import, reproduce, or change the historical ilg-wl sine experiment.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..graphs import GraphResourceError
from .backbones import _normalizer, _positive, _validate_encoder_options
from .layers import MLP, FactoredJointPairLayer
from .matrix_backend import DensePairBackend

PAIR_CHUNK_SIZE = 256
REPLACEMENT_CHUNK_SIZE = 512
JOINT_ILG3_LABEL = "ILG^r-3-GNN (joint messages)"


class JointDenseBackend(DensePairBackend):
    """Borrow dense metadata and add a joint-message memory estimate.

    The estimate concerns tensor storage, not an allocator guarantee. Python
    checkpoint metadata, framework workspaces and optimizer state are excluded;
    the training/cost runners retain their measured CUDA allocator cap.
    """

    def __init__(
        self,
        base: DensePairBackend,
        *,
        pair_chunk_size: int = PAIR_CHUNK_SIZE,
        replacement_chunk_size: int = REPLACEMENT_CHUNK_SIZE,
        relation_dim: int = 8,
        message_dim: int | None = None,
        checkpoint_chunks: bool = True,
    ) -> None:
        if type(base) is not DensePairBackend:
            raise TypeError("joint ILG3 requires a plain DensePairBackend")
        self._base = base
        self.pair_chunk_size = _positive("pair_chunk_size", pair_chunk_size)
        self.replacement_chunk_size = _positive("replacement_chunk_size", replacement_chunk_size)
        self.relation_dim = _positive("relation_dim", relation_dim)
        self.message_dim = None if message_dim is None else _positive("message_dim", message_dim)
        if type(checkpoint_chunks) is not bool:
            raise ValueError("checkpoint_chunks must be Boolean")
        self.checkpoint_chunks = checkpoint_chunks

    def __getattr__(self, name):
        return getattr(self._base, name)

    def memory_estimate(self, hidden_dim, layers, *, dtype=torch.float32, checkpoint_layers=False):
        _positive("hidden_dim", hidden_dim)
        _positive("layers", layers)
        if type(checkpoint_layers) is not bool:
            raise ValueError("checkpoint_layers must be Boolean")
        itemsize = torch.empty((), dtype=dtype).element_size()
        n, q = self.order, self.order**2
        message_dim = self.message_dim or hidden_dim
        state = q * hidden_dim * itemsize
        routes = (2 * q + n) * message_dim * itemsize
        relations = q * self.relation_dim * itemsize
        tile_entries = min(q, self.pair_chunk_size) * min(n, self.replacement_chunk_size)
        tile_bytes = tile_entries * message_dim * itemsize
        # Gathered routes, preactivation, activation and their backward buffers.
        workspace = 10 * tile_bytes + 4 * routes + 2 * relations
        # Input states also feed nonlinear all-layer readouts. Chunk checkpoints
        # save references to routes, not a fresh copy for every target/replacement.
        persistent = (layers + 2) * state + q * 8 + n * itemsize
        if not checkpoint_layers:
            persistent += layers * (routes + relations + 8 * state)
        if not self.checkpoint_chunks:
            # Without tile checkpoints, backward retains cubic hidden tensors.
            # Even a whole-layer checkpoint recomputes one such layer at a time.
            cubic_saved = 4 * n**3 * message_dim * itemsize
            if checkpoint_layers:
                workspace += cubic_saved
            else:
                persistent += layers * cubic_saved
        active = 16 * state
        estimated = persistent + active + workspace
        return {
            "order": n,
            "pair_states": q,
            "node_states": n,
            "one_pair_state_bytes": state,
            "cpu_plan_bytes": self.cpu_plan_bytes,
            "activation_estimate_bytes": persistent + active,
            "checkpoint_layers": checkpoint_layers,
            "checkpoint_chunks": self.checkpoint_chunks,
            "checkpoint_input_estimate_bytes": persistent,
            "readout_mask_estimate_bytes": 0,
            "live_layer_reserve_bytes": active,
            "product_workspace_estimate_bytes": workspace,
            "joint_tile_estimate_bytes": tile_bytes,
            "joint_messages_per_layer": n**3,
            "joint_tiles_per_layer": (
                math.ceil(q / self.pair_chunk_size) * math.ceil(n / self.replacement_chunk_size)
            ),
            "estimated_device_bytes": estimated,
            "preferred_device_bytes": self.limits.preferred_device_bytes,
            "hard_device_bytes": self.limits.hard_device_bytes,
            "within_preferred_budget": estimated <= self.limits.preferred_device_bytes,
            "within_hard_budget": estimated <= self.limits.hard_device_bytes,
            "scope": (
                "joint ILG3 tensor proxy for one graph and all-layer readout; not measured peak; "
                "excludes Python checkpoint metadata, allocator/framework overhead and parameters"
            ),
        }


def prepare_joint_backend(backend, **kwargs) -> JointDenseBackend:
    """Preserve graph/depth provenance and the original global dense limits."""
    if isinstance(backend, JointDenseBackend):
        if not kwargs:
            return backend
        if all(getattr(backend, name) == value for name, value in kwargs.items()):
            return backend
        backend = backend._base
    return JointDenseBackend(backend, **kwargs)


class CheckpointedJointPairLayer(FactoredJointPairLayer):
    """The existing recurrence, with two-dimensional differentiable tiling.

    The first message affine map is reused through ``_routes``. Nonlinearity
    remains INSIDE the replacement sum. Tile checkpointing discards nonlinear
    tile activations after forward and recomputes each tile during backward.
    """

    def __init__(
        self, *args, replacement_chunk_size=REPLACEMENT_CHUNK_SIZE, checkpoint_chunks=True, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.replacement_chunk_size = _positive("replacement_chunk_size", replacement_chunk_size)
        if type(checkpoint_chunks) is not bool:
            raise ValueError("checkpoint_chunks must be Boolean")
        self.checkpoint_chunks = checkpoint_chunks

    def _tile(self, replacement, left, right, rows, columns, start, stop):
        left_tile = left[start:stop, columns].permute(1, 0, 2)
        right_tile = right[rows, start:stop]
        preactivation = replacement[start:stop].unsqueeze(0) + left_tile + right_tile
        return self.message_activation(preactivation).sum(dim=1)

    def forward(self, pair_states, object_features, relation_codes):
        if pair_states.ndim != 3 or pair_states.shape[:2] != (len(pair_states), len(pair_states)):
            raise ValueError("pair_states must have shape [N,N,state_dim]")
        n = len(pair_states)
        if pair_states.shape[-1] != self.state_dim:
            raise ValueError("unexpected pair-state width")
        if object_features.shape != (n, self.object_dim) or relation_codes.shape != (n, n):
            raise ValueError("object features or relation codes have incorrect shape")
        if not n:
            return pair_states
        replacement, left, right = self._routes(pair_states, object_features, relation_codes)
        old = pair_states.reshape(n * n, self.state_dim)
        outputs = []
        for start in range(0, n * n, self.pair_chunk_size):
            stop = min(start + self.pair_chunk_size, n * n)
            flat = torch.arange(start, stop, device=pair_states.device)
            rows, columns = torch.div(flat, n, rounding_mode="floor"), flat.remainder(n)
            aggregate = pair_states.new_zeros((stop - start, self.message_dim))
            for first in range(0, n, self.replacement_chunk_size):
                last = min(first + self.replacement_chunk_size, n)
                args = replacement, left, right, rows, columns, first, last
                value = (
                    checkpoint(self._tile, *args, use_reentrant=False)
                    if self.checkpoint_chunks and torch.is_grad_enabled()
                    else self._tile(*args)
                )
                aggregate = aggregate + value
            aggregate = F.linear(aggregate, self.message_second.weight)
            if self.message_second.bias is not None:
                aggregate = aggregate + n * self.message_second.bias
            previous = old[start:stop]
            updated = self.update(torch.cat((previous, aggregate), dim=-1))
            outputs.append(previous + updated if self.residual else updated)
        return torch.cat(outputs).reshape(n, n, self.state_dim)


class JointILG3Encoder(nn.Module):
    """New trained k=3 instantiation; ``forward(backend) -> [output_dim]``.

    Primitive inputs are constant object features and the three atomic pair
    relations. Independent nonlinear sum readouts see initialization and each
    interaction layer (or only the final layer). The universal adapter owns
    line construction and root protection. No color IDs or orbit IDs are input.
    """

    label = JOINT_ILG3_LABEL

    def __init__(
        self,
        hidden_dim=32,
        output_dim=16,
        *,
        layers=4,
        normalization="none",
        checkpoint_layers=False,
        readout_layers="all",
        activation_name="relu",
        activation_frequency=1.0,
        residual=False,
        relation_dim=8,
        message_dim=None,
        pair_chunk_size=PAIR_CHUNK_SIZE,
        replacement_chunk_size=REPLACEMENT_CHUNK_SIZE,
        checkpoint_chunks=True,
    ):
        super().__init__()
        self.hidden_dim = _positive("hidden_dim", hidden_dim)
        self.output_dim = _positive("output_dim", output_dim)
        self.relation_dim = _positive("relation_dim", relation_dim)
        self.message_dim = None if message_dim is None else _positive("message_dim", message_dim)
        self.pair_chunk_size = _positive("pair_chunk_size", pair_chunk_size)
        self.replacement_chunk_size = _positive("replacement_chunk_size", replacement_chunk_size)
        _validate_encoder_options(layers, checkpoint_layers, readout_layers)
        if type(checkpoint_chunks) is not bool or type(residual) is not bool:
            raise ValueError("checkpoint_chunks and residual must be Boolean")
        if isinstance(activation_frequency, bool) or not isinstance(
            activation_frequency, (int, float)
        ):
            raise ValueError("activation_frequency must be positive and finite")
        if not math.isfinite(activation_frequency) or activation_frequency <= 0:
            raise ValueError("activation_frequency must be positive and finite")
        self.checkpoint_layers, self.checkpoint_chunks = checkpoint_layers, checkpoint_chunks
        self.readout_layers, self.normalization = readout_layers, normalization
        self.activation_name, self.activation_frequency = activation_name, activation_frequency
        self.residual = residual
        options = {"activation_name": activation_name, "activation_frequency": activation_frequency}
        self.initial_relation_embedding = nn.Embedding(3, relation_dim)
        self.pair_initialization = MLP(2 + relation_dim, hidden_dim, hidden_dim, **options)
        self.layers = nn.ModuleList(
            CheckpointedJointPairLayer(
                hidden_dim,
                1,
                relation_dim=relation_dim,
                message_dim=message_dim,
                pair_chunk_size=pair_chunk_size,
                replacement_chunk_size=replacement_chunk_size,
                checkpoint_chunks=checkpoint_chunks,
                residual=residual,
                **options,
            )
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(_normalizer(hidden_dim, normalization) for _ in range(layers))
        scales = layers + 1 if readout_layers == "all" else 1
        self.pair_readouts = nn.ModuleList(
            MLP(hidden_dim, hidden_dim, hidden_dim, **options) for _ in range(scales)
        )
        self.object_readout = MLP(1, hidden_dim, hidden_dim, **options)
        self.graph_readout = MLP((scales + 1) * hidden_dim, hidden_dim, output_dim, **options)

    def _pool(self, states, readout):
        def pooled(value):
            return readout(value).sum(dim=(0, 1))

        if self.checkpoint_layers and torch.is_grad_enabled():
            return checkpoint(pooled, states, use_reentrant=False)
        return pooled(states)

    def forward(self, backend):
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
        prepared = prepare_joint_backend(
            backend,
            pair_chunk_size=self.pair_chunk_size,
            replacement_chunk_size=self.replacement_chunk_size,
            relation_dim=self.relation_dim,
            message_dim=self.message_dim,
            checkpoint_chunks=self.checkpoint_chunks,
        )
        parameter = next(self.parameters())
        estimate = prepared.memory_estimate(
            self.hidden_dim,
            len(self.layers),
            dtype=parameter.dtype,
            checkpoint_layers=self.checkpoint_layers,
        )
        if not estimate["within_hard_budget"]:
            raise GraphResourceError("joint ILG3 estimated tensors exceed the hard device budget")
        n = prepared.order
        if not n:
            return parameter.new_zeros(self.output_dim) + sum(
                p.sum() * 0 for p in self.parameters()
            )
        codes = prepared.relations.to(parameter.device)
        objects = parameter.new_ones((n, 1))
        relations = self.initial_relation_embedding(codes)
        states = self.pair_initialization(
            torch.cat(
                (
                    objects[:, None, :].expand(n, n, 1),
                    objects[None, :, :].expand(n, n, 1),
                    relations,
                ),
                dim=-1,
            )
        )
        summaries = []
        if self.readout_layers == "all":
            summaries.append(self._pool(states, self.pair_readouts[0]))
        for index, (layer, norm) in enumerate(zip(self.layers, self.norms, strict=True)):

            def update(value, selected_layer=layer, selected_norm=norm):
                return selected_norm(selected_layer(value, objects, codes))

            states = (
                checkpoint(update, states, use_reentrant=False)
                if self.checkpoint_layers and torch.is_grad_enabled()
                else update(states)
            )
            if self.readout_layers == "all":
                summaries.append(self._pool(states, self.pair_readouts[index + 1]))
        if self.readout_layers == "last":
            summaries.append(self._pool(states, self.pair_readouts[0]))
        summaries.append(self.object_readout(objects).sum(dim=0))
        return self.graph_readout(torch.cat(summaries))


__all__ = [
    "CheckpointedJointPairLayer",
    "JointDenseBackend",
    "JointILG3Encoder",
    "JOINT_ILG3_LABEL",
    "prepare_joint_backend",
]
