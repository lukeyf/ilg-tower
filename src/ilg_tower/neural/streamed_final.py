"""Pool an exact final interaction layer without retaining its pair states.

The source must enumerate the whole target domain with exact multiplicities
and complete replacement histograms. No final class namespace is required.
The input prefix states remain resident; this is not a solution for an
oversized penultimate state. First-order backward replays one batch at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

from .backbones import G2N2Encoder, PPGNPlusPlusEncoder
from .finite_round_plan import PairTransition
from .joint_ilg3 import JointILG3Encoder
from .layers import Sine


@dataclass(frozen=True)
class FinalPairBatch:
    """Complete target histograms and multiplicities for one bounded batch.

    Targets can be individual ordered pairs or already certified equivalent
    pairs. Transition indices refer to the retained prefix partition. Each
    diagonal target contributes its weight once to the vertex readout too.
    Sources must be deterministic and repeatable across forward and backward.
    """

    transition: PairTransition
    weights: Tensor


@dataclass(frozen=True)
class _TargetSummary:
    """Only the metadata needed to update and pool these particular targets."""

    atomic: Tensor
    diagonal: Tensor
    weights: Tensor

    @property
    def node_count(self):
        return self.diagonal.numel()


def _deterministic_modules(modules):
    permitted = (
        nn.Linear,
        nn.Embedding,
        nn.LayerNorm,
        nn.Identity,
        nn.ReLU,
        nn.GELU,
        nn.SiLU,
        nn.Tanh,
        Sine,
    )
    for module in modules:
        for child in module.modules():
            if not tuple(child.children()) and type(child) not in permitted:
                raise ValueError("streamed replay supports audited deterministic pointwise leaves")
            if getattr(child, "inplace", False):
                raise ValueError("streamed replay does not support inplace activations")


class _ReplaySum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, operation, states, nodes, *parameters):
        ctx.operation = operation
        ctx.save_for_backward(states, nodes, *parameters)
        result = None
        for batch in operation.batches(states.device):
            contribution = operation.evaluate(states, nodes, batch)
            if result is None:
                result = torch.zeros_like(contribution)
            result.add_(contribution)
            del contribution, batch
        if result is None:
            raise ValueError("a final source must yield an empty batch for an empty carrier")
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        saved = ctx.saved_tensors  # Includes frozen parameters for version checks.
        wanted = ctx.needs_input_grad[1:]
        totals = [None] * len(saved)
        for batch in ctx.operation.batches(saved[0].device):
            with (
                torch.enable_grad(),
                torch.autocast(device_type=saved[0].device.type, enabled=False),
            ):
                states = saved[0].detach().requires_grad_(wanted[0])
                nodes = saved[1].detach().requires_grad_(wanted[1])
                inputs = (states, nodes, *saved[2:])
                indices = [i for i, needed in enumerate(wanted) if needed]
                contribution = ctx.operation.evaluate(states, nodes, batch)
                gradients = torch.autograd.grad(
                    contribution,
                    tuple(inputs[i] for i in indices),
                    incoming,
                    allow_unused=True,
                )
            for index, value in zip(indices, gradients, strict=True):
                if value is not None:
                    if totals[index] is None:
                        totals[index] = value
                    else:
                        totals[index].add_(value)
            del batch, contribution, gradients, inputs, states, nodes, value
        return None, *totals


class _FinalSummary:
    def __init__(self, encoder, before, source, chunk, mode):
        self.encoder, self.before, self.source = encoder, before, source
        self.chunk, self.mode = chunk, mode
        self.is_joint = type(encoder) is JointILG3Encoder
        self.is_g2 = type(encoder) is G2N2Encoder
        self.readout_index = len(encoder.layers) if encoder.readout_layers == "all" else 0

    def batches(self, device):
        pair_weight, node_weight = 0, 0
        for batch in self.source.batches(device):
            if not isinstance(batch, FinalPairBatch):
                raise TypeError("final source must yield FinalPairBatch objects")
            transition, weights = batch.transition, batch.weights
            if weights.ndim != 1 or len(weights) != len(transition.predecessor):
                raise ValueError("one multiplicity is required per final target")
            if any(
                t.dtype != torch.long or t.device != device for t in (*transition.tensors, weights)
            ):
                raise ValueError("final batch metadata must be int64 on the prefix device")
            if bool((weights <= 0).any()):
                raise ValueError("occupied target multiplicities must be positive")
            atomic = self.before.atomic[transition.predecessor]
            pair_weight += int(weights.sum())
            node_weight += int(weights[atomic == 0].sum())
            yield batch
            del batch, transition, weights, atomic
        if pair_weight != self.source.order**2 or node_weight != self.source.order:
            raise ValueError(
                "final source does not cover the required pair/diagonal multiplicities"
            )

    def evaluate(self, states, nodes, batch):
        # Reuse the audited layer equations; only target storage and pooling change.
        from .finite_round_executor import (
            _pair_summary,
            _pool,
            g2_class_layer,
            joint_class_layer,
            ppgn_class_layer,
        )

        transition = batch.transition
        atomic = self.before.atomic[transition.predecessor]
        after = _TargetSummary(atomic, torch.nonzero(atomic == 0).flatten(), batch.weights)
        options = dict(
            layer=self.encoder.layers[-1],
            before=self.before,
            after=after,
            transition=transition,
            chunk=self.chunk,
        )
        if self.is_joint:
            result = joint_class_layer(
                states,
                **options,
                norm=self.encoder.norms[-1],
                order=self.source.order,
                mode=self.mode,
            )
            # Keep this nonlinear readout inside each target contribution.
            result = self.encoder.pair_readouts[self.readout_index](result)
            return _pool(result, after.weights, self.chunk)
        if self.is_g2:
            pairs, vertices = g2_class_layer(states, nodes, **options)
            return torch.cat(
                (
                    _pool(vertices, after.weights[after.diagonal], self.chunk),
                    _pair_summary(pairs, after, self.chunk),
                )
            )
        return _pair_summary(ppgn_class_layer(states, **options), after, self.chunk)


def stream_final_summary(
    encoder,
    before,
    states,
    nodes,
    source,
    *,
    token_chunk_size=65536,
    joint_execution="auto",
):
    """Return the original final-layer pooled summary, with a replay VJP.

    The graph head is intentionally outside this function. Source batches must
    cover all targets, without omitted/duplicated objects, and match ``before``.
    Aggregate pair/vertex weights are checked, but are not a proof of coverage.
    The source's structural compiler and numerical parity tests supply that
    contract. Modules and source must remain unchanged until backward finishes.

    Prefix states, their gradient accumulators, model parameters and prefix
    metadata remain resident. A batch's activations and metadata are released
    before the next batch. No final state, full final partition or per-batch
    autograd tape is retained by this reduction. This does not bound host
    preparation, prefix storage, kernel workspace or complete-model runtime.
    Autocast and higher derivatives are outside the audited contract.
    """
    if type(encoder) not in (PPGNPlusPlusEncoder, G2N2Encoder, JointILG3Encoder):
        raise TypeError("expected one of the three audited encoder types")
    if type(token_chunk_size) is not int or token_chunk_size < 1:
        raise ValueError("token_chunk_size must be a positive integer")
    if joint_execution not in ("auto", "tokens", "sine_products"):
        raise ValueError("unknown joint execution mode")
    if torch.is_autocast_enabled(states.device.type):
        raise ValueError("streamed replay requires an explicit dtype without autocast")
    if states.ndim != 2 or len(states) != before.class_count:
        raise ValueError("pair states must index the retained prefix partition")
    if type(encoder) is G2N2Encoder:
        if nodes is None or nodes.ndim != 2 or len(nodes) != before.node_count:
            raise ValueError("G2 node states must index the retained prefix node classes")
    else:
        nodes = states.new_empty((0, 0))
    modules = [encoder.layers[-1]]
    if type(encoder) is JointILG3Encoder:
        modules.extend(
            (
                encoder.norms[-1],
                encoder.pair_readouts[
                    len(encoder.layers) if encoder.readout_layers == "all" else 0
                ],
            )
        )
    _deterministic_modules(modules)
    # Include frozen parameters for mutation/version checks; request VJPs only
    # for active inputs in backward. dict preserves order and removes tying.
    parameters = tuple(dict.fromkeys(p for module in modules for p in module.parameters()))
    operation = _FinalSummary(encoder, before, source, token_chunk_size, joint_execution)
    return _ReplaySum.apply(operation, states, nodes, *parameters)


__all__ = ["FinalPairBatch", "stream_final_summary"]
