"""Execute the existing three encoders on exact, round-dependent pair classes.

This preserves parameters and real-valued equations, not floating reduction
order. Replacement contractions save class features and integer metadata;
their bounded token tiles are regenerated in first-order backward. The
compiler and its integer metadata have separate memory costs. This reference
executor is not the proposed fully fused, constant-state Fourier schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .backbones import G2N2Encoder, PPGNPlusPlusEncoder
from .finite_round_plan import FiniteRoundPlan, PairTransition
from .joint_ilg3 import JointILG3Encoder
from .layers import Sine

JointExecution = Literal["auto", "tokens", "sine_products"]


def _chunk_size(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("token_chunk_size must be a positive integer")
    return value


class _WeightedContraction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, target, a, b, counts, rows, chunk, activation):
        ctx.save_for_backward(left, right, target, a, b, counts)
        ctx.chunk, ctx.activation = chunk, activation
        result = left.new_zeros((rows, left.shape[-1]))
        for start in range(0, len(target), chunk):
            sl = slice(start, start + chunk)
            x, y = left[a[sl]], right[b[sl]]
            values = x * y if activation is None else activation(x + y)
            result.index_add_(0, target[sl], values * counts[sl, None].to(left.dtype))
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        left, right, target, a, b, counts = ctx.saved_tensors
        dl, dr = torch.zeros_like(left), torch.zeros_like(right)
        for start in range(0, len(target), ctx.chunk):
            sl = slice(start, start + ctx.chunk)
            x, y = left[a[sl]], right[b[sl]]
            gradient = incoming[target[sl]] * counts[sl, None].to(incoming.dtype)
            if ctx.activation is None:
                gx, gy = gradient * y, gradient * x
            else:
                with torch.enable_grad():
                    value = (x + y).detach().requires_grad_(True)
                    gx = torch.autograd.grad(ctx.activation(value), value, gradient)[0]
                gy = gx
            dl.index_add_(0, a[sl], gx)
            dr.index_add_(0, b[sl], gy)
        return dl, dr, None, None, None, None, None, None, None


def class_contraction(
    transition: PairTransition,
    left: Tensor,
    right: Tensor,
    *,
    token_chunk_size: int = 65536,
    activation: nn.Module | None = None,
) -> Tensor:
    """Bilinear product, or a parameter-free activation inside the token sum.

    Both inputs index old pair classes. With activation=None this is the exact
    channelwise matrix product on next classes. An activation evaluates
    sum_(a,b) M(c;a,b) activation(left[a]+right[b]); it must have no parameters.
    The function deliberately supports first-order derivatives only.
    """
    chunk = _chunk_size(token_chunk_size)
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
        raise ValueError("class operands must have matching [old_classes, channels] shapes")
    if left.device != right.device or left.dtype != right.dtype or not left.is_floating_point():
        raise ValueError("class operands must share a floating dtype and device")
    if activation is not None and type(activation) not in (
        nn.ReLU,
        nn.GELU,
        nn.SiLU,
        nn.Tanh,
        Sine,
    ):
        raise ValueError("token activation must be an audited deterministic pointwise activation")
    if activation is not None and getattr(activation, "inplace", False):
        raise ValueError("token activation must not operate inplace")
    return _WeightedContraction.apply(
        left,
        right,
        transition.target,
        transition.left,
        transition.right,
        transition.multiplicity,
        len(transition.predecessor),
        chunk,
        activation,
    )


class _WeightedPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, weights, chunk):
        ctx.save_for_backward(weights)
        ctx.shape, ctx.chunk = states.shape, chunk
        result = states.new_zeros(states.shape[-1])
        for start in range(0, len(states), chunk):
            sl = slice(start, start + chunk)
            result.add_((states[sl] * weights[sl, None].to(states.dtype)).sum(0))
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        (weights,) = ctx.saved_tensors
        result = gradient.new_empty(ctx.shape)
        for start in range(0, len(weights), ctx.chunk):
            sl = slice(start, start + ctx.chunk)
            result[sl] = weights[sl, None].to(gradient.dtype) * gradient
        return result, None, None


def _pool(states, weights, chunk):
    return _WeightedPool.apply(states, weights, chunk)


def _pair_summary(states, partition, chunk):
    diagonal = partition.atomic == 0
    return torch.cat(
        (
            _pool(states, partition.weights * diagonal, chunk),
            _pool(states, partition.weights * ~diagonal, chunk),
        )
    )


def _selected_mlp(module, states, partition):
    """Evaluate each structural branch only on its selected rows.

    Empty selections still run through their modules so every parameter receives
    the same zero gradient as the dense where-based encoder, rather than None.
    """
    result = states.new_zeros((len(states), module.diagonal[-1].out_features))
    diagonal = partition.atomic == 0
    for mask, branch in ((diagonal, module.diagonal), (~diagonal, module.off_diagonal)):
        rows = torch.nonzero(mask, as_tuple=False).flatten()
        result = result.index_copy(0, rows, branch(states[rows]))
    return result


def ppgn_class_layer(states, *, layer, before, after, transition, chunk):
    """One unchanged PPGN++ layer; useful independently for parity audits."""
    left = _selected_mlp(layer.left, torch.cat((states, states[before.transpose]), -1), before)
    right = _selected_mlp(layer.right, states, before)
    product = class_contraction(transition, left, right, token_chunk_size=chunk)
    inputs = torch.cat((product, states[transition.predecessor]), -1)
    return layer.norm(_selected_mlp(layer.update, inputs, after))


def _class_matvec(pairs, nodes, before, after, transition, chunk):
    row_index = torch.full_like(after.atomic, -1)
    row_index[after.diagonal] = torch.arange(after.node_count, device=pairs.device)
    selected = row_index[transition.target] >= 0
    a = transition.left[selected]
    return _WeightedContraction.apply(
        pairs,
        nodes,
        row_index[transition.target[selected]],
        a,
        before.target[a],
        transition.multiplicity[selected],
        after.node_count,
        chunk,
        None,
    )


def g2_class_layer(states, nodes, *, layer, before, after, transition, chunk):
    """Both G²N² memories consume old pair and node states."""
    product = class_contraction(
        transition,
        layer.product_left(states),
        layer.product_right(states),
        token_chunk_size=chunk,
    )
    predecessor = transition.predecessor
    hadamard = (layer.hadamard_left(states) * layer.hadamard_right(states))[predecessor]
    diagonal = layer.diagonal_map(nodes)[before.source[predecessor]]
    diagonal = diagonal * (after.atomic == 0)[:, None]
    vector = _class_matvec(
        layer.matvec_pairs(states),
        layer.matvec_nodes(nodes),
        before,
        after,
        transition,
        chunk,
    )
    next_pairs = layer.pair_update(
        torch.cat((states[predecessor], product, hadamard, diagonal), -1)
    )
    old_nodes = nodes[before.source[predecessor[after.diagonal]]]
    next_nodes = layer.node_update(torch.cat((old_nodes, vector), -1))
    return layer.pair_norm(next_pairs), layer.node_norm(next_nodes)


def joint_class_layer(
    states,
    *,
    layer,
    norm,
    before,
    after,
    transition,
    chunk,
    order,
    mode,
):
    """The native constant-object joint recurrence on next-round classes."""
    del after
    embedded = layer.relation_embedding(before.atomic)
    weight = layer.message_first.weight
    e = layer.object_dim
    r0, r1 = e + layer.relation_dim, e + 2 * layer.relation_dim
    s0 = r1 + layer.state_dim
    objects = states.new_ones((before.node_count, e))
    replacement = F.linear(objects, weight[:, :e], layer.message_first.bias)
    right = F.linear(embedded[before.transpose], weight[:, e:r0]) + F.linear(states, weight[:, s0:])
    left = F.linear(embedded, weight[:, r0:r1]) + F.linear(states, weight[:, r1:s0])
    left = left + replacement[before.source]
    use_products = mode == "sine_products" or (
        mode == "auto" and isinstance(layer.message_activation, Sine)
    )
    if use_products:
        if not isinstance(layer.message_activation, Sine):
            raise ValueError("sine_products requires the existing Sine message activation")
        frequency = layer.message_activation.frequency
        r, t = frequency * right, frequency * left
        aggregate = class_contraction(
            transition,
            r.sin(),
            t.cos(),
            token_chunk_size=chunk,
        ) + class_contraction(transition, r.cos(), t.sin(), token_chunk_size=chunk)
    else:
        aggregate = class_contraction(
            transition,
            right,
            left,
            token_chunk_size=chunk,
            activation=layer.message_activation,
        )
    aggregate = F.linear(aggregate, layer.message_second.weight)
    if layer.message_second.bias is not None:
        aggregate = aggregate + order * layer.message_second.bias
    old = states[transition.predecessor]
    updated = layer.update(torch.cat((old, aggregate), -1))
    return norm(old + updated if layer.residual else updated)


def _nonlinear_pool(states, weights, readout, chunk):
    def contribution(value, counts):
        return _pool(readout(value), counts, chunk)

    # Also run the empty case, preserving a zero derivative for every readout
    # parameter. The native joint encoder itself handles its empty graph first.
    if not len(states):
        return contribution(states, weights)
    values = []
    for start in range(0, len(states), chunk):
        args = states[start : start + chunk], weights[start : start + chunk]
        values.append(
            checkpoint(contribution, *args, use_reentrant=False)
            if torch.is_grad_enabled()
            else contribution(*args)
        )
    return torch.stack(values).sum(0)


@dataclass(frozen=True)
class FiniteRoundTrace:
    output: Tensor
    pair_states: tuple[Tensor, ...]
    node_states: tuple[Tensor, ...]


def execute_finite_round(
    encoder: PPGNPlusPlusEncoder | G2N2Encoder | JointILG3Encoder,
    plan: FiniteRoundPlan,
    *,
    token_chunk_size: int = 65536,
    joint_execution: JointExecution = "auto",
    return_trace: bool = False,
    final_source=None,
) -> Tensor | FiniteRoundTrace:
    """Execute an existing encoder without replacing or renaming parameters.

    The plan must contain every interaction round, or all but the last when
    ``final_source`` supplies complete exact final-target batches. No requested
    layer is skipped. Trace mode deliberately retains all
    class states for audit; normal execution retains only autograd dependencies.
    Plan metadata is resident on the model device. GPU allocation and BREC
    numerical reliability must be measured separately before large deployment.
    """
    chunk = _chunk_size(token_chunk_size)
    if type(encoder) not in (PPGNPlusPlusEncoder, G2N2Encoder, JointILG3Encoder):
        raise TypeError("finite execution requires one of the three audited encoder types")
    if joint_execution not in ("auto", "tokens", "sine_products"):
        raise ValueError("unknown joint execution mode")
    if type(return_trace) is not bool:
        raise ValueError("return_trace must be Boolean")
    if len(plan.transitions) + int(final_source is not None) != len(encoder.layers):
        raise ValueError(
            "plan and final source must cover exactly the encoder's interaction rounds"
        )
    if final_source is not None:
        if return_trace:
            raise ValueError("streamed final execution cannot retain a full final-state trace")
        if final_source.order != plan.order:
            raise ValueError("final source and retained prefix must have the same carrier order")
    parameter = next(encoder.parameters())
    plan = plan.to(parameter.device)
    partition = plan.partitions[0]
    is_joint = isinstance(encoder, JointILG3Encoder)
    is_g2 = isinstance(encoder, G2N2Encoder)
    if is_joint and not plan.order:
        output = parameter.new_zeros(encoder.output_dim) + sum(
            p.sum() * 0 for p in encoder.parameters()
        )
        return FiniteRoundTrace(output, (), ()) if return_trace else output
    if is_joint:
        states = encoder.pair_initialization(
            torch.cat(
                (
                    parameter.new_ones((partition.class_count, 2)),
                    encoder.initial_relation_embedding(partition.atomic),
                ),
                -1,
            )
        )
    else:
        states = F.one_hot(partition.atomic, 3).to(parameter.dtype)
        if is_g2:
            states = states[:, :2]
    nodes = parameter.new_ones((partition.node_count, 1)) if is_g2 else None
    trace_pairs = [states] if return_trace else []
    trace_nodes = [nodes] if return_trace and is_g2 else []
    summaries = []

    def summary(value, vertices, selected, index):
        if is_joint:
            return _nonlinear_pool(value, selected.weights, encoder.pair_readouts[index], chunk)
        pair_sum = _pair_summary(value, selected, chunk)
        if is_g2:
            return torch.cat(
                (_pool(vertices, selected.weights[selected.diagonal], chunk), pair_sum)
            )
        return pair_sum

    if encoder.readout_layers == "all":
        summaries.append(summary(states, nodes, partition, 0))
    for index, transition in enumerate(plan.transitions):
        layer = encoder.layers[index]
        after = plan.partitions[index + 1]
        options = dict(
            layer=layer, before=partition, after=after, transition=transition, chunk=chunk
        )
        if is_joint:
            operation = partial(
                joint_class_layer,
                **options,
                norm=encoder.norms[index],
                order=plan.order,
                mode=joint_execution,
            )
        elif is_g2:
            operation = partial(g2_class_layer, **options)
        else:
            operation = partial(ppgn_class_layer, **options)
        args = (states, nodes) if is_g2 else (states,)
        use_checkpoint = encoder.checkpoint_layers and torch.is_grad_enabled()
        # Match the encoder's mode-dependent checkpoint policy. This affects
        # recomputation only; both branches execute identical equations.
        if not is_joint:
            use_checkpoint = use_checkpoint and encoder.training
        result = (
            checkpoint(operation, *args, use_reentrant=False)
            if use_checkpoint
            else operation(*args)
        )
        states, nodes = result if is_g2 else (result, None)
        partition = after
        if return_trace:
            trace_pairs.append(states)
            if is_g2:
                trace_nodes.append(nodes)
        if encoder.readout_layers == "all":
            summaries.append(summary(states, nodes, partition, index + 1))
    if final_source is not None:
        from .streamed_final import stream_final_summary

        summaries.append(
            stream_final_summary(
                encoder,
                partition,
                states,
                nodes,
                final_source,
                token_chunk_size=chunk,
                joint_execution=joint_execution,
            )
        )
    elif encoder.readout_layers == "last":
        summaries.append(summary(states, nodes, partition, 0))
    if is_joint:
        summaries.append(encoder.object_readout(parameter.new_ones((1, 1))).squeeze(0) * plan.order)
        output = encoder.graph_readout(torch.cat(summaries))
    else:
        output = encoder.head(torch.cat(summaries))
    return (
        FiniteRoundTrace(output, tuple(trace_pairs), tuple(trace_nodes)) if return_trace else output
    )


__all__ = [
    "FiniteRoundTrace",
    "class_contraction",
    "execute_finite_round",
    "g2_class_layer",
    "joint_class_layer",
    "ppgn_class_layer",
]
