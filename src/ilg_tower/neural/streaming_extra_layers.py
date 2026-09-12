"""Row-tiled first-order VJPs for G2N2 and the native sine joint layer.

Full feature accumulators and product stripes are detached. Autograd records
only one pointwise row tile at a time. Parameter adjoints accumulate into the
caller's id(parameter) dictionary, without modifying parameter.grad.

For equal state/update-hidden widths, consuming the incoming gradient permits
three full pair arrays in reverse: input, preactivation adjoint, input adjoint.
The default preserves the caller's gradient and requires a fourth array.
Product scratch is additional and governed by streaming_ops; its current
implementation can retain roughly ten channel stripes. Unequal widths and
G2N2's node memories must be counted separately. These are logical counts,
not measured allocator peaks. Higher-order differentiation is unsupported.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.nn import functional as F

from .layers import Sine
from .streaming_ops import product_forward, product_vjp


def _stripes(width: int, chunk: int) -> Iterator[slice]:
    if type(chunk) is not int or chunk < 1:
        raise ValueError("channel_chunk must be a positive integer")
    for start in range(0, width, chunk):
        yield slice(start, min(start + chunk, width))


def _vjp(output, inputs, parameters, gradient, parameter_grads):
    parameters = tuple(p for p in parameters if p.requires_grad)
    values = torch.autograd.grad(output, (*inputs, *parameters), gradient, allow_unused=True)
    for parameter, value in zip(parameters, values[len(inputs) :], strict=True):
        if value is not None:
            previous = parameter_grads.get(id(parameter))
            if previous is None:
                parameter_grads[id(parameter)] = value.detach()
            else:
                previous.add_(value.detach())
    return tuple(
        torch.zeros_like(value) if grad is None else grad.detach()
        for value, grad in zip(inputs, values[: len(inputs)], strict=True)
    )


def _leaf(value):
    return value.detach().requires_grad_()


def _finish(preactivation, activation, second, norm, ops):
    width = second.out_features
    result = (
        preactivation
        if preactivation.shape[1] == width
        else preactivation.new_empty((len(preactivation), width))
    )
    for start, stop in ops.rows():
        result[start:stop] = norm(second(activation(preactivation[start:stop])))
    return result


def _g2_local(layer, pairs, source_nodes, diagonal):
    first = layer.pair_update[0]
    a = layer.pair_in_channels
    b = a + layer.product_channels
    c = b + layer.hadamard_channels
    result = F.linear(pairs, first.weight[:, :a], first.bias)
    hadamard = layer.hadamard_left(pairs) * layer.hadamard_right(pairs)
    result = result + F.linear(hadamard, first.weight[:, b:c])
    diagonal_value = layer.diagonal_map(source_nodes) * diagonal
    return result + F.linear(diagonal_value, first.weight[:, c:])


def _project(module, pairs, channels, ops):
    result = pairs.new_empty((len(pairs), channels.stop - channels.start))
    for start, stop in ops.rows():
        result[start:stop] = F.linear(pairs[start:stop], module.weight[channels])
    return result


def _g2_preactivation(layer, pairs, nodes, ops, channel_chunk):
    first = layer.pair_update[0]
    result = pairs.new_empty((len(pairs), first.out_features))
    for start, stop in ops.rows():
        sources = ops.source_indices(start, stop, pairs.device)
        result[start:stop] = _g2_local(
            layer, pairs[start:stop], nodes[sources], ops.diagonal(start, stop, pairs)
        )
    offset = layer.pair_in_channels
    for channels in _stripes(layer.product_channels, channel_chunk):
        left = _project(layer.product_left, pairs, channels, ops)
        right = _project(layer.product_right, pairs, channels, ops)
        product = product_forward(ops.backend, left, right)
        del left, right
        weight = first.weight[:, offset + channels.start : offset + channels.stop]
        for start, stop in ops.rows():
            result[start:stop].add_(F.linear(product[start:stop], weight))
        del product
    return result


def _g2_vector(layer, pairs, nodes, ops):
    result = nodes.new_zeros((len(nodes), layer.matvec_channels))
    for start, stop in ops.rows():
        sources = ops.source_indices(start, stop, pairs.device)
        targets = ops.target_indices(start, stop, pairs.device)
        messages = (
            layer.matvec_pairs(pairs[start:stop])
            * layer.matvec_nodes(nodes[targets])
            * ops.valencies(start, stop, pairs)
        )
        result.index_add_(0, sources, messages)
    return result


@torch.no_grad()
def g2_layer_forward(layer, pairs, nodes, ops, channel_chunk):
    """Execute the original G2N2 recurrence on flat orbital pair states."""
    preactivation = _g2_preactivation(layer, pairs, nodes, ops, channel_chunk)
    vector = _g2_vector(layer, pairs, nodes, ops)
    next_nodes = nodes.new_empty((len(nodes), layer.node_out_channels))
    for start in range(0, len(nodes), ops.row_chunk_size):
        stop = min(start + ops.row_chunk_size, len(nodes))
        next_nodes[start:stop] = layer.node_norm(
            layer.node_update(torch.cat((nodes[start:stop], vector[start:stop]), dim=-1))
        )
    return _finish(
        preactivation, layer.pair_update[1], layer.pair_update[2], layer.pair_norm, ops
    ), next_nodes


@torch.no_grad()
def g2_layer_vjp(
    layer,
    pairs,
    nodes,
    pair_gradient,
    node_gradient,
    ops,
    channel_chunk,
    parameter_grads,
    *,
    consume_gradient=False,
):
    """Return input adjoints and add parameter adjoints to parameter_grads."""
    preactivation = _g2_preactivation(layer, pairs, nodes, ops, channel_chunk)
    for start, stop in ops.rows():
        with torch.enable_grad():
            value = _leaf(preactivation[start:stop])
            output = layer.pair_norm(layer.pair_update[2](layer.pair_update[1](value)))
            (gradient,) = _vjp(
                output, (value,), layer.parameters(), pair_gradient[start:stop], parameter_grads
            )
        preactivation[start:stop] = gradient
    gp = (
        pair_gradient.zero_()
        if consume_gradient and pair_gradient.shape == pairs.shape
        else torch.zeros_like(pairs)
    )
    gh = torch.zeros_like(nodes)
    for start, stop in ops.rows():
        sources = ops.source_indices(start, stop, pairs.device)
        with torch.enable_grad():
            z, h = _leaf(pairs[start:stop]), _leaf(nodes[sources])
            output = _g2_local(layer, z, h, ops.diagonal(start, stop, pairs))
            dz, dh = _vjp(
                output, (z, h), layer.parameters(), preactivation[start:stop], parameter_grads
            )
        gp[start:stop].add_(dz)
        gh.index_add_(0, sources, dh)
    first = layer.pair_update[0]
    offset = layer.pair_in_channels
    for channels in _stripes(layer.product_channels, channel_chunk):
        left = _project(layer.product_left, pairs, channels, ops)
        right = _project(layer.product_right, pairs, channels, ops)
        product = product_forward(ops.backend, left, right)
        product_gradient = torch.empty_like(product)
        for start, stop in ops.rows():
            with torch.enable_grad():
                value = _leaf(product[start:stop])
                output = F.linear(
                    value, first.weight[:, offset + channels.start : offset + channels.stop]
                )
                (gradient,) = _vjp(
                    output,
                    (value,),
                    first.parameters(),
                    preactivation[start:stop],
                    parameter_grads,
                )
            product_gradient[start:stop] = gradient
        if len(pairs):
            # A detached row view still owns the full product storage.
            del value, output, gradient
        del product
        dl, dr = product_vjp(ops.backend, left, right, product_gradient)
        del left, right, product_gradient
        for module, gradient in ((layer.product_left, dl), (layer.product_right, dr)):
            for start, stop in ops.rows():
                with torch.enable_grad():
                    value = _leaf(pairs[start:stop])
                    output = F.linear(value, module.weight[channels])
                    (dz,) = _vjp(
                        output,
                        (value,),
                        module.parameters(),
                        gradient[start:stop],
                        parameter_grads,
                    )
                gp[start:stop].add_(dz)
        del dl, dr, gradient

    # Both node and pair branches use old memories. The full vector is only p-wide.
    vector = _g2_vector(layer, pairs, nodes, ops)
    vector_gradient = torch.empty_like(vector)
    for start in range(0, len(nodes), ops.row_chunk_size):
        stop = min(start + ops.row_chunk_size, len(nodes))
        with torch.enable_grad():
            h, v = _leaf(nodes[start:stop]), _leaf(vector[start:stop])
            output = layer.node_norm(layer.node_update(torch.cat((h, v), dim=-1)))
            dh, dv = _vjp(
                output, (h, v), layer.parameters(), node_gradient[start:stop], parameter_grads
            )
        gh[start:stop].add_(dh)
        vector_gradient[start:stop] = dv
    del vector
    for start, stop in ops.rows():
        sources = ops.source_indices(start, stop, pairs.device)
        targets = ops.target_indices(start, stop, pairs.device)
        with torch.enable_grad():
            z, h = _leaf(pairs[start:stop]), _leaf(nodes[targets])
            output = (
                layer.matvec_pairs(z) * layer.matvec_nodes(h) * ops.valencies(start, stop, pairs)
            )
            dz, dh = _vjp(
                output, (z, h), layer.parameters(), vector_gradient[sources], parameter_grads
            )
        gp[start:stop].add_(dz)
        gh.index_add_(0, targets, dh)
    # Node gradients are small; retain a separate accumulator even when consuming.
    return gp, gh


def _joint_check(layer):
    if not isinstance(layer.message_activation, Sine):
        raise ValueError("streamed joint products require the native Sine activation")
    if len(layer.update.net) != 3:
        raise ValueError("streamed joint execution requires a one-hidden-layer update")


def _joint_relation_tables(layer):
    """Project the three atomic relations once per preactivation execution.

    These tiny tables are never retained across calls or used for the route
    VJP. The real-valued projections are unchanged; a smaller GEMM shape can
    change floating-point rounding relative to projecting every repeated row.
    """
    weight = layer.message_first.weight
    e0, r0 = layer.object_dim, layer.object_dim + layer.relation_dim
    r1 = r0 + layer.relation_dim
    relations = layer.relation_embedding.weight
    right = F.linear(relations, weight[:, e0:r0])
    left = F.linear(relations, weight[:, r0:r1])
    replacement = F.linear(
        weight.new_ones((1, layer.object_dim)), weight[:, :e0], layer.message_first.bias
    )
    return right, left, replacement


def _joint_route(layer, pairs, ops, start, stop, channels, side, relation_tables=None):
    weight = layer.message_first.weight[channels]
    e0, r0 = layer.object_dim, layer.object_dim + layer.relation_dim
    r1, s0 = r0 + layer.relation_dim, r0 + layer.relation_dim + layer.state_dim
    # Compressed graph backends have symmetric atomic labels, including in
    # relabelled gauges. Preserve the dense API's custom asymmetric code tests.
    if side == "right" and ops.is_dense:
        transposed = ops.transpose_indices(start, stop, "cpu")
        codes = ops.relation_codes_at(transposed, pairs.device)
    else:
        codes = ops.relation_codes(start, stop, pairs.device)
    if relation_tables is None:
        relations = layer.relation_embedding(codes)
        relation = F.linear(relations, weight[:, e0:r0] if side == "right" else weight[:, r0:r1])
    else:
        table = relation_tables[0 if side == "right" else 1]
        relation = table[:, channels][codes]
    if side == "right":
        return relation + F.linear(pairs, weight[:, s0:])
    # The native encoder's object features are fixed ones, never learned IDs.
    if relation_tables is None:
        ones = pairs.new_ones((1, layer.object_dim))
        replacement = F.linear(ones, weight[:, :e0], layer.message_first.bias[channels])
    else:
        replacement = relation_tables[2][:, channels]
    return replacement + relation + F.linear(pairs, weight[:, r1:s0])


def _joint_operand(layer, pairs, ops, channels, side, trig, relation_tables=None):
    result = pairs.new_empty((len(pairs), channels.stop - channels.start))
    frequency = layer.message_activation.frequency
    for start, stop in ops.rows():
        route = _joint_route(
            layer, pairs[start:stop], ops, start, stop, channels, side, relation_tables
        )
        result[start:stop] = trig(frequency * route)
    return result


def _joint_sincos_operands(layer, pairs, ops, channels, side, relation_tables):
    """Reuse each row's route and phase; retain two independently owned stripes."""
    sine = pairs.new_empty((len(pairs), channels.stop - channels.start))
    cosine = torch.empty_like(sine)
    for start, stop in ops.rows():
        route = _joint_route(
            layer, pairs[start:stop], ops, start, stop, channels, side, relation_tables
        )
        phase = layer.message_activation.frequency * route
        sine[start:stop], cosine[start:stop] = torch.sin(phase), torch.cos(phase)
    return sine, cosine


def _joint_local(layer, pairs, order):
    first = layer.update.net[0]
    width = layer.state_dim
    value = F.linear(pairs, first.weight[:, :width], first.bias)
    if layer.message_second.bias is not None:
        value = value + F.linear(order * layer.message_second.bias, first.weight[:, width:])
    return value


def _joint_composed_weight(layer):
    """Small per-execution composition; no nonlinear map lies between these weights.

    Bias paths remain in _joint_local. Reassociation preserves the real model,
    but its floating-point output need not equal the two original linear maps.
    """
    return layer.update.net[0].weight[:, layer.state_dim :] @ layer.message_second.weight


def _joint_preactivation(
    layer, pairs, ops, channel_chunk, composed_weight=None, *, cache_joint_operands=False
):
    _joint_check(layer)
    if composed_weight is None:
        composed_weight = _joint_composed_weight(layer)
    relation_tables = _joint_relation_tables(layer)
    result = pairs.new_empty((len(pairs), layer.update.net[0].out_features))
    for start, stop in ops.rows():
        result[start:stop] = _joint_local(layer, pairs[start:stop], ops.order)
    for channels in _stripes(layer.message_dim, channel_chunk):
        if cache_joint_operands:
            left_sin, left_cos = _joint_sincos_operands(
                layer, pairs, ops, channels, "right", relation_tables
            )
            right_sin, right_cos = _joint_sincos_operands(
                layer, pairs, ops, channels, "left", relation_tables
            )
        for index, (left_trig, right_trig) in enumerate(
            ((torch.sin, torch.cos), (torch.cos, torch.sin))
        ):
            if cache_joint_operands:
                if index == 0:
                    left, right = left_sin, right_cos
                    del left_sin, right_cos
                else:
                    left, right = left_cos, right_sin
                    del left_cos, right_sin
            else:
                left = _joint_operand(
                    layer, pairs, ops, channels, "right", left_trig, relation_tables
                )
                right = _joint_operand(
                    layer, pairs, ops, channels, "left", right_trig, relation_tables
                )
            product = product_forward(ops.backend, left, right)
            del left, right
            for start, stop in ops.rows():
                result[start:stop].add_(F.linear(product[start:stop], composed_weight[:, channels]))
            del product
    return result


@torch.no_grad()
def joint_layer_forward(layer, norm, pairs, ops, channel_chunk, *, cache_joint_operands=False):
    """Native sine layer with constant object features and structural relations."""
    value = _joint_preactivation(
        layer, pairs, ops, channel_chunk, cache_joint_operands=cache_joint_operands
    )
    result = value if value.shape[1] == layer.state_dim else pairs.new_empty(pairs.shape)
    for start, stop in ops.rows():
        updated = layer.update.net[2](layer.update.net[1](value[start:stop]))
        if layer.residual:
            updated = updated + pairs[start:stop]
        result[start:stop] = norm(updated)
    return result


@torch.no_grad()
def joint_layer_vjp(
    layer,
    norm,
    pairs,
    gradient,
    ops,
    channel_chunk,
    parameter_grads,
    *,
    consume_gradient=False,
):
    """Differentiate both sine products, with every original bias/residual path."""
    # Only this small weight graph survives the stripe loop. Every product
    # contribution accumulates its adjoint here, then both original parameter
    # tensors receive their chain-rule gradients once. Frozen tensors are skipped.
    composed_parameters = (layer.update.net[0].weight, layer.message_second.weight)
    with torch.enable_grad():
        composed_weight = _joint_composed_weight(layer)
    composed_gradient = torch.zeros_like(composed_weight) if composed_weight.requires_grad else None
    value = _joint_preactivation(layer, pairs, ops, channel_chunk, composed_weight)
    gp = gradient if consume_gradient and gradient.shape == pairs.shape else torch.zeros_like(pairs)
    for start, stop in ops.rows():
        with torch.enable_grad():
            a, z = _leaf(value[start:stop]), _leaf(pairs[start:stop])
            output = layer.update.net[2](layer.update.net[1](a))
            if layer.residual:
                output = output + z
            output = norm(output)
            da, dz = _vjp(
                output,
                (a, z),
                (*layer.parameters(), *norm.parameters()),
                gradient[start:stop],
                parameter_grads,
            )
        value[start:stop] = da
        # The incoming row has now been consumed by normalization and residual.
        gp[start:stop] = dz
    for start, stop in ops.rows():
        with torch.enable_grad():
            z = _leaf(pairs[start:stop])
            output = _joint_local(layer, z, ops.order)
            (dz,) = _vjp(output, (z,), layer.parameters(), value[start:stop], parameter_grads)
        gp[start:stop].add_(dz)
    for channels in _stripes(layer.message_dim, channel_chunk):
        for left_trig, right_trig in ((torch.sin, torch.cos), (torch.cos, torch.sin)):
            left = _joint_operand(layer, pairs, ops, channels, "right", left_trig)
            right = _joint_operand(layer, pairs, ops, channels, "left", right_trig)
            product = product_forward(ops.backend, left, right)
            product_gradient = torch.empty_like(product)
            for start, stop in ops.rows():
                product_gradient[start:stop] = F.linear(
                    value[start:stop], composed_weight[:, channels].T
                )
                if composed_gradient is not None:
                    composed_gradient[:, channels].add_(value[start:stop].T @ product[start:stop])
            del product
            dl, dr = product_vjp(ops.backend, left, right, product_gradient)
            del left, right, product_gradient
            for side, trig, route_gradient in (("right", left_trig, dl), ("left", right_trig, dr)):
                for start, stop in ops.rows():
                    with torch.enable_grad():
                        z = _leaf(pairs[start:stop])
                        route = _joint_route(layer, z, ops, start, stop, channels, side)
                        output = trig(layer.message_activation.frequency * route)
                        (dz,) = _vjp(
                            output,
                            (z,),
                            layer.parameters(),
                            route_gradient[start:stop],
                            parameter_grads,
                        )
                    gp[start:stop].add_(dz)
            del dl, dr, route_gradient
    if composed_gradient is not None and len(pairs):
        with torch.enable_grad():
            _vjp(composed_weight, (), composed_parameters, composed_gradient, parameter_grads)
    return gp


__all__ = ["g2_layer_forward", "g2_layer_vjp", "joint_layer_forward", "joint_layer_vjp"]
