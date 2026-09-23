"""Exact first-order encoder replay with row tiles and product-channel stripes.

Only small pooled summaries survive the encoder forward. Backward reconstructs
layer prefixes and differentiates one layer at a time. Pointwise autograd tapes
cover row tiles, and contraction tapes cover channel stripes. This deliberately
trades recomputation for storage; it is not a measured GPU memory guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from .backbones import G2N2Encoder, PPGNPlusPlusEncoder, _positive
from .joint_ilg3 import JointILG3Encoder
from .streaming_ops import MAX_ATOMIC_CACHE_BYTES, PairStructure, product_forward, product_vjp


@dataclass(frozen=True)
class StreamingOptions:
    row_chunk_size: int = 4096
    channel_chunk_size: int = 1
    cache_ppgn_producers: bool = False
    atomic_first_layer: bool = False
    cache_joint_operands: bool = False

    def __post_init__(self):
        _positive("row_chunk_size", self.row_chunk_size)
        _positive("channel_chunk_size", self.channel_chunk_size)
        if type(self.cache_ppgn_producers) is not bool:
            raise ValueError("cache_ppgn_producers must be Boolean")
        if self.cache_ppgn_producers and self.channel_chunk_size != 1:
            raise ValueError("cached PPGN producers preserve channel_chunk_size=1")
        if type(self.atomic_first_layer) is not bool:
            raise ValueError("atomic_first_layer must be Boolean")
        if self.atomic_first_layer and self.cache_ppgn_producers:
            raise ValueError("atomic first layer and PPGN producer cache support different models")
        if type(self.cache_joint_operands) is not bool:
            raise ValueError("cache_joint_operands must be Boolean")


def _parameters(module):
    return tuple(p for p in module.parameters() if p.requires_grad)


def _accumulate(destination, parameters, gradients):
    for parameter, gradient in zip(parameters, gradients, strict=True):
        if gradient is not None:
            key = id(parameter)
            if key in destination:
                destination[key].add_(gradient.detach())
            else:
                destination[key] = gradient.detach().clone()


def _pointwise_vjp(value, inputs, gradient, module, destination):
    parameters = _parameters(module)
    derivatives = torch.autograd.grad(value, (*inputs, *parameters), gradient, allow_unused=True)
    _accumulate(destination, parameters, derivatives[len(inputs) :])
    return derivatives[: len(inputs)]


def _selected(module, ops, start, stop, device):
    # Only equality membership is needed, not relabel-dependent adjacency.
    diagonal, off_diagonal = ops.diagonal_selection(start, stop, device)
    return ((module.diagonal, diagonal), (module.off_diagonal, off_diagonal))


def _producer(layer, pairs, ops, first, last, *, left):
    module = layer.left if left else layer.right
    output = pairs.new_empty((len(pairs), last - first))
    for start, stop in ops.rows():
        source = pairs[start:stop]
        if left:
            transposed = pairs[ops.transpose_indices(start, stop, pairs.device)]
            source = torch.cat((source, transposed), dim=-1)
        for mlp, indices in _selected(module, ops, start, stop, pairs.device):
            if indices.numel():
                hidden = mlp[1](mlp[0](source[indices]))
                output[start:stop][indices] = F.linear(
                    hidden,
                    mlp[2].weight[first:last],
                    None if mlp[2].bias is None else mlp[2].bias[first:last],
                )
    return output


def _ppgn_accumulator(layer, pairs, ops, channel_chunk):
    width = layer.update.diagonal[0].out_features
    accumulator = pairs.new_empty((len(pairs), width))
    for start, stop in ops.rows():
        for mlp, indices in _selected(layer.update, ops, start, stop, pairs.device):
            if indices.numel():
                accumulator[start:stop][indices] = F.linear(
                    pairs[start:stop][indices],
                    mlp[0].weight[:, layer.product_channels :],
                    mlp[0].bias,
                )
    for first in range(0, layer.product_channels, channel_chunk):
        last = min(first + channel_chunk, layer.product_channels)
        left = _producer(layer, pairs, ops, first, last, left=True)
        right = _producer(layer, pairs, ops, first, last, left=False)
        product = product_forward(ops.backend, left, right)
        del left, right
        for start, stop in ops.rows():
            for mlp, indices in _selected(layer.update, ops, start, stop, pairs.device):
                if indices.numel():
                    accumulator[start:stop][indices] += F.linear(
                        product[start:stop][indices], mlp[0].weight[:, first:last]
                    )
        del product
    return accumulator


@torch.no_grad()
def ppgn_layer_forward(layer, pairs, ops, channel_chunk):
    accumulator = _ppgn_accumulator(layer, pairs, ops, channel_chunk)
    if accumulator.shape[-1] == layer.out_channels:
        output = accumulator
    else:
        output = pairs.new_empty((len(pairs), layer.out_channels))
    for start, stop in ops.rows():
        for mlp, indices in _selected(layer.update, ops, start, stop, pairs.device):
            if indices.numel():
                output[start:stop][indices] = layer.norm(
                    mlp[2](mlp[1](accumulator[start:stop][indices]))
                )
    return output


def _producer_vjp(
    layer, pairs, ops, first, last, gradient, *, left, input_gradient, parameter_grads
):
    module = layer.left if left else layer.right
    for start, stop in ops.rows():
        transpose = ops.transpose_indices(start, stop, pairs.device) if left else None
        for mlp, indices in _selected(module, ops, start, stop, pairs.device):
            if not indices.numel():
                continue
            with torch.enable_grad():
                own = pairs[start:stop][indices].detach().requires_grad_()
                inputs = (own,)
                source = own
                if left:
                    other = pairs[transpose[indices]].detach().requires_grad_()
                    inputs = own, other
                    source = torch.cat(inputs, dim=-1)
                hidden = mlp[1](mlp[0](source))
                value = F.linear(
                    hidden,
                    mlp[2].weight[first:last],
                    None if mlp[2].bias is None else mlp[2].bias[first:last],
                )
                derivatives = _pointwise_vjp(
                    value, inputs, gradient[start:stop][indices], mlp, parameter_grads
                )
            input_gradient[start:stop][indices] += derivatives[0]
            if left:
                # Orbital transpose is a permutation; each tile has unique targets.
                input_gradient[transpose[indices]] += derivatives[1]


@torch.no_grad()
def ppgn_layer_vjp(
    layer, pairs, gradient, ops, channel_chunk, parameter_grads, *, consume_gradient=False
):
    """Return dL/dpairs; optionally recycle a caller-owned incoming adjoint."""
    accumulator = _ppgn_accumulator(layer, pairs, ops, channel_chunk)
    for start, stop in ops.rows():
        for mlp, indices in _selected(layer.update, ops, start, stop, pairs.device):
            if not indices.numel():
                continue
            with torch.enable_grad():
                tile = accumulator[start:stop][indices].detach().requires_grad_()
                value = layer.norm(mlp[2](mlp[1](tile)))
                params = (*_parameters(mlp[2]), *_parameters(layer.norm))
                derivatives = torch.autograd.grad(
                    value, (tile, *params), gradient[start:stop][indices], allow_unused=True
                )
                _accumulate(parameter_grads, params, derivatives[1:])
            accumulator[start:stop][indices] = derivatives[0]
    if consume_gradient and gradient.shape == pairs.shape:
        input_gradient = gradient.zero_()
    else:
        input_gradient = torch.zeros_like(pairs)
    # No incoming-adjoint reads occur after recycling it above.
    for start, stop in ops.rows():
        for mlp, indices in _selected(layer.update, ops, start, stop, pairs.device):
            if not indices.numel():
                continue
            with torch.enable_grad():
                tile = pairs[start:stop][indices].detach().requires_grad_()
                value = F.linear(tile, mlp[0].weight[:, layer.product_channels :], mlp[0].bias)
                (own,) = _pointwise_vjp(
                    value, (tile,), accumulator[start:stop][indices], mlp[0], parameter_grads
                )
            input_gradient[start:stop][indices] += own
    for first in range(0, layer.product_channels, channel_chunk):
        last = min(first + channel_chunk, layer.product_channels)
        left = _producer(layer, pairs, ops, first, last, left=True)
        right = _producer(layer, pairs, ops, first, last, left=False)
        product = product_forward(ops.backend, left, right)
        product_gradient = torch.empty_like(product)
        for start, stop in ops.rows():
            for mlp, indices in _selected(layer.update, ops, start, stop, pairs.device):
                if not indices.numel():
                    continue
                with torch.enable_grad():
                    tile = product[start:stop][indices].detach().requires_grad_()
                    value = F.linear(tile, mlp[0].weight[:, first:last])
                    (own,) = _pointwise_vjp(
                        value, (tile,), accumulator[start:stop][indices], mlp[0], parameter_grads
                    )
                product_gradient[start:stop][indices] = own
        del product
        left_gradient, right_gradient = product_vjp(ops.backend, left, right, product_gradient)
        del left, right, product_gradient
        _producer_vjp(
            layer,
            pairs,
            ops,
            first,
            last,
            left_gradient,
            left=True,
            input_gradient=input_gradient,
            parameter_grads=parameter_grads,
        )
        del left_gradient
        _producer_vjp(
            layer,
            pairs,
            ops,
            first,
            last,
            right_gradient,
            left=False,
            input_gradient=input_gradient,
            parameter_grads=parameter_grads,
        )
        del right_gradient
    return input_gradient


def _kind(encoder):
    if type(encoder) is PPGNPlusPlusEncoder:
        return "ppgnpp"
    if type(encoder) is G2N2Encoder:
        return "g2n2"
    if type(encoder) is JointILG3Encoder:
        return "jointilg3"
    raise TypeError("streaming supports PPGN++, G2N2 and native sine joint encoders")


def _initial(encoder, ops, prototype):
    kind = _kind(encoder)
    if kind != "jointilg3":
        pairs = ops.backend.atomic_features(dtype=prototype.dtype, device=prototype.device)
        pairs = pairs.reshape(ops.backend.pair_state_count, 3)
        if kind == "g2n2":
            return pairs[:, :2].contiguous(), ops.backend.node_ones(
                1, dtype=prototype.dtype, device=prototype.device
            )
        return pairs, None
    pairs = prototype.new_empty((ops.backend.pair_state_count, encoder.hidden_dim))
    for start, stop in ops.rows():
        codes = ops.relation_codes(start, stop, prototype.device)
        relations = encoder.initial_relation_embedding(codes)
        pairs[start:stop] = encoder.pair_initialization(
            torch.cat((prototype.new_ones((stop - start, 2)), relations), dim=-1)
        )
    return pairs, None


def _layer_forward(encoder, index, pairs, nodes, ops, options):
    kind = _kind(encoder)
    if kind == "ppgnpp":
        return ppgn_layer_forward(
            encoder.layers[index], pairs, ops, options.channel_chunk_size
        ), None
    from .streaming_extra_layers import g2_layer_forward, joint_layer_forward

    if kind == "g2n2":
        return g2_layer_forward(
            encoder.layers[index], pairs, nodes, ops, options.channel_chunk_size
        )
    return joint_layer_forward(
        encoder.layers[index],
        encoder.norms[index],
        pairs,
        ops,
        options.channel_chunk_size,
        cache_joint_operands=options.cache_joint_operands,
    ), None


def _summary(encoder, pairs, nodes, ops, index):
    if _kind(encoder) == "jointilg3":
        readout = encoder.pair_readouts[index if encoder.readout_layers == "all" else 0]
        result = pairs.new_zeros(encoder.hidden_dim)
        for start, stop in ops.rows():
            result.add_((readout(pairs[start:stop]) * ops.weights(start, stop, pairs)).sum(0))
        return result
    summary = ops.pair_summary(pairs)
    if nodes is not None:
        summary = torch.cat((ops.node_pool(nodes), summary))
    return summary


def _forward_summaries(encoder, ops, options, prototype):
    pairs, nodes = _initial(encoder, ops, prototype)
    summaries = [_summary(encoder, pairs, nodes, ops, 0)] if encoder.readout_layers == "all" else []
    for index in range(len(encoder.layers)):
        pairs, nodes = _layer_forward(encoder, index, pairs, nodes, ops, options)
        if encoder.readout_layers == "all":
            summaries.append(_summary(encoder, pairs, nodes, ops, index + 1))
    if encoder.readout_layers == "last":
        summaries.append(_summary(encoder, pairs, nodes, ops, len(encoder.layers)))
    if _kind(encoder) == "jointilg3":
        # Object features are fixed to one. Multiplicity is the graph order.
        summaries.append(encoder.object_readout(prototype.new_ones((1, 1)))[0] * ops.backend.order)
    return summaries


def _prefix(encoder, ops, options, prototype, depth):
    pairs, nodes = _initial(encoder, ops, prototype)
    for index in range(depth):
        pairs, nodes = _layer_forward(encoder, index, pairs, nodes, ops, options)
    return pairs, nodes


def _inject_summary(
    encoder, ops, index, pairs, summary_gradient, pair_gradient, node_gradient, parameter_grads
):
    if _kind(encoder) == "jointilg3":
        readout = encoder.pair_readouts[index if encoder.readout_layers == "all" else 0]
        for start, stop in ops.rows():
            with torch.enable_grad():
                tile = pairs[start:stop].detach().requires_grad_()
                value = readout(tile)
                gradient = ops.weights(start, stop, pairs) * summary_gradient
                (own,) = _pointwise_vjp(value, (tile,), gradient, readout, parameter_grads)
            pair_gradient[start:stop].add_(own)
        return
    if node_gradient is not None:
        width = node_gradient.shape[-1]
        node_gradient.add_(ops.node_pool_vjp(summary_gradient[:width], node_gradient))
        summary_gradient = summary_gradient[width:]
    for start, stop in ops.rows():
        pair_gradient[start:stop].add_(
            ops.pair_summary_vjp(summary_gradient, start, stop, pair_gradient)
        )


class _EncoderReplay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, encoder, backend, options, *parameters):
        ctx.encoder, ctx.ops, ctx.options = (
            encoder,
            PairStructure(
                backend,
                row_chunk_size=options.row_chunk_size,
                cache_relation_codes=_kind(encoder) == "jointilg3",
            ),
            options,
        )
        ctx.save_for_backward(*parameters)
        ctx.parameter_ids = tuple(id(parameter) for parameter in parameters)
        ctx.all_parameters = tuple(encoder.parameters())
        # Inference tensors have no version counter and no backward replay.
        # Models may legitimately be constructed inside inference_mode too.
        ctx.parameter_versions = (
            ()
            if torch.is_inference_mode_enabled()
            else tuple(parameter._version for parameter in ctx.all_parameters)
        )
        prototype = next(encoder.parameters())
        ctx.empty_joint = _kind(encoder) == "jointilg3" and backend.order == 0
        if ctx.empty_joint:
            return prototype.new_zeros(encoder.output_dim)
        ctx.summaries = _forward_summaries(encoder, ctx.ops, options, prototype)
        head = encoder.graph_readout if _kind(encoder) == "jointilg3" else encoder.head
        return head(torch.cat(ctx.summaries))

    @staticmethod
    @once_differentiable
    def backward(ctx, output_gradient):
        parameters = ctx.saved_tensors
        current = tuple(ctx.encoder.parameters())
        if len(current) != len(ctx.all_parameters) or any(
            now is not before or now._version != version
            for now, before, version in zip(
                current, ctx.all_parameters, ctx.parameter_versions, strict=True
            )
        ):
            raise RuntimeError("encoder parameters changed between streaming forward and backward")
        if ctx.empty_joint:
            return None, None, None, *(torch.zeros_like(p) for p in parameters)
        encoder, ops, options = ctx.encoder, ctx.ops, ctx.options
        prototype = next(encoder.parameters())
        kind = _kind(encoder)
        parameter_grads = {}
        head = encoder.graph_readout if kind == "jointilg3" else encoder.head
        with torch.enable_grad():
            summaries = tuple(value.detach().requires_grad_() for value in ctx.summaries)
            head_params = _parameters(head)
            derivatives = torch.autograd.grad(
                head(torch.cat(summaries)),
                (*summaries, *head_params),
                output_gradient,
                allow_unused=True,
            )
            _accumulate(parameter_grads, head_params, derivatives[len(summaries) :])
        summary_gradients = derivatives[: len(summaries)]
        pair_gradient = prototype.new_zeros((ops.backend.pair_state_count, encoder.hidden_dim))
        node_gradient = (
            prototype.new_zeros((ops.backend.node_state_count, encoder.hidden_dim))
            if kind == "g2n2"
            else None
        )
        for index in reversed(range(len(encoder.layers))):
            pairs, nodes = _prefix(encoder, ops, options, prototype, index)
            if encoder.readout_layers == "all" or index == len(encoder.layers) - 1:
                selected = index + 1 if encoder.readout_layers == "all" else 0
                readout_pairs = pairs
                if kind == "jointilg3":
                    readout_pairs, _ = _layer_forward(encoder, index, pairs, nodes, ops, options)
                _inject_summary(
                    encoder,
                    ops,
                    index + 1,
                    readout_pairs,
                    summary_gradients[selected],
                    pair_gradient,
                    node_gradient,
                    parameter_grads,
                )
                del readout_pairs
            if kind == "ppgnpp":
                pair_gradient = ppgn_layer_vjp(
                    encoder.layers[index],
                    pairs,
                    pair_gradient,
                    ops,
                    options.channel_chunk_size,
                    parameter_grads,
                    consume_gradient=True,
                )
            else:
                from .streaming_extra_layers import g2_layer_vjp, joint_layer_vjp

                if kind == "g2n2":
                    pair_gradient, node_gradient = g2_layer_vjp(
                        encoder.layers[index],
                        pairs,
                        nodes,
                        pair_gradient,
                        node_gradient,
                        ops,
                        options.channel_chunk_size,
                        parameter_grads,
                        consume_gradient=True,
                    )
                else:
                    pair_gradient = joint_layer_vjp(
                        encoder.layers[index],
                        encoder.norms[index],
                        pairs,
                        pair_gradient,
                        ops,
                        options.channel_chunk_size,
                        parameter_grads,
                        consume_gradient=True,
                    )
            del pairs, nodes
        if kind == "jointilg3":
            if encoder.readout_layers == "all":
                pairs, _ = _initial(encoder, ops, prototype)
                _inject_summary(
                    encoder,
                    ops,
                    0,
                    pairs,
                    summary_gradients[0],
                    pair_gradient,
                    None,
                    parameter_grads,
                )
                del pairs
            initial_params = (
                *_parameters(encoder.initial_relation_embedding),
                *_parameters(encoder.pair_initialization),
            )
            for start, stop in ops.rows() if initial_params else ():
                with torch.enable_grad():
                    relations = encoder.initial_relation_embedding(
                        ops.relation_codes(start, stop, prototype.device)
                    )
                    output = encoder.pair_initialization(
                        torch.cat((prototype.new_ones((stop - start, 2)), relations), dim=-1)
                    )
                    gradients = torch.autograd.grad(
                        output, initial_params, pair_gradient[start:stop], allow_unused=True
                    )
                    _accumulate(parameter_grads, initial_params, gradients)
            with torch.enable_grad():
                object_params = _parameters(encoder.object_readout)
                if object_params:
                    output = (
                        encoder.object_readout(prototype.new_ones((1, 1)))[0] * ops.backend.order
                    )
                    gradients = torch.autograd.grad(
                        output, object_params, summary_gradients[-1], allow_unused=True
                    )
                    _accumulate(parameter_grads, object_params, gradients)
        # Canonical MLPs evaluate even structurally unused branches. Their zero
        # gradients must remain zero tensors (not None), including for Adam's
        # weight decay and empty graphs.
        return (
            None,
            None,
            None,
            *(
                parameter_grads.get(key, torch.zeros_like(p))
                for key, p in zip(ctx.parameter_ids, parameters, strict=True)
            ),
        )


def execute_streaming(
    encoder,
    backend,
    *,
    row_chunk_size=4096,
    channel_chunk_size=1,
    cache_ppgn_producers=False,
    atomic_first_layer=False,
    cache_joint_operands=False,
):
    """Execute the unchanged encoder with first-order, no-checkpoint replay.

    Optional cached PPGN++ producers require channel size one and an outer
    torch.no_grad context. That independent inference path never enters replay.
    Native sine operand caching also requires outer no_grad and retains two
    extra pair-by-channel stripes during the first product of each stripe.
    """
    _kind(encoder)
    options = StreamingOptions(
        row_chunk_size,
        channel_chunk_size,
        cache_ppgn_producers,
        atomic_first_layer,
        cache_joint_operands,
    )
    prototype = next(encoder.parameters())
    if cache_joint_operands:
        if _kind(encoder) != "jointilg3":
            raise ValueError("cached sine operands support only native joint ILG")
        if torch.is_grad_enabled():
            raise ValueError("cached sine operands require an outer torch.no_grad context")
    if prototype.dtype not in (torch.float32, torch.float64):
        raise ValueError("streaming execution requires float32 or float64")
    if torch.is_autocast_enabled(prototype.device.type):
        raise ValueError("streaming execution requires autocast disabled")
    if any(
        isinstance(module, (nn.modules.dropout._DropoutNd, nn.modules.batchnorm._BatchNorm))
        for module in encoder.modules()
    ):
        raise ValueError("streaming replay requires stateless deterministic modules")
    if cache_ppgn_producers:
        if _kind(encoder) != "ppgnpp":
            raise ValueError("cached producers are supported only for PPGN++")
        if torch.is_grad_enabled():
            raise ValueError("cached PPGN producers require an outer torch.no_grad context")
        from .streaming_ppgn_inference import execute_ppgn_cached

        return execute_ppgn_cached(encoder, backend, row_chunk_size=row_chunk_size)
    if atomic_first_layer:
        if _kind(encoder) != "jointilg3":
            raise ValueError("atomic first layer supports only native joint ILG")
        if torch.is_grad_enabled():
            raise ValueError("atomic first layer requires an outer torch.no_grad context")
        from .joint_atomic_inference import execute_joint_atomic

        return execute_joint_atomic(
            encoder,
            backend,
            row_chunk_size=row_chunk_size,
            channel_chunk_size=channel_chunk_size,
            cache_joint_operands=cache_joint_operands,
        )
    return _EncoderReplay.apply(encoder, backend, options, *_parameters(encoder))


class StreamingEncoder(nn.Module):
    """Wrap a canonical encoder; all original trainable modules remain intact."""

    def __init__(
        self,
        encoder,
        *,
        row_chunk_size=4096,
        channel_chunk_size=1,
        cache_ppgn_producers=False,
        atomic_first_layer=False,
        cache_joint_operands=False,
    ):
        super().__init__()
        _kind(encoder)
        self.encoder = encoder
        self.options = StreamingOptions(
            row_chunk_size,
            channel_chunk_size,
            cache_ppgn_producers,
            atomic_first_layer,
            cache_joint_operands,
        )

    def forward(self, backend):
        return execute_streaming(self.encoder, backend, **vars(self.options))


def streaming_memory_estimate(
    backend, hidden_dim, layers, *, dtype=torch.float32, row_chunk_size=4096, channel_chunk_size=1
):
    """Planning proxy for the runner's uniform-width architectures.

    Three active pair arrays, a conservative fourteen-stripe product allowance,
    node/tile buffers and small summaries. It does not assert an allocator peak;
    CUDA/library allocations and execution speed still require a hardware probe.
    Nonuniform/custom layer widths require a separate allocation analysis.
    """
    options = StreamingOptions(row_chunk_size, channel_chunk_size)
    _positive("hidden_dim", hidden_dim)
    _positive("layers", layers)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("streaming memory estimate requires float32 or float64")
    d = torch.empty((), dtype=dtype).element_size()
    q, p = backend.pair_state_count, backend.node_state_count
    # Initial atomic width is three even when a deliberately narrow h is used.
    width = max(3, hidden_dim)
    channels = min(options.channel_chunk_size, hidden_dim)
    state = q * width * d
    node_reserve = 12 * p * width * d
    rows = min(options.row_chunk_size, q)
    tile_reserve = 64 * rows * width * d + 16 * rows * 8
    # _workspace_estimate includes four packed stripes for Fourier. Keep that
    # reserve in addition to the ten-array product bound from streaming_ops.
    product_reserve = 10 * q * channels * d + backend._workspace_estimate(channels, d)
    summaries = (layers + 2) * 4 * width * d
    active = 3 * state + node_reserve + tile_reserve
    metadata = backend.cuda_metadata_bytes(dtype) if hasattr(backend, "cuda_metadata_bytes") else 0
    # This shared estimator reserves the optional native-ILG atomic cache even
    # for other backbones. The cache has one byte per state, per active graph.
    atomic_cache = q if q <= MAX_ATOMIC_CACHE_BYTES else 0
    estimate = active + product_reserve + summaries + metadata + atomic_cache
    return dict(
        order=backend.order,
        pair_states=q,
        node_states=p,
        one_pair_state_bytes=q * hidden_dim * d,
        cpu_plan_bytes=backend.cpu_plan_bytes,
        # The pair runner sums both roots' resident reserves, since two graph
        # contexts can coexist while their feature states are streamed serially.
        resident_metadata_bytes=metadata + atomic_cache,
        atomic_code_cache_reserve_bytes=atomic_cache,
        activation_estimate_bytes=active + summaries,
        checkpoint_layers=False,
        checkpoint_input_estimate_bytes=summaries,
        readout_mask_estimate_bytes=0,
        live_layer_reserve_bytes=active,
        product_workspace_estimate_bytes=product_reserve,
        estimated_device_bytes=estimate,
        preferred_device_bytes=backend.limits.preferred_device_bytes,
        hard_device_bytes=backend.limits.hard_device_bytes,
        within_preferred_budget=estimate <= backend.limits.preferred_device_bytes,
        within_hard_budget=estimate <= backend.limits.hard_device_bytes,
        execution="streaming",
        row_chunk_size=options.row_chunk_size,
        channel_chunk_size=options.channel_chunk_size,
        scope="one graph; uniform-width streaming array proxy, not a measured CUDA peak; "
        "excludes parameters/optimizer, allocator and unexamined library overhead",
    )


__all__ = ["StreamingEncoder", "StreamingOptions", "execute_streaming", "streaming_memory_estimate"]
