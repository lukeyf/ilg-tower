"""PPGN++ inference with each producer MLP evaluated once per row tile.

Both producer outputs are cached. Only after their construction may the owned
input array become the update accumulator. Uniform-width layers therefore hold
three full feature arrays; unequal widths retain the old input separately when
necessary. Product stripes and tile scratch are additional. Backward prefix
replay must not use this schedule because its incoming adjoint is already live.

The final producer projections and product accumulation remain channel-one and
in their original order. Contiguous operand stripes preserve backend layouts.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .streaming_ops import PairStructure, product_forward


def _branches(module, ops, start, stop, device):
    diagonal, off_diagonal = ops.diagonal_selection(start, stop, device)
    return ((module.diagonal, diagonal), (module.off_diagonal, off_diagonal))


def _producer_cache(layer, pairs, ops, *, left):
    module = layer.left if left else layer.right
    output = pairs.new_empty((len(pairs), layer.product_channels))
    for start, stop in ops.rows():
        source = pairs[start:stop]
        if left:
            source = torch.cat(
                (source, pairs[ops.transpose_indices(start, stop, pairs.device)]), dim=-1
            )
        for mlp, indices in _branches(module, ops, start, stop, pairs.device):
            if indices.numel():
                hidden = mlp[1](mlp[0](source[indices]))
                for channel in range(layer.product_channels):
                    output[start:stop, channel : channel + 1][indices] = F.linear(
                        hidden,
                        mlp[2].weight[channel : channel + 1],
                        None if mlp[2].bias is None else mlp[2].bias[channel : channel + 1],
                    )
    return output


def ppgn_cached_layer_forward(layer, pairs, ops):
    """Consume an inference-owned input; return exactly the channel-one update."""
    if torch.is_grad_enabled():
        raise ValueError("cached PPGN producers require an outer torch.no_grad context")
    left = _producer_cache(layer, pairs, ops, left=True)
    right = _producer_cache(layer, pairs, ops, left=False)
    width = layer.update.diagonal[0].out_features
    # Both nonlinear producers have consumed every old input coordinate.
    accumulator = pairs if pairs.shape[-1] == width else pairs.new_empty((len(pairs), width))
    for start, stop in ops.rows():
        for mlp, indices in _branches(layer.update, ops, start, stop, pairs.device):
            if indices.numel():
                accumulator[start:stop][indices] = F.linear(
                    pairs[start:stop][indices],
                    mlp[0].weight[:, layer.product_channels :],
                    mlp[0].bias,
                )
    for channel in range(layer.product_channels):
        # The original producer returns contiguous Q-by-1 operands. Preserve
        # that layout as well as each projection and reduction's arithmetic.
        left_stripe = left[:, channel : channel + 1].contiguous()
        right_stripe = right[:, channel : channel + 1].contiguous()
        product = product_forward(ops.backend, left_stripe, right_stripe)
        del left_stripe, right_stripe
        for start, stop in ops.rows():
            for mlp, indices in _branches(layer.update, ops, start, stop, pairs.device):
                if indices.numel():
                    accumulator[start:stop][indices] += F.linear(
                        product[start:stop][indices], mlp[0].weight[:, channel : channel + 1]
                    )
        del product
    del left, right
    output = (
        accumulator
        if accumulator.shape[-1] == layer.out_channels
        else pairs.new_empty((len(pairs), layer.out_channels))
    )
    for start, stop in ops.rows():
        for mlp, indices in _branches(layer.update, ops, start, stop, pairs.device):
            if indices.numel():
                output[start:stop][indices] = layer.norm(
                    mlp[2](mlp[1](accumulator[start:stop][indices]))
                )
    return output


def execute_ppgn_cached(encoder, backend, *, row_chunk_size):
    """Independent inference path; never entered by encoder backward replay."""
    if torch.is_grad_enabled():
        raise ValueError("cached PPGN producers require an outer torch.no_grad context")
    ops = PairStructure(backend, row_chunk_size=row_chunk_size)
    prototype = next(encoder.parameters())
    pairs = ops.flat(backend.atomic_features(dtype=prototype.dtype, device=prototype.device))
    summaries = [ops.pair_summary(pairs)] if encoder.readout_layers == "all" else []
    for layer in encoder.layers:
        pairs = ppgn_cached_layer_forward(layer, pairs, ops)
        if encoder.readout_layers == "all":
            summaries.append(ops.pair_summary(pairs))
    if encoder.readout_layers == "last":
        summaries.append(ops.pair_summary(pairs))
    return encoder.head(torch.cat(summaries))


__all__ = ["execute_ppgn_cached", "ppgn_cached_layer_forward"]
