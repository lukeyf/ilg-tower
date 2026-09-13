"""Readout architecture diagnostics around the unchanged native streaming recurrence.

All four outputs are raw 16-vectors; the caller applies its original output
LayerNorm. The diagonal-only head retains the original constant object block.
The split head keeps the original off-diagonal/object weights and output layer,
adding one independent diagonal block drawn with a declared CPU seed, original
fan-in variance, and the encoder's fixed cell scale. This is a new readout,
not an equivalent executor or a claim of a BREC pass.
"""

from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ilg_tower.neural import streaming_executor
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.streaming_ops import PairStructure

HEAD_SEED = 20260913


def diagonal_summary(readout, pairs: Tensor, ops: PairStructure) -> Tensor:
    """Sum readout(h[v,v]) using one row per point orbit and its multiplicity."""
    indices = ops.diagonal_indices(pairs.device)
    return (readout(pairs[indices]) * ops.point_weights(pairs)).sum(0)


@torch.no_grad()
def readout_diagnostics(
    encoder: JointILG3Encoder,
    backend,
    forward: Callable[[], Tensor],
    *,
    head_seed: int = HEAD_SEED,
) -> dict:
    """Call ``forward()`` once, e.g. ``lambda: streaming_model(backend)``.

    Requires nonempty carriers, all-layer readouts, sine(5x), and 16 outputs.
    ``outputs`` contains baseline/diagonal_only/replace_object/split; ``summaries``
    contains pair/diagonal/off_diagonal [layers+1,hidden] and object [hidden].
    ``head`` records the split initialization and its small added weight matrix.
    Captures only pooled vectors; no pair state survives its summary call.
    The scoped module hook requires serial execution in this diagnostic process.
    """
    if not isinstance(encoder, JointILG3Encoder):
        raise TypeError("readout diagnostics require native JointILG3Encoder")
    if backend.order <= 0 or encoder.readout_layers != "all" or encoder.output_dim != 16:
        raise ValueError("require nonempty carrier, all-layer readouts, and 16 outputs")
    if encoder.activation_name != "sine" or any(
        module.frequency != 5 for module in encoder.modules() if isinstance(module, Sine)
    ):
        raise ValueError("readout diagnostics require unchanged sine(5x) throughout")
    ops = PairStructure(backend)
    if not ops.is_dense and not np.array_equal(
        backend.weights[backend.diagonal_indices], backend.point_sizes
    ):
        raise ValueError("diagonal multiplicities do not match point-orbit sizes")
    prototype = next(encoder.parameters())
    if ops.point_weights(prototype).sum().item() != backend.order:
        raise ValueError("point-orbit sizes do not cover the carrier")
    diagonal, captured = {}, []
    original = streaming_executor._summary

    def collect(model, pairs, nodes, current_ops, index):
        if model is encoder and current_ops.backend is backend:
            diagonal[index] = diagonal_summary(encoder.pair_readouts[index], pairs, current_ops)
        return original(model, pairs, nodes, current_ops, index)

    hook = encoder.graph_readout.register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach().clone())
    )
    try:
        with patch.object(streaming_executor, "_summary", collect):
            baseline = forward()
    finally:
        hook.remove()
    layers = len(encoder.layers)
    if len(captured) != 1 or set(diagonal) not in (
        set(range(layers + 1)),
        set(range(1, layers + 1)),
    ):
        raise ValueError("forward must execute this encoder/backend once via streaming")
    # Atomic layer zero bypasses _summary; every initial diagonal has equality type.
    if 0 not in diagonal:
        equality = encoder.initial_relation_embedding(
            torch.zeros(1, dtype=torch.long, device=prototype.device)
        )
        initial = encoder.pair_initialization(torch.cat((prototype.new_ones((1, 2)), equality), -1))
        diagonal[0] = encoder.pair_readouts[0](initial)[0] * backend.order
    head_input = captured[0].reshape(layers + 2, encoder.hidden_dim)
    pair, objects = head_input[:-1], head_input[-1]
    diag = torch.stack([diagonal[index] for index in range(layers + 1)])
    off = pair - diag
    first, sine, last = encoder.graph_readout.net
    scale = getattr(getattr(encoder, "_cell_scale_profile", None), "scale", 1.0) ** 2
    generator = torch.Generator(device="cpu").manual_seed(head_seed)
    extra = (
        torch.empty(first.out_features, pair.numel(), dtype=torch.float32)
        .uniform_(-(first.in_features**-0.5), first.in_features**-0.5, generator=generator)
        .to(first.weight)
        * scale
    )
    net = encoder.graph_readout.net
    split_preactivation = first(torch.cat((off.flatten(), objects))) + F.linear(
        diag.flatten(), extra
    )
    outputs = {
        "baseline": baseline,
        "diagonal_only": net(torch.cat((diag.flatten(), objects))),
        "replace_object": net(torch.cat((pair.flatten(), diag[-1]))),
        "split": last(sine(split_preactivation)),
    }
    return {
        "outputs": outputs,
        "summaries": {"pair": pair, "diagonal": diag, "off_diagonal": off, "object": objects},
        "head": {"seed": head_seed, "sine_frequency": 5, "scale": scale, "diagonal_weight": extra},
    }
