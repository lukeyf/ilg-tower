"""Optional fixed-per-cell initialization and Adam learning-rate conditioning.

Choose the carrier order once (the maximum across both graphs), then use the
same model for all main/reliability relabelings. Positive parameter scalings are
invertible, so the original backbone function class is unchanged. They change
initialization and optimization, not the executor's equations for given weights.

Adam uses the caller's ordinary epsilon, weight decay and moment updates, with
scaled learning rates for selected complete parameter tensors. This is not an
assertion of an identical Adam trajectory under a coordinate transformation.
In particular, scaling gradients alone is not equivalent to scaling Adam steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .backbones import G2N2Encoder, PPGNPlusPlusEncoder
from .joint_ilg3 import JointILG3Encoder


@dataclass(frozen=True)
class CellScaleProfile:
    model: str
    carrier_order: int
    reference_order: int
    exponent: int
    scale: float
    parameter_scales: tuple[tuple[str, float], ...]

    def as_dict(self):
        return dict(
            profile="fixed-cell-dyadic-init-and-adam-lr-v1",
            model=self.model,
            carrier_order=self.carrier_order,
            reference_order=self.reference_order,
            exponent=self.exponent,
            scale=self.scale,
            head_scale=self.scale**2,
            parameter_scales=dict(self.parameter_scales),
            scope="Fixed once per model and shared by both graphs and all relabelings",
            adam="Selected learning rates scaled; caller epsilon and weight decay unchanged",
        )


def _selected(encoder):
    """Names and scaling powers for whole parameter tensors, never slices."""
    selected = {}
    if type(encoder) is PPGNPlusPlusEncoder:
        kind, head = "ppgnpp", "head.0.weight"
        for i, layer in enumerate(encoder.layers):
            for branch in ("diagonal", "off_diagonal"):
                prefix = f"layers.{i}.left.{branch}.2"
                selected[prefix + ".weight"] = 1
                if getattr(layer.left, branch)[2].bias is not None:
                    selected[prefix + ".bias"] = 1
    elif type(encoder) is G2N2Encoder:
        kind, head = "g2n2", "head.0.weight"
        for i in range(len(encoder.layers)):
            selected[f"layers.{i}.product_left.weight"] = 1
            selected[f"layers.{i}.matvec_pairs.weight"] = 1
    elif type(encoder) is JointILG3Encoder:
        kind, head = "jointilg3", "graph_readout.net.0.weight"
        for i, layer in enumerate(encoder.layers):
            selected[f"layers.{i}.message_second.weight"] = 1
            # The aggregate includes N times this bias, so it must scale too.
            if layer.message_second.bias is not None:
                selected[f"layers.{i}.message_second.bias"] = 1
    else:
        raise TypeError("cell scaling supports native PPGN++, G2N2 and JointILG3 encoders")
    selected[head] = 2
    return kind, selected


@torch.no_grad()
def apply_cell_scale(encoder, *, carrier_order: int, reference_order: int = 1024):
    """Condition a freshly constructed encoder once; consumes no random draws.

    s = 2**(-ceil(log2(max(1, N/reference_order)))). For N <= reference_order,
    no parameter is written, including no in-place multiplication by one.
    """
    if type(carrier_order) is not int or carrier_order < 0:
        raise ValueError("carrier_order must be a nonnegative integer")
    if type(reference_order) is not int or reference_order < 1:
        raise ValueError("reference_order must be a positive integer")
    if hasattr(encoder, "_cell_scale_profile"):
        raise ValueError("cell scaling has already been applied to this encoder")
    kind, powers = _selected(encoder)
    exponent = ((max(1, carrier_order) - 1) // reference_order).bit_length()
    scale = math.ldexp(1.0, -exponent)
    if not scale or not (scale**2):
        raise ValueError("carrier scale underflows; no invertible floating scale is available")
    parameters = dict(encoder.named_parameters())
    if not powers.keys() <= parameters.keys():
        raise ValueError("encoder parameter layout does not match the supported backbone")
    factors = tuple((name, scale**power) for name, power in powers.items())
    profile = CellScaleProfile(kind, carrier_order, reference_order, exponent, scale, factors)
    if scale != 1.0:
        for name, factor in factors:
            parameters[name].mul_(factor)
    encoder._cell_scale_profile = profile
    return profile


def adam_parameters(encoder, profile: CellScaleProfile, *, learning_rate: float):
    """Input for Adam(..., lr=learning_rate, weight_decay=existing_value).

    The identity case returns encoder.parameters() directly, preserving the
    original single-group optimizer path and parameter order. Otherwise every
    parameter appears once, including parameters not selected for scaling.
    """
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if getattr(encoder, "_cell_scale_profile", None) != profile:
        raise ValueError("profile was not applied to this encoder")
    if profile.scale == 1.0:
        return encoder.parameters()
    factors = dict(profile.parameter_scales)
    groups = {}
    for name, parameter in encoder.named_parameters():
        factor = factors.get(name, 1.0)
        if factor not in groups:
            groups[factor] = dict(params=[], lr=learning_rate * factor)
        groups[factor]["params"].append(parameter)
    return list(groups.values())


__all__ = ["CellScaleProfile", "apply_cell_scale", "adam_parameters"]
