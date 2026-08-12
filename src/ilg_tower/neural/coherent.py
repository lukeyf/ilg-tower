"""Coherent-count features for one paper-3-WL refinement round.

For pair channels ``X[i,j,c]`` the joint count tensor is

``N[i,j,b,a] = sum_g X[i,g,b] * X[g,j,a]``.

When ``X`` is a one-hot encoding of a finite pair-color domain, ``N`` records
the multiplicity of every ordered color pair in the folklore 2-FWL message
multiset.  Concatenating the old one-hot color with the flattened ``C x C``
count table is therefore a lossless signature for one refinement round,
before an injective relabeling is applied.

The differentiable functions in this module also accept soft floating-point
channels.  Their outputs then remain useful neural features, but no arbitrary
learned projection of those features is claimed to be injective.
"""

from __future__ import annotations

try:
    import torch
    from torch import Tensor, nn
except ModuleNotFoundError as exc:  # pragma: no cover - import guard
    raise RuntimeError(
        "PyTorch is required for ilg_tower.neural; install `ilg-tower[neural]`."
    ) from exc


def _validate_pair_channels(pair_channels: Tensor) -> tuple[int, int]:
    if not isinstance(pair_channels, Tensor):
        raise ValueError("pair_channels must be a torch.Tensor")
    if pair_channels.ndim != 3 or pair_channels.shape[0] != pair_channels.shape[1]:
        raise ValueError("pair_channels must have shape [N,N,C]")
    color_count = int(pair_channels.shape[2])
    if color_count == 0:
        raise ValueError("pair_channels must have at least one color channel")
    if pair_channels.is_complex():
        raise ValueError("pair_channels must have a real or integral dtype")
    return int(pair_channels.shape[0]), color_count


def _safe_contraction_input(pair_channels: Tensor) -> Tensor:
    # PyTorch has no Boolean matrix product, and narrow integer products can
    # overflow before the result is returned.  Integral color indicators are
    # consequently promoted to the deterministic exact accumulator type.
    if not pair_channels.is_floating_point():
        return pair_channels.to(dtype=torch.int64)
    return pair_channels


def coherent_count_tensor(pair_channels: Tensor) -> Tensor:
    """Return all ordered replacement-color counts in ``[N,N,C,C]`` layout.

    The last two axes are ordered ``[left_color, right_color]``: entry
    ``[i,j,b,a]`` is ``sum_g X[i,g,b] X[g,j,a]``.  Floating inputs retain their
    dtype and autograd history.  Boolean and integral inputs are promoted to
    ``int64`` so that Boolean contraction is supported and narrow accumulator
    overflow is avoided.

    Integral one-hot inputs produce exact counts.  Floating one-hot inputs are
    exact only within the integer range and contraction guarantees of their
    dtype; use :func:`exact_coherent_signature_features` when a protected
    deterministic signature is required.
    """

    _validate_pair_channels(pair_channels)
    values = _safe_contraction_input(pair_channels)
    return torch.einsum("igb,gja->ijba", values, values)


def coherent_signature_features(pair_channels: Tensor) -> Tensor:
    """Return differentiable old-color plus flattened coherent-count features.

    The output shape is ``[N,N,C+C*C]``.  Count channels use row-major
    ``(left_color, right_color)`` order.  On exactly accumulated integral
    one-hot inputs, equality of these uncompressed features is exactly equality
    of one folklore 2-FWL round's old-color/message-multiset signatures.
    """

    _, color_count = _validate_pair_channels(pair_channels)
    counts = coherent_count_tensor(pair_channels)
    old_colors = pair_channels.to(dtype=counts.dtype)
    return torch.cat((old_colors, counts.reshape(*counts.shape[:2], color_count**2)), dim=-1)


@torch.no_grad()
def exact_coherent_signature_features(one_hot_pair_colors: Tensor) -> Tensor:
    """Return a validated, integer-exact one-round 2-FWL signature tensor.

    ``one_hot_pair_colors`` must contain exactly one 1 in its final axis for
    every pair.  The result is an ``int64`` tensor of shape ``[N,N,C+C*C]``.
    It deliberately performs no learned compression: two entries are equal
    precisely when their old colors and ordered replacement-color multisets
    are equal.  Canonical color relabeling can therefore operate directly on
    its rows without relying on hashes or trainable weights.  Comparing two
    graphs additionally requires aligned input color channels and one shared
    next-color namespace; independently relabeling each graph is not exact
    joint 2-FWL comparison.
    """

    _validate_pair_channels(one_hot_pair_colors)
    is_binary = torch.logical_or(one_hot_pair_colors == 0, one_hot_pair_colors == 1)
    if not bool(torch.all(is_binary)):
        raise ValueError("one_hot_pair_colors must contain only zeros and ones")
    indicators = one_hot_pair_colors.to(dtype=torch.int64)
    if not bool(torch.all(indicators.sum(dim=-1) == 1)):
        raise ValueError("one_hot_pair_colors must contain exactly one active color per pair")
    return coherent_signature_features(indicators)


class CoherentCountLayer(nn.Module):
    """Parameter-free ``C+C^2`` coherent feature layer for a fixed color width.

    The layer is differentiable on floating-point inputs.  Its exact 2-FWL
    interpretation applies to uncompressed, exactly accumulated one-hot colors;
    downstream learned maps may collide unless injectivity is established
    separately.
    """

    def __init__(self, color_count: int, *, include_old_color: bool = True) -> None:
        super().__init__()
        if type(color_count) is not int or color_count <= 0:
            raise ValueError("color_count must be a positive integer")
        if type(include_old_color) is not bool:
            raise ValueError("include_old_color must be Boolean")
        self.color_count = color_count
        self.include_old_color = include_old_color

    @property
    def output_dim(self) -> int:
        return self.color_count**2 + (self.color_count if self.include_old_color else 0)

    def forward(self, pair_channels: Tensor) -> Tensor:
        _, observed_color_count = _validate_pair_channels(pair_channels)
        if observed_color_count != self.color_count:
            raise ValueError(
                f"expected {self.color_count} color channels, got {observed_color_count}"
            )
        if self.include_old_color:
            return coherent_signature_features(pair_channels)
        counts = coherent_count_tensor(pair_channels)
        return counts.reshape(*counts.shape[:2], self.color_count**2)


__all__ = [
    "CoherentCountLayer",
    "coherent_count_tensor",
    "coherent_signature_features",
    "exact_coherent_signature_features",
]
