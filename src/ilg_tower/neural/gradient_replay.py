"""Recompute deterministic graph encoders to retain one graph's tape at a time."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor


class PairGradientReplay:
    """Apply the chain rule to a loss of two shared-parameter graph embeddings.

    ``forward`` computes only two small output leaves without retaining encoder
    activations. After a scalar loss is formed from those leaves, ``backward``
    obtains its two embedding gradients and accumulates parameter gradients
    through one recomputed encoder call at a time. Loss scaling (e.g. gradient
    accumulation) belongs in the scalar passed to ``backward``. This helper never
    clears gradients or steps an optimizer.

    Callbacks must be deterministic, side-effect-free forwards with unchanged
    parameters between the two phases. In particular, dropout and running-stat
    normalization are unsupported. Recomputed embeddings are checked for exact
    equality before backpropagation; mathematical equivalence does not imply
    bitwise-identical parameter gradients because their summation order changes.
    The current BREC encoders use only stateless operations and optional LayerNorm.

    Scope is the two graph calls, not branches inside an individual adapter. No
    autocast or RNG context is captured: callers must keep the same execution
    context for both phases. One instance handles exactly one forward/backward.
    """

    def __init__(self, left: Callable[[], Tensor], right: Callable[[], Tensor]) -> None:
        self._forwards = (left, right)
        self._outputs: tuple[Tensor, Tensor] | None = None
        self._started = False

    def forward(self) -> tuple[Tensor, Tensor]:
        if self._started:
            raise RuntimeError("a pair replay instance can only be used once")
        self._started = True
        with torch.no_grad():
            outputs = tuple(callback().detach() for callback in self._forwards)
        if any(output.ndim != 1 or not output.is_floating_point() for output in outputs):
            raise ValueError("pair replay expects floating graph embedding vectors")
        self._outputs = tuple(output.requires_grad_() for output in outputs)
        return self._outputs

    def backward(self, loss: Tensor) -> None:
        if self._outputs is None:
            raise RuntimeError("call pair replay forward once before backward")
        if not torch.is_grad_enabled():
            raise RuntimeError("pair replay backward requires gradient tracking")
        outputs, self._outputs = self._outputs, None
        gradients = torch.autograd.grad(loss, outputs)
        for callback, expected, gradient in zip(self._forwards, outputs, gradients, strict=True):
            replayed = callback()
            if not torch.equal(replayed.detach(), expected.detach()):
                raise RuntimeError(
                    "pair replay embedding changed; forwards must be deterministic and stateless"
                )
            if replayed.requires_grad:
                torch.autograd.backward(replayed, gradient)
            del replayed


__all__ = ["PairGradientReplay"]
