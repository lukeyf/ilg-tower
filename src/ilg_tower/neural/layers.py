"""Efficient pair-state layers for paper-3-WL / folklore 2-FWL."""

from __future__ import annotations

import math

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ModuleNotFoundError as exc:  # pragma: no cover - import guard
    raise RuntimeError(
        "PyTorch is required for ilg_tower.neural; install `ilg-tower[neural]`."
    ) from exc


def _require_positive_int(name: str, value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_nonnegative_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _require_finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


class Sine(nn.Module):
    """Elementwise sine activation used by the frozen BREC profile."""

    def __init__(self, frequency: float = 1.0) -> None:
        super().__init__()
        self.frequency = _require_finite_number("frequency", frequency)

    def forward(self, values: Tensor) -> Tensor:
        return torch.sin(self.frequency * values)


def activation(name: str, *, frequency: float = 1.0) -> nn.Module:
    if not isinstance(name, str):
        raise ValueError("activation name must be a string")
    choices: dict[str, nn.Module] = {
        "relu": nn.ReLU(),
        "gelu": nn.GELU(),
        "silu": nn.SiLU(),
        "tanh": nn.Tanh(),
        "sine": Sine(frequency),
    }
    try:
        return choices[name]
    except KeyError as exc:
        raise ValueError(f"unknown activation {name!r}; choose from {sorted(choices)}") from exc


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        activation_name: str = "relu",
        activation_frequency: float = 1.0,
    ) -> None:
        super().__init__()
        _require_positive_int("input_dim", input_dim)
        _require_positive_int("hidden_dim", hidden_dim)
        _require_positive_int("output_dim", output_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            activation(activation_name, frequency=activation_frequency),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.net(values)


class FactoredJointPairLayer(nn.Module):
    """Exact affine factorization of an unrestricted joint-message layer.

    For target pair ``(i,j)`` and replacement object ``g``, the unfactored
    message MLP receives

    ``[x_g, rel(g,i), rel(g,j), h(g,j), h(i,g)]``.

    Its first affine map separates into ``u_g + left_gj + right_ig``.  We
    precompute those routes once, apply the nonlinearity to a bounded
    ``[chunk,N,message_dim]`` tile, reduce over ``g``, and apply the second
    affine map once per target.  This is the same recurrence (up to floating
    summation order) with leading work ``O(N^2 h^2 + N^3 h)`` instead of
    ``O(N^3 h^2)`` for comparable widths.
    """

    def __init__(
        self,
        state_dim: int,
        object_dim: int,
        *,
        message_dim: int | None = None,
        relation_dim: int = 8,
        pair_chunk_size: int = 256,
        residual: bool = True,
        activation_name: str = "relu",
        activation_frequency: float = 1.0,
    ) -> None:
        super().__init__()
        _require_positive_int("state_dim", state_dim)
        _require_positive_int("object_dim", object_dim)
        _require_positive_int("relation_dim", relation_dim)
        _require_positive_int("pair_chunk_size", pair_chunk_size)
        if type(residual) is not bool:
            raise ValueError("residual must be Boolean")
        message_dim = state_dim if message_dim is None else message_dim
        _require_positive_int("message_dim", message_dim)
        self.state_dim = state_dim
        self.object_dim = object_dim
        self.message_dim = message_dim
        self.relation_dim = relation_dim
        self.pair_chunk_size = pair_chunk_size
        self.residual = residual

        self.relation_embedding = nn.Embedding(3, relation_dim)
        message_input_dim = object_dim + 2 * relation_dim + 2 * state_dim
        self.message_first = nn.Linear(message_input_dim, message_dim)
        self.message_activation = activation(
            activation_name,
            frequency=activation_frequency,
        )
        self.message_second = nn.Linear(message_dim, state_dim)
        self.update = MLP(
            2 * state_dim,
            state_dim,
            state_dim,
            activation_name=activation_name,
            activation_frequency=activation_frequency,
        )

    def _routes(
        self,
        pair_states: Tensor,
        object_features: Tensor,
        relation_codes: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        relation_vectors = self.relation_embedding(relation_codes)
        weight = self.message_first.weight
        e0 = self.object_dim
        r0 = e0 + self.relation_dim
        r1 = r0 + self.relation_dim
        s0 = r1 + self.state_dim

        replacement = F.linear(
            object_features,
            weight[:, :e0],
            self.message_first.bias,
        )
        # Indexed [g,j]: rel(g,j) occupies the second relation block and
        # h(g,j) occupies the first state block.
        left = F.linear(relation_vectors, weight[:, r0:r1]) + F.linear(
            pair_states,
            weight[:, r1:s0],
        )
        # Indexed [i,g]: rel(g,i) occupies the first relation block and
        # h(i,g) occupies the second state block.
        right = F.linear(
            relation_vectors.transpose(0, 1),
            weight[:, e0:r0],
        ) + F.linear(pair_states, weight[:, s0:])
        return replacement, left, right

    def forward(
        self,
        pair_states: Tensor,
        object_features: Tensor,
        relation_codes: Tensor,
    ) -> Tensor:
        if pair_states.ndim != 3 or pair_states.shape[0] != pair_states.shape[1]:
            raise ValueError("pair_states must have shape [N,N,state_dim]")
        order = int(pair_states.shape[0])
        if pair_states.shape[2] != self.state_dim:
            raise ValueError("unexpected pair-state width")
        if object_features.shape != (order, self.object_dim):
            raise ValueError("object_features must have shape [N,object_dim]")
        if relation_codes.shape != (order, order):
            raise ValueError("relation_codes must have shape [N,N]")
        if order == 0:
            return pair_states

        replacement, left_routes, right_routes = self._routes(
            pair_states,
            object_features,
            relation_codes,
        )
        flat_old = pair_states.reshape(order * order, self.state_dim)
        outputs: list[Tensor] = []
        for start in range(0, order * order, self.pair_chunk_size):
            stop = min(start + self.pair_chunk_size, order * order)
            flat = torch.arange(start, stop, device=pair_states.device)
            rows = torch.div(flat, order, rounding_mode="floor")
            columns = flat.remainder(order)
            left = left_routes[:, columns].permute(1, 0, 2)
            right = right_routes[rows]
            hidden = self.message_activation(replacement.unsqueeze(0) + left + right)
            hidden_sum = hidden.sum(dim=1)
            aggregated = F.linear(hidden_sum, self.message_second.weight)
            if self.message_second.bias is not None:
                aggregated = aggregated + order * self.message_second.bias
            old = flat_old.index_select(0, flat)
            updated = self.update(torch.cat((old, aggregated), dim=-1))
            outputs.append(old + updated if self.residual else updated)
        return torch.cat(outputs, dim=0).reshape(order, order, self.state_dim)


class BilinearPairLayer(nn.Module):
    """PPGN/2-FGNN-style channelwise matrix-product pair layer."""

    def __init__(
        self,
        state_dim: int,
        *,
        message_dim: int | None = None,
        residual: bool = True,
        activation_name: str = "relu",
        activation_frequency: float = 1.0,
    ) -> None:
        super().__init__()
        _require_positive_int("state_dim", state_dim)
        if type(residual) is not bool:
            raise ValueError("residual must be Boolean")
        message_dim = state_dim if message_dim is None else message_dim
        _require_positive_int("message_dim", message_dim)
        self.state_dim = state_dim
        self.message_dim = message_dim
        self.residual = residual
        self.left = MLP(
            state_dim,
            message_dim,
            message_dim,
            activation_name=activation_name,
            activation_frequency=activation_frequency,
        )
        self.right = MLP(
            state_dim,
            message_dim,
            message_dim,
            activation_name=activation_name,
            activation_frequency=activation_frequency,
        )
        self.update = MLP(
            state_dim + message_dim,
            state_dim,
            state_dim,
            activation_name=activation_name,
            activation_frequency=activation_frequency,
        )

    def forward(self, pair_states: Tensor) -> Tensor:
        if pair_states.ndim != 3 or pair_states.shape[:2] != (
            pair_states.shape[0],
            pair_states.shape[0],
        ):
            raise ValueError("pair_states must have shape [N,N,state_dim]")
        if pair_states.shape[-1] != self.state_dim:
            raise ValueError("unexpected pair-state width")
        if pair_states.shape[0] == 0:
            return pair_states
        left = self.left(pair_states).permute(2, 0, 1)
        right = self.right(pair_states).permute(2, 0, 1)
        product = torch.bmm(left, right).permute(1, 2, 0)
        updated = self.update(torch.cat((pair_states, product), dim=-1))
        return pair_states + updated if self.residual else updated


def estimated_dense_bytes(
    order: int,
    hidden_dim: int,
    *,
    dtype_bytes: int = 8,
    pair_chunk_size: int = 256,
    message_dim: int | None = None,
) -> dict[str, int]:
    """Return selected factored-layer tensor sizes, not a peak-memory bound.

    The result excludes allocator overhead, relation embeddings, output
    concatenation, parameters, gradients, and autograd-saved activations.
    """

    _require_nonnegative_int("order", order)
    _require_positive_int("hidden_dim", hidden_dim)
    _require_positive_int("dtype_bytes", dtype_bytes)
    _require_positive_int("pair_chunk_size", pair_chunk_size)
    message_dim = hidden_dim if message_dim is None else message_dim
    _require_positive_int("message_dim", message_dim)
    return {
        "pair_state_bytes": order * order * hidden_dim * dtype_bytes,
        "message_tile_bytes": pair_chunk_size * order * message_dim * dtype_bytes,
        "pair_states": order * order,
        "replacement_interactions": order**3,
    }


__all__ = [
    "BilinearPairLayer",
    "FactoredJointPairLayer",
    "MLP",
    "Sine",
    "activation",
    "estimated_dense_bytes",
]
