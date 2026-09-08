"""Pinned BREC RPC formula, with explicit degeneracy and ridge diagnostics.

Source: GraphPKU/BREC d09e8c349a8bbc0882d2932f7b37b2726f576ce9,
ProvablyPowerfulGraphNetworks_torch/main_scripts/test_BREC.py, lines 149--240.
The published runner uses mean(D)^T pinv(cov(D)) mean(D), WITHOUT a sample
count multiplier and WITHOUT covariance regularization or output normalization.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

BREC_COMMIT = "d09e8c349a8bbc0882d2932f7b37b2726f576ce9"
BREC_THRESHOLD = 72.34
BREC_RELABELINGS = 32
BREC_OUTPUT_DIM = 16
BREC_SEEDS = tuple(range(100, 1001, 100))


def rpc_statistic(left: Tensor, right: Tensor, *, ridge: float = 0.0) -> dict:
    """Evaluate q-by-d embedding arrays on CPU.

    The covariance is unbiased (q-1 denominator); pinv uses PyTorch's defaults,
    including its dtype-dependent tolerance. Zero covariance gives raw Q=0 even
    when the means differ. We retain that value and expose the degeneracy rather
    than silently changing the protocol. Raw RPC preserves input floating dtype.
    The separate positive-ridge diagnostic uses float64 so a small ridge is not
    immediately rounded away when added to an ordinary float32 covariance.
    """

    if (
        left.ndim != 2
        or left.shape != right.shape
        or left.shape[0] < 2
        or left.shape[1] < 1
        or not left.is_floating_point()
        or left.dtype != right.dtype
        or left.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("RPC requires matching float32/float64 q-by-d arrays with q >= 2")
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and nonnegative")
    first, second = left.detach().cpu(), right.detach().cpu()
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise ValueError("nonfinite embeddings cannot receive an RPC result")
    if ridge > 0:
        first, second = first.double(), second.double()
    differences = (first - second).T
    mean = differences.mean(dim=1)
    covariance = torch.cov(differences).reshape(mean.numel(), mean.numel())
    if not torch.isfinite(covariance).all():
        raise ValueError("nonfinite covariance cannot receive an RPC result")
    rank = int(torch.linalg.matrix_rank(covariance).item())
    zero_covariance = bool(torch.count_nonzero(covariance).item() == 0)
    nonzero_mean = bool(torch.count_nonzero(mean).item() != 0)
    covariance_used = covariance + ridge * torch.eye(mean.numel(), dtype=mean.dtype)
    action = (
        torch.linalg.solve(covariance_used, mean)
        if ridge > 0
        else torch.linalg.pinv(covariance_used) @ mean
    )
    value = float((mean @ action).item())
    if not math.isfinite(value):
        raise ValueError("nonfinite statistic cannot receive an RPC result")
    mean_norm = math.hypot(*mean.double().tolist())
    covariance_norm = math.hypot(*covariance.double().reshape(-1).tolist())
    if not math.isfinite(mean_norm) or not math.isfinite(covariance_norm):
        raise ValueError("nonfinite statistic diagnostics cannot be recorded")
    if zero_covariance:
        status = "zero_covariance_nonzero_mean" if nonzero_mean else "zero_covariance_zero_mean"
    else:
        status = "rank_deficient" if rank < mean.numel() else "full_rank"
    return {
        "value": value,
        "covariance_rank": rank,
        "dimension": mean.numel(),
        "relabelings": left.shape[0],
        "mean_l2": mean_norm,
        "covariance_frobenius": covariance_norm,
        "degeneracy": status,
        "covariance_ridge": ridge,
        "statistic_dtype": str(mean.dtype),
        "embedding_dtype": str(left.dtype),
        "statistic_device": "cpu",
        "sample_count_multiplier": False,
        "embedding_normalization": "none",
        "covariance_correction": 1,
        "linear_solver": (
            "torch.linalg.solve(covariance + ridge*I, mean)"
            if ridge > 0
            else "torch.linalg.pinv defaults; hermitian=False"
        ),
    }


def _decision(main: dict, reliability: dict, threshold: float) -> dict:
    # Preserve the statistic dtype in the pinned comparison as well as pinv.
    dtype = getattr(torch, main["statistic_dtype"].removeprefix("torch."))
    first = torch.tensor(main["value"], dtype=dtype)
    second = torch.tensor(reliability["value"], dtype=dtype)
    close = bool(torch.isclose(first, second, atol=1e-6, rtol=1e-5).item())
    separated = bool((first > threshold).item()) and not close
    reliable = bool((second < threshold).item())
    return {
        "main": main,
        "reliability": reliability,
        "threshold": threshold,
        "separated": separated,
        "reliable": reliable,
        "passed": separated and reliable,
    }


def evaluate_rpc(
    main_left: Tensor,
    main_right: Tensor,
    reliability_left: Tensor,
    reliability_right: Tensor,
    *,
    threshold: float = BREC_THRESHOLD,
    ridge: float = 1e-7,
) -> dict:
    """Return the pinned raw decision and a separately named ridge diagnostic.

    The ridge comparison reuses the numeric threshold only as a declared diagnostic;
    its threshold has not been calibrated and it is not a standard BREC RPC score.
    """

    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("diagnostic ridge must be finite and positive")
    if any(x.shape != main_left.shape for x in (main_right, reliability_left, reliability_right)):
        raise ValueError("main and reliability cohorts must have the same q-by-d shape")
    raw = _decision(
        rpc_statistic(main_left, main_right),
        rpc_statistic(reliability_left, reliability_right),
        threshold,
    )
    try:
        diagnostic = _decision(
            rpc_statistic(main_left, main_right, ridge=ridge),
            rpc_statistic(reliability_left, reliability_right, ridge=ridge),
            threshold,
        )
        diagnostic["status"] = "completed"
    except (RuntimeError, ValueError) as error:
        diagnostic = {
            "status": "failed",
            "passed": False,
            "error": str(error),
            "error_type": type(error).__name__,
        }
    diagnostic["interpretation"] = "ridge diagnostic; threshold uncalibrated; not standard BREC RPC"
    return {
        "raw_rpc": raw,
        "ridge_diagnostic": diagnostic,
        "canonical_rpc_shape": tuple(main_left.shape) == (BREC_RELABELINGS, BREC_OUTPUT_DIM),
        "brec_protocol_commit": BREC_COMMIT,
        # Legacy field names the upstream evaluator, not the ILG code revision.
        "source_commit": BREC_COMMIT,
    }
