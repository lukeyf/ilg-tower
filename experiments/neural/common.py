"""BREC statistics and resumable result storage."""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from experiments._provenance import file_sha256


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def score_embeddings(pred):
    """Unmodified raw RPC on the input device, with separate diagnostics.

    In particular, pinv(0) remains zero. Degenerate cases are disclosed and
    never silently replaced with another decision rule.
    """
    if pred.ndim != 2 or len(pred) < 4 or len(pred) % 2:
        raise ValueError("need alternating graph embeddings with at least two relabelings")
    if not torch.isfinite(pred).all():
        raise FloatingPointError("nonfinite prediction")
    D = pred[0::2].T - pred[1::2].T
    mean = D.mean(1).reshape(-1, 1)
    cov = torch.cov(D)
    score = mean.T @ torch.linalg.pinv(cov) @ mean
    diagnostic = dict(
        mean_difference_norm=float(mean.norm()),
        covariance_norm=float(cov.norm()),
        covariance_rank=int(torch.linalg.matrix_rank(cov)),
        covariance_exactly_zero=bool(torch.count_nonzero(cov) == 0),
        differences_exactly_constant=bool(torch.equal(D, D[:, :1].expand_as(D))),
        statistic_device=str(pred.device),
        statistic_dtype=str(pred.dtype),
    )
    return score, diagnostic


def compatible_binding(previous, current):
    """Resume a protocol without requiring identical source files or hardware."""
    keys = ("config", "seed", "data_sha256", "artifact_sha256")
    return all(previous.get(key) == current.get(key) for key in keys)


def checked_result(out, pair, binding, *, require_pass=False):
    directory = Path(out) / f"pair{pair:03d}"
    path = directory / "result.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get("status") != "complete" or not compatible_binding(record["binding"], binding):
        raise ValueError(f"pair {pair}: incompatible completed result")
    if (
        record.get("pair") != pair
        or record["binding"].get("pair") != pair
        or record.get("model") != binding["config"]["model"]
        or record.get("depth") != binding["config"]["depth"]
        or record.get("seed") != binding["seed"]
    ):
        raise ValueError(f"pair {pair}: result identity mismatch")
    artifacts = record.get("artifacts")
    required_artifacts = ("weights.pt", "embeddings.npz", "cohorts.json")
    if not isinstance(artifacts, dict) or not set(required_artifacts) <= artifacts.keys():
        raise ValueError(f"pair {pair}: missing artifact receipts")
    for name in required_artifacts:
        artifact = directory / name
        if not artifact.is_file() or file_sha256(artifact) != artifacts[name]:
            raise ValueError(f"pair {pair}: missing or changed artifact {name}")
    with np.load(directory / "embeddings.npz", allow_pickle=False) as embeddings:
        for cohort in ("main", "reliability"):
            values = embeddings[cohort]
            if values.shape != (64, 16) or not np.isfinite(values).all():
                raise ValueError(f"pair {pair}: invalid {cohort} embeddings")
    receipt = json.loads((directory / "cohorts.json").read_text())
    for cohort, begin in (("main", pair * 64), ("reliability", (pair + 400) * 64)):
        if [row["raw_index"] for row in receipt[cohort]] != list(range(begin, begin + 64)):
            raise ValueError(f"pair {pair}: invalid {cohort} indices")
    first, own = record["t2_main"], record["t2_reliability"]
    if not all(math.isfinite(value) for value in (first, own)):
        raise ValueError(f"pair {pair}: nonfinite statistic")
    separated = first > 72.34 and abs(first - own) > 1e-6 + 1e-5 * abs(own)
    reliable = own < 72.34
    expected = dict(separated=separated, reliable=reliable, passed=separated and reliable)
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"pair {pair}: decision disagrees with recorded statistics")
    if require_pass and not expected["passed"]:
        raise ValueError(f"pair {pair}: pair did not pass")
    return record
