"""Audit exact summary reuse, then rescore full native sin5 cohorts with only head scaling.

No graph is re-executed or counted as a new view. CPU mode is for unit tests;
production confirmation evaluates and scores each saved cohort on CUDA.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments._provenance import file_sha256
from experiments.neural.run_canonical_fourier import atomic_json, construct_encoder, worker_sources
from experiments.neural.run_canonical_ilg import score_embeddings

COHORTS = ("main", "reliability")
HEAD_WEIGHT = "graph_readout.net.0.weight"


def _verified_parent(parent):
    record = json.loads((parent / "result.json").read_text())
    binding = json.loads((parent / "binding.json").read_text())
    if not (
        record["full_brec_controls"] is True
        and binding["relabelings"] == 32
        and record["variant"] == binding["variant"] == "unscaled"
        and record["pair"] == binding["pair"]
        and record["spec"]["frequency"] == 5
        and record["spec"]["layers"] == 5
        and record["spec"]["hidden_norm"] is False
        and record["cell_scale"]["scale"] == 1
        and all(value == 1 for value in record["cell_scale"]["parameter_scales"].values())
    ):
        raise ValueError("require full unscaled sin5 parent controls and matching binding")
    required = {"weights.pt", "summaries.npz", "embeddings.npz", "cohorts.json"}
    if not required <= record["artifacts"].keys():
        raise ValueError("parent manifest lacks required artifacts")
    hashes = {}
    for name, expected in record["artifacts"].items():
        if Path(name).name != name or file_sha256(parent / name) != expected:
            raise ValueError(f"parent artifact hash mismatch: {name}")
        hashes[name] = expected
    hashes.update({name: file_sha256(parent / name) for name in ("result.json", "binding.json")})
    receipt = json.loads((parent / "cohorts.json").read_text())
    for cohort, offset in (("main", record["pair"]), ("reliability", record["pair"] + 400)):
        rows = receipt[cohort]
        sides = [row["side"] for row in rows]
        if [row["raw_index"] for row in rows] != list(range(offset * 64, (offset + 1) * 64)):
            raise ValueError("parent does not contain all 64 official cohort entries")
        valid = (
            len(set(sides)) == 1
            if cohort == "reliability"
            else (len(set(sides[::2])) == len(set(sides[1::2])) == 1 and sides[0] != sides[1])
        )
        if not valid or not set(sides) <= {0, 1}:
            raise ValueError("parent main/own cohort identities are invalid")
    return record, binding, hashes, receipt


@torch.no_grad()
def rescore(parent, out, device="cuda"):
    """Create a separate result only after exact single-vector baseline replay."""
    parent, out, device = Path(parent).resolve(), Path(out).resolve(), torch.device(device)
    if out == parent or out.exists() or device.type not in ("cuda", "cpu"):
        raise ValueError("require a new output directory and CUDA (or explicit CPU unit test)")
    record, binding, hashes, receipt = _verified_parent(parent)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    encoder = construct_encoder("jointilg3").double()
    encoder.load_state_dict(
        torch.load(parent / "weights.pt", map_location="cpu", weights_only=True)
    )
    encoder.to(device).eval()
    inputs, expected = {}, {}
    with (
        np.load(parent / "summaries.npz", allow_pickle=False) as summaries,
        np.load(parent / "embeddings.npz", allow_pickle=False) as embeddings,
    ):
        for cohort in COHORTS:
            pair, objects = summaries["pair__" + cohort], summaries["object__" + cohort]
            expected[cohort] = embeddings["baseline__" + cohort]
            for value, shape in (
                (pair, (64, 6, 16)),
                (objects, (64, 16)),
                (expected[cohort], (64, 16)),
            ):
                if (
                    value.shape != shape
                    or value.dtype != np.float64
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("require finite FP64 full-cohort summaries/embeddings")
            inputs[cohort] = torch.from_numpy(
                np.concatenate((pair.reshape(64, 96), objects), 1)
            ).to(device)

    def predict():
        raw = {
            cohort: torch.stack([encoder.graph_readout(vector) for vector in inputs[cohort]])
            for cohort in COHORTS
        }
        normalized = {
            cohort: torch.stack([F.layer_norm(vector, (16,), eps=1e-5) for vector in raw[cohort]])
            for cohort in COHORTS
        }
        return raw, normalized

    _, replayed = predict()
    replay = {}
    for cohort in COHORTS:
        actual = replayed[cohort].cpu().numpy()
        exact = np.array_equal(actual.view(np.uint64), expected[cohort].view(np.uint64))
        replay[cohort] = dict(
            bitwise_equal=bool(exact),
            max_abs_difference=float(np.max(np.abs(actual - expected[cohort]))),
        )
        if not exact:
            raise ValueError(f"baseline replay mismatch: {cohort}: {replay[cohort]}")
    order = max(receipt["base_carrier_orders"])
    if type(order) is not int or order <= 0:
        raise ValueError("invalid parent carrier order")
    exponent = ((order - 1) // 1024).bit_length()
    factor = math.ldexp(1.0, -2 * exponent)
    dict(encoder.named_parameters())[HEAD_WEIGHT].mul_(factor)
    raw, predictions = predict()
    statistics, diagnostics = {}, {}
    for cohort in COHORTS:
        statistic, diagnostics[cohort] = score_embeddings(predictions[cohort])
        statistics[cohort] = float(statistic)
    main, own = statistics["main"], statistics["reliability"]
    finite = bool(
        np.isfinite([main, own]).all()
        and all(torch.isfinite(v).all() for v in predictions.values())
    )
    criteria = dict(
        finite=finite,
        main_above_threshold=main > 72.34,
        own_below_threshold=own < 72.34,
        statistics_distinct=abs(main - own) > 1e-6 + 1e-5 * abs(own),
    )
    out.mkdir(parents=True, exist_ok=False)
    torch.save(encoder.cpu().state_dict(), out / "weights.pt")
    np.savez(out / "embeddings.npz", **{k: v.cpu().numpy() for k, v in predictions.items()})
    np.savez(out / "raw-embeddings.npz", **{k: v.cpu().numpy() for k, v in raw.items()})
    result = dict(
        pair=record["pair"],
        variant="unscale_messages",
        parent=str(parent),
        parent_artifacts=hashes,
        parent_binding=binding,
        full_brec_controls=True,
        reused_graph_views={cohort: 64 for cohort in COHORTS},
        new_graph_executions=0,
        unit_test_only=device.type == "cpu",
        baseline_replay=replay,
        head_scale=dict(
            reference_order=1024, carrier_order=order, exponent=exponent, factor=factor
        ),
        parameter_scales={
            key: factor if key == HEAD_WEIGHT else 1.0 for key, _ in encoder.named_parameters()
        },
        parameter_changes={HEAD_WEIGHT: dict(multiplier=factor)},
        t2_main=main,
        t2_reliability=own,
        diagnostics=diagnostics,
        raw_full_criteria=criteria,
        raw_full_criteria_pass=all(criteria.values()),
        full_control_pass=all(criteria.values()) if device.type == "cuda" else None,
        device=str(device),
        torch=str(torch.__version__),
        cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        source_manifest=worker_sources(),
        postprocessor_sha256=file_sha256(Path(__file__)),
        artifacts={
            name: file_sha256(out / name)
            for name in ("weights.pt", "embeddings.npz", "raw-embeddings.npz")
        },
    )
    atomic_json(out / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda", help="CUDA for confirmation; CPU only for unit tests"
    )
    args = parser.parse_args()
    print(json.dumps(rescore(args.parent, args.out, args.device)), flush=True)
