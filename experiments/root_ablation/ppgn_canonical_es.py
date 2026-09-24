"""Canonical BREC PPGN harness: official model code, replicated evaluation loop.

Mirrors ProvablyPowerfulGraphNetworks_torch/main_scripts/test_BREC.py (BREC d09e8c3) for a
subset of pairs without torch_geometric/loguru: brec_v3.npy input A+I (32 fixed relabelings),
config BREC.json (5x32 blocks, depth_of_mlp 1, new_suffix), Adam 1e-4/1e-4, batch 32,
20 epochs, cosine embedding loss, ReduceLROnPlateau, T^2 threshold 72.34.
Models are constructed once before evaluation, then once per pair from zero.
This preserves this harness's initialization stream for pair subsets; it does not
reproduce the official DataLoader random sequence.
Ablation switches (not canonical): --activation sine --frequency F, --dtype float64.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import torch

C = "d09e8c349a8bbc0882d2932f7b37b2726f576ce9"

NUM_RELABEL, OUTPUT_DIM, EPSILON_CMP, SAMPLE_NUM = 32, 16, 1e-6, 400
EPOCH, MARGIN, LEARNING_RATE, THRESHOLD = 20, 0.0, 1e-4, 72.34
BATCH_SIZE, WEIGHT_DECAY, LOSS_THRESHOLD = 32, 1e-4, 0.2

parser = argparse.ArgumentParser()
parser.add_argument("--pairs", type=int, nargs="+", required=True)
parser.add_argument(
    "--brec-repo",
    type=Path,
    default=Path(os.environ.get("BREC_REPO", ".cache/BREC")),
    help="BREC checkout at d09e8c3",
)
parser.add_argument(
    "--dataset", type=Path, default=Path(os.environ.get("BREC_DATASET", ".cache/brec/brec_v3.npy"))
)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--activation", choices=["relu", "sine"], default="relu")
parser.add_argument("--frequency", type=float, default=1.0)
parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
parser.add_argument("--out", required=True)
parser.add_argument("--loss-threshold", type=float, default=0.2)
args = parser.parse_args()
LOSS_THRESHOLD = args.loss_threshold
if len(args.pairs) != len(set(args.pairs)) or any(not 0 <= p < 400 for p in args.pairs):
    parser.error("--pairs must contain distinct indices from 0 through 399")
ppgn_source = args.brec_repo / "ProvablyPowerfulGraphNetworks_torch"
if not (ppgn_source / "models/base_model.py").is_file():
    parser.error(f"PPGN source is missing from {ppgn_source}; use BREC revision {C}")
sys.path.insert(0, str(ppgn_source.resolve()))
import layers.modules as modules  # noqa: E402
from models.base_model import BaseModel  # noqa: E402

Path(args.out).parent.mkdir(parents=True, exist_ok=True)

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.deterministic = True
device, dtype = torch.device("cuda"), getattr(torch, args.dtype)
config = SimpleNamespace(
    architecture=SimpleNamespace(block_features=[32] * 5, depth_of_mlp=1, new_suffix=True),
    node_labels=0,
    num_classes=OUTPUT_DIM,
)
raw = np.load(args.dataset, allow_pickle=True)


def graph_tensor(index):
    g = nx.from_graph6_bytes(raw[index])
    n = g.number_of_nodes()
    return torch.tensor(
        np.expand_dims(nx.to_numpy_array(g), 0) + np.expand_dims(np.eye(n), 0), dtype=torch.float32
    )


constructed = 0


def build():
    global constructed
    constructed += 1
    return BaseModel(config)


def t_square(model, graphs):
    with torch.no_grad():
        pred = torch.cat(
            [
                model(
                    torch.stack(graphs[k : k + BATCH_SIZE]).to(device=device, dtype=dtype)
                ).detach()
                for k in range(0, len(graphs), BATCH_SIZE)
            ]
        )
        D = pred[0::2].T - pred[1::2].T
        D_mean = D.mean(dim=1).reshape(-1, 1)
        return torch.mm(torch.mm(D_mean.T, torch.linalg.pinv(torch.cov(D))), D_mean)


build()  # test_BREC.main() constructs one model before evaluation
results = []
for pid in sorted(args.pairs):
    while constructed < 1 + pid:
        build()
    model = build().to(device=device, dtype=dtype)
    if args.activation == "sine":
        frequency = args.frequency
        for module in model.modules():
            if isinstance(module, modules.MlpBlock):
                module.activation = lambda x, f=frequency: torch.sin(f * x)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    loss_func = torch.nn.CosineEmbeddingLoss(margin=MARGIN)
    main = [graph_tensor(k) for k in range(pid * 64, (pid + 1) * 64)]
    rel = [graph_tensor(k) for k in range((pid + SAMPLE_NUM) * 64, (pid + SAMPLE_NUM + 1) * 64)]
    y = torch.tensor([-1] * (BATCH_SIZE // 2)).to(device)
    start, losses = time.time(), []
    model.train()
    for _ in range(EPOCH):
        loss_all = 0.0
        for k in range(0, len(main), BATCH_SIZE):
            optimizer.zero_grad()
            pred = model(torch.stack(main[k : k + BATCH_SIZE]).to(device=device, dtype=dtype))
            loss = loss_func(pred[0::2], pred[1::2], y)
            loss.backward()
            optimizer.step()
            loss_all += len(pred) / 2 * loss.item()
        loss_all /= NUM_RELABEL
        losses.append(loss_all)
        if loss_all < LOSS_THRESHOLD:
            break
        scheduler.step(loss_all)
    model.eval()
    t_main, t_rel = t_square(model, main), t_square(model, rel)
    separated = bool(t_main > THRESHOLD and not torch.isclose(t_main, t_rel, atol=EPSILON_CMP))
    reliable = bool(t_rel < THRESHOLD)
    record = dict(
        pair=pid,
        seed=args.seed,
        activation=args.activation,
        frequency=args.frequency,
        dtype=args.dtype,
        n=int(main[0].shape[-1]),
        n_reliability=int(rel[0].shape[-1]),
        epochs=len(losses),
        last_loss=losses[-1],
        t2_main=float(t_main),
        t2_reliability=float(t_rel),
        separated=separated,
        reliable=reliable,
        passed=separated and reliable,
        seconds=round(time.time() - start, 2),
    )
    results.append(record)
    print(json.dumps(record), flush=True)

meta = dict(
    brec_commit=C,
    harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    gpu=torch.cuda.get_device_name(),
    argv=sys.argv[1:],
    loss_threshold=LOSS_THRESHOLD,
)
with open(args.out, "w") as f:
    json.dump(dict(meta=meta, results=results), f, indent=1)
