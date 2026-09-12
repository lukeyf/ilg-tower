"""Canonical BREC protocol for the joint-message ILG^r-3-GNN on line-graph carriers L^r(G).

Everything except the model is unchanged from brec_canonical_lg.py, itself a replica of BREC d09e8c3
test_BREC.py: brec_v3.npy relabelings, batch 32 of alternating sides, Adam lr 1e-4 / wd 1e-4,
ReduceLROnPlateau, cosine embedding loss (target -1, margin 0), at most 20 epochs with early stop at mean
loss < 0.2, T^2 with pinv covariance, threshold 72.34, reliability check, canonical model-construction order,
line-graph-only adapter with the native 16-output head, carriers cached under cache/carriers/.

Model: ilg_tower JointILG3Encoder(16, 16, layers=5, LayerNorm, sine activation at --frequency) applied to
L^r(G); ILG-3-GNN is --depth 1 and ILG^2-3-GNN is --depth 2. Execution: jointilg3_batched.jointilg3_forward
evaluates each layer's replacement sum  sum_g sin(w(u_g + a_gj + b_ig))  exactly as
sin(wP) @ cos(wA) + cos(wP) @ sin(wA)  over a batch of same-order carriers, using the encoder's own modules.
Against the encoder's tiled forward it differs only at the tiled implementation's own tile-size roundoff
(CPU and GPU checks, 2026-09-11). The model has no batch-coupled layers, so --micro-batch splits are exact;
--checkpoint-layers replays layers and readouts during backward.

--epochs, --no-early-stop and --eval-epochs are ablation switches whose defaults are the canonical protocol;
--eval-epochs only adds T^2 readings after the listed epochs and leaves training unchanged.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import networkx as nx
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, "/root/autodl-tmp/brec-canonical")
import brec_canonical as bc  # noqa: E402  (protocol constants; puts ilg_tower on sys.path)
import brec_canonical_lg as lg  # noqa: E402  (carrier cache location and backend limits)
import jointilg3_batched  # noqa: E402
from ilg_tower import index_graph  # noqa: E402
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder  # noqa: E402
from ilg_tower.neural.matrix_backend import build_line_backend  # noqa: E402

MODEL = "jointilg3"


def construct(args):
    return JointILG3Encoder(16, bc.OUTPUT_DIM, layers=5, normalization=args.hidden_norm,
                            activation_name="sine", activation_frequency=args.frequency)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--pairs", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--frequency", type=float, default=5.0)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--micro-batch", type=int, default=bc.BATCH_SIZE, help="even divisor of 32; exact")
    parser.add_argument("--checkpoint-layers", action="store_true", help="memory, not math")
    parser.add_argument("--epochs", type=int, default=bc.EPOCH, help="maximum training epochs")
    parser.add_argument("--no-early-stop", action="store_true", help="train every epoch despite mean loss < 0.2")
    parser.add_argument("--eval-epochs", type=int, nargs="*", default=[],
                        help="also record T^2 after these epochs (before the last one)")
    parser.add_argument("--hidden-norm", choices=["layernorm", "none"], default="layernorm",
                        help="normalization after every interaction layer")
    parser.add_argument("--output-layernorm", action="store_true",
                        help="parameter-free LayerNorm of the graph embedding, as in the ilg-wl adapter")
    parser.add_argument("--memory-fraction", type=float, default=None, help="cap this process's CUDA memory")
    parser.add_argument("--reference-forward", action="store_true",
                        help="audit only: the encoder's tiled recurrence one graph at a time (slow)")
    parser.add_argument("--out", required=True, help="JSONL; pairs already recorded there are skipped")
    args = parser.parse_args()
    mb = args.micro_batch
    if args.depth < 0 or mb < 2 or mb % 2 or bc.BATCH_SIZE % mb:
        parser.error("depth must be >= 0 and --micro-batch an even divisor of 32")
    if args.epochs < 1 or any(e < 1 for e in args.eval_epochs):
        parser.error("--epochs and --eval-epochs must be positive")

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    device, dtype = torch.device("cuda"), getattr(torch, args.dtype)
    raw = np.load(f"{bc.ROOT}/data/brec_v3.npy", allow_pickle=True)
    limits = lg.backend_limits()

    def carrier(index):
        path = f"{lg.CACHE}/d{args.depth}/{index}.npy"
        if os.path.exists(path):
            return torch.from_numpy(np.load(path))
        g = nx.from_graph6_bytes(raw[index])
        if args.depth == 0:
            a = nx.to_numpy_array(g)
            codes = ((1 - np.eye(len(a))) * (2 - a)).round().astype(np.int8)
        else:
            graph = index_graph(list(g.edges()), nodes=range(g.number_of_nodes()))
            codes = build_line_backend(graph, depth=args.depth, kind="dense", limits=limits).relations.numpy().astype(np.int8)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npy"
        np.save(tmp, codes)
        os.replace(tmp, path)
        return torch.from_numpy(codes)

    def predict(net, codes, use_checkpoint):
        codes = codes.to(device).long()
        if args.reference_forward:
            out = jointilg3_batched.reference_forward(net, codes)
        else:
            out = jointilg3_batched.jointilg3_forward(net, codes, use_checkpoint)
        return F.layer_norm(out, out.shape[-1:], eps=1e-5) if args.output_layernorm else out

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(line)["pair"] for line in f if line.strip()}
    with open(args.out + ".meta.jsonl", "a") as f:
        f.write(json.dumps(dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), argv=sys.argv[1:], brec_commit=bc.BREC,
                                harness_sha256=sha256(__file__), lg_harness_sha256=sha256(lg.__file__),
                                base_harness_sha256=sha256(bc.__file__), batched_sha256=sha256(jointilg3_batched.__file__),
                                torch=torch.__version__, gpu=torch.cuda.get_device_name(), skipped=sorted(done))) + "\n")

    constructed = 0

    def build():
        nonlocal constructed
        constructed += 1
        return construct(args)

    build()  # test_BREC.main() constructs one model before evaluation
    half = bc.BATCH_SIZE // 2
    for pid in sorted(args.pairs):
        while constructed < 1 + pid:
            build()
        net = build()
        if pid in done:
            continue
        net = net.to(device=device, dtype=dtype)
        optimizer = torch.optim.Adam(net.parameters(), lr=bc.LEARNING_RATE, weight_decay=bc.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
        loss_func = torch.nn.CosineEmbeddingLoss(margin=bc.MARGIN)
        prep_start = time.time()
        main_c = torch.stack([carrier(k) for k in range(pid * 64, (pid + 1) * 64)])
        rel_c = torch.stack([carrier(k) for k in range((pid + bc.SAMPLE_NUM) * 64, (pid + bc.SAMPLE_NUM + 1) * 64)])
        prep_seconds = time.time() - prep_start
        assert main_c.shape == rel_c.shape
        y = torch.tensor([-1] * (mb // 2)).to(device)
        use_ckpt = args.checkpoint_layers
        def t_square(codes):
            with torch.no_grad():
                pred = torch.cat([predict(net, codes[j:j + mb], False).detach() for j in range(0, len(codes), mb)])
                D = pred[0::2].T - pred[1::2].T
                D_mean = D.mean(dim=1).reshape(-1, 1)
                return torch.mm(torch.mm(D_mean.T, torch.linalg.pinv(torch.cov(D))), D_mean)

        torch.cuda.reset_peak_memory_stats()
        start, losses, curve = time.time(), [], []
        net.train()
        for epoch in range(1, args.epochs + 1):
            loss_all = 0.0
            for k in range(0, len(main_c), bc.BATCH_SIZE):
                optimizer.zero_grad()
                step_loss = 0.0
                for j in range(k, k + bc.BATCH_SIZE, mb):
                    pred = predict(net, main_c[j:j + mb], use_ckpt)
                    loss = loss_func(pred[0::2], pred[1::2], y) * ((mb // 2) / half)
                    loss.backward()
                    step_loss += loss.item()
                optimizer.step()
                loss_all += half * step_loss
            loss_all /= bc.NUM_RELABEL
            losses.append(loss_all)
            if epoch in args.eval_epochs and epoch < args.epochs:
                net.eval()
                point = dict(pair=pid, seed=args.seed, epoch=epoch, loss=loss_all,
                             t2_main=float(t_square(main_c)), t2_reliability=float(t_square(rel_c)))
                curve.append(point)
                print("curve " + json.dumps(point), flush=True)
                net.train()
            if loss_all < bc.LOSS_THRESHOLD and not args.no_early_stop:
                break
            scheduler.step(loss_all)
        net.eval()
        t_main, t_rel = t_square(main_c), t_square(rel_c)
        separated = bool(t_main > bc.THRESHOLD and not torch.isclose(t_main, t_rel, atol=bc.EPSILON_CMP))
        reliable = bool(t_rel < bc.THRESHOLD)
        part = next(name for name, (a, b) in bc.PARTS.items() if a <= pid < b)
        record = dict(pair=pid, part=part, model=MODEL, depth=args.depth, seed=args.seed, activation="sine",
                      frequency=args.frequency, dtype=args.dtype, micro_batch=mb, checkpoint_layers=args.checkpoint_layers,
                      hidden_norm=args.hidden_norm, output_layernorm=args.output_layernorm,
                      carrier_order=int(main_c.shape[-1]), epochs=len(losses), epochs_max=args.epochs,
                      early_stop=not args.no_early_stop, last_loss=losses[-1], loss_history=losses, curve=curve,
                      t2_main=float(t_main), t2_reliability=float(t_rel), separated=separated, reliable=reliable,
                      passed=separated and reliable, finite=bool(torch.isfinite(t_main).all() and torch.isfinite(t_rel).all()),
                      prep_seconds=round(prep_seconds, 2), seconds=round(time.time() - start, 2),
                      peak_allocated=torch.cuda.max_memory_allocated())
        with open(args.out, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        del net, optimizer, main_c, rel_c
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
