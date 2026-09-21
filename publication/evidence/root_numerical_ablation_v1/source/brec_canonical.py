"""Canonical BREC protocol for PPGN (BREC official code), PPGN++ and G2N2 (ilg_tower).

Replicates ProvablyPowerfulGraphNetworks_torch/main_scripts/test_BREC.py at BREC d09e8c3:
brec_v3.npy input A+I with BREC's 32 fixed relabelings and reliability copies, batch 32 of
alternating sides, Adam lr 1e-4 / wd 1e-4, ReduceLROnPlateau, cosine embedding loss (target -1,
margin 0), at most 20 epochs with early stop at mean loss < 0.2, T^2 with pinv covariance,
threshold 72.34, reliability check and isclose(atol=1e-6). Models are constructed in canonical
order (one before evaluation, then one per pair from pair 0), so any chunk of pairs reproduces
the initialization of a full 400-pair run with the same seed.

Varied only by --activation/--frequency and --dtype (model, loss and statistic precision).
PPGN: BREC BaseModel with BREC.json (5x32 blocks) unchanged apart from those switches.
PPGN++/G2N2: ilg_tower encoders (width 16, 5 layers, LayerNorm, all-layer readout, 16-dim head),
ReLU replaced by Sine as in experiments/neural/train_brec.make_model, executed on a batched
dense backend (verified equal to per-graph DensePairBackend execution). Output: JSONL per pair.
"""
import argparse, hashlib, json, os, random, sys, time
from types import SimpleNamespace

import networkx as nx
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

BREC = "d09e8c349a8bbc0882d2932f7b37b2726f576ce9"
ROOT = "/root/autodl-tmp/brec-canonical"
REPO = "/root/autodl-tmp/gpu-compare/repo"
sys.path.insert(0, f"{ROOT}/BREC-{BREC}/ProvablyPowerfulGraphNetworks_torch")
sys.path.insert(0, f"{REPO}/src")
import layers.modules as ppgn_modules  # noqa: E402
from models.base_model import BaseModel  # noqa: E402
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder  # noqa: E402
from ilg_tower.neural.layers import Sine  # noqa: E402

NUM_RELABEL, OUTPUT_DIM, EPSILON_CMP, SAMPLE_NUM = 32, 16, 1e-6, 400
EPOCH, MARGIN, LEARNING_RATE, THRESHOLD = 20, 0.0, 1e-4, 72.34
BATCH_SIZE, WEIGHT_DECAY, LOSS_THRESHOLD = 32, 1e-4, 0.2
PARTS = {"Basic": (0, 60), "Regular": (60, 160), "Extension": (160, 260), "CFI": (260, 360),
         "4-Vertex_Condition": (360, 380), "Distance_Regular": (380, 400)}


class BatchedDenseBackend:
    """DensePairBackend operations with a leading batch axis; all graphs share order N."""

    def __init__(self, relations):
        self.relations = relations
        self.order = relations.shape[-1]

    def atomic_features(self, *, dtype, device):
        return torch.nn.functional.one_hot(self.relations.to(device), 3).to(dtype)

    def diagonal_mask(self, *, dtype, device):
        return (self.relations == 0).to(device=device, dtype=dtype).unsqueeze(-1)

    def node_ones(self, channels, *, dtype, device):
        return torch.ones((self.relations.shape[0], self.order, channels), dtype=dtype, device=device)

    def matmul(self, left, right):
        return torch.matmul(left.permute(0, 3, 1, 2), right.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    def transpose(self, value):
        return value.transpose(1, 2)

    def diagonal(self, value):
        return value.diagonal(dim1=1, dim2=2).transpose(1, 2)

    def diagonal_embed(self, value):
        return torch.diag_embed(value.transpose(1, 2)).permute(0, 2, 3, 1)

    def matvec(self, pair, node):
        return torch.einsum("bijh,bjh->bih", pair, node)

    def pair_pool(self, value):
        return value.sum(dim=(1, 2))

    def node_pool(self, value):
        return value.sum(dim=1)


def pair_summary(pairs, backend):
    diag = backend.diagonal_mask(dtype=pairs.dtype, device=pairs.device)
    return torch.cat((backend.pair_pool(pairs * diag), backend.pair_pool(pairs * (1 - diag))), dim=-1)


def ppgnpp_forward(encoder, backend, use_checkpoint=False):
    assert encoder.readout_layers == "all"
    p = next(encoder.parameters())
    pairs = backend.atomic_features(dtype=p.dtype, device=p.device)
    summaries = [pair_summary(pairs, backend)]
    for layer in encoder.layers:
        pairs = checkpoint(layer, pairs, backend, use_reentrant=False) if use_checkpoint else layer(pairs, backend)
        summaries.append(pair_summary(pairs, backend))
    return encoder.head(torch.cat(summaries, dim=-1))


def g2n2_forward(encoder, backend, use_checkpoint=False):
    assert encoder.readout_layers == "all"
    p = next(encoder.parameters())
    pairs = backend.atomic_features(dtype=p.dtype, device=p.device)[..., :2]
    nodes = backend.node_ones(1, dtype=p.dtype, device=p.device)
    summaries = [torch.cat((backend.node_pool(nodes), pair_summary(pairs, backend)), dim=-1)]
    for layer in encoder.layers:
        if use_checkpoint:
            pairs, nodes = checkpoint(layer, pairs, nodes, backend, use_reentrant=False)
        else:
            pairs, nodes = layer(pairs, nodes, backend)
        summaries.append(torch.cat((backend.node_pool(nodes), pair_summary(pairs, backend)), dim=-1))
    return encoder.head(torch.cat(summaries, dim=-1))


def relations_from_input(x):
    """x: [B,1,N,N] holding A+I. Codes: 0 equality, 1 adjacency, 2 distinct non-adjacency."""
    n = x.shape[-1]
    eye = torch.eye(n, device=x.device, dtype=x.dtype)
    return ((1 - eye) * (2 - (x[:, 0] - eye))).round().long()


def construct(model, hidden_dim=16, layers=5):
    if model == "ppgn":
        config = SimpleNamespace(architecture=SimpleNamespace(block_features=[32] * 5, depth_of_mlp=1, new_suffix=True),
                                 node_labels=0, num_classes=OUTPUT_DIM)
        return BaseModel(config)
    cls = PPGNPlusPlusEncoder if model == "ppgnpp" else G2N2Encoder
    return cls(hidden_dim, OUTPUT_DIM, layers=layers, normalization="layernorm")


def apply_activation(net, model, activation, frequency):
    if activation != "sine":
        return net
    if model == "ppgn":
        for module in net.modules():
            if isinstance(module, ppgn_modules.MlpBlock):
                module.activation = lambda x, f=frequency: torch.sin(f * x)
        return net

    def replace(module):
        for name, child in module.named_children():
            if isinstance(child, torch.nn.ReLU):
                setattr(module, name, Sine(frequency))
            else:
                replace(child)

    replace(net)
    return net


def forward_batch(net, model, x, relations, use_checkpoint):
    if model == "ppgn":
        return net(x)
    fn = ppgnpp_forward if model == "ppgnpp" else g2n2_forward
    return fn(net, BatchedDenseBackend(relations), use_checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ppgn", "ppgnpp", "g2n2"], required=True)
    parser.add_argument("--pairs", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--activation", choices=["relu", "sine"], default="relu")
    parser.add_argument("--frequency", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--checkpoint-layers", action="store_true", help="PPGN++/G2N2 only; memory, not math")
    parser.add_argument("--out", required=True, help="JSONL; pairs already recorded there are skipped")
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    device, dtype = torch.device("cuda"), getattr(torch, args.dtype)
    raw = np.load(f"{ROOT}/data/brec_v3.npy", allow_pickle=True)

    def graph_tensor(index):
        g = nx.from_graph6_bytes(raw[index])
        n = g.number_of_nodes()
        return torch.tensor(np.expand_dims(nx.to_numpy_array(g), 0) + np.expand_dims(np.eye(n), 0), dtype=torch.float32)

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(line)["pair"] for line in f if line.strip()}
    with open(args.out + ".meta.jsonl", "a") as f:
        f.write(json.dumps(dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), argv=sys.argv[1:], brec_commit=BREC,
                                harness_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                                torch=torch.__version__, gpu=torch.cuda.get_device_name(), skipped=sorted(done))) + "\n")

    constructed = 0

    def build():
        nonlocal constructed
        constructed += 1
        return construct(args.model)

    build()  # test_BREC.main() constructs one model before evaluation
    ours = args.model != "ppgn"
    for pid in sorted(args.pairs):
        while constructed < 1 + pid:
            build()
        net = build()
        if pid in done:
            continue
        net = apply_activation(net, args.model, args.activation, args.frequency).to(device=device, dtype=dtype)
        optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
        loss_func = torch.nn.CosineEmbeddingLoss(margin=MARGIN)
        main_x = torch.stack([graph_tensor(k) for k in range(pid * 64, (pid + 1) * 64)]).to(device=device, dtype=dtype)
        rel_x = torch.stack([graph_tensor(k) for k in range((pid + SAMPLE_NUM) * 64, (pid + SAMPLE_NUM + 1) * 64)]).to(device=device, dtype=dtype)
        assert main_x.shape == rel_x.shape
        main_r = relations_from_input(main_x) if ours else None
        rel_r = relations_from_input(rel_x) if ours else None
        y = torch.tensor([-1] * (BATCH_SIZE // 2)).to(device)
        use_ckpt = ours and args.checkpoint_layers
        torch.cuda.reset_peak_memory_stats()
        start, losses = time.time(), []
        net.train()
        for _ in range(EPOCH):
            loss_all = 0.0
            for k in range(0, len(main_x), BATCH_SIZE):
                optimizer.zero_grad()
                pred = forward_batch(net, args.model, main_x[k:k + BATCH_SIZE],
                                     main_r[k:k + BATCH_SIZE] if ours else None, use_ckpt)
                loss = loss_func(pred[0::2], pred[1::2], y)
                loss.backward()
                optimizer.step()
                loss_all += len(pred) / 2 * loss.item()
            loss_all /= NUM_RELABEL
            losses.append(loss_all)
            if loss_all < LOSS_THRESHOLD:
                break
            scheduler.step(loss_all)
        net.eval()

        def t_square(x, r):
            with torch.no_grad():
                pred = torch.cat([forward_batch(net, args.model, x[k:k + BATCH_SIZE], r[k:k + BATCH_SIZE] if ours else None,
                                                False).detach() for k in range(0, len(x), BATCH_SIZE)])
                D = pred[0::2].T - pred[1::2].T
                D_mean = D.mean(dim=1).reshape(-1, 1)
                return torch.mm(torch.mm(D_mean.T, torch.linalg.pinv(torch.cov(D))), D_mean)

        t_main, t_rel = t_square(main_x, main_r), t_square(rel_x, rel_r)
        separated = bool(t_main > THRESHOLD and not torch.isclose(t_main, t_rel, atol=EPSILON_CMP))
        reliable = bool(t_rel < THRESHOLD)
        part = next(name for name, (a, b) in PARTS.items() if a <= pid < b)
        record = dict(pair=pid, part=part, model=args.model, seed=args.seed, activation=args.activation,
                      frequency=args.frequency, dtype=args.dtype, n=int(main_x.shape[-1]), epochs=len(losses),
                      last_loss=losses[-1], t2_main=float(t_main), t2_reliability=float(t_rel),
                      separated=separated, reliable=reliable, passed=separated and reliable,
                      finite=bool(torch.isfinite(t_main).all() and torch.isfinite(t_rel).all()),
                      seconds=round(time.time() - start, 2), peak_allocated=torch.cuda.max_memory_allocated())
        with open(args.out, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        del net, optimizer, main_x, rel_x, main_r, rel_r
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
