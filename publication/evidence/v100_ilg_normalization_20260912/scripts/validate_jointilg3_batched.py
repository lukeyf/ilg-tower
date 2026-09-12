"""CPU float64 parity: batched sine-factorized joint ILG3 vs ilg_tower's tiled JointILG3Encoder.forward."""
import os
import sys
import time

import networkx as nx
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/Users/luke/Interests/ILG/ilg-tower/src")
sys.path.insert(0, HERE)
from ilg_tower import index_graph  # noqa: E402
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder  # noqa: E402
from ilg_tower.neural.matrix_backend import build_line_backend  # noqa: E402
from jointilg3_batched import jointilg3_forward  # noqa: E402

torch.set_num_threads(4)


def backend(graph, depth):
    return build_line_backend(index_graph(list(graph.edges()), nodes=range(graph.number_of_nodes())), depth=depth, kind="dense")


def case(name, graphs, depth, **encoder_options):
    torch.manual_seed(1)
    enc = JointILG3Encoder(16, 16, layers=5, normalization="layernorm", activation_name="sine",
                           activation_frequency=5.0, **encoder_options).double().train()
    backends = [backend(g, depth) for g in graphs]
    codes = torch.stack([b.relations.long() for b in backends])
    weights = torch.randn(len(graphs), 16, dtype=torch.float64)
    params = [p for p in enc.parameters()]

    start = time.time()
    ref = torch.stack([enc(b) for b in backends])
    ref_grads = torch.autograd.grad((ref * weights).sum(), params, allow_unused=True)
    t_ref = time.time() - start
    rows = []
    for ckpt in (False, True):
        start = time.time()
        out = jointilg3_forward(enc, codes, use_checkpoint=ckpt)
        grads = torch.autograd.grad((out * weights).sum(), params, allow_unused=True)
        t_new = time.time() - start
        out_diff = (out - ref).abs().max().item()
        grad_diff = max(((g - r).abs().max().item() if g is not None and r is not None else float(g is not r))
                        for g, r in zip(grads, ref_grads))
        grad_scale = max(r.abs().max().item() for r in ref_grads if r is not None)
        rows.append(f"ckpt={ckpt}: max|out diff| {out_diff:.2e} (|out| max {ref.abs().max().item():.2f}), "
                    f"max|grad diff| {grad_diff:.2e} (|grad| max {grad_scale:.2e}), time {t_new:.2f}s vs tiled {t_ref:.2f}s")
    print(f"{name}: B={len(graphs)} N={codes.shape[-1]}\n  " + "\n  ".join(rows), flush=True)


random_graphs = [nx.gnp_random_graph(11, 0.4, seed=s) for s in range(4)]
case("depth 0, random G(11, 0.4)", random_graphs, 0)
case("depth 0, ragged tiles 7x5", random_graphs, 0, pair_chunk_size=7, replacement_chunk_size=5)
cubic = [nx.random_regular_graph(3, 10, seed=s) for s in range(4)]
case("depth 1, L(3-regular n=10)", cubic, 1)
case("depth 0, N=40", [nx.gnp_random_graph(40, 0.3, seed=s) for s in range(2)], 0)
