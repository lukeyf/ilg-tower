#!/usr/bin/env python3
"""Relabeling stability and cost of the untrained joint ILG-3 encoder under three reduction paths.

batched  the sine-factorized matrix products used by every canonical run
tiled    the encoder's own tiled recurrence, ordinary chunked sums
sorted   the tiled recurrence with value-sorted replacement and readout sums over the whole multiset,
         which is the order-stabilized policy of the ilg-wl paper runs

For one BREC pair it evaluates several stored relabelings of each side and reports, per path, how far copies of
one graph drift apart compared with the gap between the two graphs, plus seconds per graph forward. Untrained
weights follow the canonical construction order, so they match the cell that the training harness would build.
"""
import argparse
import json
import sys
import time
import types

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/brec-canonical")
import brec_canonical_lg as lg  # noqa: E402  (carrier cache location)
import brec_canonical_ilg as harness  # noqa: E402  (same encoder construction as the runs)
import jointilg3_batched  # noqa: E402


def sorted_tile(self, replacement, left, right, rows, columns, start, stop):
    """CheckpointedJointPairLayer._tile with the replacement sum taken in value order, per channel."""
    left_tile = left[start:stop, columns].permute(1, 0, 2)
    right_tile = right[rows, start:stop]
    preactivation = replacement[start:stop].unsqueeze(0) + left_tile + right_tile
    return torch.sort(self.message_activation(preactivation), dim=1).values.sum(dim=1)


def sorted_pool(self, states, readout):
    """JointILG3Encoder._pool with the readout sum taken in value order, per channel."""
    values = readout(states).reshape(-1, states.shape[-1])
    return torch.sort(values, dim=0).values.sum(dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", type=int, default=373)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--copies", type=int, default=2, help="stored relabelings per side")
    parser.add_argument("--frequency", type=float, default=5.0)
    parser.add_argument("--hidden-norm", choices=["layernorm", "none"], default="layernorm")
    parser.add_argument("--output-layernorm", action="store_true")
    parser.add_argument("--paths", nargs="+", default=["batched", "tiled", "sorted"])
    args = parser.parse_args()
    if args.copies < 2:
        parser.error("--copies must be at least 2 to measure drift between copies of one graph")
    device, dtype = torch.device("cuda"), torch.float64

    codes = torch.stack([
        torch.from_numpy(np.load(f"{lg.CACHE}/d{args.depth}/{args.pair * 64 + index}.npy"))
        for index in range(2 * args.copies)
    ]).to(device).long()
    order = int(codes.shape[-1])
    print(f"pair {args.pair} at depth {args.depth}: carrier order {order}, {args.copies} copies per side, "
          f"hidden norm {args.hidden_norm}, output LayerNorm {bool(args.output_layernorm)}", flush=True)

    def make_net():
        """Rebuild the pair's untrained model in the canonical construction order."""
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        built = [harness.construct(args)]
        while len(built) < 1 + args.pair:
            built.append(harness.construct(args))
        net = harness.construct(args)
        return net.to(device=device, dtype=dtype).eval()

    def embed(net, path):
        with torch.no_grad():
            if path == "batched":
                out = jointilg3_batched.jointilg3_forward(net, codes, False)
            else:
                out = jointilg3_batched.reference_forward(net, codes)
            if args.output_layernorm:
                out = torch.nn.functional.layer_norm(out, out.shape[-1:], eps=1e-5)
        return out.double()

    for path in args.paths:
        net = make_net()
        if path == "sorted":
            for layer in net.layers:
                layer.replacement_chunk_size = order  # one value-sorted sum over every replacement vertex
                layer._tile = types.MethodType(sorted_tile, layer)
            net._pool = types.MethodType(sorted_pool, net)
        start = time.time()
        out = embed(net, path)
        torch.cuda.synchronize()
        seconds = time.time() - start
        left, right = out[0::2], out[1::2]
        scale = float(out.abs().max())
        drift = max(float((side[i] - side[j]).abs().max())
                    for side in (left, right)
                    for i in range(len(side)) for j in range(i + 1, len(side)))
        same = float(torch.nn.functional.cosine_similarity(left[0], left[1], dim=0))
        gap = float((left[0] - right[0]).abs().max())
        across = float(torch.nn.functional.cosine_similarity(left[0], right[0], dim=0))
        record = dict(path=path, order=order, pair=args.pair, seconds_total=round(seconds, 2),
                      seconds_per_graph=round(seconds / len(out), 2), max_abs_output=scale,
                      relabel_drift=drift, relabel_drift_relative=drift / scale if scale else None,
                      same_graph_cosine=same, cross_graph_gap=gap, cross_graph_cosine=across,
                      drift_vs_gap=drift / gap if gap else None)
        print(json.dumps(record), flush=True)
        print(f"  {path}: {seconds / len(out):.1f} s per graph · drift between copies {drift:.3g} "
              f"({100 * drift / scale:.2g}% of the largest coordinate) · cross-graph gap {gap:.3g} · "
              f"same-graph cosine {same:.6f}", flush=True)
        del net, out
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
