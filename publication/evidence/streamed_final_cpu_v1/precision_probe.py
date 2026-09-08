"""Bounded FP32 sensitivity audit against identical-parameter FP64 references.

This is a numerical investigation, not a relaxed parity test. The experimental
pool64 variant changes only reduction arithmetic in this process: messages,
updates, normalization and model parameters remain FP32, and the small pooled
summary is cast back to FP32 before the original head. No production file is
modified. The final receipt refuses a source change during its run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch
from torch import nn

from ilg_tower.graphs import index_graph
from ilg_tower.neural import (
    G2N2Encoder,
    JointILG3Encoder,
    PPGNPlusPlusEncoder,
    build_finite_line_backend,
)
from ilg_tower.neural import finite_round_executor as finite
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import DensePairBackend

SEED = 872


def model(kind, readout):
    options = dict(
        hidden_dim=4, output_dim=3, layers=2, normalization="layernorm", readout_layers=readout
    )
    if kind == "ppgn":
        value = PPGNPlusPlusEncoder(**options, product_channels=3, mlp_hidden_dim=5)
    elif kind == "g2":
        value = G2N2Encoder(**options, product_channels=3, matvec_channels=2)
    else:
        return JointILG3Encoder(
            **options,
            activation_name="sine",
            activation_frequency=5,
            message_dim=3,
            relation_dim=2,
            pair_chunk_size=6,
        )

    def replace_activations(module):
        for name, child in tuple(module.named_children()):
            if type(child) is nn.ReLU:
                setattr(module, name, Sine(5))
            else:
                replace_activations(child)

    replace_activations(value)
    return value


def literal_codes(query):
    wedges = query.vertex_wedges(np.arange(query.order, dtype=np.int64))
    edges = [{frozenset((int(a), int(b))), frozenset((int(a), int(c)))} for a, b, c in wedges]
    codes = torch.full((query.order, query.order), 2, dtype=torch.long)
    for i in range(query.order):
        for j in range(query.order):
            codes[i, j] = 0 if i == j else 1 if edges[i] & edges[j] else 2
    return codes


@contextmanager
def pool64_only(encoder, enabled):
    """Keep large states FP32; return FP64 summaries until the head boundary.

    The existing replay forward accumulates in the contribution's dtype, so
    returning FP64 contributions also upgrades its small cross-batch sum.
    Gradient accumulation for model states and parameters remains unchanged.
    """
    if not enabled:
        yield
        return

    def weighted(states, weights, chunk):
        del chunk
        return (states.double() * weights[:, None].double()).sum(0)

    def dense_pairs(backend, states):
        backend._pair(states)
        return states.sum((0, 1), dtype=torch.float64)

    def dense_nodes(backend, states):
        backend._node(states)
        return states.sum(0, dtype=torch.float64)

    def joint_pairs(instance, states, readout):
        del instance
        return readout(states).sum((0, 1), dtype=torch.float64)

    with ExitStack() as stack:
        stack.enter_context(patch.object(finite, "_pool", weighted))
        stack.enter_context(patch.object(DensePairBackend, "pair_pool", dense_pairs))
        stack.enter_context(patch.object(DensePairBackend, "node_pool", dense_nodes))
        stack.enter_context(patch.object(JointILG3Encoder, "_pool", joint_pairs))
        if type(encoder) is JointILG3Encoder:
            original = encoder.object_readout.forward
            stack.enter_context(
                patch.object(
                    encoder.object_readout, "forward", lambda value: original(value).double()
                )
            )
        yield


def run(encoder, backend, *, pool64=False):
    captures = {}
    head = encoder.graph_readout if type(encoder) is JointILG3Encoder else encoder.head
    head_dtype = next(head.parameters()).dtype

    def capture_head(module, inputs):
        del module
        captures["summary_before_head_cast"] = inputs[0].detach().double().clone()
        value = inputs[0].to(head_dtype)
        captures["head_input"] = value.detach().double().clone()
        return (value,)

    def capture_phase(module, inputs):
        captures["head_sine_phase"] = (module.frequency * inputs[0]).detach().double().clone()

    def capture_sine(module, inputs, output):
        del module, inputs
        captures["head_sine_value"] = output.detach().double().clone()

    sine = [module for module in head.modules() if type(module) is Sine]
    assert len(sine) == 1
    hooks = [
        head.register_forward_pre_hook(capture_head),
        sine[0].register_forward_pre_hook(capture_phase),
        sine[0].register_forward_hook(capture_sine),
    ]
    started = perf_counter()
    try:
        with pool64_only(encoder, pool64):
            output = encoder(backend)
            # Fix the linear objective's coefficients by the same FP32-to-FP64 rule.
            cotangent = torch.tensor([0.3, -0.7, 1.2], dtype=torch.float32).to(output.dtype)
            gradients = torch.autograd.grad(output, tuple(encoder.parameters()), cotangent)
    finally:
        for hook in hooks:
            hook.remove()
    captures["output"] = output.detach().double()
    captures["gradients"] = {
        name: gradient.detach().double()
        for (name, _), gradient in zip(encoder.named_parameters(), gradients, strict=True)
    }
    captures["seconds"] = perf_counter() - started
    return captures


def error(value, reference):
    difference = value.double() - reference.double()
    numerator = float(torch.linalg.vector_norm(difference))
    denominator = float(torch.linalg.vector_norm(reference.double()))
    return {
        "max_abs": float(difference.abs().max()) if difference.numel() else 0.0,
        "absolute_l2": numerator,
        "reference_l2": denominator,
        "relative_l2": numerator / denominator if denominator else (0.0 if not numerator else None),
    }


def comparison(value, reference):
    result = {
        name: error(value[name], reference[name])
        for name in (
            "output",
            "summary_before_head_cast",
            "head_input",
            "head_sine_phase",
            "head_sine_value",
        )
    }
    result["per_parameter_gradients"] = {
        name: error(gradient, reference["gradients"][name])
        for name, gradient in value["gradients"].items()
    }
    result["all_gradients"] = error(
        torch.cat([v.flatten() for v in value["gradients"].values()]),
        torch.cat([v.flatten() for v in reference["gradients"].values()]),
    )
    return result


def digest_parameters(encoder):
    digest = hashlib.sha256()
    for name, value in encoder.named_parameters():
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def source_hashes():
    sources = [Path(__file__).resolve(), Path("src/ilg_tower/graphs.py").resolve()]
    sources.extend(path.resolve() for path in Path("src/ilg_tower/neural").glob("*.py"))
    return {
        str(path.relative_to(Path.cwd())): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(sources)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-receipt", action="store_true", help="explore while sources are being edited"
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("precision_receipt.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    before = source_hashes()
    started = perf_counter()
    root_graph = nx.complete_graph(4)
    root = index_graph(tuple(root_graph.edges()), nodes=tuple(root_graph.nodes()))
    backend = build_finite_line_backend(
        root,
        3,
        2,
        stream_final=True,
        final_pair_chunk_size=128,
        token_chunk_size=64,
    )
    dense = DensePairBackend(literal_codes(backend.final_source.query))
    records = []
    for kind in ("ppgn", "g2", "joint"):
        for readout in ("all", "last"):
            torch.manual_seed(SEED)
            base = model(kind, readout).float()
            parameter_digest = digest_parameters(base)
            reference = run(deepcopy(base).double(), dense)
            variants = {}
            for label, dtype, chosen_backend, pool64 in (
                ("stream_fp64", torch.float64, backend, False),
                ("dense_fp32", torch.float32, dense, False),
                ("stream_fp32", torch.float32, backend, False),
                ("dense_fp32_pool64", torch.float32, dense, True),
                ("stream_fp32_pool64", torch.float32, backend, True),
            ):
                variant = run(deepcopy(base).to(dtype), chosen_backend, pool64=pool64)
                statistics = comparison(variant, reference)
                statistics["seconds"] = variant["seconds"]
                statistics["actual_output"] = variant["output"].tolist()
                # Isolate head arithmetic: retain this route's FP32 pooled input,
                # but evaluate the copied head in FP64 with the same parameter values.
                head = base.graph_readout if kind == "joint" else base.head
                head64 = deepcopy(head).double()
                with torch.no_grad():
                    ideal_head = head64(variant["head_input"])
                    statistics["fp64_head_on_same_pooled_input"] = error(
                        ideal_head, reference["output"]
                    )
                variants[label] = statistics
            row = {
                "model": kind,
                "readout_layers": readout,
                "seed": SEED,
                "initial_fp32_parameters_sha256": parameter_digest,
                "reference_output": reference["output"].tolist(),
                "reference_head_input": reference["head_input"].tolist(),
                "reference_head_sine_phase": reference["head_sine_phase"].tolist(),
                "reference_all_gradient_l2": float(
                    torch.linalg.vector_norm(
                        torch.cat([g.flatten() for g in reference["gradients"].values()])
                    )
                ),
                "variants_against_dense_fp64": variants,
            }
            records.append(row)
            print(
                json.dumps(
                    {
                        "model": kind,
                        "readout": readout,
                        "errors": {
                            key: {
                                "output_max_abs": val["output"]["max_abs"],
                                "gradient_relative_l2": val["all_gradients"]["relative_l2"],
                                "summary_max_abs": val["head_input"]["max_abs"],
                                "sine_phase_max_abs": val["head_sine_phase"]["max_abs"],
                            }
                            for key, val in variants.items()
                        },
                    }
                ),
                flush=True,
            )
    after = source_hashes()
    receipt = {
        "schema": "ilg-tower-streamed-final-precision-v1",
        "scope": (
            "K4 root, line depth 3, top order 36, two interaction layers; CPU only; "
            "numerical diagnosis, no relaxed pass criterion or BREC reliability claim"
        ),
        "parameter_rule": (
            "Initialize each model/readout ONCE in FP32 at seed 872; deepcopy identical "
            "tensors and cast to FP64 for the reference; never redraw FP64 parameters"
        ),
        "cotangent_rule": "[0.3,-0.7,1.2] initialized in FP32 and cast to each output dtype",
        "pool64_rule": (
            "FP64 reductions and integer multiplicity products in pooled summaries only; "
            "FP32 states, messages, updates, normalization, parameters and parameter-gradient "
            "accumulators; cast pooled vector to FP32 before unchanged graph head"
        ),
        "error_rule": (
            "All output and named-parameter gradient errors use one common dense FP64 reference; "
            "relative L2 is norm(error)/norm(reference), not maximum coordinatewise relative error"
        ),
        "higher_precision_head_rule": (
            "Auxiliary forward-only isolation: evaluate FP64 head on each route's identical "
            "pooled input; not part of pool64 variant"
        ),
        "source_sha256": before,
        "source_unchanged_during_run": before == after,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "networkx": nx.__version__,
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "elapsed_seconds": perf_counter() - started,
        "rows": records,
    }
    if args.no_receipt:
        print(
            json.dumps(
                {
                    "exploratory_only": True,
                    "source_unchanged": before == after,
                    "seconds": receipt["elapsed_seconds"],
                }
            )
        )
        return
    if before != after:
        raise RuntimeError("source changed during the run; refusing the precision receipt")
    receipt["content_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"receipt": str(args.output), "seconds": receipt["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
