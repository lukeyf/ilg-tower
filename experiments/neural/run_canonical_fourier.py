"""Official BREC cohorts at r=3 using exact Fourier execution.

The encoder has its native 16-output top-only head. PPGN++ and G2N2 retain
hidden LayerNorm; joint ILG uses no hidden normalization and parameter-free
output LayerNorm. Fourier multiplication and multiplicity-weighted pooling
preserve the real equations, but do not reproduce sorted dense reductions
bitwise. This is a separately named numerical profile, never a sorted result.

Actual stored relabelings and their own stored reliability graphs execute
independently. Canonical labelling only recovers verified coordinate maps for
sharing structural plans; neither labels nor other graph IDs reach the model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pynauty
import torch
from torch import nn
from torch.nn import functional as F

from experiments._provenance import file_sha256, source_manifest
from experiments.brec.common import BREC_DEFAULT_PATH, load_brec_artifact, to_indexed_graph
from experiments.neural.run_canonical_ilg import atomic_json, score_embeddings
from experiments.neural.training_checkpoint import load_training_progress, save_training_progress
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.cell_scale import adam_parameters, apply_cell_scale
from ilg_tower.neural.fourier_backend import build_fourier_backend, cfi_root_generators
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import MatrixBackendLimits, root_graph_digest
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder, streaming_memory_estimate

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_SHA256 = "6975d172d27aedcdf4eb2c747450ede7928c111caeb2689fbc67e6b62fbd5562"
R3_PAIRS = tuple(i for i in range(320, 360) if i != 354)
MODELS = ("ppgnpp", "g2n2", "jointilg3")


def construct_encoder(model, hidden_dim=16, layers=5):
    """Match the preceding-model construction sequence of the dense harness."""
    if model == "jointilg3":
        return JointILG3Encoder(
            hidden_dim,
            16,
            layers=layers,
            normalization="none",
            activation_name="sine",
            activation_frequency=5.0,
        )
    if model not in ("ppgnpp", "g2n2"):
        raise ValueError("unsupported model")
    encoder = {"ppgnpp": PPGNPlusPlusEncoder, "g2n2": G2N2Encoder}[model](
        hidden_dim, 16, layers=layers, normalization="layernorm"
    )

    def replace(module):
        for name, child in module.named_children():
            if isinstance(child, nn.ReLU):
                setattr(module, name, Sine(5.0))
            else:
                replace(child)

    replace(encoder)
    return encoder


def predict(model, backend, backbone):
    value = model(backend)
    return F.layer_norm(value, value.shape[-1:], eps=1e-5) if backbone == "jointilg3" else value


def canonical_coordinates(graph):
    if set(graph) != set(range(len(graph))):
        raise ValueError("cohort graph must have integer vertices 0..n-1")
    native = pynauty.Graph(len(graph), adjacency_dict={v: sorted(graph[v]) for v in graph})
    return pynauty.certificate(native), np.asarray(pynauty.canon_label(native), dtype=np.int64)


def recover_relabeling(source, target, source_coordinates=None):
    """Recover an isomorphism, then verify the complete mapped edge set."""
    source_certificate, source_order = source_coordinates or canonical_coordinates(source)
    certificate, order = canonical_coordinates(target)
    if source_certificate != certificate:
        raise ValueError("stored graph does not belong to the specified root")
    permutation = np.empty(len(source), dtype=np.int64)
    permutation[source_order] = order
    expected = {
        tuple(sorted((int(permutation[a]), int(permutation[b])))) for a, b in source.edges()
    }
    actual = {tuple(sorted(edge)) for edge in target.edges()}
    if not np.array_equal(np.sort(permutation), np.arange(len(source))) or expected != actual:
        raise ValueError("recovered root permutation failed exact adjacency verification")
    return permutation


def official_cohorts(raw, roots, pair, relabelings=32):
    """Retain official ordering and own reliability identity; never generate graphs."""
    if not 2 <= relabelings <= 32 or pair not in R3_PAIRS:
        raise ValueError("invalid r3 cohort selection")
    coordinates = [canonical_coordinates(g) for g in roots]
    certificates = [c[0] for c in coordinates]
    if certificates[0] == certificates[1]:
        raise ValueError("the two benchmark roots must be non-isomorphic")
    collections, receipt, cache = {}, {}, {}
    for name, first in (("main", pair * 64), ("reliability", (pair + 400) * 64)):
        entries, records = [], []
        for index in range(first, first + 2 * relabelings):
            encoded = bytes(raw[index])
            if encoded not in cache:
                graph = nx.from_graph6_bytes(encoded)
                certificate, _ = canonical_coordinates(graph)
                if certificate not in certificates:
                    raise ValueError(f"official {name} graph {index} matches neither indexed root")
                side = certificates.index(certificate)
                permutation = recover_relabeling(roots[side], graph, coordinates[side])
                cache[encoded] = to_indexed_graph(graph), side, permutation
            graph, side, permutation = cache[encoded]
            entries.append((graph, side, permutation))
            records.append(
                dict(
                    raw_index=index,
                    side=side,
                    root_digest=root_graph_digest(graph),
                    source_to_stored=permutation.tolist(),
                    graph6_sha256=hashlib.sha256(encoded).hexdigest(),
                )
            )
        collections[name], receipt[name] = entries, records
    main_sides = [r["side"] for r in receipt["main"]]
    if (
        len(set(main_sides[0::2])) != 1
        or len(set(main_sides[1::2])) != 1
        or main_sides[0] == main_sides[1]
    ):
        raise ValueError("official main cohort is not alternating relabelings of distinct roots")
    if len({r["side"] for r in receipt["reliability"]}) != 1:
        raise ValueError("own reliability cohort is not relabelings of one root")
    return collections, receipt


def prepare_views(raw, roots, pair, *, relabelings, limits, cache_dir, progress=None):
    cohorts, receipt = official_cohorts(raw, roots, pair, relabelings)
    if progress:
        progress(dict(phase="cohorts_verified", graph_count=4 * relabelings))
    families = []
    for side, graph in enumerate(roots):
        if progress:
            progress(dict(phase="building_base_plan", base_graph=side + 1, base_graphs=2))
        indexed = to_indexed_graph(graph)
        generators = cfi_root_generators(pair, ("left", "right")[side], indexed)
        backend = build_fourier_backend(
            indexed,
            generators,
            depth=3,
            limits=limits,
            cache_dir=cache_dir,
            transform_chunk_entries=4_194_304,
            product_channel_chunk=1,
        )
        families.append(FourierRelabelFamily(backend, indexed))
    retained = sum(f.shared_backend.cpu_plan_bytes + f.family_cpu_bytes for f in families)
    views, cached = {}, {}
    for name, entries in cohorts.items():
        views[name] = []
        for graph, side, permutation in entries:
            key = side, root_graph_digest(graph)
            if key not in cached:
                view = families[side].relabel(graph, permutation)
                retained += view.relabel_cpu_bytes
                if retained > limits.max_cpu_plan_bytes:
                    raise MemoryError("shared official-cohort plans exceed the retained CPU budget")
                cached[key] = view
            views[name].append(cached[key])
        if progress:
            progress(dict(phase="cohort_views_ready", cohort=name, graph_count=len(views[name])))
    receipt["retained_cpu_plan_bytes"] = retained
    receipt["base_roots"] = [root_graph_digest(f.original_root) for f in families]
    receipt["base_pair_states"] = [f.shared_backend.pair_state_count for f in families]
    receipt["base_carrier_orders"] = [f.shared_backend.order for f in families]
    return views, families, receipt


def worker_sources():
    return source_manifest(
        [
            Path(__file__),
            "experiments/neural/run_canonical_ilg.py",
            "experiments/neural/training_checkpoint.py",
            "experiments/_provenance.py",
            "experiments/brec/common.py",
            "experiments/brec/audit_cfi_backbones.py",
            "experiments/brec/audit_cfi_cycle_wht.py",
            "experiments/brec/audit_orbital_depth.py",
            "experiments/brec/audit_streamed_orbital_depth.py",
            "publication/evidence/brec_cfi_backbone_manifest_v2.json",
            *sorted((ROOT / "src/ilg_tower").rglob("*.py")),
        ],
        root=ROOT,
    )


def training_comparisons(relabelings, training_relabelings=None):
    """Prespecified uniform subset; original logical batch boundaries remain."""
    if training_relabelings is None or training_relabelings == relabelings:
        return tuple(range(relabelings))
    if (
        training_relabelings not in (2, 4, 8, 16, 32)
        or training_relabelings > relabelings
        or relabelings % training_relabelings
    ):
        raise ValueError(
            "training relabelings must be an even divisor of 32 and the evaluation count"
        )
    return tuple(range(0, relabelings, relabelings // training_relabelings))


def canonical_protocol(config, cuda):
    return bool(
        cuda
        and config.get("training_mode", "trained") == "trained"
        and config["relabelings"] == config["training_relabelings"] == 32
        and config["epochs"] == 20
        and config.get("scale_reference_order") is None
    )


def profile(
    model,
    epochs=20,
    relabelings=32,
    row_chunk_size=131_072,
    training_relabelings=None,
    *,
    evaluation_row_chunk_size=None,
    evaluation_channel_chunk_size=1,
    scale_reference_order=None,
    evaluation_cache_ppgn_producers=False,
    evaluation_atomic_first_layer=False,
    evaluation_cache_joint_operands=False,
    untrained=False,
):
    if type(untrained) is not bool:
        raise ValueError("untrained must be Boolean")
    if type(evaluation_atomic_first_layer) is not bool or (
        evaluation_atomic_first_layer and model != "jointilg3"
    ):
        raise ValueError("atomic first-layer evaluation requires native ILG")
    if type(evaluation_cache_joint_operands) is not bool or (
        evaluation_cache_joint_operands and model != "jointilg3"
    ):
        raise ValueError("cached joint operands require native ILG")
    if untrained and (relabelings != 32 or training_relabelings is not None):
        raise ValueError("untrained evaluation requires all 32 relabelings and no training subset")
    if scale_reference_order is not None and (
        type(scale_reference_order) is not int or scale_reference_order < 1
    ):
        raise ValueError("scale reference order must be a positive integer")
    if evaluation_cache_ppgn_producers and (
        model != "ppgnpp" or evaluation_channel_chunk_size != 1
    ):
        raise ValueError("producer caching requires PPGN++ evaluation with channel tile1")
    selected = () if untrained else training_comparisons(relabelings, training_relabelings)
    evaluation_rows = (
        row_chunk_size if evaluation_row_chunk_size is None else evaluation_row_chunk_size
    )
    if evaluation_rows < 1 or evaluation_channel_chunk_size not in (1, 2, 4):
        raise ValueError("evaluation requires positive row tiles and channel tiles of 1, 2 or 4")
    return dict(
        model=model,
        training_mode="untrained" if untrained else "trained",
        hidden_dim=16,
        scale_reference_order=scale_reference_order,
        evaluation_cache_ppgn_producers=evaluation_cache_ppgn_producers,
        evaluation_atomic_first_layer=evaluation_atomic_first_layer,
        evaluation_cache_joint_operands=evaluation_cache_joint_operands,
        output_dim=16,
        layers=5,
        dtype="float64",
        activation="sine",
        frequency=5.0,
        hidden_norm="none" if model == "jointilg3" else "layernorm",
        output_layernorm=model == "jointilg3",
        output_layernorm_eps=1e-5,
        adapter="top-only",
        depth=3,
        reduction="fourier-products-weighted-readout-v1",
        mathematical_equivalence="real equations; not bitwise sorted dense equivalence",
        row_chunk_size=row_chunk_size,
        channel_chunk_size=1,
        evaluation_row_chunk_size=evaluation_rows,
        evaluation_channel_chunk_size=evaluation_channel_chunk_size,
        fourier_transform_chunk_entries=4_194_304,
        fourier_product_channel_chunk=1,
        relabelings=relabelings,
        training_relabelings=len(selected),
        training_comparison_indices=list(selected),
        batch_graphs=None if untrained else 32,
        epochs=0 if untrained else epochs,
        learning_rate=None if untrained else 1e-4,
        weight_decay=None if untrained else 1e-4,
        early_stop_loss=None if untrained else 0.2,
        scheduler=None if untrained else "ReduceLROnPlateau-default",
        threshold=72.34,
        seed_policy="preceding-model-construction",
        physical_micro_batch=1 if untrained else 2,
    )


@torch.no_grad()
def evaluate_cohorts(model, views, config, progress=None):
    """Independently execute every stored graph using the same fixed parameters."""
    model.eval()
    evaluator = StreamingEncoder(
        model.encoder,
        row_chunk_size=config["evaluation_row_chunk_size"],
        channel_chunk_size=config["evaluation_channel_chunk_size"],
        cache_ppgn_producers=config.get("evaluation_cache_ppgn_producers", False),
        atomic_first_layer=config.get("evaluation_atomic_first_layer", False),
        cache_joint_operands=config.get("evaluation_cache_joint_operands", False),
    ).eval()
    embeddings, statistics, diagnostics = {}, {}, {}
    for name, backends in views.items():
        predicted = []
        for index, backend in enumerate(backends):
            predicted.append(predict(evaluator, backend, config["model"]))
            if progress:
                progress(
                    dict(
                        phase="evaluation",
                        cohort=name,
                        graphs_completed=index + 1,
                        graphs_total=len(backends),
                    )
                )
        values = torch.stack(predicted)
        statistics[name], diagnostics[name] = score_embeddings(values)
        embeddings[name] = values.cpu().numpy()
    return embeddings, statistics, diagnostics


def train_with_checkpoint(
    model, forward, *, binding, directory, stop_after_steps=None, cell_scale=None
):
    """Train at optimizer boundaries, or bypass all training in untrained mode."""
    config = binding["config"]
    if config.get("training_mode", "trained") == "untrained":
        if stop_after_steps is not None:
            raise ValueError("untrained mode has no optimizer steps to checkpoint")
        if (Path(directory) / "progress.pt").exists():
            raise ValueError("untrained output contains an incompatible training checkpoint")
        return (
            dict(
                epoch=0,
                next_offset=0,
                epoch_loss=0.0,
                epoch_losses=[],
                step_count=0,
                training_complete=True,
            ),
            0.0,
            0,
        )
    selected = training_comparisons(config["relabelings"], config.get("training_relabelings"))
    optimizer = torch.optim.Adam(
        adam_parameters(model.encoder, cell_scale, learning_rate=1e-4)
        if cell_scale is not None
        else model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    path = Path(directory) / "progress.pt"
    cursor = dict(
        epoch=0,
        next_offset=0,
        epoch_loss=0.0,
        epoch_losses=[],
        step_count=0,
        training_complete=False,
    )
    if path.exists():
        cursor = load_training_progress(
            path, binding=binding, model=model, optimizer=optimizer, scheduler=scheduler
        )
    initial_steps = cursor["step_count"]
    started = time.monotonic()

    def save():
        save_training_progress(
            path, binding=binding, model=model, optimizer=optimizer, scheduler=scheduler, **cursor
        )
        atomic_json(
            Path(directory) / "live.json",
            dict(
                cursor,
                updated_unix=time.time(),
                phase="training_complete"
                if cursor["training_complete"]
                else "optimizer_checkpoint",
                pair=binding.get("pair"),
                model=config.get("model"),
                depth=3,
                elapsed_seconds=time.monotonic() - started,
                resumed_optimizer_steps=initial_steps,
            ),
        )

    model.train()
    while not cursor["training_complete"]:
        for offset in range(cursor["next_offset"], config["relabelings"], 16):
            count = min(16, config["relabelings"] - offset)
            selected_batch = tuple(i for i in selected if offset <= i < offset + count)
            selected_count = len(selected_batch)
            if not selected_count:
                raise ValueError("a training subset must cover every original logical batch")
            optimizer.zero_grad()
            for comparison in selected_batch:
                first, second = forward(2 * comparison), forward(2 * comparison + 1)
                loss = F.cosine_embedding_loss(
                    first[None], second[None], first.new_tensor([-1]), margin=0.0
                )
                if (
                    not torch.isfinite(first).all()
                    or not torch.isfinite(second).all()
                    or not torch.isfinite(loss)
                ):
                    raise FloatingPointError("nonfinite training prediction or loss")
                (loss / selected_count).backward()
                contribution = float(loss.detach())
                if selected_count != count:
                    contribution *= count / selected_count
                cursor["epoch_loss"] += contribution
                del first, second, loss
                atomic_json(
                    Path(directory) / "live.json",
                    dict(
                        phase="training",
                        pair=binding.get("pair"),
                        model=config.get("model"),
                        depth=3,
                        epoch=cursor["epoch"] + 1,
                        comparisons_completed=sum(i <= comparison for i in selected),
                        comparisons_per_epoch=len(selected),
                        official_comparison_index=comparison,
                        last_checkpoint_optimizer_steps=cursor["step_count"],
                        elapsed_seconds=time.monotonic() - started,
                        updated_unix=time.time(),
                    ),
                )
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise FloatingPointError("nonfinite gradient")
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("nonfinite optimizer result")
            cursor["step_count"] += 1
            cursor["next_offset"] = offset + count
            save()
            if (
                stop_after_steps is not None
                and cursor["step_count"] - initial_steps >= stop_after_steps
            ):
                return cursor, time.monotonic() - started, initial_steps
        mean_loss = cursor["epoch_loss"] / config["relabelings"]
        cursor["epoch_losses"].append(mean_loss)
        stop = mean_loss < config["early_stop_loss"]
        if not stop:
            scheduler.step(mean_loss)
        cursor.update(epoch=cursor["epoch"] + 1, next_offset=0, epoch_loss=0.0)
        cursor["training_complete"] = stop or cursor["epoch"] == config["epochs"]
        save()
        print(
            json.dumps(
                dict(epoch=cursor["epoch"], loss=mean_loss, optimizer_steps=cursor["step_count"])
            ),
            flush=True,
        )
    return cursor, time.monotonic() - started, initial_steps


def _atomic_torch(path, payload):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--pairs", nargs="+", type=int, default=list(R3_PAIRS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--data", type=Path, default=Path("/root/autodl-tmp/brec-canonical/data/brec_v3.npy")
    )
    parser.add_argument("--artifact", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--cache", type=Path, default=Path(".cache/canonical-fourier"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--untrained",
        action="store_true",
        help="Evaluate initialized weights on all 128 stored views; no training or optimizer",
    )
    parser.add_argument("--relabelings", type=int, default=32)
    parser.add_argument(
        "--training-relabelings",
        type=int,
        choices=(2, 4, 8, 16, 32),
        default=None,
        help="Prespecified training subset (2/4/8/16/32); evaluation cohorts are unchanged",
    )
    parser.add_argument("--row-chunk-size", type=int, default=131_072)
    parser.add_argument(
        "--evaluation-row-chunk-size",
        type=int,
        default=None,
        help="Evaluation-only row tile; default uses the training row tile",
    )
    parser.add_argument(
        "--evaluation-channel-chunk-size",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help="Evaluation-only channel tile; training remains at one channel",
    )
    parser.add_argument("--evaluation-cache-ppgn-producers", action="store_true")
    parser.add_argument("--evaluation-atomic-first-layer", action="store_true")
    parser.add_argument("--evaluation-cache-joint-operands", action="store_true")
    parser.add_argument(
        "--scale-reference-order",
        type=int,
        default=None,
        help="Optional fixed-cell parameter initialization and Adam learning-rate scaling",
    )
    parser.add_argument("--hard-device-gb", type=float, default=80)
    parser.add_argument("--cpu-plan-gb", type=float, default=64)
    parser.add_argument("--allow-estimate-over-budget", action="store_true")
    parser.add_argument(
        "--stop-after-steps",
        type=int,
        help="Checkpointed interruption diagnostic; not a final result",
    )
    args = parser.parse_args(argv)
    if args.untrained and (
        args.relabelings != 32
        or args.training_relabelings is not None
        or args.stop_after_steps is not None
        or args.epochs != 20
    ):
        parser.error("--untrained requires all 32 relabelings and no training schedule options")
    if (
        not args.pairs
        or len(set(args.pairs)) != len(args.pairs)
        or any(p not in R3_PAIRS for p in args.pairs)
        or (args.scale_reference_order is not None and args.scale_reference_order < 1)
        or (
            args.evaluation_cache_ppgn_producers
            and (args.model != "ppgnpp" or args.evaluation_channel_chunk_size != 1)
        )
        or (args.evaluation_atomic_first_layer and args.model != "jointilg3")
        or (args.evaluation_cache_joint_operands and args.model != "jointilg3")
        or args.epochs < 1
        or not 2 <= args.relabelings <= 32
        or args.row_chunk_size < 1
        or (args.evaluation_row_chunk_size is not None and args.evaluation_row_chunk_size < 1)
        or args.hard_device_gb <= 0
        or args.cpu_plan_gb <= 0
        or (args.stop_after_steps is not None and args.stop_after_steps < 1)
    ):
        parser.error("invalid cohort, training schedule, tile or budget")
    try:
        training_comparisons(args.relabelings, args.training_relabelings)
    except ValueError as error:
        parser.error(str(error))
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no CPU fallback")
    if cuda and device.index is None:
        # The allocator-cap API requires an explicit ordinal, unlike Tensor.to.
        device = torch.device("cuda", torch.cuda.current_device())
    if args.allow_estimate_over_budget and not cuda:
        parser.error("allocator-only memory probing requires CUDA")
    digest = file_sha256(args.data)
    if digest != OFFICIAL_SHA256:
        raise ValueError("official brec_v3.npy SHA256 mismatch")
    raw = np.load(args.data, allow_pickle=True)
    roots = load_brec_artifact(args.artifact)
    sources = worker_sources()
    config = profile(
        args.model,
        args.epochs,
        args.relabelings,
        args.row_chunk_size,
        args.training_relabelings,
        evaluation_row_chunk_size=args.evaluation_row_chunk_size,
        evaluation_channel_chunk_size=args.evaluation_channel_chunk_size,
        scale_reference_order=args.scale_reference_order,
        evaluation_cache_ppgn_producers=args.evaluation_cache_ppgn_producers,
        evaluation_atomic_first_layer=args.evaluation_atomic_first_layer,
        evaluation_cache_joint_operands=args.evaluation_cache_joint_operands,
        untrained=args.untrained,
    )
    limits = MatrixBackendLimits(
        preferred_device_bytes=int(args.hard_device_gb * 1e9),
        hard_device_bytes=int(args.hard_device_gb * 1e9),
        max_cpu_plan_bytes=int(args.cpu_plan_gb * 1e9),
        max_orbitals=160_000_000,
    )
    import dataclasses

    binding_base = dict(
        config=config,
        seed=args.seed,
        data_sha256=digest,
        artifact_sha256=file_sha256(args.artifact),
        source_manifest=sources,
        torch=str(torch.__version__),
        device=str(device),
        limits=dataclasses.asdict(limits),
        numpy=np.__version__,
        networkx=nx.__version__,
        pynauty=pynauty.__version__,
        allow_estimate_over_budget=args.allow_estimate_over_budget,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    # The OS releases this lock on interruption; no stale PID heuristic is needed.
    import fcntl

    lock = (args.out / ".worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    bp = args.out / "binding.json"
    if bp.exists() and json.loads(bp.read_text()) != binding_base:
        raise ValueError("incompatible worker output binding")
    atomic_json(bp, binding_base)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, limits.hard_device_bytes / total), device
        )
    constructed = 0

    def build():
        nonlocal constructed
        constructed += 1
        return construct_encoder(args.model)

    build()
    for pair in sorted(args.pairs):
        while constructed < 1 + pair:
            build()
        encoder = build()
        directory = args.out / f"pair{pair:03d}"
        directory.mkdir(exist_ok=True)
        binding = dict(binding_base, pair=pair)
        final = directory / "result.json"
        if final.exists():
            record = json.loads(final.read_text())
            if record.get("binding") != binding or record.get("status") != "complete":
                raise ValueError("invalid completed cell")
            for name, digest in record["artifacts"].items():
                if file_sha256(directory / name) != digest:
                    raise ValueError("completed artifact hash mismatch")
            continue
        started = time.monotonic()
        atomic_json(
            directory / "live.json", dict(status="preparing", pair=pair, updated_unix=time.time())
        )
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        def progress(value, directory=directory, pair=pair, started=started):
            atomic_json(
                directory / "live.json",
                dict(
                    value,
                    pair=pair,
                    model=args.model,
                    depth=3,
                    elapsed_seconds=time.monotonic() - started,
                    updated_unix=time.time(),
                ),
            )

        views, families, receipt = prepare_views(
            raw,
            roots[pair],
            pair,
            relabelings=args.relabelings,
            limits=limits,
            cache_dir=args.cache,
            progress=progress,
        )
        atomic_json(directory / "cohorts.json", receipt)
        estimates = [
            streaming_memory_estimate(
                f.shared_backend,
                16,
                5,
                dtype=torch.float64,
                row_chunk_size=args.row_chunk_size,
                channel_chunk_size=1,
            )
            for f in families
        ]
        resident = sum(e.get("resident_metadata_bytes", 0) for e in estimates)
        estimated = (
            max(
                e["estimated_device_bytes"] - e.get("resident_metadata_bytes", 0) for e in estimates
            )
            + resident
            + 4 * sum(p.numel() * 8 for p in encoder.parameters())
        )
        if cuda and estimated > limits.hard_device_bytes and not args.allow_estimate_over_budget:
            raise MemoryError(f"estimated {estimated} bytes exceeds the allocator budget")
        scale = (
            apply_cell_scale(
                encoder.double(),
                carrier_order=max(receipt["base_carrier_orders"]),
                reference_order=args.scale_reference_order,
            )
            if args.scale_reference_order is not None
            else None
        )
        model = StreamingEncoder(encoder, row_chunk_size=args.row_chunk_size, channel_chunk_size=1)
        model = model.to(device=device, dtype=torch.float64)
        preparation = time.monotonic() - started
        cursor, training_seconds, resumed = train_with_checkpoint(
            model,
            lambda index, model=model, selected=views["main"]: predict(
                model, selected[index], args.model
            ),
            binding=binding,
            directory=directory,
            stop_after_steps=args.stop_after_steps,
            cell_scale=scale,
        )
        if not cursor["training_complete"]:
            print(
                json.dumps(dict(status="paused", pair=pair, optimizer_steps=cursor["step_count"])),
                flush=True,
            )
            return 0
        evaluation_started = time.monotonic()
        embeddings, statistics, diagnostics = evaluate_cohorts(model, views, config, progress)
        if cuda:
            torch.cuda.synchronize(device)
        first, control = statistics["main"], statistics["reliability"]
        if not torch.isfinite(first).all() or not torch.isfinite(control).all():
            raise FloatingPointError("nonfinite evaluation statistic")
        separated = bool(first > 72.34 and not torch.isclose(first, control, atol=1e-6))
        reliable = bool(control < 72.34)
        temporary = directory / f"embeddings.{os.getpid()}.tmp.npz"
        with temporary.open("wb") as handle:
            np.savez(handle, **embeddings)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(directory / "embeddings.npz")
        _atomic_torch(
            directory / "weights.pt", {k: v.detach().cpu() for k, v in model.state_dict().items()}
        )
        record = dict(
            status="complete",
            binding=binding,
            pair=pair,
            depth=3,
            seed=args.seed,
            model=args.model,
            training_mode=config["training_mode"],
            arm=config["reduction"],
            part="CFI",
            finite=True,
            carrier_order=receipt["base_carrier_orders"][0],
            cell_scale=scale.as_dict() if scale else None,
            pair_states=receipt["base_pair_states"],
            epochs=cursor["epoch"],
            optimizer_steps=cursor["step_count"],
            resumed_optimizer_steps=resumed,
            loss_history=cursor["epoch_losses"],
            last_loss=cursor["epoch_losses"][-1] if cursor["epoch_losses"] else None,
            t2_main=float(first),
            t2_reliability=float(control),
            diagnostics=diagnostics,
            separated=separated,
            reliable=reliable,
            passed=separated and reliable,
            preprocessing_seconds=preparation,
            training_seconds=training_seconds,
            evaluation_seconds=time.monotonic() - evaluation_started,
            seconds=time.monotonic() - started,
            timing_scope="current invocation only",
            gpu=torch.cuda.get_device_name(device) if cuda else None,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
            preflight_estimated_bytes=estimated,
            preflight_estimate_scope="training tiles; not a bound on wider inference tiles",
            canonical_protocol=canonical_protocol(config, cuda),
            completed_unix=time.time(),
            artifacts={
                name: file_sha256(directory / name)
                for name in ("weights.pt", "embeddings.npz", "cohorts.json")
            },
        )
        if (
            cuda
            and max(record["cuda_peak_allocated_bytes"], record["cuda_peak_reserved_bytes"])
            > limits.hard_device_bytes
        ):
            raise MemoryError("observed CUDA peak exceeds requested budget")
        atomic_json(final, record)
        print(
            json.dumps(
                {
                    k: record[k]
                    for k in (
                        "status",
                        "model",
                        "pair",
                        "passed",
                        "reliable",
                        "t2_main",
                        "t2_reliability",
                        "seconds",
                    )
                }
            ),
            flush=True,
        )
        del model, encoder, views, families
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
