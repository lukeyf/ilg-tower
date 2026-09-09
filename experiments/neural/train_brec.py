"""Per-pair BREC fitting for PPGN++/G2N2 with the universal line adapter.

Run from an editable repository checkout with ``python -m
experiments.neural.train_brec --help``. Results are measurements only of the
requested cells; skipped/failed/resource-limited cells never count as solved.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from experiments._provenance import (
    atomic_write_json,
    content_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    category_for_index,
    load_brec_artifact,
    subcategory_for_index,
    to_indexed_graph,
)
from experiments.neural.brec_rpc import BREC_COMMIT, BREC_SEEDS, evaluate_rpc
from ilg_tower.graphs import GraphResourceError, IndexedGraph
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.cosparsify import (
    COSPARSE_LABEL,
    CoSpPPGNPlusPlusEncoder,
    prepare_cosparsify_backend,
)
from ilg_tower.neural.gradient_replay import PairGradientReplay
from ilg_tower.neural.joint_ilg3 import (
    PAIR_CHUNK_SIZE,
    REPLACEMENT_CHUNK_SIZE,
    JointILG3Encoder,
    prepare_joint_backend,
)
from ilg_tower.neural.matrix_backend import (
    MatrixBackendLimits,
    backend_cache_path,
    build_line_backend,
    root_graph_digest,
)
from ilg_tower.neural.universal_adapter import UniversalLineAdapter


@dataclass(frozen=True)
class BrecTrainingConfig:
    backbone: str = "ppgnpp"
    adapter: str = "general"
    depth: int = 0
    hidden_dim: int = 32
    layers: int = 4
    output_dim: int = 16
    relabelings: int = 32
    epochs: int = 20
    batch_graphs: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    early_stop_loss: float = 0.2
    seed: int = 100
    device: str = "cuda"
    dtype: str = "float32"
    loss_dtype: str = "float32"
    backend: str = "orbital"
    orbital_preparation: str = "root_lifted"
    normalization: str = "layernorm"
    checkpoint_layers: bool = True
    pair_gradient_replay: bool = False
    diagnostic_ridge: float = 1e-7
    fourier_transform_chunk_entries: int = 65536
    fourier_product_channel_chunk: int = 4
    joint_pair_chunk_size: int = PAIR_CHUNK_SIZE
    joint_replacement_chunk_size: int = REPLACEMENT_CHUNK_SIZE
    execution: str = "canonical"
    activation_name: str = "relu"
    activation_frequency: float = 1.0
    streaming_row_chunk_size: int = 4096
    streaming_channel_chunk_size: int = 1
    reuse_relabel_plans: bool = False
    allow_estimate_over_budget: bool = False

    def __post_init__(self):
        for name in ("reuse_relabel_plans", "allow_estimate_over_budget"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be Boolean")
        if self.allow_estimate_over_budget and torch.device(self.device).type != "cuda":
            raise ValueError("allocator-only device budgeting requires CUDA")
        if self.reuse_relabel_plans and self.execution != "streaming":
            raise ValueError("relabel plan reuse requires streaming execution")
        for name in (
            "hidden_dim",
            "layers",
            "output_dim",
            "relabelings",
            "epochs",
            "batch_graphs",
            "fourier_transform_chunk_entries",
            "fourier_product_channel_chunk",
            "joint_pair_chunk_size",
            "joint_replacement_chunk_size",
            "streaming_row_chunk_size",
            "streaming_channel_chunk_size",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("depth", "seed"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.relabelings < 2 or self.batch_graphs % 2:
            raise ValueError("need at least two relabelings and an even graph batch size")
        if self.backbone not in (
            "ppgnpp",
            "g2n2",
            "cospppgnpp",
            "jointilg3",
        ) or self.adapter not in (
            "general",
            "connected",
            "root",
        ):
            raise ValueError("unsupported backbone or adapter")
        if self.adapter == "root" and self.depth != 0:
            raise ValueError("root adapter requires depth zero")
        if self.backend not in ("dense", "orbital", "fourier") or self.dtype not in (
            "float32",
            "float64",
        ):
            raise ValueError("unsupported matrix backend or dtype")
        if self.loss_dtype not in ("float32", "float64"):
            raise ValueError("loss_dtype must be float32 or float64")
        if self.backbone == "cospppgnpp" and self.backend != "dense":
            raise ValueError("CoSp-PPGN++ (paper neighborhoods) currently requires backend='dense'")
        if self.execution not in ("canonical", "streaming"):
            raise ValueError("execution must be canonical or streaming")
        if self.activation_name not in ("relu", "sine"):
            raise ValueError("activation_name must be relu or sine")
        if (
            isinstance(self.activation_frequency, bool)
            or not math.isfinite(self.activation_frequency)
            or self.activation_frequency <= 0
        ):
            raise ValueError("activation_frequency must be finite and positive")
        if self.backbone == "cospppgnpp" and (
            self.execution != "canonical" or self.activation_name != "relu"
        ):
            raise ValueError("CoSp retains its canonical ReLU execution")
        if (
            self.backbone == "jointilg3"
            and self.execution == "canonical"
            and self.backend != "dense"
        ):
            raise ValueError("ILG^r-3-GNN (joint messages) currently requires backend='dense'")
        if (
            self.backbone == "jointilg3"
            and self.execution == "streaming"
            and self.activation_name != "sine"
        ):
            raise ValueError("streaming joint ILG3 requires the exact sine product identity")
        if self.normalization not in ("none", "layernorm"):
            raise ValueError("unsupported normalization")
        if type(self.pair_gradient_replay) is not bool:
            raise ValueError("pair_gradient_replay must be Boolean")
        if self.orbital_preparation not in ("root_lifted", "predecessor"):
            raise ValueError("unsupported orbital preparation strategy")
        if self.output_dim < 2 or (self.adapter == "general" and self.output_dim % 2):
            raise ValueError(
                "general output dimension must be even; all outputs need >= 2 channels"
            )
        for name in ("learning_rate", "weight_decay", "early_stop_loss", "diagnostic_ridge"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0 or self.diagnostic_ridge == 0:
            raise ValueError("learning rate and diagnostic ridge must be positive")


def stable_seed(*parts: object) -> int:
    """Stable seeds make pair/depth cells independent of scheduling and resume."""
    data = "\x1f".join(str(part) for part in parts).encode()
    return int.from_bytes(sha256(data).digest()[:8], "big") & ((1 << 63) - 1)


def relabel(graph: IndexedGraph, permutation: np.ndarray) -> IndexedGraph:
    """Apply old-index -> new-index, retaining all isolated vertices."""
    values = np.asarray(permutation)
    if (
        values.shape != (graph.order,)
        or not np.array_equal(np.sort(values), np.arange(graph.order))
        or not np.issubdtype(values.dtype, np.integer)
    ):
        raise ValueError("invalid vertex permutation")
    edges = np.sort(values[graph.endpoints], axis=1)
    return IndexedGraph(graph.order, edges)


def make_cohorts(left: IndexedGraph, right: IndexedGraph, *, pair_index: int, config) -> dict:
    """Independent uniform permutation streams; repetitions occur naturally.

    Reliability uses the official seed-2022 main-side selection. The second half
    of brec_nonGNN.npy is not index-aligned and must not be paired with row i.
    """
    if type(pair_index) is not int or pair_index < 0:
        raise ValueError("pair index must be nonnegative")
    chooser = random.Random(2022)
    side = [chooser.randint(0, 1) for _ in range(pair_index + 1)][-1]
    source = (left, right)[side]
    graphs, receipts = {}, {}
    permutation_tables = {}
    for name, graph in (
        ("main_left", left),
        ("main_right", right),
        ("reliability_left", source),
        ("reliability_right", source),
    ):
        stream_seed = stable_seed("brec-permutations-v1", config.seed, pair_index, name)
        rng = np.random.default_rng(stream_seed)
        permutations = [rng.permutation(graph.order) for _ in range(config.relabelings)]
        permutation_tables[name] = permutations
        graphs[name] = [relabel(graph, permutation) for permutation in permutations]
        receipts[name] = {
            "stream_seed": stream_seed,
            "source_digest": root_graph_digest(graph),
            "permutations_sha256": sha256(
                np.asarray(permutations, dtype="<i8").tobytes()
            ).hexdigest(),
            "indexed_graph_digests": [root_graph_digest(item) for item in graphs[name]],
        }
    return {
        "graphs": graphs,
        "receipt": receipts,
        "reliability_source_side": side,
        "permutations": permutation_tables,
    }


def conjugate_generators(generators, permutation: np.ndarray) -> tuple[np.ndarray, ...]:
    """Transport old-index automorphisms along an old-index -> new-index relabeling."""
    inverse = np.argsort(permutation)
    return tuple(
        permutation[np.asarray(generator, dtype=np.int64)[inverse]] for generator in generators
    )


def backbone_label(name: str) -> str:
    return {
        "cospppgnpp": COSPARSE_LABEL,
        "jointilg3": "ILG^r-3-GNN (joint messages)",
    }.get(name, name)


def make_model(config: BrecTrainingConfig) -> UniversalLineAdapter:
    dimension = {
        "general": config.output_dim // 2,
        "connected": config.output_dim - 1,
        "root": config.output_dim,
    }[config.adapter]
    encoder_type = {
        "ppgnpp": PPGNPlusPlusEncoder,
        "g2n2": G2N2Encoder,
        "cospppgnpp": CoSpPPGNPlusPlusEncoder,
        "jointilg3": JointILG3Encoder,
    }[config.backbone]
    encoder = encoder_type(
        config.hidden_dim,
        dimension,
        layers=config.layers,
        normalization=config.normalization,
        checkpoint_layers=config.checkpoint_layers,
        **(
            {
                "pair_chunk_size": config.joint_pair_chunk_size,
                "replacement_chunk_size": config.joint_replacement_chunk_size,
                "activation_name": config.activation_name,
                "activation_frequency": config.activation_frequency,
            }
            if config.backbone == "jointilg3"
            else {}
        ),
    )
    if config.activation_name == "sine" and config.backbone in ("ppgnpp", "g2n2"):
        from ilg_tower.neural.layers import Sine

        def replace_activation(module):
            for name, child in module.named_children():
                if isinstance(child, torch.nn.ReLU):
                    setattr(module, name, Sine(config.activation_frequency))
                else:
                    replace_activation(child)

        replace_activation(encoder)
    if config.execution == "streaming":
        from ilg_tower.neural.streaming_executor import StreamingEncoder

        encoder = StreamingEncoder(
            encoder,
            row_chunk_size=config.streaming_row_chunk_size,
            channel_chunk_size=config.streaming_channel_chunk_size,
        )
    return UniversalLineAdapter(encoder, config.depth, config.adapter).to(
        device=config.device, dtype=getattr(torch, config.dtype)
    )


def training_loss(
    left: Tensor,
    right: Tensor,
    *,
    omit_root_order: bool = False,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Margin-zero negative cosine loss, optionally promoting only embeddings.

    ``dtype`` specifies a minimum computation precision; existing FP64 inputs
    are never downcast. Casting the small graph outputs preserves the objective
    and propagates gradients back to the original parameter/state dtype.
    """
    if omit_root_order:
        left, right = left[:-1], right[:-1]
    if dtype is not None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("loss dtype must be float32 or float64")
        compute_dtype = torch.promote_types(torch.promote_types(left.dtype, right.dtype), dtype)
        left, right = left.to(compute_dtype), right.to(compute_dtype)
    # Finite coordinates alone do not guarantee a finite cosine denominator:
    # a norm product can overflow and silently produce a misleading zero loss.
    # Reject that numerical regime instead of counting it as early convergence.
    with torch.no_grad():
        norm_product = left.square().sum() * right.square().sum()
        if not torch.isfinite(norm_product):
            raise FloatingPointError(
                "cosine norm product overflow; use float64 or a declared normalization variant"
            )
    return torch.nn.functional.cosine_embedding_loss(
        left.unsqueeze(0), right.unsqueeze(0), left.new_tensor([-1]), margin=0.0
    )


class _PlanStore:
    """Checksummed plans with optional bounded, per-cell permutation reuse."""

    def __init__(self, config, limits, cache_dir):
        self.config, self.limits, self.cache_dir = config, limits, Path(cache_dir)
        self.access_seconds = 0.0
        self.calls = 0
        self.disk_hits = 0
        self.estimates = {}
        self.root_generators = {}
        self._resident = {}
        self._relabels = {}
        self._families = {}
        self.resident_cpu_bytes = 0
        self.resident_hits = 0

    def register_relabeling(self, graph, source, permutation):
        # Repeated identical labelled graphs share the first verified view.
        self._relabels.setdefault(root_graph_digest(graph), (source, permutation))

    def _reserve(self, amount):
        if self.resident_cpu_bytes + amount > self.limits.max_cpu_plan_bytes:
            raise GraphResourceError("resident cell plans exceed the CPU plan budget")
        self.resident_cpu_bytes += amount

    def clear(self):
        """Release owned plans before collecting cyclic relabel views.

        Numeric access statistics and estimates remain available for receipts.
        Backends independently retained by callers remain their responsibility.
        """
        self._resident.clear()
        self._families.clear()
        self._relabels.clear()
        self.root_generators.clear()
        self.resident_cpu_bytes = 0

    def register_generators(self, graph, generators):
        self.root_generators[root_graph_digest(graph)] = tuple(generators)

    def load(self, graph, depth):
        if not self.config.reuse_relabel_plans:
            return self._load_fresh(graph, depth)
        key = root_graph_digest(graph), depth
        if key in self._resident:
            self.calls += 1
            self.resident_hits += 1
            return self._resident[key]
        if self.config.backend == "fourier" and depth:
            from ilg_tower.neural.relabel_fourier import FourierRelabelFamily

            source, permutation = self._relabels[key[0]]
            family_key = root_graph_digest(source), depth
            if family_key not in self._families:
                backend = self._load_fresh(source, depth)
                family = FourierRelabelFamily(backend, source)
                self._reserve(backend.cpu_plan_bytes + family.family_cpu_bytes)
                self._families[family_key] = family
            before = perf_counter()
            family = self._families[family_key]
            backend = family.relabel(graph, permutation)
            self._reserve(backend.relabel_cpu_bytes)
            self.access_seconds += perf_counter() - before
            self.calls += 1
        else:
            backend = self._load_fresh(graph, depth)
            self._reserve(backend.cpu_plan_bytes)
        self._resident[key] = backend
        return backend

    def _load_fresh(self, graph, depth):
        start = perf_counter()
        kind = "dense" if self.config.backend == "fourier" and depth == 0 else self.config.backend
        key = f"fourier-{root_graph_digest(graph)}-r{depth}"
        if kind != "fourier":
            key = backend_cache_path(
                self.cache_dir,
                graph,
                depth=depth,
                kind=kind,
                orbital_preparation=self.config.orbital_preparation,
            ).name
        try:
            if kind == "fourier":
                from ilg_tower.neural.fourier_backend import build_fourier_backend

                generators = self.root_generators.get(root_graph_digest(graph))
                if generators is None:
                    raise ValueError(
                        "Fourier execution needs verified generators for this labelled root"
                    )
                backend = build_fourier_backend(
                    graph,
                    generators,
                    depth=depth,
                    limits=self.limits,
                    cache_dir=self.cache_dir,
                    transform_chunk_entries=self.config.fourier_transform_chunk_entries,
                    product_channel_chunk=self.config.fourier_product_channel_chunk,
                )
            else:
                backend = build_line_backend(
                    graph,
                    depth=depth,
                    kind=kind,
                    limits=self.limits,
                    cache_dir=self.cache_dir,
                    orbital_preparation=self.config.orbital_preparation,
                )
            if self.config.backbone == "cospppgnpp":
                backend = prepare_cosparsify_backend(backend)
            elif self.config.backbone == "jointilg3" and self.config.execution == "canonical":
                backend = prepare_joint_backend(
                    backend,
                    pair_chunk_size=self.config.joint_pair_chunk_size,
                    replacement_chunk_size=self.config.joint_replacement_chunk_size,
                )
            self.disk_hits += int(getattr(backend, "cache_hit", False))
            self.estimates[key] = _memory_estimate(self.config, backend)
            return backend
        finally:
            self.access_seconds += perf_counter() - start
            self.calls += 1

    def branches(self, graph):
        top = self.load(graph, self.config.depth)
        root = (
            self.load(graph, 0) if self.config.adapter == "general" and self.config.depth else None
        )
        return top, root


def _cuda_device_index(device):
    """Resolve unindexed CUDA aliases for allocator APIs requiring an index."""
    selected = torch.device(device)
    if selected.type != "cuda":
        raise ValueError("expected a CUDA device")
    return torch.cuda.current_device() if selected.index is None else selected.index


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _memory_estimate(config, backend):
    if config.execution == "streaming":
        from ilg_tower.neural.streaming_executor import streaming_memory_estimate

        return streaming_memory_estimate(
            backend,
            config.hidden_dim,
            config.layers,
            dtype=getattr(torch, config.dtype),
            row_chunk_size=config.streaming_row_chunk_size,
            channel_chunk_size=config.streaming_channel_chunk_size,
        )
    return backend.memory_estimate(
        config.hidden_dim,
        config.layers,
        dtype=getattr(torch, config.dtype),
        checkpoint_layers=config.checkpoint_layers,
    )


def _preflight_pair(store, first, second, parameter_bytes, *, enforce_device_estimate=True):
    device_estimate = 0
    metadata_estimate = 0
    cpu_estimate = 0
    persistent_estimate = 0
    active_estimate = 0
    graph_device_estimates = []
    graph_persistent_estimates = []
    # Root/top inputs coexist within each graph. Pair replay releases one
    # graph's tape before building the other's; otherwise both tapes coexist.
    for graph in (first, second):
        graph_device = graph_persistent = graph_active = 0
        depths = [store.config.depth]
        if store.config.adapter == "general" and store.config.depth:
            depths.append(0)
        for depth in depths:
            backend = store.load(graph, depth)
            estimate = _memory_estimate(store.config, backend)
            metadata = estimate.get("resident_metadata_bytes", 0)
            metadata_estimate += metadata
            if store.config.execution == "streaming":
                graph_persistent += estimate["checkpoint_input_estimate_bytes"]
                graph_active = max(
                    graph_active,
                    estimate["live_layer_reserve_bytes"]
                    + estimate["product_workspace_estimate_bytes"],
                )
            elif store.config.checkpoint_layers:
                graph_persistent += (
                    estimate["checkpoint_input_estimate_bytes"]
                    + estimate["readout_mask_estimate_bytes"]
                )
                graph_active = max(
                    graph_active,
                    estimate["live_layer_reserve_bytes"]
                    + estimate["product_workspace_estimate_bytes"],
                )
            else:
                graph_device += estimate["estimated_device_bytes"] - metadata
            cpu_estimate += backend.cpu_plan_bytes
            del backend
        graph_device_estimates.append(graph_device + graph_persistent + graph_active)
        graph_persistent_estimates.append(graph_persistent)
        device_estimate += graph_device
        persistent_estimate += graph_persistent
        active_estimate = max(active_estimate, graph_active)
    if store.config.pair_gradient_replay:
        device_estimate = max(graph_device_estimates)
        persistent_estimate = max(graph_persistent_estimates)
    else:
        device_estimate += persistent_estimate + active_estimate
    # Fixed backend caches may coexist even when pair gradients are replayed.
    # Reserve every root/top plan independently of the active feature schedule.
    device_estimate += metadata_estimate + 4 * parameter_bytes
    if enforce_device_estimate and device_estimate > store.limits.hard_device_bytes:
        raise GraphResourceError("two-graph training estimate exceeds the hard device budget")
    if cpu_estimate > store.limits.max_cpu_plan_bytes:
        raise GraphResourceError("simultaneously retained pair plans exceed the CPU plan budget")
    return {
        "estimated_device_bytes": device_estimate,
        "retained_cpu_plan_bytes": cpu_estimate,
        "resident_metadata_bytes": metadata_estimate,
        "checkpoint_persistent_bytes": persistent_estimate,
        "checkpoint_active_peak_bytes": active_estimate,
        "pair_gradient_replay": store.config.pair_gradient_replay,
    }


def _forward(model, store, graph):
    top, root = store.branches(graph)
    return model(graph, top, root)


def train_cell(
    left: IndexedGraph,
    right: IndexedGraph,
    *,
    pair_index: int,
    config: BrecTrainingConfig,
    cache_dir: str | Path,
    limits: MatrixBackendLimits | None = None,
    checkpoint_path: str | Path | None = None,
    root_generators: tuple | None = None,
    progress_path: str | Path | None = None,
    resume_progress: bool = False,
    progress_binding: dict | None = None,
    progress_callback=None,
) -> dict:
    """Fresh model, main-cohort fitting, independent same-graph reliability.

    Exceptions become explicit failed/resource-limited cell records. The caller
    must retain these cells in the planned denominator, rather than dropping them.
    """
    limits = limits or MatrixBackendLimits()
    start = perf_counter()
    store = _PlanStore(config, limits, cache_dir)
    record = {
        "schema": "ilg-tower-brec-matrix-training-v1",
        "loss_compute_dtype": "float64"
        if "float64" in (config.dtype, config.loss_dtype)
        else "float32",
        "pair_index": pair_index,
        "config": asdict(config),
        "backbone_label": backbone_label(config.backbone),
        "limits": asdict(limits),
        "status": "running",
        "root_digests": [root_graph_digest(left), root_graph_digest(right)],
        "root_orders": [left.order, right.order],
        "source_commit": BREC_COMMIT,
        "raw_rpc": None,
        "ridge_diagnostic": None,
        "cuda_peak_allocated_bytes": None,
        "cuda_peak_reserved_bytes": None,
        "canonical_schedule": (
            config.relabelings == 32
            and config.output_dim == 16
            and config.epochs == 20
            and config.batch_graphs == 32
            and config.learning_rate == 1e-4
            and config.weight_decay == 1e-4
            and config.early_stop_loss == 0.2
        ),
        "protocol_note": (
            "fresh independent relabelings and per-cell initialization; "
            "not bitwise official reproduction"
        ),
    }
    using_cuda = torch.device(config.device).type == "cuda"
    old_memory_fraction = None
    cuda_allocator_device = None
    cuda_stats_ready = False
    cuda_cap_set = False
    try:
        if using_cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no CUDA measurements were produced")
        if using_cuda:
            cuda_allocator_device = _cuda_device_index(config.device)
            getter = getattr(torch.cuda, "get_per_process_memory_fraction", None)
            if getter is not None:
                old_memory_fraction = getter(cuda_allocator_device)
            total_memory = torch.cuda.get_device_properties(config.device).total_memory
            memory_fraction = min(
                1.0,
                old_memory_fraction if old_memory_fraction is not None else 1.0,
                limits.hard_device_bytes / total_memory,
            )
            torch.cuda.set_per_process_memory_fraction(memory_fraction, cuda_allocator_device)
            cuda_cap_set = True
            record["cuda_allocator_memory_fraction"] = memory_fraction
            record["cuda_allocator_cap_bytes"] = int(memory_fraction * total_memory)
            record["cuda_total_device_bytes"] = total_memory
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(config.device)
            cuda_stats_ready = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            record["cuda_device_name"] = torch.cuda.get_device_name(config.device)
        # Pair seed excludes line depth/backbone for controlled matched initialization.
        model_seed = stable_seed("brec-model-v1", config.seed, pair_index)
        torch.manual_seed(model_seed)
        if using_cuda:
            torch.cuda.manual_seed_all(model_seed)
        model = make_model(config)
        record["model_seed"] = model_seed
        record["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        cohorts = make_cohorts(left, right, pair_index=pair_index, config=config)
        record["cohorts"] = cohorts["receipt"]
        record["reliability_source_side"] = cohorts["reliability_source_side"]
        graphs = cohorts["graphs"]
        if config.reuse_relabel_plans:
            for name, collection in graphs.items():
                side = (
                    cohorts["reliability_source_side"]
                    if name.startswith("reliability")
                    else int(name == "main_right")
                )
                for graph, permutation in zip(
                    collection, cohorts["permutations"][name], strict=True
                ):
                    store.register_relabeling(graph, (left, right)[side], permutation)
        if config.backend == "fourier":
            if root_generators is None:
                from ilg_tower.neural.fourier_backend import cfi_root_generators

                root_generators = tuple(
                    cfi_root_generators(pair_index, side, graph)
                    for side, graph in zip(("left", "right"), (left, right), strict=True)
                )
            if len(root_generators) != 2:
                raise ValueError("Fourier execution needs generators for both roots")
            record["fourier_root_generator_sha256"] = [
                sha256(np.asarray(generators, dtype="<i8").tobytes()).hexdigest()
                for generators in root_generators
            ]
            if config.reuse_relabel_plans:
                for graph, generators in zip((left, right), root_generators, strict=True):
                    store.register_generators(graph, generators)
            for name, collection in graphs.items():
                side = (
                    cohorts["reliability_source_side"]
                    if name.startswith("reliability")
                    else int(name == "main_right")
                )
                for graph, permutation in zip(
                    collection, cohorts["permutations"][name], strict=True
                ):
                    if not config.reuse_relabel_plans:
                        store.register_generators(
                            graph, conjugate_generators(root_generators[side], permutation)
                        )
            record["fourier_generator_source"] = (
                "verified CFI cycle-flip manifest or explicit graph-verified generators"
            )
            record["fourier_root_branch_backend"] = "dense"
            record["fourier_relabeling_mode"] = (
                "transported_permutation_gauges"
                if config.reuse_relabel_plans
                else "independent_labelled_plans"
            )
        preflight_start = perf_counter()
        estimates = []
        for cohort in ("main", "reliability"):
            for first, second in zip(
                graphs[f"{cohort}_left"], graphs[f"{cohort}_right"], strict=True
            ):
                estimates.append(
                    _preflight_pair(
                        store,
                        first,
                        second,
                        parameter_bytes,
                        enforce_device_estimate=not (
                            config.allow_estimate_over_budget and cuda_cap_set
                        ),
                    )
                )
        record["preprocessing_seconds"] = perf_counter() - preflight_start
        record["preflight_max_device_bytes"] = max(
            item["estimated_device_bytes"] for item in estimates
        )
        record["preflight_max_cpu_plan_bytes"] = max(
            item["retained_cpu_plan_bytes"] for item in estimates
        )
        record["within_preferred_device_budget"] = (
            record["preflight_max_device_bytes"] <= limits.preferred_device_bytes
        )
        record["gpu_estimate_override_applied"] = (
            record["preflight_max_device_bytes"] > limits.hard_device_bytes
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
            amsgrad=False,
            foreach=False,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=10,
            threshold=1e-4,
            threshold_mode="rel",
            cooldown=0,
            min_lr=0,
            eps=1e-8,
        )
        omit_order = config.adapter == "connected" and left.order == right.order
        record["cosine_omits_equal_protected_order"] = omit_order
        epoch_losses = []
        step_count = 0
        epoch, next_offset, partial_epoch_loss = 0, 0, 0.0
        training_complete = False
        binding = {
            "config": asdict(config),
            "limits": asdict(limits),
            "pair_index": pair_index,
            "root_digests": record["root_digests"],
            "torch_version": str(torch.__version__),
            "context": progress_binding or {},
        }
        if resume_progress:
            if progress_path is None:
                raise ValueError("resuming training requires a progress checkpoint path")
            from experiments.neural.training_checkpoint import load_training_progress

            saved = load_training_progress(
                progress_path,
                binding=binding,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            epoch, next_offset = saved["epoch"], saved["next_offset"]
            partial_epoch_loss = saved["epoch_loss"]
            epoch_losses, step_count = saved["epoch_losses"], saved["step_count"]
            training_complete = saved["training_complete"]
            record["resumed_optimizer_steps"] = step_count

        def save_progress():
            if progress_path is not None:
                from experiments.neural.training_checkpoint import save_training_progress

                save_training_progress(
                    progress_path,
                    binding=binding,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    next_offset=next_offset,
                    epoch_loss=partial_epoch_loss,
                    epoch_losses=epoch_losses,
                    step_count=step_count,
                    training_complete=training_complete,
                )
            if progress_callback is not None:
                progress_callback(
                    {
                        "epoch": epoch,
                        "next_offset": next_offset,
                        "optimizer_steps": step_count,
                        "training_complete": training_complete,
                    }
                )

        model.train()
        _sync(config.device)
        training_start = perf_counter()
        while epoch < config.epochs and not training_complete:
            epoch_loss = partial_epoch_loss
            for offset in range(next_offset, config.relabelings, config.batch_graphs // 2):
                count = min(config.batch_graphs // 2, config.relabelings - offset)
                optimizer.zero_grad(set_to_none=False)
                for index in range(offset, offset + count):
                    if config.pair_gradient_replay:
                        replay = PairGradientReplay(
                            lambda index=index: _forward(model, store, graphs["main_left"][index]),
                            lambda index=index: _forward(model, store, graphs["main_right"][index]),
                        )
                        first, second = replay.forward()
                    else:
                        first = _forward(model, store, graphs["main_left"][index])
                        second = _forward(model, store, graphs["main_right"][index])
                    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
                        raise FloatingPointError("nonfinite training embedding")
                    loss = training_loss(
                        first,
                        second,
                        omit_root_order=omit_order,
                        dtype=getattr(torch, config.loss_dtype),
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite training loss")
                    if config.pair_gradient_replay:
                        replay.backward(loss / count)
                    else:
                        (loss / count).backward()
                    epoch_loss += float(loss.detach().item())
                    del first, second, loss
                if any(
                    p.grad is not None and not torch.isfinite(p.grad).all()
                    for p in model.parameters()
                ):
                    raise FloatingPointError("nonfinite training gradient")
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError("nonfinite trained parameter")
                step_count += 1
                if (
                    using_cuda
                    and torch.cuda.memory_allocated(config.device) > limits.hard_device_bytes
                ):
                    raise GraphResourceError("observed CUDA allocation exceeds the hard budget")
                next_offset = offset + count
                partial_epoch_loss = epoch_loss
                save_progress()
            epoch_losses.append(epoch_loss / config.relabelings)
            early_stop = epoch_losses[-1] < config.early_stop_loss
            if not early_stop:
                scheduler.step(epoch_losses[-1])
            epoch += 1
            next_offset, partial_epoch_loss = 0, 0.0
            training_complete = early_stop or epoch == config.epochs
            save_progress()
        _sync(config.device)
        record["training_seconds"] = perf_counter() - training_start
        record["training_time_scope"] = "current invocation; excludes work before resume"
        record["epoch_losses"] = epoch_losses
        record["epochs_completed"] = len(epoch_losses)
        record["optimizer_steps"] = step_count
        model.eval()
        inference_start = perf_counter()
        predictions = {}
        with torch.no_grad():
            for name, collection in graphs.items():
                predictions[name] = torch.stack(
                    [_forward(model, store, g).cpu() for g in collection]
                )
        _sync(config.device)
        record["inference_seconds"] = perf_counter() - inference_start
        statistics_start = perf_counter()
        record.update(evaluate_rpc(**predictions, ridge=config.diagnostic_ridge))
        record["embeddings"] = {name: values.tolist() for name, values in predictions.items()}
        record["statistics_seconds"] = perf_counter() - statistics_start
        if checkpoint_path is not None:
            saving_start = perf_counter()
            destination = Path(checkpoint_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "schema": "ilg-tower-brec-trained-state-v1",
                "state_dict": {
                    name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                },
                "config": asdict(config),
                "model_seed": model_seed,
                "root_digests": record["root_digests"],
                "pair_index": pair_index,
                "source_manifest": source_manifest(
                    [
                        Path(__file__),
                        "src/ilg_tower/neural/backbones.py",
                        "src/ilg_tower/neural/universal_adapter.py",
                        "src/ilg_tower/neural/gradient_replay.py",
                    ]
                    + (
                        ["src/ilg_tower/neural/cosparsify.py"]
                        if config.backbone == "cospppgnpp"
                        else []
                    )
                    + (
                        ["src/ilg_tower/neural/joint_ilg3.py", "src/ilg_tower/neural/layers.py"]
                        if config.backbone == "jointilg3"
                        else []
                    )
                    + (
                        ["src/ilg_tower/neural/layers.py"]
                        if config.activation_name == "sine" and config.backbone != "jointilg3"
                        else []
                    )
                    + (
                        [
                            "src/ilg_tower/neural/streaming_executor.py",
                            "src/ilg_tower/neural/streaming_extra_layers.py",
                            "src/ilg_tower/neural/streaming_ops.py",
                        ]
                        if config.execution == "streaming"
                        else []
                    ),
                    root=Path(__file__).resolve().parents[2],
                ),
            }
            if progress_binding is not None and "source_manifest" in progress_binding:
                checkpoint["source_manifest"] = progress_binding["source_manifest"]
            with NamedTemporaryFile(dir=destination.parent, suffix=".pt", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                torch.save(checkpoint, temporary)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            record["model_checkpoint"] = {
                "filename": destination.name,
                "sha256": file_sha256(destination),
                "load_contract": "torch.load(path, map_location='cpu', weights_only=True)",
            }
            record["checkpoint_seconds"] = perf_counter() - saving_start
        record["status"] = "completed"
    except (GraphResourceError, MemoryError, torch.cuda.OutOfMemoryError) as error:
        record.update(status="resource_limited", error_type=type(error).__name__, error=str(error))
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
    finally:
        if cuda_stats_ready:
            record["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(config.device)
            record["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(config.device)
            if (
                max(record["cuda_peak_allocated_bytes"], record["cuda_peak_reserved_bytes"])
                > limits.hard_device_bytes
            ):
                record.update(
                    status="resource_limited",
                    error_type="GraphResourceError",
                    error="observed CUDA allocation/reservation exceeded the hard budget",
                )
        if cuda_cap_set and old_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(old_memory_fraction, cuda_allocator_device)
        record["backend_access_seconds"] = store.access_seconds
        record["backend_accesses"] = store.calls
        record["backend_disk_hits"] = store.disk_hits
        record["backend_resident_hits"] = store.resident_hits
        record["resident_cpu_plan_bytes"] = store.resident_cpu_bytes
        record["backend_plans"] = store.estimates
        record["elapsed_seconds"] = perf_counter() - start
        record["torch_version"] = torch.__version__
        record["cuda_runtime_version"] = torch.version.cuda
        record["floating_point_note"] = (
            "TF32 disabled; orbital scatter may change rounding with labels"
        )
        # A view's provider points back to that view. Dropping the store's
        # strong references first lets collection release its shared CPU/GPU
        # plans before the next cell begins.
        store.clear()
        gc.collect()
    return record


def summarize(records: list[dict], *, planned_cells: int) -> dict:
    completed = [item for item in records if item["status"] == "completed"]
    return {
        "planned_cells": planned_cells,
        "recorded_cells": len(records),
        "completed_cells": len(completed),
        "resource_limited_cells": sum(item["status"] == "resource_limited" for item in records),
        "failed_cells": sum(item["status"] == "failed" for item in records),
        "raw_rpc_passed": sum(item["raw_rpc"]["passed"] for item in completed),
        "raw_rpc_reliability_failures": sum(not item["raw_rpc"]["reliable"] for item in completed),
        "ridge_diagnostic_passed": sum(item["ridge_diagnostic"]["passed"] for item in completed),
        "ridge_diagnostic_failures": sum(
            item["ridge_diagnostic"].get("status") == "failed" for item in completed
        ),
        "all_planned_cells_completed": len(completed) == planned_cells,
        "reporting_note": (
            "counts cover only the declared cells; ridge counts are not standard RPC scores"
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/neural-matrix-backends"))
    parser.add_argument("--pair-indices", type=int, nargs="+", default=list(range(400)))
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(BREC_SEEDS))
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=["ppgnpp", "g2n2", "cospppgnpp", "jointilg3"],
        default=["ppgnpp", "g2n2"],
    )
    parser.add_argument("--adapter", choices=["general", "connected", "root"], default="general")
    parser.add_argument("--backend", choices=["orbital", "dense", "fourier"], default="orbital")
    parser.add_argument(
        "--orbital-preparation", choices=["root_lifted", "predecessor"], default="root_lifted"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--execution", choices=["canonical", "streaming"], default="canonical")
    parser.add_argument("--activation-name", choices=["relu", "sine"], default="relu")
    parser.add_argument("--activation-frequency", type=float, default=1.0)
    parser.add_argument("--streaming-row-chunk-size", type=int, default=4096)
    parser.add_argument("--streaming-channel-chunk-size", type=int, default=1)
    parser.add_argument(
        "--loss-dtype",
        choices=["float32", "float64"],
        default="float32",
        help="minimum precision for the small-output cosine loss; graph states are unchanged",
    )
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--relabelings", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--normalization", choices=["none", "layernorm"], default="layernorm")
    parser.add_argument("--checkpoint-layers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--pair-gradient-replay",
        action="store_true",
        help="recompute left/right graph forwards to retain one graph's autograd tape at a time",
    )
    parser.add_argument("--preferred-device-gb", type=float, default=40)
    parser.add_argument("--hard-device-gb", type=float, default=80)
    parser.add_argument("--cpu-plan-gb", type=float, default=8)
    parser.add_argument("--max-tower-vertices", type=int, default=250_000)
    parser.add_argument("--max-tower-edges", type=int, default=2_000_000)
    parser.add_argument("--max-orbitals", type=int, default=2_000_000)
    parser.add_argument("--replacement-chunk-size", type=int, default=2048)
    parser.add_argument("--fourier-transform-chunk-entries", type=int, default=65536)
    parser.add_argument("--fourier-product-channel-chunk", type=int, default=4)
    parser.add_argument(
        "--joint-pair-chunk-size",
        type=int,
        default=PAIR_CHUNK_SIZE,
        help="jointilg3 only: target pairs per message tile; larger tiles use more memory",
    )
    parser.add_argument(
        "--joint-replacement-chunk-size",
        type=int,
        default=REPLACEMENT_CHUNK_SIZE,
        help="jointilg3 only: replacement vertices per message tile; all replacements are retained",
    )
    args = parser.parse_args(argv)
    if any(index not in range(400) for index in args.pair_indices):
        parser.error("pair indices must be main BREC rows 0..399")
    if any(value < 0 for value in [*args.depths, *args.seeds]):
        parser.error("depths and seeds must be nonnegative")
    for name in ("pair_indices", "depths", "seeds", "backbones"):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            parser.error(f"duplicate {name} would duplicate planned cells")
    limits = MatrixBackendLimits(
        preferred_device_bytes=int(args.preferred_device_gb * 1e9),
        hard_device_bytes=int(args.hard_device_gb * 1e9),
        max_cpu_plan_bytes=int(args.cpu_plan_gb * 1e9),
        max_tower_vertices=args.max_tower_vertices,
        max_tower_edges=args.max_tower_edges,
        max_orbitals=args.max_orbitals,
        replacement_chunk_size=args.replacement_chunk_size,
    )
    dataset = load_brec_artifact(args.artifact)
    root = Path(__file__).resolve().parents[2]
    provenance = source_manifest(
        [
            Path(__file__),
            Path(__file__).with_name("brec_rpc.py"),
            "src/ilg_tower/neural/backbones.py",
            "src/ilg_tower/neural/matrix_backend.py",
            "src/ilg_tower/neural/universal_adapter.py",
            "src/ilg_tower/neural/gradient_replay.py",
            "src/ilg_tower/graphs.py",
            "src/ilg_tower/neural/line_adapter.py",
            "experiments/brec/common.py",
            "experiments/brec/audit_orbital_depth.py",
            "experiments/brec/audit_streamed_orbital_depth.py",
        ]
        + (["src/ilg_tower/neural/cosparsify.py"] if "cospppgnpp" in args.backbones else [])
        + (
            ["src/ilg_tower/neural/joint_ilg3.py", "src/ilg_tower/neural/layers.py"]
            if "jointilg3" in args.backbones
            else []
        )
        + (
            ["src/ilg_tower/neural/layers.py"]
            if args.activation_name == "sine" and "jointilg3" not in args.backbones
            else []
        )
        + (
            [
                "src/ilg_tower/neural/streaming_executor.py",
                "src/ilg_tower/neural/streaming_extra_layers.py",
                "src/ilg_tower/neural/streaming_ops.py",
            ]
            if args.execution == "streaming"
            else []
        )
        + (
            [
                "src/ilg_tower/neural/fourier_backend.py",
                "experiments/brec/audit_cfi_cycle_wht.py",
                "experiments/brec/audit_cfi_backbones.py",
                "publication/evidence/brec_cfi_backbone_manifest_v2.json",
            ]
            if args.backend == "fourier"
            else []
        ),
        root=root,
    )
    planned = len(args.pair_indices) * len(args.depths) * len(args.seeds) * len(args.backbones)
    records = []
    for backbone in args.backbones:
        for depth in args.depths:
            for seed in args.seeds:
                config = BrecTrainingConfig(
                    backbone=backbone,
                    adapter=args.adapter,
                    depth=depth,
                    seed=seed,
                    hidden_dim=args.hidden_dim,
                    layers=args.layers,
                    device=args.device,
                    dtype=args.dtype,
                    execution=args.execution,
                    activation_name=args.activation_name,
                    activation_frequency=args.activation_frequency,
                    streaming_row_chunk_size=args.streaming_row_chunk_size,
                    streaming_channel_chunk_size=args.streaming_channel_chunk_size,
                    loss_dtype=args.loss_dtype,
                    backend=args.backend,
                    orbital_preparation=args.orbital_preparation,
                    relabelings=args.relabelings,
                    epochs=args.epochs,
                    normalization=args.normalization,
                    checkpoint_layers=args.checkpoint_layers,
                    pair_gradient_replay=args.pair_gradient_replay,
                    fourier_transform_chunk_entries=args.fourier_transform_chunk_entries,
                    fourier_product_channel_chunk=args.fourier_product_channel_chunk,
                    joint_pair_chunk_size=args.joint_pair_chunk_size,
                    joint_replacement_chunk_size=args.joint_replacement_chunk_size,
                )
                for index in args.pair_indices:
                    destination = (
                        args.output_dir
                        / f"{backbone}-{args.adapter}-r{depth}-s{seed}-p{index:03}.json"
                    )
                    if destination.exists() and not args.resume:
                        raise FileExistsError(
                            f"refusing to overwrite an existing cell: {destination}"
                        )
                    root_pair = tuple(to_indexed_graph(graph) for graph in dataset[index])
                    if destination.exists():
                        result = json.loads(destination.read_text())
                        expected = {
                            "config": asdict(config),
                            "limits": asdict(limits),
                            "source_manifest": provenance,
                            "pair_index": index,
                            "dataset_sha256": BREC_ARTIFACT_SHA256,
                            "root_digests": [root_graph_digest(graph) for graph in root_pair],
                            "torch_version": torch.__version__,
                        }
                        if result.get("content_sha256") != content_sha256(result) or any(
                            result.get(key) != value for key, value in expected.items()
                        ):
                            raise ValueError(f"resume fingerprint mismatch: {destination}")
                        saved_model = result.get("model_checkpoint")
                        if saved_model is not None:
                            model_path = destination.with_suffix(".pt")
                            if (
                                not model_path.is_file()
                                or file_sha256(model_path) != saved_model["sha256"]
                            ):
                                raise ValueError(f"resume model checkpoint mismatch: {model_path}")
                    else:
                        result = train_cell(
                            *root_pair,
                            pair_index=index,
                            config=config,
                            cache_dir=args.cache_dir,
                            limits=limits,
                            checkpoint_path=destination.with_suffix(".pt"),
                        )
                        result.update(
                            category=category_for_index(index),
                            subcategory=subcategory_for_index(index),
                            dataset_sha256=BREC_ARTIFACT_SHA256,
                            source_manifest=provenance,
                            runtime=runtime_metadata(),
                        )
                        atomic_write_json(destination, result)
                    records.append(result)
                    aggregate = summarize(records, planned_cells=planned)
                    atomic_write_json(args.output_dir / "summary.json", aggregate)
                    print(
                        json.dumps(
                            {
                                "cell": destination.name,
                                "status": result["status"],
                                "progress_percent": round(100 * len(records) / planned, 1),
                            }
                        ),
                        flush=True,
                    )
    return 0 if all(item["status"] == "completed" for item in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
