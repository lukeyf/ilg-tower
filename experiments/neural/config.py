"""Strict, honest TOML schema for neural ILG tower experiments.

The runnable schema names only constructor arguments implemented by
``CumulativeILG3Model``.  Historical results whose executor has not yet been
ported use a separate, deliberately non-runnable manifest status.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from experiments._provenance import canonical_sha256


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    artifact: str
    sha256: str
    main_pairs: int


@dataclass(frozen=True)
class TowerConfig:
    depths: tuple[int, ...]
    paper_k: int
    cumulative: bool
    adaptive_depth: bool
    max_vertices: int
    max_line_edges: int
    max_tuple_states: int
    max_replacement_messages: int


@dataclass(frozen=True)
class ModelConfig:
    """Arguments that map directly to ``CumulativeILG3Model``."""

    backend: str
    object_dim: int
    hidden_dim: int
    output_dim: int
    refinement_layers: int
    relation_dim: int
    pair_chunk_size: int
    residual: bool
    activation_name: str
    activation_frequency: float


@dataclass(frozen=True)
class NumericsConfig:
    device: str
    model_dtype: str
    loss_dtype: str
    statistic_dtype: str
    autocast: bool


@dataclass(frozen=True)
class TrainingConfig:
    seeds: tuple[int, ...]
    epochs: int
    learning_rate: float
    weight_decay: float
    batch_pairs: int
    num_relabels: int


@dataclass(frozen=True)
class EvaluationConfig:
    protocol: str
    threshold: float
    reliability_gate: bool
    reliability_side_seed: int
    epsilon_matrix: float
    epsilon_compare: float


@dataclass(frozen=True)
class LegacyManifestConfig:
    """Frozen metadata for a result produced outside this repository."""

    verified_score: int
    verified_total: int
    verification_source: str
    source_profile: str
    executor_ported: bool
    historical_backend: str
    historical_readout: str
    optimizer: str
    adam_beta1: float
    adam_beta2: float
    adam_epsilon: float
    adam_amsgrad: bool
    adam_maximize: bool
    adam_foreach: bool
    adam_fused: bool
    zero_grad_set_to_none: bool
    scheduler_enabled: bool
    loss_threshold: float
    covariance_ridge: bool
    relabel_mode: str
    statistic_convention: str
    hotelling_q_multiplier: bool
    seed_aggregation: str
    reliability_policy: str
    pair_seed_derivation: str
    missing_executor_components: tuple[str, ...]


@dataclass(frozen=True)
class NeuralExperimentConfig:
    schema_version: int
    experiment_id: str
    status: str
    dataset: DatasetConfig
    tower: TowerConfig
    model: ModelConfig | None
    numerics: NumericsConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    legacy: LegacyManifestConfig | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def load_neural_config(path: str | Path) -> NeuralExperimentConfig:
    """Parse and fully validate one neural experiment TOML document."""

    config_path = Path(path)
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    required_root = {
        "schema_version",
        "experiment_id",
        "status",
        "dataset",
        "tower",
        "numerics",
        "training",
        "evaluation",
    }
    _keys(raw, required=required_root, optional={"model", "legacy"}, location="root")
    schema_version = _integer(raw, "schema_version", minimum=1)
    if schema_version != 1:
        raise ValueError(f"unsupported neural config schema {schema_version}")
    status = _choice(raw, "status", {"exploratory", "legacy_verified_manifest"})

    dataset_raw = _table(raw, "dataset")
    tower_raw = _table(raw, "tower")
    numerics_raw = _table(raw, "numerics")
    training_raw = _table(raw, "training")
    evaluation_raw = _table(raw, "evaluation")

    _keys(
        dataset_raw,
        required={"name", "artifact", "sha256", "main_pairs"},
        location="dataset",
    )
    dataset = DatasetConfig(
        name=_string(dataset_raw, "name"),
        artifact=_string(dataset_raw, "artifact"),
        sha256=_digest(dataset_raw, "sha256"),
        main_pairs=_integer(dataset_raw, "main_pairs", minimum=1),
    )

    _keys(
        tower_raw,
        required={
            "depths",
            "paper_k",
            "cumulative",
            "adaptive_depth",
            "max_vertices",
            "max_line_edges",
            "max_tuple_states",
            "max_replacement_messages",
        },
        location="tower",
    )
    depths = _integer_tuple(tower_raw, "depths", minimum=0)
    if not depths or tuple(sorted(set(depths))) != depths:
        raise ValueError("tower.depths must be nonempty, sorted, and unique")
    cumulative = _boolean(tower_raw, "cumulative")
    adaptive_depth = _boolean(tower_raw, "adaptive_depth")
    if cumulative and depths != tuple(range(depths[-1] + 1)):
        raise ValueError("a cumulative tower must request the contiguous prefix 0..max(depths)")
    if not cumulative and len(depths) != 1:
        raise ValueError("an exact-depth experiment must request exactly one depth")
    if adaptive_depth and not cumulative:
        raise ValueError("adaptive_depth requires a cumulative tower")
    paper_k = _integer(tower_raw, "paper_k", minimum=3)
    if paper_k != 3:
        raise ValueError("the current neural executor supports exactly paper_k=3")
    tower = TowerConfig(
        depths=depths,
        paper_k=paper_k,
        cumulative=cumulative,
        adaptive_depth=adaptive_depth,
        max_vertices=_integer(tower_raw, "max_vertices", minimum=1),
        max_line_edges=_integer(tower_raw, "max_line_edges", minimum=0),
        max_tuple_states=_integer(tower_raw, "max_tuple_states", minimum=1),
        max_replacement_messages=_integer(tower_raw, "max_replacement_messages", minimum=1),
    )

    model: ModelConfig | None = None
    if "model" in raw:
        model_raw = _table(raw, "model")
        _keys(
            model_raw,
            required={
                "backend",
                "object_dim",
                "hidden_dim",
                "output_dim",
                "refinement_layers",
                "relation_dim",
                "pair_chunk_size",
                "residual",
                "activation_name",
                "activation_frequency",
            },
            location="model",
        )
        model = ModelConfig(
            backend=_choice(model_raw, "backend", {"factored", "bilinear"}),
            object_dim=_integer(model_raw, "object_dim", minimum=1),
            hidden_dim=_integer(model_raw, "hidden_dim", minimum=1),
            output_dim=_integer(model_raw, "output_dim", minimum=1),
            refinement_layers=_integer(model_raw, "refinement_layers", minimum=1),
            relation_dim=_integer(model_raw, "relation_dim", minimum=1),
            pair_chunk_size=_integer(model_raw, "pair_chunk_size", minimum=1),
            residual=_boolean(model_raw, "residual"),
            activation_name=_choice(model_raw, "activation_name", {"relu", "gelu", "sine"}),
            activation_frequency=_number(model_raw, "activation_frequency", minimum=0.0),
        )
        if model.activation_name != "sine" and model.activation_frequency != 1.0:
            raise ValueError("activation_frequency must be 1.0 unless activation_name='sine'")

    _keys(
        numerics_raw,
        required={"device", "model_dtype", "loss_dtype", "statistic_dtype", "autocast"},
        location="numerics",
    )
    numerics = NumericsConfig(
        device=_choice(numerics_raw, "device", {"auto", "cpu", "cuda", "mps"}),
        model_dtype=_choice(numerics_raw, "model_dtype", {"float32", "float64", "bfloat16"}),
        loss_dtype=_choice(numerics_raw, "loss_dtype", {"float32", "float64"}),
        statistic_dtype=_choice(numerics_raw, "statistic_dtype", {"float32", "float64"}),
        autocast=_boolean(numerics_raw, "autocast"),
    )
    if numerics.model_dtype == "float64" and numerics.autocast:
        raise ValueError("autocast is incompatible with a float64 model")

    _keys(
        training_raw,
        required={
            "seeds",
            "epochs",
            "learning_rate",
            "weight_decay",
            "batch_pairs",
            "num_relabels",
        },
        location="training",
    )
    seeds = _integer_tuple(training_raw, "seeds", minimum=0)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("training.seeds must be nonempty and unique")
    training = TrainingConfig(
        seeds=seeds,
        epochs=_integer(training_raw, "epochs", minimum=1),
        learning_rate=_number(training_raw, "learning_rate", exclusive_minimum=0.0),
        weight_decay=_number(training_raw, "weight_decay", minimum=0.0),
        batch_pairs=_integer(training_raw, "batch_pairs", minimum=1),
        num_relabels=_integer(training_raw, "num_relabels", minimum=2),
    )

    _keys(
        evaluation_raw,
        required={
            "protocol",
            "threshold",
            "reliability_gate",
            "reliability_side_seed",
            "epsilon_matrix",
            "epsilon_compare",
        },
        location="evaluation",
    )
    evaluation = EvaluationConfig(
        protocol=_string(evaluation_raw, "protocol"),
        threshold=_number(evaluation_raw, "threshold", exclusive_minimum=0.0),
        reliability_gate=_boolean(evaluation_raw, "reliability_gate"),
        reliability_side_seed=_integer(evaluation_raw, "reliability_side_seed", minimum=0),
        epsilon_matrix=_number(evaluation_raw, "epsilon_matrix", exclusive_minimum=0.0),
        epsilon_compare=_number(evaluation_raw, "epsilon_compare", minimum=0.0),
    )

    legacy = _load_legacy(raw["legacy"]) if "legacy" in raw else None
    if status == "exploratory":
        if model is None:
            raise ValueError("an exploratory config requires a runnable model table")
        if legacy is not None:
            raise ValueError("an exploratory config cannot contain a legacy manifest")
    else:
        if model is not None:
            raise ValueError("a legacy manifest is metadata, not a runnable model config")
        if legacy is None:
            raise ValueError("legacy_verified_manifest requires a legacy table")
        if legacy.executor_ported:
            raise ValueError("use exploratory status once the executor is actually ported")

    return NeuralExperimentConfig(
        schema_version=schema_version,
        experiment_id=_string(raw, "experiment_id"),
        status=status,
        dataset=dataset,
        tower=tower,
        model=model,
        numerics=numerics,
        training=training,
        evaluation=evaluation,
        legacy=legacy,
    )


def _load_legacy(value: Any) -> LegacyManifestConfig:
    if not isinstance(value, dict):
        raise ValueError("legacy must be a TOML table")
    required = {
        "verified_score",
        "verified_total",
        "verification_source",
        "source_profile",
        "executor_ported",
        "historical_backend",
        "historical_readout",
        "optimizer",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
        "adam_amsgrad",
        "adam_maximize",
        "adam_foreach",
        "adam_fused",
        "zero_grad_set_to_none",
        "scheduler_enabled",
        "loss_threshold",
        "covariance_ridge",
        "relabel_mode",
        "statistic_convention",
        "hotelling_q_multiplier",
        "seed_aggregation",
        "reliability_policy",
        "pair_seed_derivation",
        "missing_executor_components",
    }
    _keys(value, required=required, location="legacy")
    score = _integer(value, "verified_score", minimum=0)
    total = _integer(value, "verified_total", minimum=1)
    if score > total:
        raise ValueError("legacy.verified_score cannot exceed verified_total")
    beta1 = _number(value, "adam_beta1", minimum=0.0)
    beta2 = _number(value, "adam_beta2", minimum=0.0)
    if beta1 >= 1.0 or beta2 >= 1.0:
        raise ValueError("legacy Adam beta values must be below 1")
    missing = _string_tuple(value, "missing_executor_components")
    if not missing:
        raise ValueError("legacy.missing_executor_components must be nonempty")
    return LegacyManifestConfig(
        verified_score=score,
        verified_total=total,
        verification_source=_string(value, "verification_source"),
        source_profile=_string(value, "source_profile"),
        executor_ported=_boolean(value, "executor_ported"),
        historical_backend=_string(value, "historical_backend"),
        historical_readout=_string(value, "historical_readout"),
        optimizer=_string(value, "optimizer"),
        adam_beta1=beta1,
        adam_beta2=beta2,
        adam_epsilon=_number(value, "adam_epsilon", exclusive_minimum=0.0),
        adam_amsgrad=_boolean(value, "adam_amsgrad"),
        adam_maximize=_boolean(value, "adam_maximize"),
        adam_foreach=_boolean(value, "adam_foreach"),
        adam_fused=_boolean(value, "adam_fused"),
        zero_grad_set_to_none=_boolean(value, "zero_grad_set_to_none"),
        scheduler_enabled=_boolean(value, "scheduler_enabled"),
        loss_threshold=_number(value, "loss_threshold", minimum=0.0),
        covariance_ridge=_boolean(value, "covariance_ridge"),
        relabel_mode=_string(value, "relabel_mode"),
        statistic_convention=_string(value, "statistic_convention"),
        hotelling_q_multiplier=_boolean(value, "hotelling_q_multiplier"),
        seed_aggregation=_string(value, "seed_aggregation"),
        reliability_policy=_string(value, "reliability_policy"),
        pair_seed_derivation=_string(value, "pair_seed_derivation"),
        missing_executor_components=missing,
    )


def _table(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a TOML table")
    return value


def _keys(
    mapping: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] | None = None,
    location: str,
) -> None:
    optional = set() if optional is None else optional
    extra = set(mapping) - required - optional
    missing = required - set(mapping)
    if extra:
        raise ValueError(f"unknown keys in {location}: {sorted(extra)}")
    if missing:
        raise ValueError(f"missing keys in {location}: {sorted(missing)}")


def _string(mapping: Mapping[str, Any], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _string_tuple(mapping: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = mapping.get(key)
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{key} must be a nonempty-string array")
    return tuple(value)


def _boolean(mapping: Mapping[str, Any], key: str) -> bool:
    value = mapping.get(key)
    if type(value) is not bool:
        raise ValueError(f"{key} must be Boolean")
    return value


def _integer(mapping: Mapping[str, Any], key: str, *, minimum: int) -> int:
    value = mapping.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def _integer_tuple(mapping: Mapping[str, Any], key: str, *, minimum: int) -> tuple[int, ...]:
    value = mapping.get(key)
    if not isinstance(value, list) or any(
        type(item) is not int or item < minimum for item in value
    ):
        raise ValueError(f"{key} must be an integer array with values >= {minimum}")
    return tuple(value)


def _number(
    mapping: Mapping[str, Any],
    key: str,
    *,
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{key} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    if exclusive_minimum is not None and result <= exclusive_minimum:
        raise ValueError(f"{key} must be > {exclusive_minimum}")
    return result


def _choice(mapping: Mapping[str, Any], key: str, choices: set[str]) -> str:
    value = _string(mapping, key)
    if value not in choices:
        raise ValueError(f"{key} must be one of {sorted(choices)}")
    return value


def _digest(mapping: Mapping[str, Any], key: str) -> str:
    value = _string(mapping, key).lower()
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{key} must be a lowercase SHA-256 digest")
    return value
