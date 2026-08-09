"""Optional PyTorch models for efficient ILG-depth refinement."""

try:
    from .data import uncolored_level_inputs
    from .layers import BilinearPairLayer, FactoredJointPairLayer, estimated_dense_bytes
    from .model import CumulativeILG3Model, LevelInput
    from .relations import relation_codes_from_adjacency, relation_codes_from_endpoints
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency guard
    if exc.name == "torch" or (exc.name is not None and exc.name.startswith("torch.")):
        raise RuntimeError(
            "PyTorch is required for ilg_tower.neural; install `ilg-tower[neural]`."
        ) from exc
    raise

__all__ = [
    "BilinearPairLayer",
    "CumulativeILG3Model",
    "FactoredJointPairLayer",
    "LevelInput",
    "estimated_dense_bytes",
    "relation_codes_from_adjacency",
    "relation_codes_from_endpoints",
    "uncolored_level_inputs",
]
