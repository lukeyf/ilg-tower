"""Optional PyTorch models for efficient ILG-depth refinement."""

try:
    from .coherent import (
        CoherentCountLayer,
        coherent_count_tensor,
        coherent_signature_features,
        exact_coherent_signature_features,
    )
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
    "CoherentCountLayer",
    "CumulativeILG3Model",
    "FactoredJointPairLayer",
    "LevelInput",
    "coherent_count_tensor",
    "coherent_signature_features",
    "estimated_dense_bytes",
    "exact_coherent_signature_features",
    "relation_codes_from_adjacency",
    "relation_codes_from_endpoints",
    "uncolored_level_inputs",
]
