"""Reusable graph encoders, line graph adapters and exact matrix execution."""

try:
    from .backbones import G2N2Encoder, PPGNPlusPlusEncoder
    from .fourier_backend import FourierPairBackend, build_fourier_backend
    from .joint_ilg3 import JointDenseBackend, JointILG3Encoder, prepare_joint_backend
    from .layers import FactoredJointPairLayer, Sine
    from .matrix_backend import (
        DensePairBackend,
        MatrixBackendLimits,
        OrbitalPairBackend,
        build_line_backend,
    )
    from .relations import relation_codes_from_adjacency, relation_codes_from_endpoints
    from .streaming_executor import StreamingEncoder, StreamingOptions, execute_streaming
    from .universal_adapter import UniversalLineAdapter
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency guard
    if exc.name == "torch" or (exc.name is not None and exc.name.startswith("torch.")):
        raise RuntimeError(
            "PyTorch is required for ilg_tower.neural; install `ilg-tower[neural]`."
        ) from exc
    raise

__all__ = [
    "DensePairBackend",
    "FactoredJointPairLayer",
    "FourierPairBackend",
    "G2N2Encoder",
    "JointDenseBackend",
    "JointILG3Encoder",
    "MatrixBackendLimits",
    "OrbitalPairBackend",
    "PPGNPlusPlusEncoder",
    "Sine",
    "StreamingEncoder",
    "StreamingOptions",
    "UniversalLineAdapter",
    "build_fourier_backend",
    "build_line_backend",
    "execute_streaming",
    "prepare_joint_backend",
    "relation_codes_from_adjacency",
    "relation_codes_from_endpoints",
]
