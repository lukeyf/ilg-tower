"""Graph encoders and exact execution for universal iterated-line adapters."""

try:
    from .backbones import G2N2Encoder, PPGNPlusPlusEncoder
    from .coherent import (
        CoherentCountLayer,
        coherent_count_tensor,
        coherent_signature_features,
        exact_coherent_signature_features,
    )
    from .cosparsify import CoSpDenseBackend, CoSpPPGNPlusPlusEncoder, prepare_cosparsify_backend
    from .data import uncolored_level_inputs
    from .finite_line_backend import PreparedFiniteRoundBackend, build_finite_line_backend
    from .finite_round_executor import FiniteRoundTrace, execute_finite_round
    from .finite_round_plan import (
        FiniteRoundPlan,
        build_finite_round_plan,
        plan_from_irregular_r3_prefix,
        plan_from_regular_r3_prefix,
    )
    from .fourier_backend import FourierPairBackend, build_fourier_backend
    from .irregular_line_prefix import compile_irregular_r3_prefix
    from .joint_ilg3 import JointDenseBackend, JointILG3Encoder, prepare_joint_backend
    from .layers import BilinearPairLayer, FactoredJointPairLayer, estimated_dense_bytes
    from .matrix_backend import (
        DensePairBackend,
        MatrixBackendLimits,
        OrbitalPairBackend,
        build_line_backend,
    )
    from .model import CumulativeILG3Model, LevelInput
    from .regular_line_prefix import compile_regular_r3_prefix
    from .regular_second_plan import compile_regular_r3_two_rounds
    from .regular_second_tiles import prepare_regular_second_tiles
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
    "StreamingEncoder",
    "StreamingOptions",
    "execute_streaming",
    "PreparedFiniteRoundBackend",
    "build_finite_line_backend",
    "FiniteRoundPlan",
    "FiniteRoundTrace",
    "build_finite_round_plan",
    "execute_finite_round",
    "compile_regular_r3_prefix",
    "plan_from_regular_r3_prefix",
    "plan_from_irregular_r3_prefix",
    "compile_irregular_r3_prefix",
    "compile_regular_r3_two_rounds",
    "prepare_regular_second_tiles",
    "CoSpDenseBackend",
    "CoSpPPGNPlusPlusEncoder",
    "prepare_cosparsify_backend",
    "JointDenseBackend",
    "JointILG3Encoder",
    "prepare_joint_backend",
    "DensePairBackend",
    "G2N2Encoder",
    "FourierPairBackend",
    "build_fourier_backend",
    "MatrixBackendLimits",
    "OrbitalPairBackend",
    "PPGNPlusPlusEncoder",
    "UniversalLineAdapter",
    "build_line_backend",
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
