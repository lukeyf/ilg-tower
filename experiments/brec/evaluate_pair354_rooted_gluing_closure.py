#!/usr/bin/env python3
"""Exact rooted-gluing postprocessor for the frozen pair-354 PHC bank result.

The program accepts only an already completed, terminal-valid 32-candidate
PHC evaluation.  It never evaluates a PHC circuit, opens BREC, or constructs a
line graph.  Default mode is preflight; ``--evaluate`` explicitly computes the
degree-two, degree-three, and degree-four one-point-union closure from the two
physical 32-by-1,061 rooted contribution receipts.

Residues are written in canonical monomial order to one content-addressed raw
receipt.  A cache hit reopens the bank inputs and receipt, recomputes every
weighted modular total, and reconstructs the first explicit width-two witness
if one exists.  Hashes bind bytes and provenance only; they never decide
mathematical equality.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import uuid
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.audit_pair354_phc_witness_bank import audit as audit_bank
from experiments.brec.evaluate_pair354_phc_witness_bank import (
    CONTRIBUTION_SCHEMA as BANK_CONTRIBUTION_SCHEMA,
)
from experiments.brec.evaluate_pair354_phc_witness_bank import (
    SCHEMA as BANK_RESULT_SCHEMA,
)
from experiments.brec.evaluate_pair354_phc_witness_bank import (
    SOURCE_PATHS as BANK_SOURCE_PATHS,
)
from experiments.brec.evaluate_pair354_phc_witness_bank import (
    _bank_certificate,
)
from experiments.brec.evaluate_pair354_phc_witness_bank import (
    _cached_result_valid as bank_cached_result_valid,
)
from experiments.brec.evaluate_pair354_q4_full_aut import (
    _load_orbit_problem,
    validate_burnside_input,
    validate_pinned_production_input,
)
from ilg_tower.rooted_gluing import (
    CANONICAL_CANDIDATES,
    CANONICAL_DEGREES,
    CANONICAL_POINT_ORBITS,
    ONE_MIB,
    RootedGluingError,
    RootedGluingLimits,
    RootedGluingPreflight,
    RootedGraphInput,
    contribution_input_sha256,
    enumeration_record,
    evaluate_rooted_gluing_side,
    first_residue_mismatch,
    monomial_descriptor,
    one_point_union_certificate,
    preflight_rooted_gluing,
    rooted_graph_input_from_record,
    validate_canonical_pair354_plan,
    validate_rooted_graph,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
DEPTH = 4
SCHEMA = "ilg-tower-brec-pair354-rooted-gluing-closure-v1"
RESIDUE_SCHEMA = "ilg-tower-brec-pair354-rooted-gluing-residues-v1"
DEFAULT_BANK_RESULT = Path("results/brec_pair354_phc_witness_bank_eval/evaluate/pair_000354.json")
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_rooted_gluing_closure")
SIDE_ORDER = ("left", "right")
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_full_aut_burnside.py",
    "experiments/brec/audit_pair354_phc_witness_bank.py",
    "experiments/brec/evaluate_pair354_q4_full_aut.py",
    "experiments/brec/evaluate_pair354_phc_witness_bank.py",
    "experiments/brec/evaluate_pair354_rooted_gluing_closure.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_hom_bank.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_pair_round.py",
    "src/ilg_tower/rooted_gluing.py",
)


class Pair354RootedClosureError(RuntimeError):
    """An input, binding, receipt, resource, or terminal invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354RootedClosureError(message)


def _array_sha256(values: np.ndarray) -> str:
    return sha256(np.asarray(values, dtype="<u8").tobytes(order="C")).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True, slots=True)
class ClosureSideInput:
    side: str
    contribution_path: Path
    contribution_file_sha256: str
    contribution_bytes: int
    contribution_shape: tuple[int, int]
    contribution_descriptor: dict[str, Any]
    orbit_weights: np.ndarray
    orbit_weights_sha256: str
    orbit_sizes_sum: int
    orbit_npz_file_sha256: str
    closure_input_sha256: str

    def __post_init__(self) -> None:
        weights = np.asarray(self.orbit_weights, dtype="<u8")
        weights.flags.writeable = False
        object.__setattr__(self, "orbit_weights", weights)
        _require(self.side in SIDE_ORDER, "closure input has an invalid side")
        _require(
            len(self.contribution_shape) == 2
            and all(type(value) is int and value >= 1 for value in self.contribution_shape),
            "closure contribution shape is invalid",
        )
        _require(
            self.contribution_bytes == 8 * int(np.prod(self.contribution_shape))
            and self.contribution_path.is_file()
            and self.contribution_path.stat().st_size == self.contribution_bytes
            and file_sha256(self.contribution_path) == self.contribution_file_sha256,
            "closure contribution receipt is not physically valid",
        )
        _require(
            weights.ndim == 1
            and len(weights) == self.contribution_shape[1]
            and bool(len(weights))
            and int(weights.min()) >= 1
            and self.orbit_sizes_sum == sum(map(int, weights))
            and self.orbit_weights_sha256 == _array_sha256(weights),
            "closure orbit weights are invalid",
        )
        _require(
            all(
                _is_sha256(value)
                for value in (
                    self.contribution_file_sha256,
                    self.orbit_weights_sha256,
                    self.orbit_npz_file_sha256,
                    self.closure_input_sha256,
                    self.contribution_descriptor.get("contribution_sha256"),
                )
            ),
            "closure side digests are invalid",
        )

    def binding(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "contribution_path": str(self.contribution_path.resolve()),
            "contribution_file_sha256": self.contribution_file_sha256,
            "contribution_bytes": self.contribution_bytes,
            "contribution_shape": list(self.contribution_shape),
            "contribution_descriptor_content_sha256": canonical_sha256(
                self.contribution_descriptor
            ),
            "contribution_sha256": self.contribution_descriptor["contribution_sha256"],
            "orbit_weights_sha256": self.orbit_weights_sha256,
            "orbit_count": len(self.orbit_weights),
            "orbit_sizes_sum": self.orbit_sizes_sum,
            "orbit_npz_file_sha256": self.orbit_npz_file_sha256,
            "closure_input_sha256": self.closure_input_sha256,
        }


@dataclass(frozen=True, slots=True)
class ClosureInput:
    result_path: Path
    result_file_sha256: str
    result_content_sha256: str
    bank_source_sha256: str
    bank_config_sha256: str
    bank_sha256: str
    modulus: int
    candidate_identifiers: tuple[str, ...]
    candidate_graph_sha256: tuple[str, ...]
    candidate_decomposition_sha256: tuple[str, ...]
    rooted_graphs: tuple[RootedGraphInput, ...]
    root_gluing_semantics: dict[str, Any]
    root_gluing_semantics_sha256: str
    enumeration: dict[str, Any]
    sides: tuple[ClosureSideInput, ClosureSideInput]

    def __post_init__(self) -> None:
        _require(
            self.result_path.is_file() and file_sha256(self.result_path) == self.result_file_sha256,
            "bank result binding is not physically valid",
        )
        _require(
            all(
                _is_sha256(value)
                for value in (
                    self.result_file_sha256,
                    self.result_content_sha256,
                    self.bank_source_sha256,
                    self.bank_config_sha256,
                    self.bank_sha256,
                    self.root_gluing_semantics_sha256,
                    *self.candidate_graph_sha256,
                    *self.candidate_decomposition_sha256,
                )
            ),
            "closure input digests are invalid",
        )
        _require(
            len(self.candidate_identifiers)
            == len(self.candidate_graph_sha256)
            == len(self.candidate_decomposition_sha256)
            == len(self.rooted_graphs),
            "closure candidate bindings have different lengths",
        )
        _require(
            tuple(graph.identifier for graph in self.rooted_graphs) == self.candidate_identifiers
            and tuple(graph.graph_sha256 for graph in self.rooted_graphs)
            == self.candidate_graph_sha256,
            "explicit rooted graphs disagree with the bank candidate order",
        )
        for graph in self.rooted_graphs:
            validate_rooted_graph(graph)
        _require(
            self.enumeration == enumeration_record(self.candidate_identifiers, CANONICAL_DEGREES),
            "closure enumeration is not canonical",
        )
        _require(
            canonical_sha256(self.root_gluing_semantics) == self.root_gluing_semantics_sha256,
            "root-gluing semantics digest changed",
        )
        _require(
            tuple(side.side for side in self.sides) == SIDE_ORDER
            and all(
                side.contribution_shape
                == (len(self.candidate_identifiers), len(side.orbit_weights))
                and side.contribution_descriptor.get("modulus") == self.modulus
                for side in self.sides
            ),
            "closure sides disagree with the candidate or modulus binding",
        )

    def side(self, name: str) -> ClosureSideInput:
        for side in self.sides:
            if side.side == name:
                return side
        raise KeyError(name)

    def binding(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "bank_result": {
                "path": str(self.result_path.resolve()),
                "file_sha256": self.result_file_sha256,
                "content_sha256": self.result_content_sha256,
                "source_sha256": self.bank_source_sha256,
                "config_sha256": self.bank_config_sha256,
                "bank_sha256": self.bank_sha256,
            },
            "modulus": self.modulus,
            "candidate_identifiers": list(self.candidate_identifiers),
            "candidate_graph_sha256": list(self.candidate_graph_sha256),
            "candidate_decomposition_sha256": list(self.candidate_decomposition_sha256),
            "root_gluing_semantics": self.root_gluing_semantics,
            "root_gluing_semantics_sha256": self.root_gluing_semantics_sha256,
            "enumeration": self.enumeration,
            "sides": {side.side: side.binding() for side in self.sides},
        }
        record["input_sha256"] = canonical_sha256(record)
        return record


def _contribution_path(receipt: dict[str, Any], descriptor: dict[str, Any]) -> Path:
    path = Path(receipt["path"])
    _require(
        set(receipt) == {"path", "file_sha256", "bytes"},
        "bank contribution receipt fields changed",
    )
    _require(
        path.is_file()
        and path.name == f"{receipt['file_sha256']}{path.suffix}"
        and path.stat().st_size == receipt["bytes"] == descriptor["bytes"]
        and file_sha256(path) == receipt["file_sha256"] == descriptor["file_sha256"],
        "bank contribution receipt failed physical validation",
    )
    return path


def _load_existing_bank_result(path: Path) -> ClosureInput:
    """Revalidate and bind one completed frozen bank result."""

    resolved = path.resolve()
    _require(resolved.is_file(), "the completed PHC bank result does not exist")
    document = json.loads(resolved.read_text(encoding="utf-8"))
    _require(document.get("schema") == BANK_RESULT_SCHEMA, "input is not a PHC bank result")
    _require(document.get("status") == "ok", "PHC bank result is not complete")
    _require(
        document.get("content_sha256") == content_sha256(document),
        "PHC bank result content digest is invalid",
    )
    settings = document.get("settings")
    _require(
        isinstance(settings, dict)
        and settings.get("mode") == "evaluate"
        and settings.get("pair_index") == PAIR_INDEX
        and settings.get("depth") == DEPTH
        and settings.get("candidate_count") == CANONICAL_CANDIDATES,
        "closure requires an evaluated canonical 32-candidate pair-354 bank",
    )
    requests = document.get("requests")
    _require(
        isinstance(requests, dict) and set(requests) == set(SIDE_ORDER),
        "bank requests are missing",
    )
    left_request = requests["left"]
    right_request = requests["right"]
    bank_artifact_path = Path(left_request["bank_artifact_path"])
    _require(
        Path(right_request["bank_artifact_path"]).resolve() == bank_artifact_path.resolve(),
        "bank sides bind different structural artifacts",
    )
    bank, bank_certificate = _bank_certificate(
        bank_artifact_path,
        CANONICAL_CANDIDATES,
    )
    burnside = validate_burnside_input(
        Path(left_request["burnside_top_path"]),
        left_npz=Path(left_request["left_npz_path"]),
        right_npz=Path(left_request["right_npz_path"]),
        validate_npz_payloads=False,
    )
    validate_pinned_production_input(burnside)
    bank_source = source_manifest(BANK_SOURCE_PATHS, root=REPO_ROOT)
    _require(
        bank_cached_result_valid(
            document,
            settings=settings,
            bindings=document["bindings"],
            config_sha256=document["config_sha256"],
            source=bank_source,
            bank=bank,
            bank_certificate=bank_certificate,
            bank_artifact_path=bank_artifact_path,
            burnside=burnside,
        ),
        "completed PHC bank result failed terminal revalidation",
    )
    identifiers = tuple(candidate.identifier for candidate in bank.candidates)
    _require(len(identifiers) == CANONICAL_CANDIDATES, "bank candidate count changed")
    audit = audit_bank()
    records = audit["bank"]["candidate_records"]
    _require(
        isinstance(records, list)
        and [record["candidate"]["identifier"] for record in records] == list(identifiers),
        "live rooted candidate records disagree with the evaluated bank",
    )
    rooted_graphs = tuple(rooted_graph_input_from_record(record) for record in records)

    side_inputs: list[ClosureSideInput] = []
    for side_name in SIDE_ORDER:
        side_document = document["sides"][side_name]
        descriptor = side_document["result"]["contribution_artifact"]
        receipt = document["contribution_receipts"][side_name]
        _require(
            descriptor.get("schema") == BANK_CONTRIBUTION_SCHEMA,
            "bank contribution schema changed",
        )
        contribution_path = _contribution_path(receipt, descriptor)
        shape = tuple(map(int, descriptor["shape"]))
        _require(
            shape == (CANONICAL_CANDIDATES, CANONICAL_POINT_ORBITS)
            and descriptor.get("dtype") == "<u8"
            and descriptor.get("modulus") == settings["modulus"],
            "bank contribution matrix is not canonical 32-by-1,061 uint64",
        )
        root, point_orbits = _load_orbit_problem(burnside.side(side_name))
        weights = np.asarray(point_orbits.sizes, dtype="<u8")
        del root, point_orbits
        _require(
            len(weights) == CANONICAL_POINT_ORBITS and sum(map(int, weights)) == 400_110,
            "full-automorphism orbit weights do not cover L4",
        )
        contributions = np.memmap(
            contribution_path,
            dtype="<u8",
            mode="r",
            shape=shape,
        )
        closure_input_digest = contribution_input_sha256(
            identifiers,
            weights,
            contributions,
            int(settings["modulus"]),
        )
        del contributions
        side_inputs.append(
            ClosureSideInput(
                side=side_name,
                contribution_path=contribution_path,
                contribution_file_sha256=str(receipt["file_sha256"]),
                contribution_bytes=int(receipt["bytes"]),
                contribution_shape=shape,
                contribution_descriptor=dict(descriptor),
                orbit_weights=weights,
                orbit_weights_sha256=_array_sha256(weights),
                orbit_sizes_sum=sum(map(int, weights)),
                orbit_npz_file_sha256=str(burnside.side(side_name).descriptor["file_sha256"]),
                closure_input_sha256=closure_input_digest,
            )
        )
    enumeration = enumeration_record(identifiers, CANONICAL_DEGREES)
    return ClosureInput(
        result_path=resolved,
        result_file_sha256=file_sha256(resolved),
        result_content_sha256=str(document["content_sha256"]),
        bank_source_sha256=str(document["source_sha256"]),
        bank_config_sha256=str(document["config_sha256"]),
        bank_sha256=bank.bank_sha256,
        modulus=int(settings["modulus"]),
        candidate_identifiers=identifiers,
        candidate_graph_sha256=tuple(candidate.graph_sha256 for candidate in bank.candidates),
        candidate_decomposition_sha256=tuple(
            candidate.decomposition_sha256 for candidate in bank.candidates
        ),
        rooted_graphs=rooted_graphs,
        root_gluing_semantics=dict(bank_certificate["root_gluing_semantics"]),
        root_gluing_semantics_sha256=str(bank_certificate["root_gluing_semantics_sha256"]),
        enumeration=enumeration,
        sides=tuple(side_inputs),  # type: ignore[arg-type]
    )


def _limits(settings: dict[str, Any]) -> RootedGluingLimits:
    return RootedGluingLimits(
        max_candidates=CANONICAL_CANDIDATES,
        max_point_orbits=CANONICAL_POINT_ORBITS,
        max_monomials=int(settings["max_monomials"]),
        max_monomial_orbit_updates=int(settings["max_monomial_orbit_updates"]),
        max_modular_multiplications=int(settings["max_modular_multiplications"]),
        max_working_tile_bytes=int(settings["max_working_tile_bytes"]),
        max_active_side_payload_bytes=int(settings["max_active_side_payload_bytes"]),
        max_pair_output_bytes=int(settings["max_pair_output_bytes"]),
    )


def _preflight(problem: ClosureInput, settings: dict[str, Any]) -> RootedGluingPreflight:
    _require(
        problem.enumeration == enumeration_record(problem.candidate_identifiers, CANONICAL_DEGREES),
        "rooted-gluing enumeration binding changed",
    )
    plans = tuple(
        preflight_rooted_gluing(
            problem.candidate_identifiers,
            problem.side(side).orbit_weights,
            modulus=problem.modulus,
            degrees=CANONICAL_DEGREES,
            tile_size=int(settings["tile_size"]),
            limits=_limits(settings),
        )
        for side in SIDE_ORDER
    )
    _require(plans[0].to_dict() == plans[1].to_dict(), "side preflights disagree")
    validate_canonical_pair354_plan(plans[0])
    return plans[0]


def _open_contributions(
    problem: ClosureInput,
    side: ClosureSideInput,
) -> np.memmap:
    _require(
        side.contribution_path.is_file()
        and side.contribution_path.stat().st_size == side.contribution_bytes
        and file_sha256(side.contribution_path) == side.contribution_file_sha256,
        f"{side.side} rooted contribution input changed",
    )
    _require(
        side.contribution_descriptor.get("modulus") == problem.modulus
        and side.orbit_weights_sha256 == _array_sha256(side.orbit_weights)
        and side.orbit_sizes_sum == sum(map(int, side.orbit_weights)),
        f"{side.side} rooted contribution metadata changed",
    )
    values = np.memmap(
        side.contribution_path,
        dtype="<u8",
        mode="r",
        shape=side.contribution_shape,
    )
    _require(
        not values.size or int(values.max()) < side.contribution_descriptor["modulus"],
        f"{side.side} rooted contribution input is not reduced",
    )
    _require(
        contribution_input_sha256(
            problem.candidate_identifiers,
            side.orbit_weights,
            values,
            problem.modulus,
        )
        == side.closure_input_sha256,
        f"{side.side} rooted contribution semantic binding changed",
    )
    return values


def _evaluate_pair(
    problem: ClosureInput,
    plan: RootedGluingPreflight,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    residues = np.memmap(
        output_path,
        dtype="<u8",
        mode="w+",
        shape=(len(SIDE_ORDER), plan.monomials),
    )
    for side_index, side_name in enumerate(SIDE_ORDER):
        side = problem.side(side_name)
        contributions = _open_contributions(problem, side)
        evaluate_rooted_gluing_side(
            contributions,
            side.orbit_weights,
            plan,
            output=residues[side_index],
        )
        del contributions
        residues.flush()
    del residues
    _require(
        output_path.stat().st_size == plan.pair_output_bytes,
        "rooted closure receipt has the wrong physical size",
    )


def _promote_file(source: Path, directory: Path) -> dict[str, Any]:
    digest = file_sha256(source)
    destination = directory / f"{digest}{source.suffix}"
    directory.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        _require(file_sha256(destination) == digest, "existing residue receipt changed")
    else:
        temporary = directory / f".{digest}.{uuid.uuid4().hex}.tmp"
        shutil.copyfile(source, temporary)
        _require(file_sha256(temporary) == digest, "residue receipt copy changed")
        temporary.replace(destination)
    return {
        "path": str(destination.resolve()),
        "file_sha256": digest,
        "bytes": destination.stat().st_size,
    }


def _residue_descriptor(
    receipt: dict[str, Any],
    problem: ClosureInput,
    plan: RootedGluingPreflight,
    *,
    source_sha256: str,
    config_sha256: str,
    input_sha256: str,
) -> dict[str, Any]:
    return {
        "schema": RESIDUE_SCHEMA,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "input_sha256": input_sha256,
        "bank_sha256": problem.bank_sha256,
        "modulus": problem.modulus,
        "enumeration_sha256": plan.enumeration_sha256,
        "side_order": list(SIDE_ORDER),
        "representation": ("side-major exact modular hom counts in canonical rooted-gluing order"),
        "dtype": "<u8",
        "shape": [len(SIDE_ORDER), plan.monomials],
        "bytes": receipt["bytes"],
        "file_sha256": receipt["file_sha256"],
        "content_sha256": receipt["file_sha256"],
    }


def _first_witness(
    problem: ClosureInput,
    residues: np.ndarray,
    plan: RootedGluingPreflight,
) -> dict[str, Any]:
    first, mismatch_count = first_residue_mismatch(
        residues[0],
        residues[1],
        tile_size=plan.tile_size,
    )
    witness = None
    if first is not None:
        descriptor = monomial_descriptor(
            problem.candidate_identifiers,
            first,
            CANONICAL_DEGREES,
        )
        selected = tuple(problem.rooted_graphs[index] for index in descriptor["candidate_indices"])
        certificate = one_point_union_certificate(selected, descriptor)
        witness = {
            "priority": first,
            "left_residue": int(residues[0, first]),
            "right_residue": int(residues[1, first]),
            "monomial": descriptor,
            "explicit_one_point_union": certificate,
        }
    return {
        "modulus": problem.modulus,
        "mismatch_count": mismatch_count,
        "separated": first is not None,
        "first_positive_witness": witness,
        "claim": (
            "exact-positive-width-two-hom-witness"
            if first is not None
            else "no-positive-witness-in-degree-two-through-four-closure-at-prime"
        ),
        "positive_semantics": (
            "one unequal residue proves unequal integer hom counts for the explicit "
            "one-point-union graph"
        ),
        "equal_semantics": "equal residues are inconclusive",
        "hashes_decide_equality": False,
    }


def _validate_residue_receipt(
    receipt: object,
    descriptor: object,
    problem: ClosureInput,
    plan: RootedGluingPreflight,
    *,
    source_sha256: str,
    config_sha256: str,
    input_sha256: str,
    recompute: bool,
) -> tuple[bool, np.memmap | None]:
    try:
        if (
            not isinstance(receipt, dict)
            or set(receipt) != {"path", "file_sha256", "bytes"}
            or not isinstance(descriptor, dict)
            or set(descriptor)
            != {
                "schema",
                "source_sha256",
                "config_sha256",
                "input_sha256",
                "bank_sha256",
                "modulus",
                "enumeration_sha256",
                "side_order",
                "representation",
                "dtype",
                "shape",
                "bytes",
                "file_sha256",
                "content_sha256",
            }
        ):
            return False, None
        path = Path(receipt["path"])
        if (
            descriptor.get("schema") != RESIDUE_SCHEMA
            or descriptor.get("source_sha256") != source_sha256
            or descriptor.get("config_sha256") != config_sha256
            or descriptor.get("input_sha256") != input_sha256
            or descriptor.get("bank_sha256") != problem.bank_sha256
            or descriptor.get("modulus") != problem.modulus
            or descriptor.get("enumeration_sha256") != plan.enumeration_sha256
            or descriptor.get("side_order") != list(SIDE_ORDER)
            or descriptor.get("representation")
            != "side-major exact modular hom counts in canonical rooted-gluing order"
            or descriptor.get("dtype") != "<u8"
            or descriptor.get("shape") != [len(SIDE_ORDER), plan.monomials]
            or receipt.get("bytes") != descriptor.get("bytes")
            or receipt.get("bytes") != plan.pair_output_bytes
            or receipt.get("file_sha256") != descriptor.get("file_sha256")
            or descriptor.get("content_sha256") != descriptor.get("file_sha256")
            or path.name != f"{receipt.get('file_sha256')}{path.suffix}"
            or path.suffix != ".u64"
            or not path.is_file()
            or path.stat().st_size != receipt.get("bytes")
            or path.stat().st_size != plan.pair_output_bytes
            or file_sha256(path) != receipt.get("file_sha256")
        ):
            return False, None
        residues = np.memmap(
            path,
            dtype="<u8",
            mode="r",
            shape=(len(SIDE_ORDER), plan.monomials),
        )
        if residues.size and int(residues.max()) >= problem.modulus:
            return False, None
        if recompute:
            for side_index, side_name in enumerate(SIDE_ORDER):
                side = problem.side(side_name)
                contributions = _open_contributions(problem, side)
                expected = evaluate_rooted_gluing_side(
                    contributions,
                    side.orbit_weights,
                    plan,
                )
                if not np.array_equal(expected, residues[side_index]):
                    return False, None
                del contributions, expected
        return True, residues
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        Pair354RootedClosureError,
        RootedGluingError,
    ):
        return False, None


def _exactness_record() -> dict[str, str]:
    return {
        "arithmetic": "exact modulo the declared prime with reduction after every product",
        "rooted_identity": (
            "orbit-weighted products count explicit one-point unions at the shared root"
        ),
        "positive": "an unequal residue is a rigorous integer hom-count witness",
        "equal": "equal residues are inconclusive",
        "hashes": "content/provenance binding only; never mathematical equality",
    }


def _cached_result_valid(
    document: object,
    *,
    settings: dict[str, Any],
    input_binding: dict[str, Any],
    config_sha256: str,
    source: dict[str, Any],
    problem: ClosureInput,
    plan: RootedGluingPreflight,
) -> bool:
    try:
        if (
            not isinstance(document, dict)
            or set(document)
            != {
                "schema",
                "status",
                "source",
                "source_sha256",
                "settings",
                "input",
                "config_sha256",
                "preflight",
                "residue_receipt",
                "residue_artifact",
                "comparison",
                "exactness",
                "runtime",
                "content_sha256",
            }
            or document.get("schema") != SCHEMA
            or document.get("status") != "ok"
            or document.get("content_sha256") != content_sha256(document)
            or document.get("source") != source
            or document.get("source_sha256") != source["sha256"]
            or document.get("settings") != settings
            or document.get("input") != input_binding
            or document.get("config_sha256") != config_sha256
            or document.get("preflight") != plan.to_dict()
            or document.get("exactness") != _exactness_record()
        ):
            return False
        if settings["mode"] == "preflight":
            return (
                document.get("residue_receipt") is None
                and document.get("residue_artifact") is None
                and document.get("comparison") is None
            )
        valid, residues = _validate_residue_receipt(
            document.get("residue_receipt"),
            document.get("residue_artifact"),
            problem,
            plan,
            source_sha256=source["sha256"],
            config_sha256=config_sha256,
            input_sha256=input_binding["input_sha256"],
            recompute=True,
        )
        return bool(valid and residues is not None) and document.get("comparison") == (
            _first_witness(problem, residues, plan)
        )
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        Pair354RootedClosureError,
        RootedGluingError,
    ):
        return False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-result", type=Path, default=DEFAULT_BANK_RESULT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--tile-size", type=int, default=4_096)
    parser.add_argument("--max-monomials", type=int, default=58_872)
    parser.add_argument("--max-monomial-orbit-updates", type=int, default=70_000_000)
    parser.add_argument("--max-modular-multiplications", type=int, default=70_000_000)
    parser.add_argument("--max-working-tile-kib", type=int, default=1_024)
    parser.add_argument("--max-active-side-kib", type=int, default=1_024)
    parser.add_argument("--max-pair-output-kib", type=int, default=1_024)
    return parser


def _validate_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    positive = (
        args.tile_size,
        args.max_monomials,
        args.max_monomial_orbit_updates,
        args.max_modular_multiplications,
        args.max_working_tile_kib,
        args.max_active_side_kib,
        args.max_pair_output_kib,
    )
    if any(value < 1 for value in positive):
        parser.error("all closure resource limits must be positive")
    if any(
        value > ONE_MIB // 1024
        for value in (
            args.max_working_tile_kib,
            args.max_active_side_kib,
            args.max_pair_output_kib,
        )
    ):
        parser.error("numeric working, active-side, and output gates may not exceed one MiB")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    _validate_cli(args, parser)
    problem = _load_existing_bank_result(args.bank_result)
    settings = {
        "pair_index": PAIR_INDEX,
        "depth": DEPTH,
        "mode": "evaluate" if args.evaluate else "preflight",
        "degrees": list(CANONICAL_DEGREES),
        "tile_size": args.tile_size,
        "max_monomials": args.max_monomials,
        "max_monomial_orbit_updates": args.max_monomial_orbit_updates,
        "max_modular_multiplications": args.max_modular_multiplications,
        "max_working_tile_bytes": args.max_working_tile_kib * 1024,
        "max_active_side_payload_bytes": args.max_active_side_kib * 1024,
        "max_pair_output_bytes": args.max_pair_output_kib * 1024,
        "input_policy": "completed terminal-valid PHC bank evaluation only",
        "opens_brec_object_array": False,
        "constructs_graph_or_line_tower": False,
        "evaluates_phc_circuits": False,
        "sequential_input_sides": True,
    }
    input_binding = problem.binding()
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    config_sha256 = canonical_sha256({"settings": settings, "input": input_binding})
    plan = _preflight(problem, settings)
    destination = args.output_dir / settings["mode"] / f"pair_{PAIR_INDEX:06d}.json"
    if destination.is_file() and not args.rerun:
        with suppress(OSError, ValueError):
            candidate = json.loads(destination.read_text(encoding="utf-8"))
            if _cached_result_valid(
                candidate,
                settings=settings,
                input_binding=input_binding,
                config_sha256=config_sha256,
                source=source,
                problem=problem,
                plan=plan,
            ):
                print(json.dumps({"status": "cached", "path": str(destination)}, sort_keys=True))
                return

    receipt = None
    descriptor = None
    comparison = None
    if args.evaluate:
        worker_dir = args.output_dir / ".workers" / config_sha256
        worker_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=worker_dir,
            prefix="rooted-gluing-",
            suffix=".u64",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        try:
            _evaluate_pair(problem, plan, temporary)
            receipt = _promote_file(temporary, args.output_dir / "residue_receipts")
        finally:
            temporary.unlink(missing_ok=True)
        descriptor = _residue_descriptor(
            receipt,
            problem,
            plan,
            source_sha256=source["sha256"],
            config_sha256=config_sha256,
            input_sha256=input_binding["input_sha256"],
        )
        valid, residues = _validate_residue_receipt(
            receipt,
            descriptor,
            problem,
            plan,
            source_sha256=source["sha256"],
            config_sha256=config_sha256,
            input_sha256=input_binding["input_sha256"],
            recompute=True,
        )
        _require(valid and residues is not None, "fresh residue receipt failed revalidation")
        comparison = _first_witness(problem, residues, plan)

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok",
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "input": input_binding,
        "config_sha256": config_sha256,
        "preflight": plan.to_dict(),
        "residue_receipt": receipt,
        "residue_artifact": descriptor,
        "comparison": comparison,
        "exactness": _exactness_record(),
        "runtime": runtime_metadata(),
    }
    atomic_write_json(destination, report)
    print(json.dumps({"status": "ok", "path": str(destination)}, sort_keys=True))


if __name__ == "__main__":
    main()
