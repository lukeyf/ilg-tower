#!/usr/bin/env python3
"""Promote the exact depth-six certificate for BREC pair 354.

The expensive audits write to the ignored ``results/`` tree.  This command
does not recompute them.  It verifies their content digests, live source
manifests, cross-artifact receipts, pinned BREC identity, and terminal
semantics before copying the complete proof witnesses into
``publication/evidence`` and writing a compact exact-minimum manifest.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "publication/evidence"
DEFAULT_DATASET = REPO_ROOT / ".cache/brec/brec_nonGNN.npy"

PAIR_INDEX = 354
MINIMUM_DEPTH = 6
SCHEMA = "ilg-tower-publication-brec-pair354-exact-minimum-v1"
MANIFEST_NAME = "brec_pair354_exact_minimum_v1.json"

BACKBONE_SCHEMA = "ilg-tower-brec-cfi-backbone-manifest-v2"
R5_SCHEMA = "ilg-tower-brec-pair354-r5-cfi-three-pebble-certificate-v1"
ENERGY_SCHEMA = "ilg-tower-brec-pair354-r6-history-energy-v1"
R6_SCHEMA = "ilg-tower-brec-pair354-r6-macro-separator-v2"

INPUTS = {
    "backbone": (
        RESULTS_ROOT / "brec_cfi_backbone_manifest.json",
        "brec_cfi_backbone_manifest_v2.json",
        BACKBONE_SCHEMA,
    ),
    "depth5_nonseparation": (
        RESULTS_ROOT / "brec_pair354_r5_cfi_game_certificate.json",
        "brec_pair354_r5_cfi_game_v1.json",
        R5_SCHEMA,
    ),
    "depth6_history_energy": (
        RESULTS_ROOT / "brec_pair354_r6_history_energy.json",
        "brec_pair354_r6_history_energy_v1.json",
        ENERGY_SCHEMA,
    ),
    "depth6_separator": (
        RESULTS_ROOT / "brec_pair354_r6_macro_separator.json",
        "brec_pair354_r6_macro_separator_v2.json",
        R6_SCHEMA,
    ),
}

PROMOTION_SOURCES = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/promote_pair354_exact_minimum.py",
)
PREEXISTING_PUBLICATION_RECORDS = (
    "brec_growth_v1.json",
    "brec_kernel_parity_v1.json",
    "coherent_scaling_v1.json",
)
FORBIDDEN_PUBLICATION_TEXT = (
    "/users/",
    "/home/",
    "lukes",
    "mac.mynet",
)


class PromotionRejected(ValueError):
    """Raised when an input cannot support the publication claim."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PromotionRejected(message)


def _is_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str) and len(value) == 64 and set(value) <= frozenset("0123456789abcdef")
    )


def _load_record(path: Path, schema: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionRejected(f"unreadable input record: {path}") from exc
    _require(isinstance(payload, dict), f"input is not a JSON object: {path}")
    _require(payload.get("schema") == schema, f"schema mismatch: {path}")
    _require(_is_sha256(payload.get("content_sha256")), f"content digest missing: {path}")
    _require(
        payload["content_sha256"] == content_sha256(payload),
        f"content digest mismatch: {path}",
    )
    return payload


def _record_source(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    source = payload.get("source", payload.get("source_manifest"))
    _require(isinstance(source, Mapping), "source manifest missing")
    files = source.get("files")
    _require(isinstance(files, Mapping) and bool(files), "source file manifest missing")
    _require(all(isinstance(key, str) for key in files), "source paths are malformed")
    _require(all(_is_sha256(value) for value in files.values()), "source digest is malformed")
    _require(source.get("sha256") == canonical_sha256(files), "source manifest digest mismatch")
    for relative, expected in files.items():
        candidate = (REPO_ROOT / relative).resolve()
        try:
            candidate.relative_to(REPO_ROOT.resolve())
        except ValueError as exc:
            raise PromotionRejected("source path escapes the repository") from exc
        _require(candidate.is_file(), f"source file is missing: {relative}")
        _require(file_sha256(candidate) == expected, f"live source mismatch: {relative}")
    return source


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT.resolve()))


def _dataset_display_path(path: Path) -> str:
    """Keep a repository symlink legible without trusting its target path."""

    absolute = path.absolute()
    try:
        return str(absolute.relative_to(REPO_ROOT.absolute()))
    except ValueError:
        return str(path.resolve())


def _redact_publication_value(value: Any, *, parent_key: str | None = None) -> Any:
    """Remove local identity and absolute checkout paths from retained JSON."""

    if isinstance(value, Mapping):
        return {
            key: _redact_publication_value(item, parent_key=str(key)) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_publication_value(item, parent_key=parent_key) for item in value]
    if parent_key in {"hostname", "pid"}:
        return None
    if not isinstance(value, str):
        return value
    repo_prefix = f"{REPO_ROOT.resolve()}/"
    redacted = value.replace(repo_prefix, "")
    lowered = redacted.lower()
    if redacted.startswith("/Users/") or redacted.startswith("/home/"):
        return "<redacted-absolute-path>"
    if "lukes" in lowered or "mac.mynet" in lowered:
        return "<redacted-local-identity>"
    return redacted


def _publication_derivative(
    payload: Mapping[str, Any],
    *,
    raw_path: Path,
) -> dict[str, Any]:
    document = _redact_publication_value(deepcopy(dict(payload)))
    document["publication_provenance"] = {
        "raw_content_sha256": payload["content_sha256"],
        "raw_file_sha256": file_sha256(raw_path),
        "sanitization": {
            "absolute_checkout_paths": "repository-relative",
            "runtime_hostname": None,
            "runtime_pid": None,
        },
        "sanitizer": {
            "path": "experiments/brec/promote_pair354_exact_minimum.py",
            "sha256": file_sha256(REPO_ROOT / "experiments/brec/promote_pair354_exact_minimum.py"),
        },
    }
    document.pop("content_sha256", None)
    return document


def _write_publication_record(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    atomic_write_json(path, payload)
    return json.loads(path.read_text(encoding="utf-8"))


def _sanitize_preexisting_publication_records(output_root: Path) -> None:
    for name in PREEXISTING_PUBLICATION_RECORDS:
        path = output_root / name
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        _require(isinstance(payload, dict), f"publication record is malformed: {name}")
        _require(
            payload.get("content_sha256") == content_sha256(payload),
            f"publication content digest mismatch: {name}",
        )
        redacted = _redact_publication_value(payload)
        if redacted == payload:
            continue
        redacted["publication_sanitization"] = {
            "previous_content_sha256": payload["content_sha256"],
            "runtime_hostname": None,
            "runtime_pid": None,
        }
        redacted.pop("content_sha256", None)
        atomic_write_json(path, redacted)


def _assert_publication_tree_anonymous(output_root: Path) -> None:
    for path in sorted(candidate for candidate in output_root.iterdir() if candidate.is_file()):
        text = path.read_text(encoding="utf-8").lower()
        for token in FORBIDDEN_PUBLICATION_TEXT:
            _require(token not in text, f"local identity leaked into {path.name}: {token}")


def _validate_backbone(
    payload: Mapping[str, Any],
    path: Path,
) -> Mapping[str, Any]:
    _require(payload.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "backbone BREC mismatch")
    _require(
        payload.get("source_sha256") == _record_source(payload)["sha256"],
        "backbone source binding mismatch",
    )
    result = payload.get("result")
    _require(isinstance(result, Mapping), "backbone result missing")
    _require(result.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "nested BREC mismatch")
    entries = result.get("entries")
    _require(isinstance(entries, list), "backbone entries missing")
    matching = [entry for entry in entries if entry.get("index") == PAIR_INDEX]
    _require(len(matching) == 1, "pair 354 backbone entry is not unique")
    entry = matching[0]
    orientation = entry.get("exact_isomorphism_matrix")
    _require(
        orientation
        == {
            "generated_even_to_brec_left": True,
            "generated_even_to_brec_right": False,
            "generated_odd_to_brec_left": False,
            "generated_odd_to_brec_right": True,
        },
        "pair 354 CFI-to-BREC orientation mismatch",
    )
    return {
        "content_sha256": payload["content_sha256"],
        "file_sha256": file_sha256(path),
        "orientation": orientation,
    }


def _validate_r5(
    payload: Mapping[str, Any],
    path: Path,
    backbone: Mapping[str, Any],
) -> Mapping[str, Any]:
    source = _record_source(payload)
    result = payload.get("result")
    _require(isinstance(result, Mapping), "depth-five result missing")
    _require(
        (
            result.get("pair_index"),
            result.get("line_depth"),
            result.get("logic"),
            result.get("game"),
            result.get("conclusion"),
        )
        == (354, 5, "C^3", "bijective_three_pebble", "nonseparable_at_r5"),
        "depth-five terminal semantics mismatch",
    )
    backbone_binding = result.get("backbone_binding")
    _require(isinstance(backbone_binding, Mapping), "depth-five backbone binding missing")
    _require(
        backbone_binding.get("content_sha256") == backbone["content_sha256"],
        "depth-five backbone content binding mismatch",
    )
    _require(
        backbone_binding.get("file_sha256") == backbone["file_sha256"],
        "depth-five backbone file binding mismatch",
    )
    _require(
        backbone_binding.get("dataset_sha256") == BREC_ARTIFACT_SHA256,
        "depth-five dataset binding mismatch",
    )
    obligations = result.get("proof_obligations")
    _require(
        isinstance(obligations, Mapping)
        and obligations
        and all(value is True for value in obligations.values()),
        "depth-five proof obligations are incomplete",
    )
    game = result.get("finite_game")
    _require(isinstance(game, Mapping), "depth-five finite-game witness missing")
    _require(game.get("eliminated_states") == 0, "depth-five Duplicator kernel loses a state")
    _require(
        type(game.get("replacement_obligations_checked")) is int
        and game["replacement_obligations_checked"] > 0,
        "depth-five replacement obligations were not checked",
    )
    _require(
        game.get("strategy_kernel_count") == len(game.get("strategy_kernel", [])),
        "depth-five strategy kernel is incomplete",
    )
    proof = result.get("formal_proof")
    _require(isinstance(proof, Mapping), "depth-five formal proof binding missing")
    _require(
        proof.get("sha256") == file_sha256(REPO_ROOT / "docs/PAIR354_R5_CFI_GAME_CERTIFICATE.md"),
        "depth-five formal proof digest mismatch",
    )
    return {
        "content_sha256": payload["content_sha256"],
        "file_sha256": file_sha256(path),
        "source_sha256": source["sha256"],
        "replacement_obligations_checked": game["replacement_obligations_checked"],
        "strategy_kernel_sha256": game["strategy_kernel_sha256"],
    }


def _validate_energy(payload: Mapping[str, Any], path: Path) -> Mapping[str, Any]:
    source = _record_source(payload)
    claim = payload.get("claim")
    enumeration = payload.get("enumeration")
    _require(isinstance(claim, Mapping), "history-energy claim missing")
    _require(isinstance(enumeration, Mapping), "history-energy enumeration missing")
    _require(
        claim.get("depth") == 6
        and claim.get("minimum_ancestry_energy") == 924
        and claim.get("next_energy") == 926
        and claim.get("equality_iff_canonical_six_edge_path") is True
        and claim.get("equality_ancestry_weights") == [1, 6, 15, 20, 15, 6, 1],
        "history-energy terminal semantics mismatch",
    )
    _require(
        enumeration.get("connected_unlabeled_support_graphs") == 52
        and enumeration.get("local_depth6_histories") == 405_693,
        "history-energy exhaustive catalogue mismatch",
    )
    return {
        "content_sha256": payload["content_sha256"],
        "file_sha256": file_sha256(path),
        "source_sha256": source["sha256"],
        "support_table_sha256": enumeration["support_table_sha256"],
    }


def _validate_r6(
    payload: Mapping[str, Any],
    path: Path,
    backbone: Mapping[str, Any],
    r5: Mapping[str, Any],
    energy: Mapping[str, Any],
) -> Mapping[str, Any]:
    source = _record_source(payload)
    result = payload.get("result")
    _require(isinstance(result, Mapping), "depth-six result missing")
    _require(
        (
            result.get("pair_index"),
            result.get("line_depth"),
            result.get("logic"),
            result.get("conclusion"),
        )
        == (354, 6, "C^3", "minimal_separating_depth_6"),
        "depth-six terminal semantics mismatch",
    )
    r5_binding = result.get("r5_nonseparation")
    _require(isinstance(r5_binding, Mapping), "depth-six lower-bound binding missing")
    _require(
        r5_binding.get("content_sha256") == r5["content_sha256"]
        and r5_binding.get("sha256") == r5["file_sha256"]
        and r5_binding.get("conclusion") == "nonseparable_at_r5",
        "depth-six record does not bind the retained lower-bound witness",
    )
    _require(
        r5_binding.get("backbone_binding", {}).get("content_sha256") == backbone["content_sha256"],
        "depth-six record has the wrong backbone binding",
    )
    energy_binding = result.get("universal_history_energy")
    _require(isinstance(energy_binding, Mapping), "depth-six energy binding missing")
    _require(
        energy_binding.get("content_sha256") == energy["content_sha256"]
        and energy_binding.get("sha256") == energy["file_sha256"]
        and energy_binding.get("support_table_sha256") == energy["support_table_sha256"],
        "depth-six record does not bind the retained energy witness",
    )
    obligations = result.get("proof_obligations")
    _require(
        isinstance(obligations, Mapping)
        and obligations
        and all(value is True for value in obligations.values()),
        "depth-six proof obligations are incomplete",
    )
    admissibility = result.get("stable_prefix_admissibility")
    _require(
        isinstance(admissibility, Mapping)
        and admissibility.get("conclusion") == "all_six_absolute_reflection_steps_are_admissible",
        "depth-six reflection prefix is not certified admissible",
    )
    dependencies = result.get("theorem_dependencies")
    _require(isinstance(dependencies, Mapping), "theorem dependencies missing")
    dependency = dependencies.get("stable_prefix_naturality")
    _require(isinstance(dependency, Mapping), "stable-prefix theorem dependency missing")
    _require(
        dependency.get("imported_clause") == "companion absolute reflection clause (P.4)"
        and dependency.get("relative_reflection_required") is False
        and dependency.get("pointwise_automorphism_invariance_required") is False,
        "stable-prefix theorem dependency changed",
    )
    lean = dependency.get("lean_checked_components")
    _require(isinstance(lean, Mapping) and len(lean) == 3, "Lean theorem bindings missing")

    comparison = result.get("comparison")
    _require(isinstance(comparison, Mapping), "depth-six comparison missing")
    _require(
        comparison.get("distinguished") is True
        and comparison.get("exact_positive_certificate") is True
        and comparison.get("first_coarsening_separating_round") == 3
        and comparison.get("exact_separating_round_upper_bound") == 3
        and comparison.get("stable") is False
        and comparison.get("stop_reason") == "distinguished",
        "depth-six positive-certificate terminal state mismatch",
    )
    trace = comparison.get("trace")
    _require(
        isinstance(trace, list) and [row.get("round") for row in trace] == [0, 1, 2, 3],
        "depth-six trace is incomplete",
    )
    _require(
        [row.get("distinguished") for row in trace] == [False, False, False, True],
        "depth-six first-separation trace mismatch",
    )
    for row in trace[:3]:
        _require(
            row.get("left_histogram", {}).get("sha256")
            == row.get("right_histogram", {}).get("sha256"),
            "a preterminal depth-six histogram differs",
        )
    _require(
        trace[3].get("left_histogram", {}).get("sha256")
        != trace[3].get("right_histogram", {}).get("sha256"),
        "the terminal depth-six histogram does not differ",
    )
    proof = result.get("formal_proof")
    _require(isinstance(proof, Mapping), "depth-six formal proof binding missing")
    _require(
        proof.get("sha256")
        == file_sha256(REPO_ROOT / "docs/PAIR354_R6_MACRO_SEPARATOR_CERTIFICATE.md"),
        "depth-six formal proof digest mismatch",
    )
    return {
        "content_sha256": payload["content_sha256"],
        "file_sha256": file_sha256(path),
        "source_sha256": source["sha256"],
        "round2_joint_histogram_sha256": trace[2]["left_histogram"]["sha256"],
        "round3_left_histogram_sha256": trace[3]["left_histogram"]["sha256"],
        "round3_right_histogram_sha256": trace[3]["right_histogram"]["sha256"],
    }


def promote(*, output_root: Path, dataset: Path) -> dict[str, Any]:
    _require(dataset.is_file(), f"pinned BREC artifact is missing: {dataset}")
    observed_dataset_sha256 = file_sha256(dataset)
    _require(observed_dataset_sha256 == BREC_ARTIFACT_SHA256, "pinned BREC digest mismatch")

    payloads = {
        name: _load_record(path, schema) for name, (path, _retained_name, schema) in INPUTS.items()
    }
    backbone = _validate_backbone(payloads["backbone"], INPUTS["backbone"][0])
    r5 = _validate_r5(
        payloads["depth5_nonseparation"],
        INPUTS["depth5_nonseparation"][0],
        backbone,
    )
    energy = _validate_energy(
        payloads["depth6_history_energy"],
        INPUTS["depth6_history_energy"][0],
    )
    r6 = _validate_r6(
        payloads["depth6_separator"],
        INPUTS["depth6_separator"][0],
        backbone,
        r5,
        energy,
    )

    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    _sanitize_preexisting_publication_records(output_root)

    published: dict[str, dict[str, Any]] = {}
    backbone_destination = output_root / INPUTS["backbone"][1]
    published["backbone"] = _write_publication_record(
        backbone_destination,
        _publication_derivative(
            payloads["backbone"],
            raw_path=INPUTS["backbone"][0],
        ),
    )

    r5_document = _publication_derivative(
        payloads["depth5_nonseparation"],
        raw_path=INPUTS["depth5_nonseparation"][0],
    )
    r5_backbone = r5_document["result"]["backbone_binding"]
    r5_backbone.update(
        {
            "content_sha256": published["backbone"]["content_sha256"],
            "file_sha256": file_sha256(backbone_destination),
            "path": _relative(backbone_destination),
            "raw_content_sha256": backbone["content_sha256"],
            "raw_file_sha256": backbone["file_sha256"],
        }
    )
    r5_destination = output_root / INPUTS["depth5_nonseparation"][1]
    published["depth5_nonseparation"] = _write_publication_record(
        r5_destination,
        r5_document,
    )

    energy_destination = output_root / INPUTS["depth6_history_energy"][1]
    published["depth6_history_energy"] = _write_publication_record(
        energy_destination,
        _publication_derivative(
            payloads["depth6_history_energy"],
            raw_path=INPUTS["depth6_history_energy"][0],
        ),
    )

    r6_document = _publication_derivative(
        payloads["depth6_separator"],
        raw_path=INPUTS["depth6_separator"][0],
    )
    r6_r5 = r6_document["result"]["r5_nonseparation"]
    r6_r5.update(
        {
            "content_sha256": published["depth5_nonseparation"]["content_sha256"],
            "path": _relative(r5_destination),
            "raw_content_sha256": r5["content_sha256"],
            "raw_file_sha256": r5["file_sha256"],
            "sha256": file_sha256(r5_destination),
        }
    )
    r6_r5["backbone_binding"] = r5_backbone
    r6_energy = r6_document["result"]["universal_history_energy"]
    r6_energy.update(
        {
            "content_sha256": published["depth6_history_energy"]["content_sha256"],
            "path": _relative(energy_destination),
            "raw_content_sha256": energy["content_sha256"],
            "raw_file_sha256": energy["file_sha256"],
            "sha256": file_sha256(energy_destination),
        }
    )
    r6_destination = output_root / INPUTS["depth6_separator"][1]
    published["depth6_separator"] = _write_publication_record(
        r6_destination,
        r6_document,
    )

    retained_inputs: dict[str, dict[str, Any]] = {}
    for name, (_source_path, retained_name, schema) in INPUTS.items():
        destination = output_root / retained_name
        retained_inputs[name] = {
            "content_sha256": published[name]["content_sha256"],
            "file_sha256": file_sha256(destination),
            "path": _relative(destination),
            "raw_content_sha256": payloads[name]["content_sha256"],
            "raw_file_sha256": file_sha256(INPUTS[name][0]),
            "schema": schema,
            "source_sha256": _record_source(payloads[name])["sha256"],
        }

    config = {
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "logic": "C^3",
        "lower_bound_depth": 5,
        "macro_refinement": {
            "batch_size": 32,
            "fingerprint_key_words": 8,
            "mode": "positive-scan",
            "round_limit": 3,
            "side_workers": 1,
            "signature_cap_bytes": 1_000_000,
        },
        "minimum_depth": MINIMUM_DEPTH,
        "pair_index": PAIR_INDEX,
        "paper_k": 3,
        "upper_bound_depth": 6,
    }
    terminal_semantics = {
        "combined": {
            "minimum_depth": 6,
            "status": "exact_minimum",
        },
        "lower": {
            "certificate": "bijective_three_pebble_duplicator_strategy",
            "c3_equivalent": True,
            "implication_lower_bound": 6,
            "line_depth": 5,
            "terminal": "nonseparable_at_r5",
        },
        "upper": {
            "c3_distinguished": True,
            "certificate": "coherent_macro_exact_positive",
            "coarsening_equality_is_inconclusive": True,
            "implication_upper_bound": 6,
            "line_depth": 6,
            "positive_mismatch_is_exact": True,
            "terminal": "distinguished",
        },
    }

    covered_sources = set(PROMOTION_SOURCES)
    for payload in payloads.values():
        covered_sources.update(_record_source(payload)["files"])
    sources = source_manifest(sorted(covered_sources), root=REPO_ROOT)
    macro_source_files = _record_source(payloads["depth6_separator"])["files"]
    theorem_bindings = {
        "reviewed_proof_documents": {
            "docs/PAIR354_R5_CFI_GAME_CERTIFICATE.md": file_sha256(
                REPO_ROOT / "docs/PAIR354_R5_CFI_GAME_CERTIFICATE.md"
            ),
            "docs/PAIR354_R6_MACRO_SEPARATOR_CERTIFICATE.md": file_sha256(
                REPO_ROOT / "docs/PAIR354_R6_MACRO_SEPARATOR_CERTIFICATE.md"
            ),
        },
        "lean_sources": {
            relative: digest
            for relative, digest in sorted(macro_source_files.items())
            if relative.endswith(".lean")
        },
        "stable_prefix_dependency": payloads["depth6_separator"]["result"]["theorem_dependencies"][
            "stable_prefix_naturality"
        ],
    }
    r5_receipt = dict(r5)
    r5_receipt.update(
        {
            "content_sha256": published["depth5_nonseparation"]["content_sha256"],
            "file_sha256": file_sha256(r5_destination),
            "raw_content_sha256": r5["content_sha256"],
            "raw_file_sha256": r5["file_sha256"],
        }
    )
    energy_receipt = dict(energy)
    energy_receipt.update(
        {
            "content_sha256": published["depth6_history_energy"]["content_sha256"],
            "file_sha256": file_sha256(energy_destination),
            "raw_content_sha256": energy["content_sha256"],
            "raw_file_sha256": energy["file_sha256"],
        }
    )
    r6_receipt = dict(r6)
    r6_receipt.update(
        {
            "content_sha256": published["depth6_separator"]["content_sha256"],
            "file_sha256": file_sha256(r6_destination),
            "raw_content_sha256": r6["content_sha256"],
            "raw_file_sha256": r6["file_sha256"],
        }
    )
    manifest: dict[str, Any] = {
        "config": config,
        "config_sha256": canonical_sha256(config),
        "dataset": {
            "expected_sha256": BREC_ARTIFACT_SHA256,
            "observed_sha256": observed_dataset_sha256,
            "official_pinned_brec": True,
            "path": _dataset_display_path(dataset),
        },
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "inputs": retained_inputs,
        "result": {
            "category": "CFI",
            "index": PAIR_INDEX,
            "logic": "C^3",
            "minimum_depth": MINIMUM_DEPTH,
            "paper_k": 3,
            "status": "exact_minimum",
            "subcategory": "CFI_4WL",
        },
        "schema": SCHEMA,
        "source": sources,
        "source_sha256": sources["sha256"],
        "terminal_semantics": terminal_semantics,
        "theorem_bindings": theorem_bindings,
        "verification_receipts": {
            "depth5": r5_receipt,
            "depth6": r6_receipt,
            "history_energy": energy_receipt,
        },
        "runtime": _redact_publication_value(runtime_metadata()),
    }
    atomic_write_json(output_root / MANIFEST_NAME, manifest)
    _assert_publication_tree_anonymous(output_root)
    return json.loads((output_root / MANIFEST_NAME).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    manifest = promote(output_root=args.output_root, dataset=args.dataset)
    print(
        json.dumps(
            {
                "content_sha256": manifest["content_sha256"],
                "minimum_depth": manifest["result"]["minimum_depth"],
                "output": str((args.output_root / MANIFEST_NAME).resolve()),
                "retained_inputs": len(manifest["inputs"]),
                "schema": manifest["schema"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
