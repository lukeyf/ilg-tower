"""Build a provenance-checked ledger of BREC line-depth separation bounds.

The ledger concerns ordered-pair 2-FWL (the paper's 3-WL convention) on
``L^r(G)``.  It deliberately keeps two one-sided facts separate:

* an exact stabilized equality at depth ``d`` proves ``r_min >= d + 1``;
* an exact positive certificate at depth ``d`` proves ``r_min <= d``.

Finite-round equality and equality from a positive-only coarsening prove
neither statement.  Combining the strongest accepted facts gives an exact
minimum, a finite interval, a lower bound, or an unresolved row.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    source_manifest,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_MAIN_PAIR_COUNT,
    category_for_index,
    subcategory_for_index,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results"
DEFAULT_OUTPUT = DEFAULT_RESULTS_ROOT / "brec_min_depth_ledger.json"
RETAINED_EXACT_MINIMUM_RELATIVE = Path("publication/evidence/brec_pair354_exact_minimum_v1.json")
BACKBONE_MANIFEST = "brec_cfi_backbone_manifest.json"
SCHEMA = "ilg-tower-brec-minimum-depth-ledger-v2"
RETAINED_EXACT_MINIMUM_SCHEMA = "ilg-tower-publication-brec-pair354-exact-minimum-v1"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/build_min_depth_ledger.py",
)

EXACT_PAIR_SCHEMA = "ilg-tower-brec-exact-pair-v3"
ORBITAL_SCHEMAS = frozenset(
    {
        "ilg-tower-brec-orbital-depth-v1",
        "ilg-tower-brec-streamed-orbital-depth-v1",
        "ilg-tower-brec-streamed-orbital-depth-v2",
    }
)
EXACT_ALIGNED_SCHEMA = "ilg-tower-brec-exact-aligned-stability-v1"
CYCLE_SCHEMAS = frozenset(
    {
        "ilg-tower-brec-cfi-cycle-wht-pair-v1",
        "ilg-tower-brec-cfi-cycle-wht-sequential-rebuild-pair-v1",
        "ilg-tower-brec-cfi-cycle-wht-spawned-rebuild-pair-v1",
        "ilg-tower-brec-cfi-cycle-wht-spawned-prime1-pair-v1",
    }
)
SUPPORTED_SCHEMAS = (
    frozenset({EXACT_PAIR_SCHEMA, EXACT_ALIGNED_SCHEMA}) | ORBITAL_SCHEMAS | CYCLE_SCHEMAS
)
RETAINED_INPUT_SCHEMAS = {
    "backbone": "ilg-tower-brec-cfi-backbone-manifest-v2",
    "depth5_nonseparation": "ilg-tower-brec-pair354-r5-cfi-three-pebble-certificate-v1",
    "depth6_history_energy": "ilg-tower-brec-pair354-r6-history-energy-v1",
    "depth6_separator": "ilg-tower-brec-pair354-r6-macro-separator-v2",
}

EvidenceKind = Literal["exact_minimum", "lower_bound", "upper_bound"]


class RecordRejected(ValueError):
    """Raised when a purported evidence record fails provenance validation."""


@dataclass(frozen=True)
class Evidence:
    """One accepted implication for the unknown minimum line depth."""

    index: int
    kind: EvidenceKind
    bound: int
    depth: int
    path: str
    content_sha256: str
    schema: str
    source_sha256: str
    source_live_status: str

    @property
    def identifier(self) -> str:
        return self.content_sha256

    def to_record(self) -> dict[str, Any]:
        return {
            "bound": self.bound,
            "content_sha256": self.content_sha256,
            "depth": self.depth,
            "kind": self.kind,
            "path": self.path,
            "schema": self.schema,
            "source_live_status": self.source_live_status,
            "source_sha256": self.source_sha256,
        }


@dataclass(frozen=True)
class ValidatedRecord:
    """A content-, dataset-, and source-manifest-bound JSON record."""

    path: Path
    relative_path: str
    payload: dict[str, Any]
    schema: str
    index: int
    source_sha256: str
    source_live_status: str


def _is_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str) and len(value) == 64 and set(value) <= frozenset("0123456789abcdef")
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecordRejected(message)


def _path_index(path: Path) -> int:
    stem = path.stem
    _require(stem.startswith("pair_") and stem[5:].isdigit(), "invalid pair filename")
    index = int(stem[5:])
    _require(0 <= index < BREC_MAIN_PAIR_COUNT, "pair index outside the main BREC split")
    return index


def _record_index(payload: Mapping[str, Any]) -> Any:
    if "index" in payload:
        return payload["index"]
    result = payload.get("result")
    return result.get("index") if isinstance(result, Mapping) else None


def _validate_named_digest(
    payload: Mapping[str, Any],
    field: str,
    *,
    required: bool,
) -> None:
    value = payload.get(field)
    digest = payload.get(f"{field}_sha256")
    if value is None and digest is None and not required:
        return
    _require(isinstance(value, Mapping), f"{field} mapping missing")
    _require(_is_sha256(digest), f"invalid {field}_sha256")
    _require(digest == canonical_sha256(value), f"{field}_sha256 mismatch")


def _validate_source_manifest(
    payload: Mapping[str, Any],
    *,
    repo_root: Path,
    live_digest_cache: dict[Path, str | None],
) -> tuple[str, str]:
    source = payload.get("source")
    _require(isinstance(source, Mapping), "source manifest missing")
    files = source.get("files")
    _require(isinstance(files, Mapping) and bool(files), "source file manifest missing")
    _require(all(isinstance(key, str) for key in files), "source paths must be strings")
    _require(all(_is_sha256(value) for value in files.values()), "invalid source file digest")
    source_sha = source.get("sha256")
    _require(_is_sha256(source_sha), "invalid source manifest digest")
    _require(source_sha == canonical_sha256(files), "source manifest digest mismatch")
    _require(_is_sha256(payload.get("source_sha256")), "top-level source binding missing")
    _require(payload["source_sha256"] == source_sha, "top-level source binding mismatch")

    live_states: set[str] = set()
    root = repo_root.resolve()
    for relative, expected in files.items():
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise RecordRejected("source path escapes repository root") from exc
        if candidate not in live_digest_cache:
            live_digest_cache[candidate] = file_sha256(candidate) if candidate.is_file() else None
        observed = live_digest_cache[candidate]
        live_states.add(
            "missing" if observed is None else "match" if observed == expected else "mismatch"
        )
    if live_states == {"match"}:
        live_status = "all_match"
    elif "missing" in live_states:
        live_status = "historical_source_missing"
    else:
        live_status = "historical_source_mismatch"
    return str(source_sha), live_status


def validate_record(
    path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    require_live_sources: bool = False,
    live_digest_cache: dict[Path, str | None] | None = None,
) -> ValidatedRecord:
    """Validate one supported pair artifact without trusting its outcome yet."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecordRejected("record is not readable canonical JSON") from exc
    _require(isinstance(payload, dict), "record must be a JSON object")
    schema = payload.get("schema")
    _require(schema in SUPPORTED_SCHEMAS, "unsupported schema")
    _require(_is_sha256(payload.get("content_sha256")), "content digest missing")
    _require(payload["content_sha256"] == content_sha256(payload), "content digest mismatch")
    _require(payload.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "dataset binding mismatch")

    index = _path_index(path)
    _require(_record_index(payload) == index, "filename and record indices disagree")
    expected_category = category_for_index(index)
    expected_subcategory = subcategory_for_index(index)
    result = payload.get("result")
    for container in (payload, result if isinstance(result, Mapping) else {}):
        if container.get("category") is not None:
            _require(container["category"] == expected_category, "category binding mismatch")
        if container.get("subcategory") is not None:
            _require(
                container["subcategory"] == expected_subcategory,
                "subcategory binding mismatch",
            )
        if container.get("dataset_sha256") is not None:
            _require(container["dataset_sha256"] == BREC_ARTIFACT_SHA256, "nested dataset mismatch")

    source_sha, live_status = _validate_source_manifest(
        payload,
        repo_root=repo_root,
        live_digest_cache={} if live_digest_cache is None else live_digest_cache,
    )
    if schema == EXACT_PAIR_SCHEMA:
        _validate_named_digest(payload, "settings", required=True)
    elif schema in CYCLE_SCHEMAS:
        _validate_named_digest(payload, "config", required=True)
    elif schema == EXACT_ALIGNED_SCHEMA:
        settings = payload.get("settings")
        _require(isinstance(settings, Mapping), "settings mapping missing")
        expected_config_sha = canonical_sha256(
            {
                "schema": schema,
                "dataset_sha256": BREC_ARTIFACT_SHA256,
                "source_sha256": source_sha,
                "settings": settings,
            }
        )
        _require(_is_sha256(payload.get("config_sha256")), "invalid config_sha256")
        _require(payload["config_sha256"] == expected_config_sha, "config_sha256 mismatch")
    elif schema in ORBITAL_SCHEMAS:
        _require(isinstance(payload.get("settings"), Mapping), "settings mapping missing")
    config = payload.get("config")
    if isinstance(config, Mapping):
        if schema in CYCLE_SCHEMAS:
            _require(
                config.get("dataset_sha256") == BREC_ARTIFACT_SHA256,
                "config dataset mismatch",
            )
            _require(config.get("source_sha256") == source_sha, "config source mismatch")
        elif config.get("dataset_sha256") is not None:
            _require(config["dataset_sha256"] == BREC_ARTIFACT_SHA256, "config dataset mismatch")
        if schema not in CYCLE_SCHEMAS and config.get("source_sha256") is not None:
            _require(config["source_sha256"] == source_sha, "config source mismatch")
    if require_live_sources:
        _require(live_status == "all_match", "source files differ from recorded manifest")

    relative = str(path.resolve().relative_to(repo_root.resolve()))
    return ValidatedRecord(
        path=path,
        relative_path=relative,
        payload=payload,
        schema=str(schema),
        index=index,
        source_sha256=source_sha,
        source_live_status=live_status,
    )


def validate_retained_exact_minimum(
    path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    require_live_sources: bool = False,
    live_digest_cache: dict[Path, str | None] | None = None,
) -> Evidence:
    """Validate the retained two-sided certificate for BREC pair 354."""

    repo_root = repo_root.resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecordRejected("retained exact-minimum record is unreadable") from exc
    _require(isinstance(payload, dict), "retained exact-minimum record must be an object")
    _require(
        payload.get("schema") == RETAINED_EXACT_MINIMUM_SCHEMA,
        "retained exact-minimum schema mismatch",
    )
    _require(_is_sha256(payload.get("content_sha256")), "retained content digest missing")
    _require(
        payload["content_sha256"] == content_sha256(payload),
        "retained content digest mismatch",
    )
    _require(payload.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "dataset binding mismatch")
    dataset = payload.get("dataset")
    _require(isinstance(dataset, Mapping), "retained dataset receipt missing")
    _require(
        dataset.get("expected_sha256") == BREC_ARTIFACT_SHA256
        and dataset.get("observed_sha256") == BREC_ARTIFACT_SHA256
        and dataset.get("official_pinned_brec") is True,
        "retained dataset receipt mismatch",
    )

    cache = {} if live_digest_cache is None else live_digest_cache
    source_sha, live_status = _validate_source_manifest(
        payload,
        repo_root=repo_root,
        live_digest_cache=cache,
    )
    if require_live_sources:
        _require(live_status == "all_match", "source files differ from recorded manifest")

    _validate_named_digest(payload, "config", required=True)
    config = payload["config"]
    _require(
        config
        == {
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
            "minimum_depth": 6,
            "pair_index": 354,
            "paper_k": 3,
            "upper_bound_depth": 6,
        },
        "retained exact-minimum config mismatch",
    )

    terminal = payload.get("terminal_semantics")
    _require(isinstance(terminal, Mapping), "terminal semantics missing")
    _require(
        terminal.get("lower")
        == {
            "certificate": "bijective_three_pebble_duplicator_strategy",
            "c3_equivalent": True,
            "implication_lower_bound": 6,
            "line_depth": 5,
            "terminal": "nonseparable_at_r5",
        },
        "retained lower-bound semantics mismatch",
    )
    _require(
        terminal.get("upper")
        == {
            "c3_distinguished": True,
            "certificate": "coherent_macro_exact_positive",
            "coarsening_equality_is_inconclusive": True,
            "implication_upper_bound": 6,
            "line_depth": 6,
            "positive_mismatch_is_exact": True,
            "terminal": "distinguished",
        },
        "retained upper-bound semantics mismatch",
    )
    _require(
        terminal.get("combined") == {"minimum_depth": 6, "status": "exact_minimum"},
        "retained combined semantics mismatch",
    )

    result = payload.get("result")
    _require(isinstance(result, Mapping), "retained exact-minimum result missing")
    _require(
        result
        == {
            "category": category_for_index(354),
            "index": 354,
            "logic": "C^3",
            "minimum_depth": 6,
            "paper_k": 3,
            "status": "exact_minimum",
            "subcategory": subcategory_for_index(354),
        },
        "retained exact-minimum result mismatch",
    )

    inputs = payload.get("inputs")
    _require(isinstance(inputs, Mapping), "retained input receipts missing")
    _require(set(inputs) == set(RETAINED_INPUT_SCHEMAS), "retained input set mismatch")
    for name, expected_schema in RETAINED_INPUT_SCHEMAS.items():
        receipt = inputs[name]
        _require(isinstance(receipt, Mapping), f"retained {name} receipt missing")
        _require(receipt.get("schema") == expected_schema, f"retained {name} schema mismatch")
        _require(_is_sha256(receipt.get("file_sha256")), f"retained {name} file digest missing")
        _require(
            _is_sha256(receipt.get("content_sha256")),
            f"retained {name} content digest missing",
        )
        _require(
            _is_sha256(receipt.get("source_sha256")),
            f"retained {name} source digest missing",
        )
        relative = receipt.get("path")
        _require(isinstance(relative, str), f"retained {name} path missing")
        candidate = (repo_root / relative).resolve()
        try:
            candidate.relative_to(repo_root)
        except ValueError as exc:
            raise RecordRejected(f"retained {name} path escapes repository root") from exc
        _require(candidate.is_file(), f"retained {name} artifact is missing")
        if candidate not in cache:
            cache[candidate] = file_sha256(candidate)
        _require(
            cache[candidate] == receipt["file_sha256"],
            f"retained {name} file digest mismatch",
        )
        try:
            retained_payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RecordRejected(f"retained {name} artifact is unreadable") from exc
        _require(
            isinstance(retained_payload, Mapping),
            f"retained {name} artifact must be an object",
        )
        _require(
            retained_payload.get("schema") == expected_schema,
            f"retained {name} payload schema mismatch",
        )
        _require(
            retained_payload.get("content_sha256") == receipt["content_sha256"]
            and receipt["content_sha256"] == content_sha256(retained_payload),
            f"retained {name} payload content mismatch",
        )
        retained_source = retained_payload.get("source", retained_payload.get("source_manifest"))
        _require(isinstance(retained_source, Mapping), f"retained {name} source missing")
        retained_files = retained_source.get("files")
        _require(
            isinstance(retained_files, Mapping)
            and retained_source.get("sha256") == canonical_sha256(retained_files),
            f"retained {name} source manifest mismatch",
        )
        _require(
            retained_source.get("sha256") == receipt["source_sha256"],
            f"retained {name} source receipt mismatch",
        )

    theorem = payload.get("theorem_bindings")
    _require(isinstance(theorem, Mapping), "theorem bindings missing")
    proof_documents = theorem.get("reviewed_proof_documents")
    lean_sources = theorem.get("lean_sources")
    _require(
        isinstance(proof_documents, Mapping) and len(proof_documents) == 2,
        "reviewed proof-document bindings incomplete",
    )
    _require(
        isinstance(lean_sources, Mapping) and len(lean_sources) == 4,
        "Lean source bindings incomplete",
    )
    source_files = payload["source"]["files"]
    for relative, digest in {**proof_documents, **lean_sources}.items():
        _require(
            source_files.get(relative) == digest,
            f"theorem source is not bound by the publication manifest: {relative}",
        )
    dependency = theorem.get("stable_prefix_dependency")
    _require(isinstance(dependency, Mapping), "stable-prefix dependency missing")
    _require(
        dependency.get("imported_clause") == "companion absolute reflection clause (P.4)"
        and dependency.get("relative_reflection_required") is False
        and dependency.get("pointwise_automorphism_invariance_required") is False,
        "stable-prefix dependency mismatch",
    )

    try:
        relative_path = str(path.resolve().relative_to(repo_root))
    except ValueError as exc:
        raise RecordRejected("retained exact-minimum path escapes repository root") from exc
    return Evidence(
        index=354,
        kind="exact_minimum",
        bound=6,
        depth=6,
        path=relative_path,
        content_sha256=payload["content_sha256"],
        schema=RETAINED_EXACT_MINIMUM_SCHEMA,
        source_sha256=source_sha,
        source_live_status=live_status,
    )


def _certificate_evidence_sha256(payload: Mapping[str, Any]) -> str:
    keys = (
        "schema",
        "status",
        "index",
        "dataset_sha256",
        "backbone_manifest_content_sha256",
        "source",
        "source_sha256",
        "config",
        "config_sha256",
        "preflight",
        "launch_gate",
        "postbuild_gate",
        "comparison",
        "resources",
        "exactness",
        "simultaneous_control_trace_parity",
        "reference_trace_parity",
    )
    _require(all(key in payload for key in keys), "certificate evidence fields are incomplete")
    return canonical_sha256({key: payload[key] for key in keys})


def _depth(value: Any) -> int:
    _require(type(value) is int and value >= 0, "invalid line depth")
    return int(value)


def _exactness_declaration(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    exactness = payload.get("exactness")
    _require(isinstance(exactness, Mapping), "exactness declaration missing")
    return exactness


def _exactness_claim(payload: Mapping[str, Any]) -> str:
    exactness = _exactness_declaration(payload)
    claim = exactness.get("claim")
    _require(isinstance(claim, str), "exactness claim missing")
    return claim.lower()


def _evidence(record: ValidatedRecord, kind: EvidenceKind, *, depth: int, bound: int) -> Evidence:
    return Evidence(
        index=record.index,
        kind=kind,
        bound=bound,
        depth=depth,
        path=record.relative_path,
        content_sha256=record.payload["content_sha256"],
        schema=record.schema,
        source_sha256=record.source_sha256,
        source_live_status=record.source_live_status,
    )


def _extract_exact_pair(record: ValidatedRecord) -> tuple[Evidence | None, str]:
    payload = record.payload
    result = payload.get("result")
    settings = payload.get("settings")
    if not isinstance(result, Mapping) or not isinstance(settings, Mapping):
        return None, "incomplete_exact_pair"
    oracle = result.get("oracle")
    if not isinstance(oracle, Mapping) or oracle.get("exact") is not True:
        return None, "nonexact_or_incomplete"
    if result.get("status") != "ok":
        if result.get("status") == "round_limit":
            return None, "finite_round_equality_inconclusive"
        return None, "resource_or_runtime_limit"

    requested_depth = _depth(settings.get("line_depth"))
    _require(settings.get("paper_k") == 3, "exact-pair paper_k convention mismatch")
    _require(settings.get("signature") == "cumulative", "noncumulative exact-pair record")
    first = oracle.get("first_separating_depth")
    if oracle.get("distinguished") is True and type(first) is int:
        first_depth = _depth(first)
        _require(first_depth <= requested_depth, "separating depth exceeds request")
        _require(result.get("distinguished") is True, "top-level verdict mismatch")
        _require(oracle.get("completed_depth") == first_depth, "completed depth mismatch")
        levels = oracle.get("levels")
        _require(
            isinstance(levels, list) and len(levels) == first_depth + 1,
            "missing depth levels",
        )
        _require(all(isinstance(row, Mapping) for row in levels), "malformed depth level")
        _require(
            [row.get("depth") for row in levels] == list(range(first_depth + 1)),
            "bad level sequence",
        )
        prior = levels[:first_depth]
        separating_comparison = levels[first_depth].get("comparison")
        _require(isinstance(separating_comparison, Mapping), "missing separating comparison")
        _require(separating_comparison.get("exact") is True, "nonexact separating comparison")
        _require(
            separating_comparison.get("distinguished") is True,
            "separating comparison verdict mismatch",
        )
        _require(
            separating_comparison.get("stable") is False,
            "separating comparison cannot be stable",
        )
        _require(
            separating_comparison.get("stop_reason") == "distinguished",
            "separating comparison stop reason mismatch",
        )
        prior_stable = all(
            isinstance(row.get("comparison"), Mapping)
            and row["comparison"].get("exact") is True
            and row["comparison"].get("distinguished") is False
            and row["comparison"].get("stable") is True
            and row["comparison"].get("stop_reason") == "stable"
            for row in prior
        )
        kind: EvidenceKind = "exact_minimum" if prior_stable else "upper_bound"
        return _evidence(record, kind, depth=first_depth, bound=first_depth), "accepted"

    if oracle.get("distinguished") is not False:
        return None, "incomplete_exact_pair"
    _require(first is None, "nonseparating oracle has a separating depth")
    _require(result.get("distinguished") is False, "top-level verdict mismatch")
    _require(oracle.get("completed_depth") == requested_depth, "exact run did not complete depth")
    levels = oracle.get("levels")
    _require(
        isinstance(levels, list) and len(levels) == requested_depth + 1,
        "missing depth levels",
    )
    _require(
        [row.get("depth") for row in levels] == list(range(requested_depth + 1)),
        "bad level sequence",
    )
    for row in levels:
        comparison = row.get("comparison")
        _require(isinstance(comparison, Mapping), "missing exact level comparison")
        _require(comparison.get("exact") is True, "nonexact level comparison")
        _require(comparison.get("distinguished") is False, "inconsistent level verdict")
        _require(comparison.get("stable") is True, "finite-round equality is inconclusive")
        _require(comparison.get("stop_reason") == "stable", "non-stable equality is inconclusive")
    return (
        _evidence(
            record,
            "lower_bound",
            depth=requested_depth,
            bound=requested_depth + 1,
        ),
        "accepted",
    )


def _extract_orbital(record: ValidatedRecord) -> tuple[Evidence | None, str]:
    payload = record.payload
    result = payload.get("result")
    settings = payload.get("settings")
    if not isinstance(result, Mapping) or not isinstance(settings, Mapping):
        return None, "incomplete_orbital_record"
    depth = _depth(result.get("depth"))
    _require(settings.get("depth") == depth, "settings and result depths disagree")
    if settings.get("mode") is not None:
        _require(settings["mode"] == result.get("mode"), "settings and result modes disagree")
    comparison = result.get("comparison")
    if not isinstance(comparison, Mapping):
        return None, "resource_or_runtime_limit"
    mode = result.get("mode")
    if comparison.get("exact_positive_certificate") is True:
        _require(result.get("status") == "ok", "positive certificate did not complete")
        _require(result.get("distinguished") is True, "positive certificate verdict mismatch")
        _require(comparison.get("distinguished") is True, "positive comparison verdict mismatch")
        claim = json.dumps(_exactness_declaration(payload), sort_keys=True).lower()
        _require(
            "exact positive" in claim or "exact-positive" in claim,
            "exact-positive claim missing",
        )
        return _evidence(record, "upper_bound", depth=depth, bound=depth), "accepted"

    if mode == "positive-scan":
        return None, "positive_scan_equality_inconclusive"
    if result.get("status") != "ok":
        return None, "resource_or_runtime_limit"
    claim = _exactness_claim(payload)
    _require("exact ordered-pair 2-fwl" in claim, "exact nonseparation claim missing")
    if (
        result.get("distinguished") is False
        and comparison.get("distinguished") is False
        and comparison.get("stable") is True
        and comparison.get("stop_reason") == "stable"
    ):
        return _evidence(record, "lower_bound", depth=depth, bound=depth + 1), "accepted"
    return None, "finite_round_equality_inconclusive"


def _extract_exact_aligned(record: ValidatedRecord) -> tuple[Evidence | None, str]:
    payload = record.payload
    result = payload.get("result")
    settings = payload.get("settings")
    if not isinstance(result, Mapping) or not isinstance(settings, Mapping):
        return None, "incomplete_exact_aligned_record"
    depth = _depth(result.get("depth"))
    _require(settings.get("depth") == depth, "settings and result depths disagree")
    comparison = result.get("comparison")
    _require(isinstance(comparison, Mapping), "exact-aligned comparison missing")
    claim = _exactness_claim(payload)
    if (
        comparison.get("status") == "exact_nonseparation"
        and comparison.get("distinguished") is False
        and comparison.get("exact_positive_certificate") is False
        and comparison.get("stable") is True
        and "exact ordered-pair 2-fwl nonseparation" in claim
    ):
        return _evidence(record, "lower_bound", depth=depth, bound=depth + 1), "accepted"
    return None, "incomplete_exact_aligned_record"


def _extract_cycle(
    record: ValidatedRecord,
    *,
    backbone_content_sha256: str,
) -> tuple[Evidence | None, str]:
    payload = record.payload
    config = payload.get("config")
    comparison = payload.get("comparison")
    if not isinstance(config, Mapping) or not isinstance(comparison, Mapping):
        return None, "incomplete_cycle_record"
    _require(
        payload.get("backbone_manifest_content_sha256") == backbone_content_sha256,
        "backbone manifest binding mismatch",
    )
    _require(
        config.get("backbone_manifest_content_sha256") == backbone_content_sha256,
        "config backbone manifest binding mismatch",
    )
    certificate_sha = payload.get("certificate_evidence_sha256")
    if certificate_sha is not None:
        _require(_is_sha256(certificate_sha), "invalid certificate evidence digest")
        _require(
            certificate_sha == _certificate_evidence_sha256(payload),
            "certificate evidence digest mismatch",
        )
    if payload.get("status") != "completed":
        return None, "resource_or_runtime_limit"
    depth = _depth(config.get("depth"))
    claim = _exactness_claim(payload)
    if (
        comparison.get("exact_positive_certificate") is True
        and comparison.get("distinguished") is True
        and ("exact positive" in claim or "exact-positive" in claim)
    ):
        return _evidence(record, "upper_bound", depth=depth, bound=depth), "accepted"
    return None, "noncertificate_cycle_outcome"


def extract_evidence(
    record: ValidatedRecord,
    *,
    backbone_content_sha256: str,
) -> tuple[Evidence | None, str]:
    """Interpret one validated record using only schema-specific implications."""

    if record.schema == EXACT_PAIR_SCHEMA:
        return _extract_exact_pair(record)
    if record.schema in ORBITAL_SCHEMAS:
        return _extract_orbital(record)
    if record.schema == EXACT_ALIGNED_SCHEMA:
        return _extract_exact_aligned(record)
    if record.schema in CYCLE_SCHEMAS:
        return _extract_cycle(record, backbone_content_sha256=backbone_content_sha256)
    raise RecordRejected("unsupported schema")


def _load_backbone_manifest(results_root: Path) -> str:
    path = results_root / BACKBONE_MANIFEST
    payload = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(payload, dict), "backbone manifest must be an object")
    _require(payload.get("content_sha256") == content_sha256(payload), "backbone content mismatch")
    _require(payload.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "backbone dataset mismatch")
    return str(payload["content_sha256"])


def _better_lower(candidate: Evidence, current: Evidence | None) -> bool:
    return current is None or (candidate.bound, candidate.path) > (current.bound, current.path)


def _better_upper(candidate: Evidence, current: Evidence | None) -> bool:
    return current is None or (candidate.bound, candidate.path) < (current.bound, current.path)


def _combine(events: list[Evidence]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    grouped: dict[int, list[Evidence]] = {index: [] for index in range(BREC_MAIN_PAIR_COUNT)}
    for event in events:
        grouped[event.index].append(event)

    rows: list[dict[str, Any]] = []
    selected: dict[str, Evidence] = {}
    for index in range(BREC_MAIN_PAIR_COUNT):
        lower = 0
        upper: int | None = None
        lower_evidence: Evidence | None = None
        upper_evidence: Evidence | None = None
        for event in grouped[index]:
            if (
                event.kind in {"lower_bound", "exact_minimum"}
                and event.bound >= lower
                and (event.bound > lower or _better_lower(event, lower_evidence))
            ):
                lower = event.bound
                lower_evidence = event
            if (
                event.kind in {"upper_bound", "exact_minimum"}
                and (upper is None or event.bound <= upper)
                and (upper is None or event.bound < upper or _better_upper(event, upper_evidence))
            ):
                upper = event.bound
                upper_evidence = event
        if upper is not None and lower > upper:
            raise ValueError(f"contradictory depth evidence for BREC pair {index}: {lower}>{upper}")

        if upper is not None and lower == upper:
            status = "exact_minimum"
            minimum = lower
            direct = sorted(
                (
                    event
                    for event in grouped[index]
                    if event.kind == "exact_minimum" and event.bound == minimum
                ),
                key=lambda event: event.path,
            )
            if direct:
                lower_evidence = upper_evidence = direct[0]
        elif upper is not None:
            status = "interval"
            minimum = None
        elif lower > 0:
            status = "lower_bound"
            minimum = None
        else:
            status = "unresolved"
            minimum = None
        if lower_evidence is not None:
            selected[lower_evidence.identifier] = lower_evidence
        if upper_evidence is not None:
            selected[upper_evidence.identifier] = upper_evidence
        rows.append(
            {
                "category": category_for_index(index),
                "evidence": {
                    "lower": None if lower_evidence is None else lower_evidence.identifier,
                    "upper": None if upper_evidence is None else upper_evidence.identifier,
                },
                "index": index,
                "lower_bound": lower,
                "minimum_depth": minimum,
                "status": status,
                "subcategory": subcategory_for_index(index),
                "upper_bound": upper,
            }
        )
    evidence_records = {key: selected[key].to_record() for key in sorted(selected)}
    return rows, evidence_records


def build_ledger(
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    repo_root: Path = REPO_ROOT,
    require_live_sources: bool = False,
    retained_exact_minimum_path: Path | None = None,
) -> dict[str, Any]:
    """Audit development and retained pair artifacts, then combine their bounds."""

    results_root = results_root.resolve()
    repo_root = repo_root.resolve()
    backbone_sha = _load_backbone_manifest(results_root)
    counters: Counter[str] = Counter()
    rejected_reasons: Counter[str] = Counter()
    inconclusive_reasons: Counter[str] = Counter()
    live_statuses: Counter[str] = Counter()
    events: list[Evidence] = []
    live_digest_cache: dict[Path, str | None] = {}

    for path in sorted(results_root.rglob("pair_*.json")):
        counters["candidate_pair_records"] += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            rejected_reasons["unreadable_json"] += 1
            continue
        if not isinstance(payload, dict) or payload.get("schema") not in SUPPORTED_SCHEMAS:
            counters["unsupported_records"] += 1
            continue
        try:
            record = validate_record(
                path,
                repo_root=repo_root,
                require_live_sources=require_live_sources,
                live_digest_cache=live_digest_cache,
            )
            counters["provenance_valid_records"] += 1
            live_statuses[record.source_live_status] += 1
            event, reason = extract_evidence(
                record,
                backbone_content_sha256=backbone_sha,
            )
        except RecordRejected as exc:
            rejected_reasons[str(exc)] += 1
            continue
        if event is None:
            inconclusive_reasons[reason] += 1
            continue
        counters["evidence_bearing_records"] += 1
        events.append(event)

    if retained_exact_minimum_path is None:
        retained_exact_minimum_path = repo_root / RETAINED_EXACT_MINIMUM_RELATIVE
    retained_exact_minimum_path = retained_exact_minimum_path.resolve()
    counters["candidate_pair_records"] += 1
    try:
        retained_event = validate_retained_exact_minimum(
            retained_exact_minimum_path,
            repo_root=repo_root,
            require_live_sources=require_live_sources,
            live_digest_cache=live_digest_cache,
        )
    except RecordRejected as exc:
        rejected_reasons[str(exc)] += 1
    else:
        counters["provenance_valid_records"] += 1
        counters["evidence_bearing_records"] += 1
        live_statuses[retained_event.source_live_status] += 1
        events.append(retained_event)

    rows, selected_evidence = _combine(events)
    status_counts = Counter(row["status"] for row in rows)
    exact_depths = Counter(
        str(row["minimum_depth"]) for row in rows if row["status"] == "exact_minimum"
    )
    output_source = source_manifest(SOURCE_PATHS, root=repo_root)
    ledger: dict[str, Any] = {
        "audit": {
            "inconclusive_by_reason": dict(sorted(inconclusive_reasons.items())),
            "record_counts": dict(sorted(counters.items())),
            "rejected_by_reason": dict(sorted(rejected_reasons.items())),
            "source_live_status": dict(sorted(live_statuses.items())),
        },
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "evidence": selected_evidence,
        "pairs": rows,
        "policy": {
            "exact_stable_nonseparation": "at depth d implies minimum_depth >= d+1",
            "exact_three_pebble_nonseparation": (
                "a complete Duplicator strategy at depth d implies minimum_depth >= d+1"
            ),
            "finite_round_equality": "inconclusive",
            "historical_source_manifest": (
                "the internally content-addressed source manifest is mandatory; current-file "
                "mismatch is reported, and is rejected only with --require-live-sources"
            ),
            "positive_certificate": "at depth d implies minimum_depth <= d",
            "retained_two_sided_certificate": (
                "an independently validated lower and upper bound at the same depth "
                "implies an exact minimum"
            ),
            "positive_scan_equality": "inconclusive",
        },
        "schema": SCHEMA,
        "source": output_source,
        "source_sha256": output_source["sha256"],
        "summary": {
            "exact_minimum_by_depth": dict(
                sorted(exact_depths.items(), key=lambda row: int(row[0]))
            ),
            "pairs": BREC_MAIN_PAIR_COUNT,
            "status_counts": dict(sorted(status_counts.items())),
        },
    }
    ledger["content_sha256"] = content_sha256(ledger)
    return ledger


def promote_retained_exact_minimum_into_ledger(
    ledger_path: Path,
    *,
    retained_exact_minimum_path: Path,
    repo_root: Path = REPO_ROOT,
    require_live_sources: bool = True,
) -> dict[str, Any]:
    """Patch only pair 354 into an existing audited ledger.

    This release path deliberately preserves every historical pair row and
    evidence record.  It avoids reinterpreting unrelated scratch results that
    may have appeared below ``results/`` since the base ledger was produced.
    """

    repo_root = repo_root.resolve()
    try:
        base = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecordRejected("base ledger is unreadable") from exc
    _require(isinstance(base, dict), "base ledger must be an object")
    _require(
        base.get("schema") in {"ilg-tower-brec-minimum-depth-ledger-v1", SCHEMA},
        "base ledger schema mismatch",
    )
    _require(base.get("content_sha256") == content_sha256(base), "base ledger digest mismatch")
    _require(base.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "base ledger BREC mismatch")
    pairs = base.get("pairs")
    evidence = base.get("evidence")
    _require(
        isinstance(pairs, list)
        and len(pairs) == BREC_MAIN_PAIR_COUNT
        and [row.get("index") for row in pairs] == list(range(BREC_MAIN_PAIR_COUNT)),
        "base ledger pair table mismatch",
    )
    _require(isinstance(evidence, Mapping), "base ledger evidence table missing")

    event = validate_retained_exact_minimum(
        retained_exact_minimum_path,
        repo_root=repo_root,
        require_live_sources=require_live_sources,
    )
    _require(event.index == 354 and event.bound == 6, "retained event is not pair 354 at six")
    old_row = pairs[354]
    _require(
        type(old_row.get("lower_bound")) is int and old_row["lower_bound"] <= 6,
        "base pair-354 lower bound contradicts the retained minimum",
    )
    _require(
        old_row.get("upper_bound") is None or old_row["upper_bound"] >= 6,
        "base pair-354 upper bound contradicts the retained minimum",
    )

    promoted = deepcopy(base)
    superseded_promotion_ids = {
        identifier
        for identifier, record in promoted["evidence"].items()
        if record.get("schema") == RETAINED_EXACT_MINIMUM_SCHEMA
        and record.get("path") == event.path
    }
    superseded_statuses = Counter(
        promoted["evidence"][identifier].get("source_live_status")
        for identifier in superseded_promotion_ids
    )
    for identifier in superseded_promotion_ids:
        del promoted["evidence"][identifier]
    promoted["evidence"][event.identifier] = event.to_record()
    promoted["pairs"][354] = {
        "category": category_for_index(354),
        "evidence": {"lower": event.identifier, "upper": event.identifier},
        "index": 354,
        "lower_bound": 6,
        "minimum_depth": 6,
        "status": "exact_minimum",
        "subcategory": subcategory_for_index(354),
        "upper_bound": 6,
    }

    policy = promoted.setdefault("policy", {})
    _require(isinstance(policy, dict), "base ledger policy is malformed")
    policy["exact_three_pebble_nonseparation"] = (
        "a complete Duplicator strategy at depth d implies minimum_depth >= d+1"
    )
    policy["retained_two_sided_certificate"] = (
        "an independently validated lower and upper bound at the same depth "
        "implies an exact minimum"
    )
    policy["retained_ledger_promotion"] = (
        "pair 354 is patched from publication evidence; all other historical "
        "rows and evidence records are preserved without rescanning results/"
    )

    count_delta = 1 - len(superseded_promotion_ids)
    counts = promoted["audit"]["record_counts"]
    for key in (
        "candidate_pair_records",
        "evidence_bearing_records",
        "provenance_valid_records",
    ):
        counts[key] = int(counts.get(key, 0)) + count_delta
    live = promoted["audit"]["source_live_status"]
    for status, count in superseded_statuses.items():
        if status is not None:
            live[status] = int(live.get(status, 0)) - count
    live[event.source_live_status] = int(live.get(event.source_live_status, 0)) + 1
    promoted["audit"]["source_live_status"] = {
        status: count for status, count in live.items() if count
    }

    status_counts = Counter(row["status"] for row in promoted["pairs"])
    exact_depths = Counter(
        str(row["minimum_depth"]) for row in promoted["pairs"] if row["status"] == "exact_minimum"
    )
    promoted["summary"] = {
        "exact_minimum_by_depth": dict(sorted(exact_depths.items(), key=lambda item: int(item[0]))),
        "pairs": BREC_MAIN_PAIR_COUNT,
        "status_counts": dict(sorted(status_counts.items())),
    }

    base_content_sha256 = base.get("promotions", [{}])[-1].get(
        "base_ledger_content_sha256", base["content_sha256"]
    )
    promoted["promotions"] = [
        {
            "all_other_evidence_records_preserved": True,
            "all_other_pair_rows_preserved": True,
            "base_ledger_content_sha256": base_content_sha256,
            "evidence_content_sha256": event.identifier,
            "index": 354,
            "mode": "retained_exact_minimum_only",
        }
    ]
    promoted["schema"] = SCHEMA
    output_source = source_manifest(SOURCE_PATHS, root=repo_root)
    promoted["source"] = output_source
    promoted["source_sha256"] = output_source["sha256"]
    promoted.pop("content_sha256", None)
    promoted["content_sha256"] = content_sha256(promoted)

    for index, (before, after) in enumerate(zip(base["pairs"], promoted["pairs"], strict=True)):
        if index != 354:
            _require(before == after, f"promotion changed unrelated pair row {index}")
    for identifier, record in base["evidence"].items():
        if identifier in superseded_promotion_ids:
            continue
        _require(
            promoted["evidence"].get(identifier) == record,
            f"promotion changed historical evidence {identifier}",
        )
    return promoted


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--promote-retained-only",
        action="store_true",
        help="patch only retained pair-354 evidence into the existing output ledger",
    )
    parser.add_argument(
        "--retained-exact-minimum",
        type=Path,
        default=REPO_ROOT / RETAINED_EXACT_MINIMUM_RELATIVE,
    )
    parser.add_argument(
        "--require-live-sources",
        action="store_true",
        help="reject records whose current source files differ from their frozen manifests",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.promote_retained_only:
        ledger = promote_retained_exact_minimum_into_ledger(
            args.output,
            retained_exact_minimum_path=args.retained_exact_minimum,
            repo_root=REPO_ROOT,
            require_live_sources=True,
        )
    else:
        ledger = build_ledger(
            results_root=args.results_root,
            repo_root=REPO_ROOT,
            require_live_sources=args.require_live_sources,
            retained_exact_minimum_path=args.retained_exact_minimum,
        )
    atomic_write_json(args.output, ledger)
    print(json.dumps(ledger["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
