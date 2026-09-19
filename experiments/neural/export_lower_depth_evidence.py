"""Recover lower-depth BREC scores from retained logs and verified raw cells.

This is an archival audit, not an experiment runner. It uses only the standard
library and never loads model checkpoints. Input paths are supplied explicitly;
the export contains logical archive paths rather than personal filesystem paths.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath


FIELDS = (
    "status", "model", "depth", "seed", "pair", "passed", "reliable",
    "t2_main", "t2_reliability", "seconds",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def relative_name(name: str) -> str:
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts,
            f"Expected a relative archive path: {name!r}")
    return str(path)


def key_for(record: dict) -> str:
    return (f"{record['model']}/r{record['depth']}/seed{record['seed']}"
            f"/pair{record['pair']:03d}")


def check_score(record: dict) -> None:
    require(record["status"] == "complete", "Incomplete source cell")
    main, own = record["t2_main"], record["t2_reliability"]
    require(math.isfinite(main) and math.isfinite(own), "Nonfinite statistic")
    reliable = own < 72.34
    passed = (main > 72.34 and reliable
              and abs(main - own) > 1e-6 + 1e-5 * abs(own))
    require(record["reliable"] == reliable, "Own-control flag mismatch")
    require(record["passed"] == passed, "Separation flag mismatch")


def build_export(args: argparse.Namespace) -> dict:
    config = read_json(args.config)
    inventory = read_json(args.verified_cells)
    expected = read_json(args.expected_summary)
    source_files = {
        "deployment/config.json": sha256(args.config),
        "lower-depth/verified-cells.json": sha256(args.verified_cells),
        "publication/lower_depth_10seeds_summary.json": sha256(args.expected_summary),
    }
    records: dict[str, dict] = {}
    for path in sorted(args.supervision.glob("*.log")):
        logical_path = f"supervision/{path.name}"
        source_files[logical_path] = sha256(path)
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            require(all(field in record for field in FIELDS),
                    f"Unexpected log record in {logical_path}:{line_number}")
            check_score(record)
            key = key_for(record)
            require(key not in records, f"Duplicate log cell: {key}")
            records[key] = {
                **{field: record[field] for field in FIELDS},
                "evidence_type": "supervisor-log",
                "source": {"file": logical_path, "line": line_number},
            }
    log_cells = len(records)
    overlap = 0
    artifact_files = 0
    gpu_names: Counter[str] = Counter()
    for key, receipt in sorted(inventory.items()):
        relative_name(key)
        snapshot = Path(receipt["directory"])
        # An optional root makes the index usable after moving the archives.
        if args.snapshot_root is not None:
            snapshot = args.snapshot_root / snapshot.name
        cell_dir = snapshot / key
        path = cell_dir / "result.json"
        require(sha256(path) == receipt["result_sha256"],
                f"Raw result checksum mismatch: {key}")
        raw = read_json(path)
        require(key_for(raw) == key, f"Raw result identity mismatch: {key}")
        check_score(raw)
        template_key = f"{raw['model']}:r{raw['depth']}"
        binding = dict(raw["binding"])
        require(binding.pop("pair") == raw["pair"], "Binding pair mismatch")
        require(binding.pop("seed") == raw["seed"], "Binding seed mismatch")
        require(binding == config["expected_binding_templates"][template_key],
                f"Deployment binding mismatch: {key}")
        artifact_hashes = raw["artifacts"]
        for artifact, digest in artifact_hashes.items():
            relative_name(artifact)
            require(sha256(cell_dir / artifact) == digest,
                    f"Raw artifact checksum mismatch: {key}/{artifact}")
            artifact_files += 1
        logical_path = f"lower-depth/{snapshot.name}/{key}/result.json"
        raw_receipt = {
            "file": logical_path,
            "sha256": receipt["result_sha256"],
            "artifact_sha256": artifact_hashes,
        }
        if key in records:
            require(all(records[key][field] == raw[field] for field in FIELDS),
                    f"Log/raw disagreement: {key}")
            overlap += 1
        else:
            records[key] = {
                **{field: raw[field] for field in FIELDS},
                "evidence_type": "raw-result",
                "source": {"file": logical_path},
            }
        records[key]["verified_raw_artifacts"] = raw_receipt
        gpu_names[raw["gpu"]] += 1

    expected_keys: set[str] = set()
    for job in config["jobs"]:
        for pair in job["pairs"]:
            key = key_for({**job, "pair": pair})
            require(key not in expected_keys, f"Duplicate deployment cell: {key}")
            expected_keys.add(key)
    require(set(records) == expected_keys, "Recovered cells differ from deployment")
    groups: dict[str, dict] = {}
    for group, original in sorted(expected["groups"].items()):
        cells = [r for key, r in records.items() if key.startswith(group + "/")]
        completed = len(cells)
        passed = sum(r["passed"] for r in cells)
        reliable = sum(r["reliable"] for r in cells)
        require(completed == original["completed"] == original["total"],
                f"Group completion mismatch: {group}")
        require(passed == original["passed"], f"Group score mismatch: {group}")
        require(completed - passed == original["valid_negative"],
                f"Group negative count mismatch: {group}")
        groups[group] = {
            "completed": completed, "passed": passed, "reliable": reliable,
            "valid_negative": completed - passed,
        }
    require(sum(g["completed"] for g in groups.values()) == len(records),
            "Summary groups do not cover every recovered cell")
    require(len(records) == expected["completed"] == expected["total"],
            "Overall completion mismatch")

    source_manifests = {}

    def retain_manifest(manifest: dict) -> str:
        for filename in manifest["files"]:
            relative_name(filename)
        source_manifests[manifest["sha256"]] = manifest
        return manifest["sha256"]

    deployment_manifest = retain_manifest(config["execution_source_manifest"])
    templates = {}
    for name, binding in sorted(config["expected_binding_templates"].items()):
        template = dict(binding)
        template["source_manifest_id"] = retain_manifest(template.pop("source_manifest"))
        templates[name] = template
    raw_cells = len(inventory)
    return {
        "schema": "ilg-lower-depth-all-cell-evidence-v1",
        "scope": "Completed untrained BREC lower-depth study; 10 seeds, 80 model/depth/seed groups.",
        "evidence_note": (
            "Scores are recovered from original supervisor log lines and hash-verified raw results. "
            "Log-only cells cannot be independently rescored from embeddings using this export. "
            "This audit does not rerun inference or infer missing statistics from group totals."
        ),
        "summary": {
            "completed": len(records),
            "passed": sum(r["passed"] for r in records.values()),
            "reliable": sum(r["reliable"] for r in records.values()),
            "valid_negative": sum(not r["passed"] for r in records.values()),
            "groups": len(groups),
        },
        "verification": {
            "unique_log_cells": log_cells,
            "raw_result_cells_sha256_verified": raw_cells,
            "raw_artifact_files_sha256_verified": artifact_files,
            "overlapping_log_and_raw_cells_exactly_matching": overlap,
            "raw_cells_supplementing_logs": raw_cells - overlap,
            "all_recovered_scores_match_brec_decision_rule": True,
            "all_groups_match_final_supervisor_summary": True,
            "all_raw_bindings_match_deployment_templates": True,
            "all_planned_cell_identities_present_exactly_once": True,
        },
        "archival_status": {
            "per_cell_statistics_locally_recovered": len(records),
            "raw_embedding_and_weight_cells_locally_verified": raw_cells,
            "raw_embedding_and_weight_cells_retrieval_outstanding": len(records) - raw_cells,
            "remote_persistent_archive_manifest_sha256": expected["backup"]["manifest_sha256"],
            "note": (
                "The final supervisor recorded a complete persistent archive on the remote machine. "
                "The remaining raw artifacts were not located in the inspected local backups; "
                "their present remote availability has not been verified."
            ),
        },
        "deployment": {
            "code_commit": config["code_commit"],
            "execution_source_manifest_id": deployment_manifest,
            "seeds": config["seeds"],
            "gpu_from_verified_raw_cells": dict(sorted(gpu_names.items())),
            "binding_templates": templates,
        },
        "source_manifests": source_manifests,
        "source_file_sha256": dict(sorted(source_files.items())),
        "groups": groups,
        "records": [dict(cell_id=key, **records[key]) for key in sorted(records)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervision", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verified-cells", type=Path, required=True)
    parser.add_argument("--snapshot-root", type=Path)
    parser.add_argument("--expected-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = build_export(args)
    serialized = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    require(json.loads(serialized) == evidence, "JSON round-trip mismatch")
    args.output.write_text(serialized)
    print(json.dumps({"summary": evidence["summary"],
                      "verification": evidence["verification"],
                      "raw_artifact_cells_outstanding": evidence["archival_status"][
                          "raw_embedding_and_weight_cells_retrieval_outstanding"]}, indent=2))


if __name__ == "__main__":
    main()
