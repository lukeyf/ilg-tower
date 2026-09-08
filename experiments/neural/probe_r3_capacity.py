"""Audit all 400 fixed-depth-three BREC cells against a specified byte budget.

This dependency-free audit reuses content-addressed size and group certificates.
It measures no GPU workload and never labels a cell as a measured training fit.
The bounds concern one pair-state activation on the larger side of each pair;
even sequential branch replay cannot remove this particular storage requirement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments._provenance import atomic_write_json, content_sha256, source_manifest

ROOT = Path(__file__).resolve().parents[2]
DATASET_SHA256 = "f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208"
GROWTH_PATH = ROOT / "publication/evidence/brec_growth_v1.json"
ORBITAL_PATH = ROOT / "publication/evidence/autodl_r3_orbital_lower_bounds_v1.json"
FINITE_LAYER_PATH = ROOT / "publication/evidence/brec_depth1_four_layer_obstructions_v1.json"
ELEMENT_BYTES = {"float32": 4, "bfloat16": 2}


def read_checked(path: Path) -> dict:
    result = json.loads(path.read_text())
    if result.get("content_sha256") != content_sha256(result):
        raise ValueError(f"Invalid content digest: {path}")
    return result


def prepare_rows(growth: dict, orbital: dict) -> list[dict]:
    """Cross-check exact sizes and the scope of every imported orbital bound."""
    if (
        growth.get("dataset", {}).get("sha256") != DATASET_SHA256
        or orbital.get("dataset_sha256") != DATASET_SHA256
    ):
        raise ValueError("Input certificates must use the pinned BREC artifact")
    source_rows = growth["results"]
    if len(source_rows) != 400 or {r["index"] for r in source_rows} != set(range(400)):
        raise ValueError("Carrier-size certificate must cover exactly 400 distinct pairs")
    by_pair = {row["index"]: row for row in source_rows}
    groups = {}
    for row in orbital["rows"]:
        key = (row["pair_index"], row["side"])
        if key in groups or key[0] not in by_pair or key[1] not in (0, 1):
            raise ValueError("Invalid or duplicate orbital graph record")
        if row["status"] != "completed":
            continue
        if not all(
            row.get(field) is True
            for field in (
                "root_connected",
                "root_simple",
                "full_line_automorphism_lifting_applicable",
                "each_generator_verified_against_root_edges",
            )
        ):
            raise ValueError("Full line-automorphism lifting is not certified")
        side_name = ("left", "right")[key[1]]
        levels = by_pair[key[0]][side_name]["levels"]
        orders = [level["vertices"] for level in levels[:4]]
        if row["orders_depth_0_to_3"] != orders or min(orders[:3]) < 5:
            raise ValueError("Orbital certificate and carrier sizes disagree")
        group = row["exact_group_order"]
        if not isinstance(group, int) or isinstance(group, bool) or group < 1:
            raise ValueError("Group orders must be positive integers")
        lower = (orders[3] ** 2 + group - 1) // group
        if row["pair_orbit_lower_bound"] != lower:
            raise ValueError("Orbital certificate has an invalid integer ceiling")
        groups[key] = (group, lower)

    rows = []
    for index, row in sorted(by_pair.items()):
        sides = []
        for side, name in enumerate(("left", "right")):
            levels = row[name]["levels"]
            if [level["depth"] for level in levels[:4]] != list(range(4)):
                raise ValueError("Carrier certificate must include depths zero through three")
            orders = [level["vertices"] for level in levels[:4]]
            if any(not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in orders):
                raise ValueError("Carrier orders must be nonnegative integers")
            group, lower = groups.get((index, side), (None, int(orders[3] > 0)))
            sides.append(
                {
                    "side": side,
                    "orders_depth_0_to_3": orders,
                    "dense_pair_states": orders[3] ** 2,
                    "certified_group_order": group,
                    "orbital_pair_states_lower_bound": lower,
                    "orbital_pair_states_upper_bound": orders[3] ** 2,
                    "orbital_bound_source": "full_root_group" if group else "nonempty_carrier",
                }
            )
        rows.append({"pair_index": index, "category": row["category"], "sides": sides})
    return rows


def summarize_configuration(rows: list[dict], *, budget_bytes: int, width: int, dtype: str) -> dict:
    if budget_bytes <= 0 or width <= 0:
        raise ValueError("Budget and width must be positive")
    factor = ELEMENT_BYTES[dtype] * width
    dense_excluded, orbital_excluded, orbital_undetermined = [], [], []
    for row in rows:
        upper = max(side["dense_pair_states"] for side in row["sides"]) * factor
        lower = max(side["orbital_pair_states_lower_bound"] for side in row["sides"]) * factor
        if upper > budget_bytes:
            dense_excluded.append(row["pair_index"])
        if lower > budget_bytes:
            orbital_excluded.append(row["pair_index"])
        elif upper > budget_bytes:
            orbital_undetermined.append(row["pair_index"])
    return {
        "dtype": dtype,
        "width": width,
        "element_bytes": ELEMENT_BYTES[dtype],
        "dense_single_activation_excluded_count": len(dense_excluded),
        "dense_single_activation_excluded_pairs": dense_excluded,
        "orbital_single_activation_excluded_count": len(orbital_excluded),
        "orbital_single_activation_excluded_pairs": orbital_excluded,
        "orbital_single_activation_undetermined_count": len(orbital_undetermined),
        "orbital_single_activation_undetermined_pairs": orbital_undetermined,
        "single_activation_upper_bound_within_budget_count": len(rows) - len(dense_excluded),
        "training_fit_status": "unmeasured for every pair; all non-excluded peaks remain unknown",
        "width_one_layernorm_warning": width == 1,
    }


def run_audit(
    *, budget_bytes: int = 96_000_000_000, widths: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
):
    growth, orbital, finite = [
        read_checked(path) for path in (GROWTH_PATH, ORBITAL_PATH, FINITE_LAYER_PATH)
    ]
    if finite["dataset_sha256"] != DATASET_SHA256:
        raise ValueError("Finite-layer certificate uses a different dataset")
    rows = prepare_rows(growth, orbital)
    configurations = [
        summarize_configuration(rows, budget_bytes=budget_bytes, width=width, dtype=dtype)
        for dtype in ELEMENT_BYTES
        for width in widths
    ]
    return {
        "schema": "ilg-tower-fixed-r3-capacity-v1",
        "dataset_sha256": DATASET_SHA256,
        "line_depth": 3,
        "pair_count": len(rows),
        "budget_bytes": budget_bytes,
        "budget_decimal_gb": budget_bytes / 10**9,
        "budget_binary_gib": budget_bytes / 2**30,
        "scope": "representation storage bounds only; not a CUDA measurement or neural score",
        "memory_scope": (
            "one graph side, one width-h pair activation; excludes gradients, extra activations, "
            "root branch, metadata, indices, temporary workspaces, allocator and CUDA overhead"
        ),
        "layer_scope": (
            "The one-activation lower bound applies at every positive layer count. "
            "Checkpointing, branch replay and batch accumulation do not remove this state. "
            "This is not an algorithm-independent lower bound: finite-round class compression, "
            "offloading or a different executor may avoid storing the complete orbital state."
        ),
        "precision_scope": (
            "BF16 entries assume every feature in this one tensor uses two bytes; "
            "they do not assert BF16 support, accuracy or a twofold reduction in total peak memory."
        ),
        "certified_full_group_graphs": sum(
            side["certified_group_order"] is not None for row in rows for side in row["sides"]
        ),
        "unmeasured_training_pairs": 400,
        "separation_caveats": {
            "width_one_layernorm": (
                "LayerNorm over one feature maps every finite input to its learned bias. "
                "With width one the normalized interaction states lose their structural signal; "
                "the all-layer initialization readout can still retain atomic size/edge counts. "
                "Width one with LayerNorm is therefore not a sound separation-preserving fallback."
            ),
            "smaller_width": "No measured score-loss estimate is provided; capacity may decrease.",
            "fewer_layers": (
                "Interaction depth upper-bounds the WL rounds accessible to the present encoders. "
                "The retained obstruction is at line depth one, not line depth three."
            ),
            "retained_line_depth_one_obstruction": {
                "backbones": ["ppgnpp", "g2n2"],
                "neural_layers": 4,
                "stable_ceiling": finite["stable_depth1_ceiling"],
                "finite_layer_ceiling_upper_bound": finite["four_layer_ceiling"],
                "witness_pairs": finite["pair_indices"],
                "scope": finite["scope"],
            },
            "line_depth_three_score_prediction": None,
        },
        "configurations": configurations,
        "rows": rows,
        "input_content_sha256": {
            str(path.relative_to(ROOT)): record["content_sha256"]
            for path, record in zip(
                (GROWTH_PATH, ORBITAL_PATH, FINITE_LAYER_PATH),
                (growth, orbital, finite),
                strict=True,
            )
        },
        "source_manifest": source_manifest(
            [Path(__file__), "experiments/_provenance.py"], root=ROOT
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-bytes", type=int, default=96_000_000_000)
    parser.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument(
        "--output", type=Path, default=ROOT / "publication/evidence/r3_capacity_96gb_v1.json"
    )
    args = parser.parse_args(argv)
    record = run_audit(budget_bytes=args.budget_bytes, widths=tuple(args.widths))
    atomic_write_json(args.output, record)
    print(f"All 400 pairs at r=3; budget {args.budget_bytes:,} bytes; no GPU fits measured")
    print("dtype width dense_excluded orbital_excluded orbital_single_state_unknown")
    for row in record["configurations"]:
        print(
            row["dtype"],
            row["width"],
            row["dense_single_activation_excluded_count"],
            row["orbital_single_activation_excluded_count"],
            row["orbital_single_activation_undetermined_count"],
        )
    print(f"Receipt: {args.output}")


if __name__ == "__main__":
    main()
