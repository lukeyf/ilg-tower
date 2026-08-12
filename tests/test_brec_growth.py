from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import networkx as nx
import pytest

from experiments._provenance import canonical_sha256, content_sha256
from experiments.brec.audit_growth import (
    _exact_fwl_resources,
    _nearest_rank,
    _summary,
    analytic_orders_through_three,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_CATEGORIES,
    BREC_FINE_SUBCATEGORIES,
    BREC_MAIN_CATEGORIES,
    category_for_index,
    select_main_indices,
    subcategory_for_index,
)
from experiments.brec.growth import materialized_growth, next_line_counts
from experiments.brec.run_exact import (
    _effective_vertex_cap,
    _evaluate_pair,
    _load_valid_pair,
    _pair_path,
    _summarize,
    _write_pair,
)
from experiments.brec.run_exact import (
    main as run_exact_main,
)
from experiments.neural.config import load_neural_config
from experiments.neural.plan import _plan_pair
from ilg_tower.graphs import index_graph

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_official_brec_categories_are_a_contiguous_partition() -> None:
    assert [(row.name, row.start, row.end) for row in BREC_MAIN_CATEGORIES] == [
        ("Basic", 0, 60),
        ("Regular", 60, 160),
        ("Extension", 160, 260),
        ("CFI", 260, 360),
        ("4-Vertex_Condition", 360, 380),
        ("Distance_Regular", 380, 400),
    ]
    assert BREC_CATEGORIES[-1].name == "Reliability"
    assert BREC_CATEGORIES[-1].end == 800
    assert sum(category.size for category in BREC_MAIN_CATEGORIES) == 400
    assert sum(category.size for category in BREC_FINE_SUBCATEGORIES) == 400
    assert category_for_index(339) == "CFI"
    assert category_for_index(340) == "CFI"
    assert subcategory_for_index(339) == "CFI_3WL"
    assert subcategory_for_index(340) == "CFI_4WL"
    assert category_for_index(399) == "Distance_Regular"
    assert category_for_index(400) == "Reliability"
    assert BREC_ARTIFACT_SHA256 == (
        "f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208"
    )


def test_brec_category_selection_is_stable_and_checked() -> None:
    assert select_main_indices(start=315, end=345, categories=("CFI",)) == tuple(range(315, 345))
    with pytest.raises(ValueError, match="unknown BREC categories"):
        select_main_indices(categories=("CFI_3WL",))
    with pytest.raises(IndexError):
        category_for_index(800)
    with pytest.raises(IndexError):
        subcategory_for_index(800)


def test_line_count_identity_covers_star_and_isolates() -> None:
    assert next_line_counts((3, 1, 1, 1, 0, 0)) == (3, 3)
    assert next_line_counts((2, 2, 2)) == (3, 3)
    with pytest.raises(ValueError, match="even"):
        next_line_counts((2, 1))


def test_analytic_orders_match_materialized_star_triangle_and_isolates() -> None:
    star = nx.Graph([(0, 1), (0, 2), (0, 3)])
    star.add_nodes_from((4, 5))
    triangle = nx.cycle_graph(3)
    assert analytic_orders_through_three(star) == (6, 3, 3, 3)
    assert analytic_orders_through_three(triangle) == (3, 3, 3, 3)


def test_analytic_orders_reject_non_simple_roots() -> None:
    looped = nx.Graph()
    looped.add_edge(0, 0)
    with pytest.raises(ValueError, match="simple loopless"):
        analytic_orders_through_three(looped)

    parallel = nx.MultiGraph()
    parallel.add_edges_from(((0, 1), (0, 1)))
    with pytest.raises(ValueError, match="simple loopless"):
        analytic_orders_through_three(parallel)


def test_arbitrary_precision_audit_matches_backend_counts_in_materialized_range() -> None:
    from ilg_tower.growth import estimate_fwl_resources

    for vertices in (0, 1, 7):
        for paper_k in (3, 4, 5):
            analytic = _exact_fwl_resources(vertices, paper_k=paper_k)
            materialized = estimate_fwl_resources(vertices, paper_k=paper_k).to_dict()
            assert {key: analytic[key] for key in materialized} == materialized


def test_growth_summary_uses_standard_median_and_nearest_rank() -> None:
    records = [
        {
            "category": "Basic",
            "left": {"orders": [2, 3, 4, 5]},
            "right": {"orders": [4, 5, 6, 7]},
        }
    ]
    summary = _summary(records, 3)
    assert summary["by_depth"][0]["median_vertices"] == 3
    assert _nearest_rank(list(range(1, 11)), 0.9) == 9
    assert _nearest_rank(list(range(1, 11)), 0.95) == 10
    assert summary["truncated_graphs"] == 0
    assert summary["root_paper4_vs_ilgr_paper3_structural_proxies"][0]["scope"].startswith(
        "exact structural"
    )


def test_cubic_prism_growth_matches_regular_recurrence() -> None:
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    rows = materialized_growth(index_graph(edges, nodes=range(8)), 2)
    assert [row.vertices for row in rows] == [8, 12, 24]
    assert [row.max_degree for row in rows] == [3, 4, 6]
    assert [row.pair_states for row in rows] == [64, 144, 576]
    assert [row.replacement_messages for row in rows] == [512, 1728, 13824]


def test_neural_configs_are_honest_strict_and_content_addressed(tmp_path: Path) -> None:
    legacy = load_neural_config(REPO_ROOT / "configs/brec_neural_legacy_manifest.toml")
    optimized_path = REPO_ROOT / "configs/brec_neural_optimized.toml"
    optimized = load_neural_config(optimized_path)
    assert legacy.status == "legacy_verified_manifest"
    assert legacy.model is None
    assert legacy.legacy is not None
    assert (legacy.legacy.verified_score, legacy.legacy.verified_total) == (359, 400)
    assert not legacy.legacy.executor_ported
    assert optimized.status == "exploratory"
    assert optimized.model is not None
    assert optimized.model.backend == "bilinear"
    assert optimized.model.activation_name == "sine"
    assert optimized.tower.adaptive_depth
    assert legacy.sha256 == canonical_sha256(legacy.to_dict())

    invalid = tmp_path / "invalid.toml"
    invalid.write_text(
        optimized_path.read_text(encoding="utf-8").replace(
            'backend = "bilinear"', 'backend = "g2n2"'
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="backend must be one of"):
        load_neural_config(invalid)

    unsupported_k = tmp_path / "unsupported-k.toml"
    unsupported_k.write_text(
        optimized_path.read_text(encoding="utf-8").replace("paper_k = 3", "paper_k = 4"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="supports exactly paper_k=3"):
        load_neural_config(unsupported_k)


def test_neural_planner_selects_longest_prefix_before_materializing_overflow() -> None:
    config = load_neural_config(REPO_ROOT / "configs/brec_neural_optimized.toml")
    tower = replace(
        config.tower,
        max_vertices=10,
        max_line_edges=1_000,
        max_tuple_states=1_000_000,
        max_replacement_messages=1_000_000_000,
    )
    config = replace(config, tower=tower)
    complete = nx.complete_graph(5)
    plan = _plan_pair(0, complete, complete, config=config)
    assert plan["accepted_depths"] == [0, 1]
    assert plan["selected_max_depth"] == 1
    assert plan["rejected_depths"] == {"2": "vertex budget", "3": "blocked by prefix"}
    assert len(plan["growth"]["left"]) == 2
    assert plan["preflight"]["2"]["vertices"] == [30, 30]


def test_finite_round_nonseparation_is_unresolved() -> None:
    task = {
        "index": 0,
        "category": "Basic",
        "subcategory": "Basic",
        "left_nodes": (0, 1, 2),
        "left_edges": ((0, 1), (1, 2)),
        "right_nodes": (0, 1, 2),
        "right_edges": ((0, 1), (1, 2)),
        "settings": {
            "signature": "cumulative",
            "paper_k": 3,
            "line_depth": 0,
            "rounds": 0,
            "early_stop": True,
        },
        "limits": {},
    }
    result = _evaluate_pair(task)
    assert result["status"] == "round_limit"
    assert result["distinguished"] is None


def test_exact_summary_separates_missing_records_from_unresolved_records() -> None:
    results = [
        {
            "index": 0,
            "category": "Basic",
            "status": "ok",
            "distinguished": True,
        },
        {
            "index": 1,
            "category": "Basic",
            "status": "round_limit",
            "distinguished": None,
        },
    ]
    summary = _summarize(results, expected_pairs=3)
    assert summary["missing_pairs"] == 1
    assert summary["unresolved"] == 1
    assert summary["records_complete"] is False
    assert summary["resolved_complete"] is False
    assert summary["complete"] is False


def test_exact_cli_rejects_invalid_resource_limits_before_dataset_access() -> None:
    with pytest.raises(ValueError, match="--max-states must be a positive integer"):
        run_exact_main(["--max-states", "0"])


def test_brec_vertex_cap_applies_lookup_bound_only_to_known_multiset_routes() -> None:
    common = {
        "max_vertices": 100,
        "max_states": 10_000,
        "max_color_lookups": 108,
    }
    assert _effective_vertex_cap(paper_k=3, pair_kernel="count", **common) == 100
    assert _effective_vertex_cap(paper_k=3, pair_kernel="adaptive", **common) == 100
    assert _effective_vertex_cap(paper_k=3, pair_kernel="multiset", **common) == 3
    assert _effective_vertex_cap(paper_k=4, pair_kernel="count", **common) == 2


def test_exact_pair_cache_validates_identity_settings_and_status(tmp_path: Path) -> None:
    settings = {"rounds": None, "paper_k": 3}
    digest = canonical_sha256(settings)
    source = {"files": {}, "sha256": "a" * 64}
    selection = {"indices": [0], "expected_pairs": 1}
    result = {
        "index": 0,
        "category": "Basic",
        "subcategory": "Basic",
        "status": "ok",
        "distinguished": False,
        "elapsed_seconds": 0.1,
        "runtime": {"python": "test"},
        "oracle": {"stable": True},
    }
    _write_pair(
        tmp_path,
        result,
        settings=settings,
        settings_sha256=digest,
        source=source,
        experiment={"id": "test", "claim_scope": "diagnostic"},
        config=None,
        config_sha256=None,
        selection=selection,
    )
    path = _pair_path(tmp_path, 0)
    assert (
        _load_valid_pair(
            path,
            expected_index=0,
            expected_category="Basic",
            expected_subcategory="Basic",
            settings=settings,
            settings_sha256=digest,
            source_sha256=source["sha256"],
            config_sha256=None,
        )
        == result
    )
    assert (
        _load_valid_pair(
            path,
            expected_index=1,
            expected_category="Basic",
            expected_subcategory="Basic",
            settings=settings,
            settings_sha256=digest,
            source_sha256=source["sha256"],
            config_sha256=None,
        )
        is None
    )

    _write_pair(
        tmp_path,
        {**result, "status": "error", "distinguished": None, "error": "boom"},
        settings=settings,
        settings_sha256=digest,
        source=source,
        experiment={"id": "test", "claim_scope": "diagnostic"},
        config=None,
        config_sha256=None,
        selection=selection,
    )
    assert (
        _load_valid_pair(
            path,
            expected_index=0,
            expected_category="Basic",
            expected_subcategory="Basic",
            settings=settings,
            settings_sha256=digest,
            source_sha256=source["sha256"],
            config_sha256=None,
        )
        is None
    )


def test_record_hash_ignores_only_self_digest() -> None:
    record = {"schema": "test-v1", "value": [1, 2, 3]}
    digest = content_sha256(record)
    assert content_sha256({**record, "content_sha256": digest}) == digest
