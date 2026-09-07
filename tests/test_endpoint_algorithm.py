from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import networkx as nx
import pytest

import ilg_tower.exact as exact
from ilg_tower import (
    compare_ilg_endpoint,
    compare_ilg_tower,
    compare_ilg_wl,
    root_loss_ledger,
)
from ilg_tower.cli import main

Edge = tuple[int, int]


def _cycle(order: int) -> list[Edge]:
    return [(vertex, (vertex + 1) % order) for vertex in range(order)]


def _complete(order: int) -> list[Edge]:
    return [(left, right) for left in range(order) for right in range(left + 1, order)]


@pytest.mark.parametrize(
    ("left", "right", "left_nodes", "right_nodes", "depth"),
    [
        (_cycle(5), _cycle(5), range(5), range(5), 2),
        (_cycle(5), _complete(5), range(5), range(5), 1),
        (
            [(0, 1), (1, 2), (0, 2)],
            [(0, 1), (0, 2), (0, 3)],
            range(4),
            range(4),
            3,
        ),
        ([(0, 1), (1, 2)], [(0, 1), (1, 2), (2, 3)], range(3), range(4), 4),
    ],
)
def test_endpoint_verdict_matches_full_stable_history(
    left: Iterable[Edge],
    right: Iterable[Edge],
    left_nodes: Iterable[int],
    right_nodes: Iterable[int],
    depth: int,
) -> None:
    endpoint = compare_ilg_endpoint(
        left,
        right,
        left_nodes=left_nodes,
        right_nodes=right_nodes,
        max_depth=depth,
    )
    history = compare_ilg_tower(
        left,
        right,
        left_nodes=left_nodes,
        right_nodes=right_nodes,
        max_depth=depth,
        early_stop=False,
    )

    assert endpoint.distinguished == history.distinguished
    assert endpoint.decision_complete
    assert endpoint.wl_depths == (() if endpoint.ledger_distinguished else (depth,))


def test_endpoint_matches_history_on_all_unlabeled_graphs_through_order_four() -> None:
    graphs = [
        nx.convert_node_labels_to_integers(graph)
        for graph in nx.graph_atlas_g()
        if graph.number_of_nodes() <= 4
    ]
    for left_index, left in enumerate(graphs):
        for right in graphs[left_index:]:
            for depth in range(4):
                endpoint = compare_ilg_endpoint(
                    left.edges(),
                    right.edges(),
                    left_nodes=left.nodes(),
                    right_nodes=right.nodes(),
                    max_depth=depth,
                )
                history = compare_ilg_tower(
                    left.edges(),
                    right.edges(),
                    left_nodes=left.nodes(),
                    right_nodes=right.nodes(),
                    max_depth=depth,
                    early_stop=False,
                )
                assert endpoint.distinguished == history.distinguished


def test_root_loss_ledger_counts_claws_paths_and_explicit_isolates() -> None:
    graph = [
        (0, 1),
        (0, 2),
        (0, 3),  # K_1,3
        (4, 5),
        (5, 6),  # P_3
        (7, 8),  # P_2
    ]

    ledger = root_loss_ledger(graph, nodes=range(10), depth=3)

    assert ledger.claw_components == 1
    assert ledger.path_component_multiplicities == (1, 1, 1)
    assert ledger.to_dict()["path_components"] == [
        {"order": 1, "multiplicity": 1},
        {"order": 2, "multiplicity": 1},
        {"order": 3, "multiplicity": 1},
    ]


def test_depth_zero_uses_t0_and_an_empty_ledger() -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    claw = [(0, 1), (0, 2), (0, 3)]
    result = compare_ilg_endpoint(
        triangle,
        claw,
        left_nodes=range(4),
        right_nodes=range(4),
        max_depth=0,
    )

    assert result.left_ledger.path_component_multiplicities == ()
    assert result.left_ledger.claw_components == 0
    assert result.right_ledger.claw_components == 0
    assert not result.ledger_distinguished
    assert result.top_distinguished
    assert result.wl_depths == (0,)
    assert result.wl_invocations[0].carrier_representation == "explicit_graph"


def test_endpoint_ledger_separation_skips_line_construction_and_wl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    implementation = exact._joint_fwl

    def recording_joint_fwl(*args: Any, **kwargs: Any):
        calls.append(kwargs.copy())
        return implementation(*args, **kwargs)

    monkeypatch.setattr(exact, "_joint_fwl", recording_joint_fwl)
    result = exact.compare_ilg_endpoint(
        [(0, 1), (1, 2), (0, 2)],
        [(0, 1), (0, 2), (0, 3)],
        left_nodes=range(4),
        right_nodes=range(4),
        max_depth=3,
        limits=exact.ResourceLimits(max_vertices=1, max_edges=1),
    )

    assert result.ledger_distinguished
    assert not calls
    assert not result.top_computed
    assert result.completed_carrier_depth == 0
    assert result.wl_depths == ()
    assert result.to_dict()["wl_invocation_count"] == 0
    assert result.to_dict()["wl_invocations"] == []


def test_matching_ledgers_invoke_wl_once_at_the_requested_top(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    implementation = exact._joint_fwl

    def recording_joint_fwl(*args: Any, **kwargs: Any):
        calls.append(kwargs.copy())
        return implementation(*args, **kwargs)

    monkeypatch.setattr(exact, "_joint_fwl", recording_joint_fwl)
    result = exact.compare_ilg_endpoint(_cycle(5), _cycle(5), max_depth=2)

    assert not result.ledger_distinguished
    assert len(calls) == 1
    assert calls[0]["paper_k"] == 3
    assert calls[0]["rounds"] is None
    assert result.top_computed
    assert result.completed_carrier_depth == 2
    assert result.wl_depths == (2,)
    assert result.to_dict()["wl_invocation_count"] == 1
    assert [entry["depth"] for entry in result.to_dict()["wl_invocations"]] == [2]


def test_implicit_top_endpoint_rows_match_an_explicit_top_graph() -> None:
    endpoint = compare_ilg_endpoint(_cycle(5), _complete(5), max_depth=1)
    explicit = compare_ilg_wl(_cycle(5), _complete(5), line_depth=1)

    assert endpoint.top_comparison == explicit.comparison
    assert endpoint.wl_invocations[0].carrier_representation == "parent_endpoint_rows"


def test_endpoint_does_not_materialize_the_top_edge_table() -> None:
    star = [(0, leaf) for leaf in range(1, 7)]
    result = compare_ilg_endpoint(
        star,
        star,
        max_depth=1,
        limits=exact.ResourceLimits(max_vertices=10, max_edges=10),
    )

    assert not result.distinguished
    assert result.top_comparison is not None
    assert result.left_levels[-1].vertices == 6
    assert result.left_levels[-1].edges == 15  # reported, but no 15-row edge table is allocated
    assert result.wl_invocations[0].carrier_representation == "parent_endpoint_rows"


def test_endpoint_resource_limit_aborts_instead_of_returning_false_equivalence() -> None:
    with pytest.raises(exact.ResourceLimitError, match="state space"):
        compare_ilg_endpoint(
            _cycle(5),
            _cycle(5),
            max_depth=1,
            limits=exact.ResourceLimits(max_states=24),
        )


def test_endpoint_top_decision_is_exact_across_pair_backends() -> None:
    cycle_six = _cycle(6)
    two_triangles = [
        (0, 1),
        (1, 2),
        (0, 2),
        (3, 4),
        (4, 5),
        (3, 5),
    ]
    results = [
        compare_ilg_endpoint(
            cycle_six,
            two_triangles,
            max_depth=1,
            pair_kernel=exact.PairKernelConfig(backend=backend),
        )
        for backend in ("count", "multiset")
    ]

    assert all(result.top_comparison is not None for result in results)
    assert {(result.distinguished, result.top_distinguished) for result in results} == {
        (True, True)
    }


def test_endpoint_does_not_claim_a_first_separating_depth() -> None:
    result = compare_ilg_endpoint(_cycle(5), _complete(5), max_depth=1)
    payload = result.to_dict()

    assert result.distinguished
    assert not hasattr(result, "first_separating_depth")
    assert "first_separating_depth" not in payload


@pytest.mark.parametrize("paper_k", [4, 5])
def test_endpoint_rejects_dimensions_outside_the_theorem(paper_k: int) -> None:
    with pytest.raises(ValueError, match="only for stable paper_k=3"):
        compare_ilg_endpoint([], [], paper_k=paper_k)


@pytest.mark.parametrize("depth", [True, 1.0])
def test_endpoint_depth_requires_a_genuine_integer(depth: object) -> None:
    with pytest.raises(ValueError, match="max_depth must be an integer"):
        compare_ilg_endpoint([], [], max_depth=depth)  # type: ignore[arg-type]


def test_endpoint_api_has_no_finite_round_escape_hatch() -> None:
    with pytest.raises(TypeError, match="rounds"):
        compare_ilg_endpoint([], [], rounds=1)  # type: ignore[call-arg]


def test_cli_defaults_to_endpoint_and_reports_the_single_wl_depth(tmp_path, capsys) -> None:
    graph = tmp_path / "cycle.json"
    graph.write_text(
        json.dumps({"nodes": list(range(5)), "edges": [list(edge) for edge in _cycle(5)]}),
        encoding="utf-8",
    )

    assert main(["compare", str(graph), str(graph), "--depth", "2"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["algorithm"] == "root-loss-ledger-plus-top"
    assert payload["wl_invocation_count"] == 1
    assert payload["wl_depths"] == [2]


def test_cli_rejects_finite_rounds_for_endpoint(tmp_path) -> None:
    graph = tmp_path / "edge.json"
    graph.write_text('{"nodes":[0,1],"edges":[[0,1]]}', encoding="utf-8")

    with pytest.raises(ValueError, match="finite --rounds"):
        main(["compare", str(graph), str(graph), "--rounds", "1"])

    with pytest.raises(ValueError, match="only to cumulative"):
        main(["compare", str(graph), str(graph), "--no-early-stop"])
