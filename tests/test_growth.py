from __future__ import annotations

import pytest

from ilg_tower.graphs import index_graph
from ilg_tower.growth import estimate_fwl_resources, forecast_growth


def test_star_growth_matches_exact_degree_formula() -> None:
    star = index_graph((0, leaf) for leaf in range(1, 5))
    forecast = forecast_growth(star, 1)
    root, line = forecast.levels

    assert (root.vertices, root.edges) == (5, 4)
    assert root.degree_sum == 8
    assert root.degree_square_sum == 20
    assert root.next_vertices == 4
    assert root.next_edges == 6
    assert (line.vertices, line.edges, line.max_degree) == (4, 6, 3)

    # dbar(LG) = 2*dbar(G)-2 + 2*Var(d)/dbar(G).
    predicted = 2 * root.mean_degree - 2 + 2 * root.degree_variance / root.mean_degree
    assert line.mean_degree == pytest.approx(predicted)


def test_cubic_regular_growth_sequence() -> None:
    complete_four = index_graph((left, right) for left in range(4) for right in range(left + 1, 4))
    forecast = forecast_growth(complete_four, 3)

    assert [level.vertices for level in forecast.levels] == [4, 6, 12, 36]
    assert [level.max_degree for level in forecast.levels] == [3, 4, 6, 10]


def test_cycles_do_not_expand_under_line_transformation() -> None:
    cycle = index_graph((vertex, (vertex + 1) % 7) for vertex in range(7))
    forecast = forecast_growth(cycle, 4)

    assert [level.vertices for level in forecast.levels] == [7] * 5
    assert [level.edges for level in forecast.levels] == [7] * 5


def test_pair_fwl_resource_estimate_uses_paper_indexing() -> None:
    estimate = estimate_fwl_resources(10, paper_k=3)

    assert estimate.arity == 2
    assert estimate.tuple_states == 100
    assert estimate.replacement_messages_per_round == 1_000
    assert estimate.color_lookups_per_round == 2_000
    assert estimate.reference_signature_bytes_upper_bound == 100 * 8 * 21


def test_higher_paper_k_raises_tuple_arity() -> None:
    estimate = estimate_fwl_resources(10, paper_k=4)
    assert estimate.arity == 3
    assert estimate.tuple_states == 1_000
    assert estimate.replacement_messages_per_round == 10_000


def test_invalid_resource_estimate_inputs() -> None:
    with pytest.raises(ValueError, match="integer >= 0"):
        estimate_fwl_resources(-1)
    with pytest.raises(ValueError, match="integer >= 3"):
        estimate_fwl_resources(5, paper_k=2)
    with pytest.raises(ValueError, match="integer >= 3"):
        estimate_fwl_resources(5, paper_k=3.0)  # type: ignore[arg-type]


def test_materialized_resource_estimate_rejects_backend_overflow() -> None:
    with pytest.raises(ValueError, match="index-size"):
        estimate_fwl_resources(2, paper_k=1_000_000)
