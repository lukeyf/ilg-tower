"""Known group orders and retained finite counting bounds, without GPU work."""

import json
from pathlib import Path

import networkx as nx
import pytest

pytest.importorskip("pynauty")
pytest.importorskip("sympy")
pytest.importorskip("torch")

from experiments._provenance import content_sha256  # noqa: E402
from experiments.neural.orbital_lower_bound_census import exact_root_group  # noqa: E402


@pytest.mark.parametrize(
    ("graph", "expected"),
    [
        (nx.path_graph(8), 2),
        (nx.cycle_graph(5), 10),
        (nx.complete_graph(5), 120),
        (nx.frucht_graph(), 1),
    ],
)
def test_exact_generator_group_order_on_known_groups(graph, expected):
    result = exact_root_group(graph)
    assert result["exact_group_order"] == expected
    assert result["each_generator_verified_against_root_edges"]


def test_retained_order_bound_uses_exact_integer_ceiling_and_correct_byte_units():
    path = Path(__file__).resolve().parents[1] / (
        "publication/evidence/autodl_r3_orbital_lower_bounds_v1.json"
    )
    record = json.loads(path.read_text())
    assert record["content_sha256"] == content_sha256(record)
    assert record["summary"]["completed_graphs"] == 118
    for row in record["rows"]:
        n = row["orders_depth_0_to_3"][3]
        group = row["exact_group_order"]
        lower = row["pair_orbit_lower_bound"]
        assert (lower - 1) * group < n * n <= lower * group
        assert row["one_float32_channel_lower_bytes"] == 4 * lower
        assert row["one_float64_channel_lower_bytes"] == 8 * lower
        assert row["float32_width32_lower_bytes"] == 128 * lower
        assert row["full_line_automorphism_lifting_applicable"]
    worst = next(row for row in record["rows"] if (row["pair_index"], row["side"]) == (363, 0))
    assert worst["one_float32_channel_lower_bytes"] == 1_220_054_773_616
