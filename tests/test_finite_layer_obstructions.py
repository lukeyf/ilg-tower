"""Exact finite-round checks independent of training and BREC data downloads."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from experiments._provenance import content_sha256  # noqa: E402
from experiments.neural.finite_layer_obstructions import (  # noqa: E402
    PAIR_INDICES,
    atomic_colors,
    pair_trace,
)
from ilg_tower.coherent import PairKernelConfig, refine_joint_pair_round  # noqa: E402
from ilg_tower.graphs import GraphResourceError, index_graph  # noqa: E402


def test_exact_round_partition_agrees_with_literal_python_multisets():
    path = index_graph([(0, 1), (1, 2), (2, 3)], nodes=range(4))
    star = index_graph([(0, 1), (0, 2), (0, 3)], nodes=range(4))
    colors = [atomic_colors(path), atomic_colors(star)]
    namespace = {}
    literal = []
    for matrix in colors:
        output = []
        for i in range(4):
            for j in range(4):
                tokens = tuple(sorted((int(matrix[z, j]), int(matrix[i, z])) for z in range(4)))
                signature = (int(matrix[i, j]), tokens)
                output.append(namespace.setdefault(signature, len(namespace)))
        literal.extend(output)
    observed = refine_joint_pair_round(
        colors, 3, config=PairKernelConfig(backend="multiset", row_chunk_size=2)
    )
    actual = np.concatenate([matrix.ravel() for matrix in observed.colors])
    forward, backward = {}, {}
    for expected, value in zip(literal, actual, strict=True):
        assert forward.setdefault(expected, int(value)) == value
        assert backward.setdefault(int(value), expected) == expected
    assert Counter(literal[:16]) != Counter(literal[16:])


def test_relabelled_graphs_have_equal_histograms_at_every_retained_round():
    first = index_graph([(0, 1), (1, 2), (2, 3), (1, 4)], nodes=range(5))
    permutation = [4, 2, 0, 3, 1]
    second = index_graph(
        [(permutation[u], permutation[v]) for u, v in first.endpoints], nodes=range(5)
    )
    assert all(step["histograms_equal"] for step in pair_trace(first, second))


def test_carrier_cap_is_checked_before_dense_allocation():
    oversized = index_graph([], nodes=range(513))
    with pytest.raises(GraphResourceError, match="order cap"):
        atomic_colors(oversized)


def test_retained_obstructions_bind_all_four_roots_and_line_graphs_through_five():
    path = Path(__file__).resolve().parents[1] / (
        "publication/evidence/brec_depth1_four_layer_obstructions_v1.json"
    )
    record = json.loads(path.read_text())
    assert record["content_sha256"] == content_sha256(record)
    assert record["pair_indices"] == list(PAIR_INDICES)
    assert record["stable_depth1_ceiling"] == 359
    assert record["four_layer_ceiling"] == 355
    assert set(PAIR_INDICES) <= set(record["stable_depth1_positive_indices"])
    for pair in record["records"]:
        assert [carrier["line_depth"] for carrier in pair["carriers"]] == [0, 1]
        for carrier in pair["carriers"]:
            assert carrier["first_distinguishing_round"] == 5
            assert [step["round"] for step in carrier["trace"]] == list(range(6))
            for step in carrier["trace"]:
                left, right = step["class_histograms"]
                assert sum(left) == carrier["orders"][0] ** 2
                assert sum(right) == carrier["orders"][1] ** 2
                assert (left == right) == (step["round"] < 5)
                assert step["histograms_equal"] == (left == right)
