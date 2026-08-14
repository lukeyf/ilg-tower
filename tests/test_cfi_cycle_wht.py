from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from experiments.brec.audit_cfi_backbones import standard_cfi_with_coordinates
from experiments.brec.audit_cfi_cycle_wht import (
    cycle_basis_masks,
    fourier_work,
    gf2_rank,
    gf2_row_basis,
    lift_permutation,
    orbit_stabilizers,
    preflight_pair,
    root_cycle_permutation,
)
from experiments.brec.common import BREC_DEFAULT_PATH, load_brec_artifact

REPO_ROOT = Path(__file__).resolve().parents[1]


def _span(basis: tuple[int, ...]) -> set[int]:
    words = {0}
    for row in basis:
        words |= {word ^ row for word in tuple(words)}
    return words


def _edge_set(graph: nx.Graph) -> set[frozenset[int]]:
    return {frozenset((int(left), int(right))) for left, right in graph.edges()}


def _word_image(generators: tuple[np.ndarray, ...], word: int, vertex: int) -> int:
    image = vertex
    for generator_index, permutation in enumerate(generators):
        if (word >> generator_index) & 1:
            image = int(permutation[image])
    return image


def test_gf2_basis_has_same_span_and_expected_rank() -> None:
    rows = (0b10110, 0b01101, 0b11011, 0, 0b00111, 0b10110)
    basis = gf2_row_basis(rows)

    assert basis == gf2_row_basis(list(reversed(rows)))
    assert gf2_rank(rows) == len(basis) == 3
    assert _span(basis) == _span(tuple(row for row in rows if row))
    assert all(
        row.bit_length() > next_row.bit_length()
        for row, next_row in zip(basis, basis[1:], strict=False)
    )


def test_cycle_basis_is_lexicographic_fundamental_basis() -> None:
    # The first three lexicographic edges form the star spanning tree.  Each
    # remaining edge closes the stated tree path.
    edges = ((0, 1), (0, 2), (0, 3), (1, 2), (2, 3))
    basis = cycle_basis_masks(4, edges)

    assert basis == (0b01011, 0b10110)
    assert gf2_rank(basis) == len(edges) - 4 + 1
    for mask in basis:
        degrees = [0] * 4
        for edge_index, (left, right) in enumerate(edges):
            if mask & (1 << edge_index):
                degrees[left] ^= 1
                degrees[right] ^= 1
        assert degrees == [0, 0, 0, 0]


def test_root_cycle_action_is_exact_cfi_automorphism() -> None:
    base = nx.Graph(((0, 1), (0, 2), (1, 2)))
    generated, coordinates, base_edges = standard_cfi_with_coordinates(base, twisted=False)
    cycle_mask = cycle_basis_masks(3, base_edges)[0]
    permutation = root_cycle_permutation(coordinates, base_edges, cycle_mask)

    assert cycle_mask == 0b111
    np.testing.assert_array_equal(permutation[permutation], np.arange(len(permutation)))
    mapped_edges = {
        frozenset((int(permutation[left]), int(permutation[right])))
        for left, right in generated.edges()
    }
    assert mapped_edges == _edge_set(generated)

    coordinate_keys = []
    for record in coordinates:
        if record["kind"] == "port":
            coordinate_keys.append(
                (
                    "port",
                    record["base_vertex"],
                    record["base_edge_index"],
                    record["bit"],
                )
            )
        else:
            coordinate_keys.append(
                (
                    "middle",
                    record["base_vertex"],
                    tuple(record["even_subset_edge_indices"]),
                )
            )
    key_to_vertex = {key: vertex for vertex, key in enumerate(coordinate_keys)}
    assert permutation[key_to_vertex[("port", 0, 0, 0)]] == key_to_vertex[("port", 0, 0, 1)]
    assert permutation[key_to_vertex[("middle", 0, ())]] == key_to_vertex[("middle", 0, (0, 1))]


def test_lift_permutation_uses_canonical_unordered_child_pairs() -> None:
    child_pairs = np.asarray(((0, 1), (0, 3), (1, 2), (2, 3)), dtype=np.int64)
    reflection = np.asarray((3, 2, 1, 0), dtype=np.int64)

    lifted = lift_permutation(reflection, child_pairs)

    np.testing.assert_array_equal(lifted, np.asarray((3, 1, 2, 0)))
    np.testing.assert_array_equal(np.sort(lifted), np.arange(len(child_pairs)))
    for source, target in enumerate(lifted):
        expected = tuple(sorted(reflection[child_pairs[source]].tolist()))
        assert tuple(child_pairs[target]) == expected


def test_orbit_stabilizers_match_brute_force_group_enumeration() -> None:
    # One regular orbit, one orbit whose stabilizer is <g0+g1>, and one fixed
    # point with the whole F_2^2 as stabilizer.
    generators = (
        np.asarray((1, 0, 3, 2, 5, 4, 6), dtype=np.int64),
        np.asarray((2, 3, 0, 1, 5, 4, 6), dtype=np.int64),
    )
    result = orbit_stabilizers(generators, order=7)

    assert result.sizes == (4, 2, 1)
    representatives = (0, 4, 6)
    for representative, size, reported_basis in zip(
        representatives, result.sizes, result.stabilizers, strict=True
    ):
        images = {
            _word_image(generators, word, representative) for word in range(1 << len(generators))
        }
        stabilizer = {
            word
            for word in range(1 << len(generators))
            if _word_image(generators, word, representative) == representative
        }
        assert len(images) == size
        assert _span(reported_basis) == stabilizer
        assert size * len(stabilizer) == 1 << len(generators)


def test_fourier_work_matches_pair_and_triple_stabilizer_rank_formulas() -> None:
    beta = 3
    stabilizers = ((), (0b001,), (0b010,), (0b011,), (0b100, 0b011))

    observed = fourier_work(beta, stabilizers)
    direct_q = sum(
        1 << (beta - gf2_rank(stabilizers[left] + stabilizers[right]))
        for left in range(len(stabilizers))
        for right in range(len(stabilizers))
    )
    direct_p = sum(
        1 << (beta - gf2_rank(stabilizers[first] + stabilizers[second] + stabilizers[third]))
        for first in range(len(stabilizers))
        for second in range(len(stabilizers))
        for third in range(len(stabilizers))
    )
    support_counts = [
        sum(all((character & row).bit_count() % 2 == 0 for row in basis) for basis in stabilizers)
        for character in range(1 << beta)
    ]

    assert observed["Q_A"] == direct_q == sum(count**2 for count in support_counts)
    assert observed["P_A"] == direct_p == sum(count**3 for count in support_counts)


@pytest.mark.skipif(not BREC_DEFAULT_PATH.is_file(), reason="pinned BREC artifact is unavailable")
def test_pinned_pair_333_depth_three_preflight() -> None:
    manifest = json.loads(
        (REPO_ROOT / "results/brec_cfi_backbone_manifest.json").read_text(encoding="utf-8")
    )
    entry = next(row for row in manifest["result"]["entries"] if row["index"] == 333)
    result = preflight_pair(load_brec_artifact(), entry)

    assert result["index"] == 333
    assert result["cycle_dimension"] == 3
    assert result["cycle_basis_edge_masks"] == [27, 45, 69]
    for side in ("left", "right"):
        record = result[side]
        assert record["line_carrier_orders"] == [66, 126, 364]
        assert record["depth_three_carrier_order"] == 364
        assert record["point_orbit_size_sum"] == 364
        assert record["point_orbit_size_max"] <= 1 << result["cycle_dimension"]
        assert record["packed_payload_within_cap"] is True
    assert result["left"]["Q_A"] == result["right"]["Q_A"]
    assert result["left"]["P_A"] == result["right"]["P_A"]
