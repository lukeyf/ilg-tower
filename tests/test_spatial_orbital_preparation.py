"""Exact compiler parity for bounded word-image and stabilizer memoization."""

import io
from dataclasses import fields

import networkx as nx
import numpy as np
import pytest

from experiments.brec import audit_cfi_cycle_wht as compiler
from experiments.brec.audit_cfi_backbones import standard_cfi_with_coordinates
from ilg_tower.graphs import index_graph


def case(name):
    if name == "unequal-stabilizers":
        generators = (np.array([1, 0, 3, 2, 5, 4, 6]), np.array([2, 3, 0, 1, 5, 4, 6]))
        return generators, compiler.orbit_stabilizers(generators, 7)
    graph, coordinates, edges = standard_cfi_with_coordinates(
        nx.complete_bipartite_graph(3, 3), twisted=False
    )
    generators = tuple(
        compiler.root_cycle_permutation(coordinates, edges, mask)
        for mask in compiler.cycle_basis_masks(6, edges)
    )
    root = index_graph(list(graph.edges()), nodes=range(len(graph)))
    history = compiler.line_history_pairs(root, depth=3)
    generators = compiler.lift_generators(generators, history)
    return generators, compiler.orbit_stabilizers(generators, len(history[-1]))


@pytest.mark.parametrize("name", ["unequal-stabilizers", "cfi-bipartite-r3"])
@pytest.mark.parametrize("retain_keys", [False, True])
def test_every_compiled_array_and_serialized_payload_matches_original_path(
    name, retain_keys, monkeypatch
):
    generators, points = case(name)
    with monkeypatch.context() as context:
        context.setattr(compiler, "_SPATIAL_WORD_IMAGE_MAX_BYTES", 0)
        context.setattr(compiler, "lru_cache", lambda **kwargs: lambda function: function)
        expected = compiler.compile_spatial_orbitals(
            generators, points, retain_key_index=retain_keys
        )
    actual = compiler.compile_spatial_orbitals(generators, points, retain_key_index=retain_keys)
    for field in fields(actual):
        first, second = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(first, np.ndarray):
            assert first.dtype == second.dtype
            np.testing.assert_array_equal(first, second)
            first_bytes, second_bytes = io.BytesIO(), io.BytesIO()
            np.save(first_bytes, first, allow_pickle=False)
            np.save(second_bytes, second, allow_pickle=False)
            assert first_bytes.getvalue() == second_bytes.getvalue(), field.name
        elif field.name == "point_orbits":
            assert first is second
        else:
            assert first == second, field.name


def test_word_image_table_respects_exact_byte_cap_and_falls_back(monkeypatch):
    generators, points = case("unequal-stabilizers")
    required = (1 << len(generators)) * len(points.representatives) * 4
    calls = []
    original = compiler._word_image

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(compiler, "_word_image", counted)
    monkeypatch.setattr(compiler, "_SPATIAL_WORD_IMAGE_MAX_BYTES", required - 1)
    compiler.compile_spatial_orbitals(generators, points)
    assert calls
    calls.clear()
    monkeypatch.setattr(compiler, "_SPATIAL_WORD_IMAGE_MAX_BYTES", required)
    compiler.compile_spatial_orbitals(generators, points)
    assert calls == []


def test_basis_memoization_is_bounded_and_reuses_both_passes(monkeypatch):
    generators, points = case("unequal-stabilizers")
    cached = []
    original = compiler.lru_cache

    def capture(**kwargs):
        assert kwargs == {"maxsize": 65536}

        def decorate(function):
            wrapped = original(**kwargs)(function)
            cached.append(wrapped)
            return wrapped

        return decorate

    monkeypatch.setattr(compiler, "lru_cache", capture)
    compiler.compile_spatial_orbitals(generators, points)
    info = cached[0].cache_info()
    assert info.maxsize == 65536
    assert info.misses == len(set(points.stabilizers)) ** 2
    assert info.hits >= len(points.representatives) ** 2
