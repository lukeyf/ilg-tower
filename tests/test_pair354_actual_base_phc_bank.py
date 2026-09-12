from __future__ import annotations

import networkx as nx
import numpy as np

from experiments._provenance import canonical_sha256
from experiments.brec.audit_pair354_actual_base_phc_bank import (
    PROFILES,
    audit,
    build_bank,
    expand_profile,
)


def _explicit_hom_by_elimination(
    pattern: nx.Graph, host: nx.Graph, elimination_order: tuple[int, ...]
) -> int:
    """Independent exact factor elimination for a certified width-two graph."""

    host_nodes = tuple(sorted(host))
    adjacency = nx.to_numpy_array(host, nodelist=host_nodes, dtype=object)
    order = len(host_nodes)
    factors: list[tuple[tuple[int, ...], np.ndarray]] = [
        (tuple(sorted((left, right))), np.array(adjacency, copy=True))
        for left, right in pattern.edges()
    ]
    for vertex in elimination_order:
        selected = [(scope, table) for scope, table in factors if vertex in scope]
        factors = [(scope, table) for scope, table in factors if vertex not in scope]
        union = tuple(sorted({item for scope, _table in selected for item in scope}))
        assert vertex in union and len(union) <= 3
        product = np.ones((order,) * len(union), dtype=object)
        for scope, table in selected:
            shape = tuple(order if item in scope else 1 for item in union)
            product *= table.reshape(shape)
        reduced_scope = tuple(item for item in union if item != vertex)
        reduced = product.sum(axis=union.index(vertex), dtype=object)
        factors.append((reduced_scope, np.asarray(reduced, dtype=object)))
    assert all(not scope for scope, _table in factors)
    output = 1
    for _scope, table in factors:
        output *= int(np.asarray(table).item())
    return output


def _dense_circuit_count(host: nx.Graph, bank: object, candidate_index: int) -> int:
    adjacency = nx.to_numpy_array(host, nodelist=tuple(sorted(host)), dtype=object)
    values: dict[str, np.ndarray] = {}
    current = np.eye(len(adjacency), dtype=object)
    for power in range(1, max(bank.path_powers) + 1):
        current = current @ adjacency
        if power in bank.path_powers:
            values[f"K{power}"] = np.array(current, copy=True)
    for node in bank.nodes:
        if node.operation == "parallel":
            output = np.array(values[node.children[0]], copy=True)
            for child in node.children[1:]:
                output *= values[child]
        else:
            output = values[f"K{node.power}"] @ values[node.children[0]]
        values[node.identifier] = output
    candidate = bank.candidates[candidate_index]
    output = np.array(values[candidate.factors[0]], copy=True)
    for factor in candidate.factors[1:]:
        output *= values[factor]
    for power in candidate.rooted_cycle_powers:
        output *= np.diag(values[f"K{power}"])[None, :]
    return sum(int(value) for value in output.ravel())


def test_actual_base_bank_has_thirty_explicit_width_two_beta_nine_graphs() -> None:
    bank, records = build_bank()
    assert len(PROFILES) == len(records) == len(bank.candidates) == 30
    assert bank.path_powers == (1, 2, 3, 4, 5)
    assert bank.series_recurrences == 23
    assert len({candidate.graph_sha256 for candidate in bank.candidates}) == 30
    for profile, candidate, record in zip(PROFILES, bank.candidates, records, strict=True):
        graph = expand_profile(profile)
        assert (graph.number_of_nodes(), graph.number_of_edges()) == (39, 47)
        assert nx.is_connected(graph)
        assert graph.number_of_edges() - graph.number_of_nodes() + 1 == 9
        edge_list = tuple(sorted(tuple(sorted(edge)) for edge in graph.edges()))
        assert canonical_sha256(edge_list) == candidate.graph_sha256
        decomposition = record["width_two_decomposition"]
        assert decomposition["width"] <= 2
        assert decomposition["certificate_sha256"] == candidate.decomposition_sha256


def test_actual_base_matrix_circuits_match_independent_graph_elimination() -> None:
    bank, records = build_bank()
    hosts = (nx.path_graph(2), nx.cycle_graph(3))
    for index, (profile, record) in enumerate(zip(PROFILES, records, strict=True)):
        pattern = expand_profile(profile)
        elimination = tuple(record["width_two_decomposition"]["elimination_order"])
        for host in hosts:
            assert _dense_circuit_count(host, bank, index) == _explicit_hom_by_elimination(
                pattern, host, elimination
            )


def test_actual_base_audit_states_sampling_claim_boundary() -> None:
    document = audit()
    assert document["status"] == "ok"
    assert document["construction_scope"]["exhaustive"] is False
    assert document["construction_scope"]["sampling_trials"] == 100000
    assert document["bank"]["bank_sha256"] == build_bank()[0].bank_sha256
