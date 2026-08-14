from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiments._provenance import canonical_sha256, content_sha256, file_sha256
from experiments.brec.evaluate_pair354_rooted_gluing_closure import (
    SCHEMA,
    ClosureInput,
    ClosureSideInput,
    Pair354RootedClosureError,
    _array_sha256,
    _cached_result_valid,
    _evaluate_pair,
    _exactness_record,
    _first_witness,
    _load_existing_bank_result,
    _parser,
    _promote_file,
    _residue_descriptor,
    _validate_cli,
    _validate_residue_receipt,
)
from ilg_tower.rooted_gluing import (
    RootedGluingPreflight,
    RootedGraphInput,
    contribution_input_sha256,
    enumeration_record,
    monomial_descriptor,
    preflight_rooted_gluing,
)


def _graph(
    identifier: str,
    vertices: int,
    edges: tuple[tuple[int, int], ...],
    root: int,
    bags: tuple[tuple[int, ...], ...],
    tree_edges: tuple[tuple[int, int], ...],
) -> RootedGraphInput:
    return RootedGraphInput(
        identifier=identifier,
        vertices=vertices,
        edges=edges,
        root=root,
        bags=bags,
        tree_edges=tree_edges,
        graph_sha256=canonical_sha256(edges),
        decomposition_sha256=canonical_sha256({"bags": bags, "tree_edges": tree_edges}),
    )


def _side(
    tmp_path: Path,
    side: str,
    identifiers: tuple[str, ...],
    contributions: np.ndarray,
    weights: np.ndarray,
    modulus: int,
) -> ClosureSideInput:
    path = tmp_path / f"{side}-contributions.u64"
    normalized = np.asarray(contributions, dtype="<u8")
    path.write_bytes(normalized.tobytes(order="C"))
    digest = file_sha256(path)
    descriptor = {
        "modulus": modulus,
        "contribution_sha256": canonical_sha256({"synthetic": side, "values": normalized.tolist()}),
    }
    return ClosureSideInput(
        side=side,
        contribution_path=path,
        contribution_file_sha256=digest,
        contribution_bytes=path.stat().st_size,
        contribution_shape=normalized.shape,
        contribution_descriptor=descriptor,
        orbit_weights=weights,
        orbit_weights_sha256=_array_sha256(weights),
        orbit_sizes_sum=sum(map(int, weights)),
        orbit_npz_file_sha256=canonical_sha256({"synthetic-orbits": side}),
        closure_input_sha256=contribution_input_sha256(
            identifiers,
            weights,
            normalized,
            modulus,
        ),
    )


def _problem(tmp_path: Path) -> ClosureInput:
    identifiers = ("edge", "path")
    rooted_graphs = (
        _graph("edge", 2, ((0, 1),), 1, ((0, 1),), ()),
        _graph(
            "path",
            3,
            ((0, 1), (1, 2)),
            1,
            ((0, 1), (1, 2)),
            ((0, 1),),
        ),
    )
    weights = np.asarray([1, 2, 3], dtype="<u8")
    left = np.asarray([[1, 1, 1], [2, 3, 4]], dtype="<u8")
    right = np.asarray([[1, 2, 1], [2, 3, 4]], dtype="<u8")
    bank_result = tmp_path / "synthetic-bank-result.json"
    bank_result.write_text("{}\n", encoding="utf-8")
    root_gluing_semantics = {
        "matrix_axes": ["candidate", "host point orbit"],
        "fixed_root": "explicit graph vertex 1",
        "summed_terminal": "explicit graph vertex 0",
    }
    return ClosureInput(
        result_path=bank_result,
        result_file_sha256=file_sha256(bank_result),
        result_content_sha256=canonical_sha256({"synthetic": "bank"}),
        bank_source_sha256=canonical_sha256({"synthetic": "source"}),
        bank_config_sha256=canonical_sha256({"synthetic": "config"}),
        bank_sha256=canonical_sha256({"synthetic": "bank-circuits"}),
        modulus=101,
        candidate_identifiers=identifiers,
        candidate_graph_sha256=tuple(graph.graph_sha256 for graph in rooted_graphs),
        candidate_decomposition_sha256=tuple(graph.decomposition_sha256 for graph in rooted_graphs),
        rooted_graphs=rooted_graphs,
        root_gluing_semantics=root_gluing_semantics,
        root_gluing_semantics_sha256=canonical_sha256(root_gluing_semantics),
        enumeration=enumeration_record(identifiers),
        sides=(
            _side(tmp_path, "left", identifiers, left, weights, 101),
            _side(tmp_path, "right", identifiers, right, weights, 101),
        ),
    )


def _artifacts(
    tmp_path: Path,
) -> tuple[
    ClosureInput,
    RootedGluingPreflight,
    dict[str, object],
    dict[str, object],
]:
    problem = _problem(tmp_path)
    weights = problem.side("left").orbit_weights
    plan = preflight_rooted_gluing(
        problem.candidate_identifiers,
        weights,
        modulus=problem.modulus,
        tile_size=3,
    )
    temporary = tmp_path / "closure.u64"
    _evaluate_pair(problem, plan, temporary)
    receipt = _promote_file(temporary, tmp_path / "receipts")
    descriptor = _residue_descriptor(
        receipt,
        problem,
        plan,
        source_sha256="source",
        config_sha256="config",
        input_sha256=problem.binding()["input_sha256"],
    )
    return problem, plan, receipt, descriptor


def _report(
    problem: ClosureInput,
    plan: RootedGluingPreflight,
    receipt: dict[str, object],
    descriptor: dict[str, object],
) -> tuple[dict[str, object], dict[str, object], dict[str, object], str]:
    settings = {"mode": "evaluate", "synthetic": True}
    source = {"files": {"synthetic.py": "digest"}, "sha256": "source"}
    input_binding = problem.binding()
    config_sha256 = "config"
    path = Path(receipt["path"])
    residues = np.memmap(
        path,
        dtype="<u8",
        mode="r",
        shape=(2, plan.monomials),
    )
    document: dict[str, object] = {
        "schema": SCHEMA,
        "status": "ok",
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "input": input_binding,
        "config_sha256": config_sha256,
        "preflight": plan.to_dict(),
        "residue_receipt": receipt,
        "residue_artifact": descriptor,
        "comparison": _first_witness(problem, residues, plan),
        "exactness": _exactness_record(),
        "runtime": {"synthetic": True},
    }
    document["content_sha256"] = content_sha256(document)
    return document, settings, source, config_sha256


def test_physical_receipt_recomputes_every_total_and_builds_first_witness(
    tmp_path: Path,
) -> None:
    problem, plan, receipt, descriptor = _artifacts(tmp_path)
    assert receipt["bytes"] == 2 * plan.monomials * 8
    assert Path(receipt["path"]).name == f"{receipt['file_sha256']}.u64"
    valid, residues = _validate_residue_receipt(
        receipt,
        descriptor,
        problem,
        plan,
        source_sha256="source",
        config_sha256="config",
        input_sha256=problem.binding()["input_sha256"],
        recompute=True,
    )
    assert valid and residues is not None
    comparison = _first_witness(problem, residues, plan)
    witness = comparison["first_positive_witness"]
    assert comparison["separated"] is True
    assert witness["priority"] == 0
    assert witness["monomial"] == monomial_descriptor(("edge", "path"), 0)
    assert witness["explicit_one_point_union"]["graph"]["edge_list"] == [
        [0, 1],
        [0, 2],
    ]
    assert witness["explicit_one_point_union"]["tree_decomposition"]["width"] == 1


def test_every_synthetic_monomial_has_a_reproducible_descriptor(tmp_path: Path) -> None:
    problem = _problem(tmp_path)
    descriptors = [
        monomial_descriptor(problem.candidate_identifiers, priority)
        for priority in range(problem.enumeration["total_monomials"])
    ]
    assert len(descriptors) == 12
    assert [descriptor["priority"] for descriptor in descriptors] == list(range(12))
    assert len({descriptor["descriptor_sha256"] for descriptor in descriptors}) == 12


def test_receipt_and_terminal_cache_fail_closed_on_every_binding(tmp_path: Path) -> None:
    problem, plan, receipt, descriptor = _artifacts(tmp_path)
    document, settings, source, config_sha256 = _report(
        problem,
        plan,
        receipt,
        descriptor,
    )
    input_binding = problem.binding()
    assert _cached_result_valid(
        document,
        settings=settings,
        input_binding=input_binding,
        config_sha256=config_sha256,
        source=source,
        problem=problem,
        plan=plan,
    )

    for key, value in (
        ("source_sha256", "forged-source"),
        ("config_sha256", "forged-config"),
        ("input_sha256", "forged-input"),
        ("bytes", 8),
        ("representation", "hashes decide equality"),
    ):
        forged_descriptor = deepcopy(descriptor)
        forged_descriptor[key] = value
        valid, _ = _validate_residue_receipt(
            receipt,
            forged_descriptor,
            problem,
            plan,
            source_sha256="source",
            config_sha256="config",
            input_sha256=problem.binding()["input_sha256"],
            recompute=True,
        )
        assert valid is False

    forged_report = deepcopy(document)
    forged_report["comparison"]["mismatch_count"] = 0
    forged_report["content_sha256"] = content_sha256(forged_report)
    assert not _cached_result_valid(
        forged_report,
        settings=settings,
        input_binding=input_binding,
        config_sha256=config_sha256,
        source=source,
        problem=problem,
        plan=plan,
    )

    # Even a self-consistent report hash cannot hide a changed physical input.
    problem.side("left").contribution_path.write_bytes(b"\0" * 48)
    assert not _cached_result_valid(
        document,
        settings=settings,
        input_binding=input_binding,
        config_sha256=config_sha256,
        source=source,
        problem=problem,
        plan=plan,
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--tile-size", "0"],
        ["--max-working-tile-kib", "1025"],
        ["--max-active-side-kib", "1025"],
        ["--max-pair-output-kib", "1025"],
    ],
)
def test_cli_resource_gates_are_positive_and_never_exceed_one_mib(
    arguments: list[str],
) -> None:
    parser = _parser()
    namespace = parser.parse_args(arguments)
    with pytest.raises(SystemExit):
        _validate_cli(namespace, parser)


def test_default_is_preflight_and_a_completed_bank_result_is_mandatory(
    tmp_path: Path,
) -> None:
    assert _parser().parse_args([]).evaluate is False
    with pytest.raises(Pair354RootedClosureError, match="does not exist"):
        _load_existing_bank_result(tmp_path / "missing-bank-result.json")
