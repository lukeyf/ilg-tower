from __future__ import annotations

import importlib
import os
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLICATION_TREES = (
    Path(".github/workflows"),
    Path("configs"),
    Path("experiments"),
    Path("lean"),
    Path("publication"),
    Path("src/ilg_tower"),
    Path("tests"),
)
REQUIRED_ROOT_FILES = {
    Path("CITATION.cff"),
    Path("LICENSE"),
    Path("MANIFEST.in"),
    Path("README.md"),
    Path("pyproject.toml"),
    Path("requirements.txt"),
    Path("results/brec_cfi_backbone_manifest.json"),
    Path("results/brec_min_depth_ledger.json"),
}
REQUIRED_TOOLCHAIN_FILES = {
    Path("lean/lake-manifest.json"),
    Path("lean/lakefile.toml"),
    Path("lean/lean-toolchain"),
}


def _publication_source_files() -> set[Path]:
    files = REQUIRED_ROOT_FILES | REQUIRED_TOOLCHAIN_FILES
    for tree in PUBLICATION_TREES:
        for path in (REPO_ROOT / tree).rglob("*"):
            relative = path.relative_to(REPO_ROOT)
            if not path.is_file():
                continue
            if ".lake" in relative.parts or "__pycache__" in relative.parts:
                continue
            if path.suffix in {".pyc", ".pyo"} or path.name == ".DS_Store":
                continue
            files.add(relative)
    return files


def _sdist_files(path: Path) -> set[Path]:
    with tarfile.open(path, mode="r:gz") as archive:
        members = [Path(member.name) for member in archive.getmembers() if member.isfile()]
    if not members:
        return set()
    roots = {member.parts[0] for member in members}
    assert len(roots) == 1, "sdist members must share one versioned root directory"
    return {Path(*member.parts[1:]) for member in members}


def test_checkout_exposes_research_assets_and_experiment_modules() -> None:
    missing = sorted(
        path for path in _publication_source_files() if not (REPO_ROOT / path).is_file()
    )
    assert not missing
    for module in (
        "experiments.brec.run_exact",
        "experiments.neural.run_canonical_fourier",
        "experiments.neural.run_untrained_lower",
        "experiments.complexity_tradeoff.benchmark_synthetic_cost",
        "experiments.complexity_tradeoff.reproduce_depth_two_witness",
    ):
        assert importlib.import_module(module).__name__ == module


def test_built_sdist_contains_every_publication_source() -> None:
    configured = os.environ.get("ILG_TOWER_SDIST")
    if configured is None:
        pytest.skip("set ILG_TOWER_SDIST to inspect a freshly built source distribution")
    archive = Path(configured)
    if not archive.is_absolute():
        archive = REPO_ROOT / archive
    assert archive.is_file()
    packaged = _sdist_files(archive)
    missing = sorted(_publication_source_files() - packaged)
    assert not missing, f"source distribution omitted publication files: {missing}"
    assert not any(path.parts[0] in {"build", "dist"} for path in packaged)
    assert not any(".lake" in path.parts for path in packaged)
    assert not any(path.suffix in {".pyc", ".pyo"} for path in packaged)
