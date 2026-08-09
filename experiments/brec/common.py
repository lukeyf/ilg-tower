"""Pinned BREC metadata and artifact loading.

The BREC binary is deliberately not vendored.  It must be obtained from the
official GraphPKU/BREC repository and is rejected unless its SHA-256 digest
matches the release artifact used by the benchmark.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments._provenance import file_sha256

BREC_REPOSITORY = "https://github.com/GraphPKU/BREC"
BREC_ARTIFACT_RELATIVE_PATH = "Non-GNNs/brec_nonGNN.npy"
BREC_ARTIFACT_SHA256 = "f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208"
BREC_DEFAULT_PATH = Path(".cache/brec/brec_nonGNN.npy")
BREC_MAIN_PAIR_COUNT = 400
BREC_RELIABILITY_PAIR_COUNT = 400


@dataclass(frozen=True)
class BrecCategory:
    """One half-open category interval in the official BREC ordering."""

    name: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not self.name or self.start < 0 or self.end <= self.start:
            raise ValueError("invalid BREC category")

    @property
    def size(self) -> int:
        return self.end - self.start

    def contains(self, index: int) -> bool:
        return self.start <= index < self.end


BREC_MAIN_CATEGORIES = (
    BrecCategory("Basic", 0, 60),
    BrecCategory("Regular", 60, 160),
    BrecCategory("Extension", 160, 260),
    BrecCategory("CFI", 260, 360),
    BrecCategory("4-Vertex_Condition", 360, 380),
    BrecCategory("Distance_Regular", 380, 400),
)
BREC_CATEGORIES = BREC_MAIN_CATEGORIES + (BrecCategory("Reliability", 400, 800),)

# Finer project/release subdivisions are useful for diagnostics, but are not
# the official top-level category table.  Keep them under a distinct name so
# reports cannot accidentally present twelve subgroups as the six categories.
BREC_FINE_SUBCATEGORIES = (
    BrecCategory("Basic", 0, 60),
    BrecCategory("Simple_Regular", 60, 110),
    BrecCategory("Strongly_Regular", 110, 160),
    BrecCategory("Extension_S3", 160, 220),
    BrecCategory("Extension_N1", 220, 240),
    BrecCategory("Extension_S4", 240, 250),
    BrecCategory("Extension_Virtual", 250, 260),
    BrecCategory("CFI_1WL", 260, 320),
    BrecCategory("CFI_3WL", 320, 340),
    BrecCategory("CFI_4WL", 340, 360),
    BrecCategory("4-Vertex_Condition", 360, 380),
    BrecCategory("Distance_Regular", 380, 400),
)


def _validate_categories() -> None:
    cursor = 0
    for category in BREC_CATEGORIES:
        if category.start != cursor:
            raise RuntimeError("BREC categories do not form a contiguous partition")
        cursor = category.end
    if cursor != BREC_MAIN_PAIR_COUNT + BREC_RELIABILITY_PAIR_COUNT:
        raise RuntimeError("BREC categories do not cover the pinned artifact")
    cursor = 0
    for category in BREC_FINE_SUBCATEGORIES:
        if category.start != cursor:
            raise RuntimeError("BREC fine subcategories do not form a contiguous partition")
        cursor = category.end
    if cursor != BREC_MAIN_PAIR_COUNT:
        raise RuntimeError("BREC fine subcategories do not cover the 400 main pairs")


_validate_categories()


def category_for_index(index: int) -> str:
    """Return the official category for one BREC row index."""

    for category in BREC_CATEGORIES:
        if category.contains(index):
            return category.name
    raise IndexError(f"BREC row index outside [0, 800): {index}")


def subcategory_for_index(index: int) -> str:
    """Return a fine diagnostic subgroup for a BREC main-pair index."""

    for category in BREC_FINE_SUBCATEGORIES:
        if category.contains(index):
            return category.name
    if BREC_MAIN_PAIR_COUNT <= index < BREC_MAIN_PAIR_COUNT + BREC_RELIABILITY_PAIR_COUNT:
        return "Reliability"
    raise IndexError(f"BREC row index outside [0, 800): {index}")


def select_main_indices(
    *,
    start: int = 0,
    end: int = BREC_MAIN_PAIR_COUNT,
    categories: Iterable[str] | None = None,
) -> tuple[int, ...]:
    """Resolve an index range and optional category filter deterministically."""

    if not 0 <= start <= end <= BREC_MAIN_PAIR_COUNT:
        raise ValueError("BREC main-pair range must lie in [0, 400]")
    allowed = None if categories is None else frozenset(categories)
    known = {category.name for category in BREC_MAIN_CATEGORIES}
    if allowed is not None and not allowed <= known:
        unknown = sorted(allowed - known)
        raise ValueError(f"unknown BREC categories: {unknown}")
    return tuple(
        index
        for index in range(start, end)
        if allowed is None or category_for_index(index) in allowed
    )


def verify_brec_artifact(path: str | Path) -> str:
    """Verify and return the digest of the pinned official BREC artifact."""

    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(
            f"BREC artifact not found at {artifact}. Download "
            f"{BREC_ARTIFACT_RELATIVE_PATH} from {BREC_REPOSITORY} and place "
            f"it at {BREC_DEFAULT_PATH}."
        )
    observed = file_sha256(artifact)
    if observed != BREC_ARTIFACT_SHA256:
        raise ValueError(
            f"BREC artifact digest mismatch: expected {BREC_ARTIFACT_SHA256}, observed {observed}"
        )
    return observed


def load_brec_artifact(path: str | Path = BREC_DEFAULT_PATH) -> Any:
    """Load the verified BREC object array, importing NumPy only on demand."""

    verify_brec_artifact(path)
    try:
        import numpy as np
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("BREC experiments require NumPy") from exc
    dataset = np.load(Path(path), allow_pickle=True)
    expected_shape = (
        BREC_MAIN_PAIR_COUNT + BREC_RELIABILITY_PAIR_COUNT,
        2,
    )
    if dataset.shape != expected_shape:
        raise ValueError(
            f"pinned BREC artifact must have shape {expected_shape}, got {dataset.shape}"
        )
    return dataset


def to_indexed_graph(graph: Any) -> Any:
    """Convert a NetworkX-like BREC graph through the public core API."""

    from ilg_tower.graphs import index_graph

    if not hasattr(graph, "nodes") or not hasattr(graph, "edges"):
        raise TypeError("BREC entries must expose NetworkX-style nodes() and edges()")
    return index_graph(tuple(graph.edges()), nodes=tuple(graph.nodes()))
