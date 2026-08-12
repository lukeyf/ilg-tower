"""ILG tower: structural depth versus Weisfeiler--Leman dimension."""

from .coherent import (
    PairKernelConfig,
    PairRoundResult,
    PairSignatureLimitError,
    estimate_pair_workspace_bytes,
    refine_joint_pair_round,
)
from .exact import (
    ILGComparisonResult,
    ResourceLimitError,
    ResourceLimits,
    TowerComparisonResult,
    WLComparisonResult,
    compare_ilg_tower,
    compare_ilg_wl,
    compare_paper_wl,
)
from .graphs import (
    GraphResourceError,
    IndexedGraph,
    LineGraphLevel,
    LineGraphLimits,
    index_graph,
    iterated_line_graph,
    line_graph_once,
)
from .growth import GrowthForecast, estimate_fwl_resources, forecast_growth

__version__ = "0.1.0"

__all__ = [
    "GraphResourceError",
    "GrowthForecast",
    "ILGComparisonResult",
    "IndexedGraph",
    "LineGraphLevel",
    "LineGraphLimits",
    "PairKernelConfig",
    "PairRoundResult",
    "PairSignatureLimitError",
    "ResourceLimitError",
    "ResourceLimits",
    "TowerComparisonResult",
    "WLComparisonResult",
    "compare_ilg_tower",
    "compare_ilg_wl",
    "compare_paper_wl",
    "estimate_pair_workspace_bytes",
    "estimate_fwl_resources",
    "forecast_growth",
    "index_graph",
    "iterated_line_graph",
    "line_graph_once",
    "refine_joint_pair_round",
]
