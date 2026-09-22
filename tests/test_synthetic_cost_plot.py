from copy import deepcopy

import numpy as np
import pytest

from experiments.complexity_tradeoff.plot_synthetic_cost import aggregate_repetitions


def measurements() -> dict:
    setting = dict(sweep="variance", family="two_degree", n=32, d=4, delta=0)
    records = []
    for seed, times in enumerate(((1.0, 2.0, 99.0), (8.0, 9.0, 10.0))):
        for repetition, seconds in enumerate(times):
            records.append(dict(
                setting_index=0, setting=setting, seed=seed, method="root3",
                repetition=repetition, status="completed",
                graph_stats=dict(degree_variance=0), total_seconds=seconds,
                peak_rss_bytes=seconds * 100,
            ))
    return dict(protocol=dict(version=5, settings=[setting], seeds=[0, 1],
                              methods=["root3"], repetitions=3), records=records)


def test_technical_medians_keep_graph_seeds_separate() -> None:
    data = measurements()
    original = deepcopy(data)
    data["records"].reverse()
    rows = aggregate_repetitions(data)
    assert [row["seed"] for row in rows] == [0, 1]
    assert [row["total_seconds"] for row in rows] == [2.0, 9.0]
    assert [row["peak_rss_bytes"] for row in rows] == [200.0, 900.0]
    np.testing.assert_allclose(
        np.quantile([row["total_seconds"] for row in rows], [0.1, 0.5, 0.9]),
        [2.7, 5.5, 8.3],
    )
    assert data["records"] == list(reversed(original["records"]))


def test_single_measurement_protocol_remains_supported() -> None:
    data = measurements()
    data["protocol"].pop("repetitions")
    data["protocol"]["version"] = 4
    data["records"] = [record for record in data["records"] if record["repetition"] == 0]
    for record in data["records"]:
        record.pop("repetition")
    assert [row["total_seconds"] for row in aggregate_repetitions(data)] == [1.0, 8.0]


@pytest.mark.parametrize("defect, message", [
    ("missing", "Finish the measurement grid"),
    ("duplicate", "Duplicate measurement"),
    ("outside", "outside the requested grid"),
    ("incomplete", "completed measurements"),
])
def test_invalid_measurement_grid_is_rejected(defect: str, message: str) -> None:
    data = measurements()
    if defect == "missing":
        data["records"].pop()
    elif defect == "duplicate":
        data["records"][-1] = deepcopy(data["records"][0])
    elif defect == "outside":
        data["records"][-1]["repetition"] = 3
    else:
        data["records"][-1]["status"] = "error"
    with pytest.raises(ValueError, match=message):
        aggregate_repetitions(data)
