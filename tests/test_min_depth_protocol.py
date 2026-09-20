"""The assigned-depth schedule never imputes a neural separation."""

import json
from collections import Counter

import pytest

from experiments.neural.min_depth_protocol import (
    DEFAULT_SCHEDULE,
    assignments,
    load_minimum_schedule,
)


def test_exact_depth_profile_and_hard_cohorts():
    schedule = load_minimum_schedule()
    rows = schedule["pairs"]
    assert Counter(row["minimum_depth"] for row in rows) == {0: 270, 1: 89, 2: 1, 3: 39, 6: 1}
    assert all(rows[index]["minimum_depth"] == 1 for index in [*range(110, 160), *range(360, 380)])
    assert rows[380]["minimum_depth"] == 2
    assert rows[354]["minimum_depth"] == 6
    assert rows[354]["round_upper_bound"] is None
    assert [row["index"] for row in rows if row["minimum_depth"] == 3] == [
        index for index in range(320, 360) if index != 354
    ]


def test_assignments_respect_depth_cap_without_marking_exclusions_as_passes():
    eligible, excluded = assignments(load_minimum_schedule(), range(400), 3)
    assert len(eligible) == 399
    assert len(excluded) == 1
    assert excluded[0]["index"] == 354
    assert excluded[0]["reason"] == "minimum_depth_exceeds_cap"
    assert all("passed" not in row for row in eligible + excluded)


@pytest.mark.parametrize("field,value", [("dataset_sha256", "wrong"), ("schema", "wrong")])
def test_schedule_rejects_incompatible_inputs(tmp_path, field, value):
    schedule = load_minimum_schedule()
    schedule[field] = value
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps(schedule))
    with pytest.raises(ValueError):
        load_minimum_schedule(path)


def test_schedule_is_portable_and_assignments_do_not_mutate_it(tmp_path):
    path = tmp_path / "schedule.json"
    path.write_bytes(DEFAULT_SCHEDULE.read_bytes())
    schedule = load_minimum_schedule(path)
    eligible, _ = assignments(schedule, [380], 2)
    eligible[0]["minimum_depth"] = 0
    assert schedule["pairs"][380]["minimum_depth"] == 2
