"""Completed neural cells must retain their own intact evidence artifacts."""

import json

import numpy as np
import pytest

from experiments._provenance import file_sha256
from experiments.neural.common import checked_result


@pytest.fixture
def completed_cell(tmp_path):
    directory = tmp_path / "pair000"
    directory.mkdir()
    binding = dict(config=dict(model="ppgnpp", depth=0), seed=100, data_sha256="data")
    np.savez(directory / "embeddings.npz", main=np.zeros((64, 16)),
             reliability=np.zeros((64, 16)))
    (directory / "weights.pt").write_bytes(b"fixture weights; never deserialized")
    receipt = {name: [dict(raw_index=i) for i in range(start, start + 64)]
               for name, start in (("main", 0), ("reliability", 400 * 64))}
    (directory / "cohorts.json").write_text(json.dumps(receipt))
    record = dict(status="complete", binding=dict(binding, pair=0), pair=0,
                  model="ppgnpp", depth=0, seed=100, finite=True,
                  t2_main=0.0, t2_reliability=0.0, separated=False,
                  reliable=True, passed=False,
                  artifacts={name: file_sha256(directory / name) for name in
                             ("weights.pt", "embeddings.npz", "cohorts.json")})
    (directory / "result.json").write_text(json.dumps(record))
    assert checked_result(tmp_path, 0, binding) == record
    return tmp_path, directory, binding, record


@pytest.mark.parametrize("artifact", ["weights.pt", "embeddings.npz", "cohorts.json"])
@pytest.mark.parametrize("mutation", ["missing", "changed"])
def test_completed_cell_rejects_missing_or_changed_artifact(completed_cell, artifact, mutation):
    out, directory, binding, _ = completed_cell
    path = directory / artifact
    if mutation == "missing":
        path.unlink()
    elif artifact == "embeddings.npz":
        # Finite arrays of the correct shape used to pass despite different content.
        np.savez(path, main=np.ones((64, 16)), reliability=np.zeros((64, 16)))
    elif artifact == "cohorts.json":
        receipt = json.loads(path.read_text())
        receipt["main"][0]["root_digest"] = "a different graph"
        path.write_text(json.dumps(receipt))
    else:
        path.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="artifact"):
        checked_result(out, 0, binding)


@pytest.mark.parametrize("field,value", [("depth", 1), ("seed", 200)])
def test_completed_cell_rejects_conflicting_result_identity(completed_cell, field, value):
    out, directory, binding, record = completed_cell
    record[field] = value
    (directory / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="identity"):
        checked_result(out, 0, binding)


def test_completed_cell_requires_artifact_receipts(completed_cell):
    out, directory, binding, record = completed_cell
    record.pop("artifacts")
    (directory / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="artifact"):
        checked_result(out, 0, binding)


def test_missing_result_is_unfinished(completed_cell):
    out, directory, binding, _ = completed_cell
    (directory / "result.json").unlink()
    assert checked_result(out, 0, binding) is None
