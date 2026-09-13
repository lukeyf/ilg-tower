"""Synthetic head-only unit fixtures; these are not executed BREC graph cohorts."""

import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments._provenance import file_sha256
from experiments.neural import rescore_native_head as rescoring
from experiments.neural.run_canonical_fourier import construct_encoder


def _json(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def parent(tmp_path):
    root = tmp_path / "parent"
    root.mkdir()
    torch.manual_seed(812)
    model = construct_encoder("jointilg3").double().eval()
    torch.save(model.state_dict(), root / "weights.pt")
    summaries, predictions, cohorts = {}, {}, {"base_carrier_orders": [14092, 14092]}
    for cohort, offset in (("main", 340), ("reliability", 740)):
        pair, objects = torch.randn(64, 6, 16).double(), torch.randn(64, 16).double()
        summaries["pair__" + cohort], summaries["object__" + cohort] = pair.numpy(), objects.numpy()
        with torch.no_grad():
            predictions["baseline__" + cohort] = torch.stack(
                [
                    F.layer_norm(model.graph_readout(torch.cat((p.flatten(), o))), (16,), eps=1e-5)
                    for p, o in zip(pair, objects, strict=True)
                ]
            ).numpy()
        cohorts[cohort] = [
            dict(raw_index=offset * 64 + i, side=i % 2 if cohort == "main" else 0)
            for i in range(64)
        ]
    np.savez(root / "summaries.npz", **summaries)
    np.savez(root / "embeddings.npz", **predictions)
    _json(root / "cohorts.json", cohorts)
    _json(root / "binding.json", dict(pair=340, variant="unscaled", relabelings=32))
    _json(
        root / "result.json",
        dict(
            pair=340,
            variant="unscaled",
            full_brec_controls=True,
            spec=dict(frequency=5, layers=5, hidden_norm=False),
            cell_scale=dict(
                scale=1, parameter_scales={key: 1.0 for key, _ in model.named_parameters()}
            ),
            artifacts={
                name: file_sha256(root / name)
                for name in ("weights.pt", "summaries.npz", "embeddings.npz", "cohorts.json")
            },
        ),
    )
    return root


def test_exact_single_vector_reuse_changes_only_head_weight(parent, tmp_path, monkeypatch):
    shapes = []

    def construct(*args, **kwargs):
        model = construct_encoder(*args, **kwargs)
        model.graph_readout.register_forward_pre_hook(
            lambda _, inputs: shapes.append(inputs[0].shape)
        )
        return model

    monkeypatch.setattr(rescoring, "construct_encoder", construct)
    out = tmp_path / "rescore"
    result = rescoring.rescore(parent, out, "cpu")
    assert shapes == [torch.Size([112])] * 256
    assert result["unit_test_only"] and result["full_control_pass"] is None
    assert result["new_graph_executions"] == 0
    assert result["head_scale"]["factor"] == 1 / 256
    assert all(
        audit == dict(bitwise_equal=True, max_abs_difference=0.0)
        for audit in result["baseline_replay"].values()
    )
    original = torch.load(parent / "weights.pt", weights_only=True)
    changed = torch.load(out / "weights.pt", weights_only=True)
    for key, value in original.items():
        factor = 1 / 256 if key == rescoring.HEAD_WEIGHT else 1
        assert torch.equal(changed[key], value * factor), key
        assert result["parameter_scales"][key] == factor
    model = construct_encoder("jointilg3").double().eval()
    model.load_state_dict(changed)
    with (
        np.load(parent / "summaries.npz") as summaries,
        np.load(out / "embeddings.npz") as saved,
        torch.no_grad(),
    ):
        for cohort in rescoring.COHORTS:
            expected = np.stack(
                [
                    F.layer_norm(
                        model.graph_readout(
                            torch.from_numpy(np.concatenate((pair.flatten(), objects)))
                        ),
                        (16,),
                        eps=1e-5,
                    ).numpy()
                    for pair, objects in zip(
                        summaries["pair__" + cohort],
                        summaries["object__" + cohort],
                        strict=True,
                    )
                ]
            )
            np.testing.assert_array_equal(saved[cohort], expected)
    for name, sha in result["parent_artifacts"].items():
        assert file_sha256(parent / name) == sha
    assert result["postprocessor_sha256"] == file_sha256(rescoring.__file__)


@pytest.mark.parametrize("corruption", ["hash", "baseline", "partial", "cohort"])
def test_rejects_unverified_partial_or_nonidentical_reuse(parent, tmp_path, corruption):
    record = json.loads((parent / "result.json").read_text())
    if corruption in ("hash", "baseline"):
        with np.load(parent / "embeddings.npz") as loaded:
            values = dict(loaded)
        values["baseline__main"][0, 0] += 1e-8
        np.savez(parent / "embeddings.npz", **values)
        if corruption == "baseline":
            record["artifacts"]["embeddings.npz"] = file_sha256(parent / "embeddings.npz")
    elif corruption == "partial":
        record["full_brec_controls"] = False
    else:
        cohorts = json.loads((parent / "cohorts.json").read_text())
        cohorts["reliability"][0]["raw_index"] += 1
        _json(parent / "cohorts.json", cohorts)
        record["artifacts"]["cohorts.json"] = file_sha256(parent / "cohorts.json")
    _json(parent / "result.json", record)
    out = tmp_path / "rejected"
    with pytest.raises(ValueError):
        rescoring.rescore(parent, out, "cpu")
    assert not out.exists()
