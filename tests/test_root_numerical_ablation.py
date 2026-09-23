"""Portable ablation harness and batched execution parity."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from ilg_tower.neural.matrix_backend import DensePairBackend  # noqa: E402

SOURCE = (
    Path(__file__).resolve().parents[1] / "publication/evidence/root_numerical_ablation_v1/source"
)
spec = importlib.util.spec_from_file_location("ablation_harness", SOURCE / "brec_canonical.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


@pytest.mark.parametrize("model", ["ppgnpp", "g2n2"])
@pytest.mark.parametrize("activation", ["relu", "sine"])
@pytest.mark.parametrize("checkpoint_layers", [False, True])
def test_batched_harness_preserves_embeddings_and_gradients(model, activation, checkpoint_layers):
    torch.manual_seed(100)
    net = harness.construct(model, hidden_dim=4, layers=2).double()
    harness.apply_activation(net, model, activation, 5)
    inputs = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1).unsqueeze(1)
    for batch, edges in enumerate(([(0, 1), (1, 2), (2, 3)], [(0, 1), (0, 2), (0, 3)])):
        for left, right in edges:
            inputs[batch, 0, left, right] = inputs[batch, 0, right, left] = 1
    relations = harness.relations_from_input(inputs)
    batched = harness.forward_batch(net, model, inputs, relations, checkpoint_layers)
    reference = torch.stack([net(DensePairBackend(codes)) for codes in relations])
    torch.testing.assert_close(batched, reference, atol=1e-10, rtol=1e-10)
    parameters = tuple(net.parameters())
    batched_grads = torch.autograd.grad(batched.square().sum(), parameters)
    reference_grads = torch.autograd.grad(reference.square().sum(), parameters)
    for actual, expected in zip(batched_grads, reference_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)


def test_resume_rejects_another_condition_or_seed(tmp_path):
    args = SimpleNamespace(
        model="g2n2", seed=100, activation="sine", frequency=5.0, dtype="float64"
    )
    path = tmp_path / "cells.jsonl"
    assert harness.completed_pairs(path, args) == set()
    path.write_text(json.dumps(dict(vars(args), pair=3)) + "\n")
    assert harness.completed_pairs(path, args) == {3}
    args.seed = 200
    with pytest.raises(ValueError, match="another condition or seed"):
        harness.completed_pairs(path, args)


@pytest.mark.parametrize("filename", ["brec_canonical.py", "ppgn_canonical_es.py"])
def test_help_does_not_require_upstream_checkout_or_cuda(filename, tmp_path):
    completed = subprocess.run(
        [sys.executable, str(SOURCE / filename), "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(SOURCE.parents[3] / "src")},
        check=True,
        text=True,
        capture_output=True,
    )
    assert "--brec-repo" in completed.stdout
    assert "--dataset" in completed.stdout
