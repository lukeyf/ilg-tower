"""Canonical-cohort ILG profile and numerical execution contracts."""
from copy import deepcopy

import pytest
import torch

from experiments.neural.run_canonical_ilg import construct, profile_for_arm, score_embeddings
from ilg_tower.neural.fast_joint_executor import jointilg3_forward
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.matrix_backend import DensePairBackend


def codes():
    first = torch.full((4, 4), 2, dtype=torch.long)
    first.fill_diagonal_(0)
    for i in range(3):
        first[i, i+1] = first[i+1, i] = 1
    second = first.clone()
    second[0,3] = second[3,0] = 1
    return torch.stack([first, second])


def encoder():
    torch.manual_seed(100)
    return JointILG3Encoder(4, 4, layers=2, normalization="none",
                           activation_name="sine", activation_frequency=5).double()


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("sort_readout", [False, True])
def test_fast_executor_matches_tiled_recurrence_and_all_parameter_gradients(replay, sort_readout):
    actual_model = encoder()
    reference = deepcopy(actual_model)
    got = jointilg3_forward(actual_model, codes(), replay, sorted_readout=sort_readout)
    expected = torch.stack([reference(DensePairBackend(graph)) for graph in codes()])
    torch.testing.assert_close(got, expected, atol=1e-10, rtol=1e-10)
    weight = torch.arange(1,9,dtype=torch.float64).reshape(2,4)
    actual_gradients = torch.autograd.grad((got*weight).sum(), tuple(actual_model.parameters()))
    expected_gradients = torch.autograd.grad((expected*weight).sum(), tuple(reference.parameters()))
    for actual, expected in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


def test_profile_has_only_declared_arm_differences_and_explicit_epoch_binding():
    old, fast, sorted_fast = [profile_for_arm(name) for name in
                             ("old-fast", "norm-fast", "norm-fast-sorted-readout")]
    assert {key for key in old if old[key] != fast[key]} == {
        "hidden_norm", "output_layernorm", "experiment_arm"}
    assert {key for key in fast if fast[key] != sorted_fast[key]} == {"reduction", "experiment_arm"}
    assert old["epochs_max"] == fast["epochs_max"] == sorted_fast["epochs_max"] == 20
    assert {key for key in fast if fast[key] != profile_for_arm("norm-fast", 7)[key]} == {"epochs_max"}
    assert sorted_fast["hidden_dim"] == sorted_fast["output_dim"] == 16
    assert sorted_fast["layers"] == 5
    with pytest.raises(ValueError):
        profile_for_arm("norm-fast", 0)


def test_normalization_removal_preserves_shared_initialization_and_random_stream():
    torch.manual_seed(100)
    baseline = construct("layernorm")
    original_rng = torch.random.get_rng_state().clone()
    torch.manual_seed(100)
    changed = construct("none")
    torch.testing.assert_close(torch.random.get_rng_state(), original_rng, rtol=0, atol=0)
    for key, value in changed.state_dict().items():
        torch.testing.assert_close(value, baseline.state_dict()[key], rtol=0, atol=0)
    assert len(baseline.state_dict())-len(changed.state_dict()) == 10


def test_scoring_keeps_raw_zero_covariance_failure_and_exposes_diagnostic():
    embeddings = torch.tensor([[1.,0.], [0.,1.]], dtype=torch.float64).repeat(32,1)
    score, diagnostics = score_embeddings(embeddings)
    assert score.item() == 0
    assert diagnostics["mean_difference_norm"] > 1
    assert diagnostics["covariance_exactly_zero"]
    assert diagnostics["differences_exactly_constant"]
    assert diagnostics["statistic_device"] == "cpu"


def test_scoring_matches_pinned_formula_without_regularization_or_normalization():
    torch.manual_seed(200)
    embeddings = torch.randn(64,16,dtype=torch.float64)
    difference = embeddings[0::2].T-embeddings[1::2].T
    mean = difference.mean(1).reshape(-1,1)
    expected = mean.T@torch.linalg.pinv(torch.cov(difference))@mean
    got, _ = score_embeddings(embeddings)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    with pytest.raises(FloatingPointError):
        score_embeddings(torch.full((64,16), float("inf")))
