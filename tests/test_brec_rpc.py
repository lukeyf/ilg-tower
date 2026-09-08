"""Numerical contracts of the raw BREC statistic and separate diagnostics."""

import pytest

torch = pytest.importorskip("torch")

from experiments.neural.brec_rpc import BREC_COMMIT, evaluate_rpc, rpc_statistic  # noqa: E402


def test_raw_formula_has_no_sample_count_multiplier_or_normalization():
    first = torch.tensor([[3.0, 1.0], [4.0, 0.0], [1.0, 4.0], [5.0, 2.0]], dtype=torch.float64)
    second = torch.zeros_like(first)
    difference = first.T
    mean = difference.mean(1)
    expected = mean @ torch.linalg.pinv(torch.cov(difference)) @ mean
    result = rpc_statistic(first, second)
    assert result["value"] == pytest.approx(expected.item())
    assert result["value"] != pytest.approx(4 * expected.item())
    assert result["covariance_rank"] == 2
    assert result["statistic_dtype"] == "torch.float64"


def test_exact_invariance_is_degenerate_not_a_fake_raw_success():
    first = torch.ones(32, 16)
    second = torch.zeros_like(first)
    evaluation = evaluate_rpc(first, second, first, first)
    raw = evaluation["raw_rpc"]
    assert raw["main"]["value"] == 0
    assert raw["main"]["degeneracy"] == "zero_covariance_nonzero_mean"
    assert raw["reliability"]["degeneracy"] == "zero_covariance_zero_mean"
    assert raw["reliable"] and not raw["passed"]
    assert evaluation["ridge_diagnostic"]["passed"]
    assert "not standard" in evaluation["ridge_diagnostic"]["interpretation"]


def test_protocol_revision_is_explicit_and_keeps_the_legacy_alias():
    outputs = torch.zeros(2, 2)
    evaluation = evaluate_rpc(outputs, outputs, outputs, outputs)
    assert evaluation["brec_protocol_commit"] == BREC_COMMIT
    assert evaluation["source_commit"] == evaluation["brec_protocol_commit"]


def test_one_dimensional_covariance_and_reduced_cohort_are_explicit():
    first = torch.tensor([[1.0], [2.0]])
    result = rpc_statistic(first, torch.zeros_like(first))
    assert result["value"] == pytest.approx(4.5)
    evaluation = evaluate_rpc(first, torch.zeros_like(first), first, first)
    assert not evaluation["canonical_rpc_shape"]


@pytest.mark.parametrize("problem", ["shape", "singleton", "nonfinite", "integer", "dtype"])
def test_invalid_embeddings_are_rejected(problem):
    left, right = torch.zeros(3, 2), torch.zeros(3, 2)
    if problem == "shape":
        right = torch.zeros(2, 2)
    elif problem == "singleton":
        left, right = left[:1], right[:1]
    elif problem == "nonfinite":
        left[0, 0] = float("nan")
    elif problem == "integer":
        left, right = left.long(), right.long()
    else:
        right = right.double()
    with pytest.raises(ValueError):
        rpc_statistic(left, right)


def test_rank_deficiency_is_preserved_with_positive_raw_statistic():
    first = torch.tensor([[1.0, 1.0], [2.0, 2.0], [4.0, 4.0]])
    result = rpc_statistic(first, torch.zeros_like(first))
    assert result["degeneracy"] == "rank_deficient"
    assert result["value"] > 0


def test_reliability_failure_cannot_count_as_a_pass():
    first = 100 + torch.arange(32, dtype=torch.float32).unsqueeze(1) / 100
    zero = torch.zeros_like(first)
    result = evaluate_rpc(first, zero, first, zero)
    assert not result["raw_rpc"]["reliable"]
    assert not result["raw_rpc"]["passed"]


def test_float32_is_not_silently_promoted_and_ridge_does_not_mutate_input():
    first = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    original = first.clone()
    result = rpc_statistic(first, torch.zeros_like(first), ridge=1e-7)
    assert result["embedding_dtype"] == "torch.float32"
    assert result["statistic_dtype"] == "torch.float64"
    raw = rpc_statistic(first, torch.zeros_like(first))
    assert raw["statistic_dtype"] == "torch.float32"
    torch.testing.assert_close(first, original)
