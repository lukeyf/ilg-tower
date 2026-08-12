from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ilg_tower.neural.coherent import (  # noqa: E402
    CoherentCountLayer,
    coherent_count_tensor,
    coherent_signature_features,
    exact_coherent_signature_features,
)


def _one_hot(color_ids, color_count: int):
    return torch.nn.functional.one_hot(color_ids, num_classes=color_count)


def _literal_counts(color_ids, color_count: int):
    order = int(color_ids.shape[0])
    result = torch.zeros(order, order, color_count, color_count, dtype=torch.int64)
    for i in range(order):
        for j in range(order):
            for g in range(order):
                left_color = int(color_ids[i, g])
                right_color = int(color_ids[g, j])
                result[i, j, left_color, right_color] += 1
    return result


def _literal_signature(color_ids, color_count: int):
    old = _one_hot(color_ids, color_count)
    counts = _literal_counts(color_ids, color_count)
    return torch.cat((old, counts.flatten(start_dim=2)), dim=-1)


def test_coherent_counts_match_literal_cubic_enumeration() -> None:
    color_ids = torch.tensor(
        [[0, 1, 2, 1], [2, 0, 1, 2], [1, 2, 0, 0], [2, 1, 1, 0]],
        dtype=torch.long,
    )
    indicators = _one_hot(color_ids, 3)

    assert torch.equal(coherent_count_tensor(indicators), _literal_counts(color_ids, 3))
    assert torch.equal(coherent_signature_features(indicators), _literal_signature(color_ids, 3))
    assert torch.equal(
        exact_coherent_signature_features(indicators),
        _literal_signature(color_ids, 3),
    )


def test_signature_equality_is_exactly_one_round_2fwl_signature_equality() -> None:
    color_ids = torch.tensor(
        [[0, 1, 0, 2], [2, 0, 1, 0], [1, 2, 0, 1], [0, 1, 2, 0]],
        dtype=torch.long,
    )
    signatures = exact_coherent_signature_features(_one_hot(color_ids, 3))

    for i in range(4):
        for j in range(4):
            expected = (
                int(color_ids[i, j]),
                tuple(sorted((int(color_ids[i, g]), int(color_ids[g, j])) for g in range(4))),
            )
            for i_other in range(4):
                for j_other in range(4):
                    observed_equal = torch.equal(signatures[i, j], signatures[i_other, j_other])
                    expected_other = (
                        int(color_ids[i_other, j_other]),
                        tuple(
                            sorted(
                                (int(color_ids[i_other, g]), int(color_ids[g, j_other]))
                                for g in range(4)
                            )
                        ),
                    )
                    assert observed_equal == (expected == expected_other)


def test_coherent_counts_are_pair_permutation_equivariant() -> None:
    color_ids = torch.tensor(
        [[0, 1, 2, 0], [2, 0, 1, 1], [1, 2, 0, 2], [0, 1, 2, 0]],
        dtype=torch.long,
    )
    indicators = _one_hot(color_ids, 3)
    permutation = torch.tensor([2, 0, 3, 1])

    expected = coherent_count_tensor(indicators)[permutation][:, permutation]
    permuted = indicators[permutation][:, permutation]
    assert torch.equal(coherent_count_tensor(permuted), expected)


def test_differentiable_counts_and_layer_pass_gradcheck() -> None:
    torch.manual_seed(29)
    channels = torch.randn(3, 3, 2, dtype=torch.float64, requires_grad=True)
    layer = CoherentCountLayer(2)

    assert torch.autograd.gradcheck(coherent_count_tensor, (channels,))
    assert torch.autograd.gradcheck(layer, (channels,))
    output = layer(channels)
    assert output.shape == (3, 3, 6)
    assert output.dtype == torch.float64


def test_empty_and_singleton_domains() -> None:
    empty = torch.empty(0, 0, 2, dtype=torch.int64)
    assert coherent_count_tensor(empty).shape == (0, 0, 2, 2)
    assert exact_coherent_signature_features(empty).shape == (0, 0, 6)

    singleton = torch.ones(1, 1, 1, dtype=torch.int64)
    assert torch.equal(coherent_count_tensor(singleton), torch.ones(1, 1, 1, 1, dtype=torch.int64))
    assert torch.equal(
        exact_coherent_signature_features(singleton),
        torch.tensor([[[1, 1]]], dtype=torch.int64),
    )


def test_dtype_policy_preserves_floats_and_protects_exact_counts() -> None:
    color_ids = torch.zeros((300, 300), dtype=torch.long)
    narrow = _one_hot(color_ids, 1).to(torch.uint8)
    counts = coherent_count_tensor(narrow)
    assert counts.dtype == torch.int64
    assert int(counts[0, 0, 0, 0]) == 300

    floating = narrow.to(torch.float32).requires_grad_(True)
    floating_counts = coherent_count_tensor(floating)
    assert floating_counts.dtype == torch.float32
    floating_counts[0, 0].sum().backward()
    assert floating.grad is not None

    half_signature = exact_coherent_signature_features(narrow.to(torch.float16))
    assert half_signature.dtype == torch.int64
    assert not half_signature.requires_grad


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (torch.empty(2, 3, 1), "shape"),
        (torch.empty(2, 2, 0), "at least one"),
        (torch.empty(2, 2, 1, dtype=torch.complex64), "real or integral"),
    ],
)
def test_coherent_count_validation(bad, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        coherent_count_tensor(bad)


def test_exact_signature_rejects_non_one_hot_channels() -> None:
    with pytest.raises(ValueError, match="zeros and ones"):
        exact_coherent_signature_features(torch.tensor([[[0.25, 0.75]]]))
    with pytest.raises(ValueError, match="exactly one"):
        exact_coherent_signature_features(torch.tensor([[[1, 1]]]))
    with pytest.raises(ValueError, match="exactly one"):
        exact_coherent_signature_features(torch.tensor([[[0, 0]]]))


def test_layer_width_and_validation() -> None:
    assert CoherentCountLayer(3).output_dim == 12
    counts_only = CoherentCountLayer(3, include_old_color=False)
    assert counts_only.output_dim == 9
    assert counts_only(torch.zeros(2, 2, 3)).shape == (2, 2, 9)

    with pytest.raises(ValueError, match="positive integer"):
        CoherentCountLayer(0)
    with pytest.raises(ValueError, match="Boolean"):
        CoherentCountLayer(2, include_old_color=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected 2"):
        CoherentCountLayer(2)(torch.empty(1, 1, 3))
