"""Small CPU algebra audit; this is not a production executor or BREC run.

Compare the literal native joint message, its existing affine-factored layer,
and the sine addition formula. No parameters or model equations are changed.
Run from the repository with PYTHONPATH=src and redirect stdout to results.json.
"""

import json

import torch
from torch.nn import functional as F

from ilg_tower.neural.layers import FactoredJointPairLayer


def literal(layer, states, objects, codes):
    n = len(states)
    relations = layer.relation_embedding(codes)
    rows = []
    for i in range(n):
        columns = []
        for j in range(n):
            inputs = torch.cat(
                (objects, relations[:, i], relations[:, j], states[:, j], states[i]),
                dim=-1,
            )
            messages = layer.message_second(layer.message_activation(layer.message_first(inputs)))
            updated = layer.update(torch.cat((states[i, j], messages.sum(0))))
            columns.append(states[i, j] + updated if layer.residual else updated)
        rows.append(torch.stack(columns))
    return torch.stack(rows)


def sine_products(layer, states, objects, codes):
    n = len(states)
    replacement, left, right = layer._routes(states, objects, codes)
    frequency = layer.message_activation.frequency
    r = frequency * right
    t = frequency * (replacement[:, None, :] + left)

    def product(a, b):
        return torch.bmm(a.permute(2, 0, 1), b.permute(2, 0, 1)).permute(1, 2, 0)

    hidden = product(r.sin(), t.cos()) + product(r.cos(), t.sin())
    aggregate = F.linear(hidden, layer.message_second.weight)
    if layer.message_second.bias is not None:
        aggregate = aggregate + n * layer.message_second.bias
    updated = layer.update(torch.cat((states, aggregate), dim=-1))
    return states + updated if layer.residual else updated


def comparison(actual, expected):
    delta = (actual - expected).double()
    return {
        "max_absolute_error": delta.abs().max().item(),
        "relative_l2_error": (delta.norm() / expected.double().norm().clamp_min(1e-30)).item(),
        "bitwise_equal": torch.equal(actual, expected),
    }


def main():
    torch.set_num_threads(1)
    rows = []
    for dtype in (torch.float64, torch.float32):
        for n, width, object_width, message_width in ((1, 4, 1, 3), (3, 8, 3, 5), (7, 32, 2, 16)):
            for frequency in (1.0, 5.0):
                for residual in (False, True):
                    torch.manual_seed(1729)
                    layer = FactoredJointPairLayer(
                        width,
                        object_width,
                        message_dim=message_width,
                        relation_dim=4,
                        residual=residual,
                        activation_name="sine",
                        activation_frequency=frequency,
                        pair_chunk_size=5,
                    ).to(dtype)
                    states = torch.randn(n, n, width, dtype=dtype, requires_grad=True)
                    objects = torch.randn(n, object_width, dtype=dtype, requires_grad=True)
                    # Asymmetry stresses route orientation; real simple graphs
                    # are a restricted subset of these valid tensor inputs.
                    codes = torch.randint(0, 3, (n, n))
                    cotangent = torch.randn(n, n, width, dtype=dtype)
                    variables = (states, objects, *layer.parameters())
                    reference = literal(layer, states, objects, codes)
                    ref_grads = torch.autograd.grad((reference * cotangent).sum(), variables)
                    ref_flat = torch.cat([g.reshape(-1) for g in ref_grads])
                    row = {
                        "dtype": str(dtype),
                        "order": n,
                        "width": width,
                        "object_width": object_width,
                        "message_width": message_width,
                        "frequency": frequency,
                        "residual": residual,
                    }
                    for name, function in (("existing", layer), ("two_products", sine_products)):
                        result = (
                            function(states, objects, codes)
                            if name == "existing"
                            else function(layer, states, objects, codes)
                        )
                        grads = torch.autograd.grad((result * cotangent).sum(), variables)
                        flat = torch.cat([g.reshape(-1) for g in grads])
                        row[name] = {
                            "output": comparison(result, reference),
                            "all_input_and_parameter_gradients": comparison(flat, ref_flat),
                        }
                        tolerance = 1e-9 if dtype == torch.float64 else 5e-4
                        torch.testing.assert_close(
                            result, reference, atol=tolerance, rtol=tolerance
                        )
                        for actual, expected in zip(grads, ref_grads, strict=True):
                            torch.testing.assert_close(
                                actual, expected, atol=tolerance, rtol=tolerance
                            )
                    rows.append(row)
    print(
        json.dumps(
            {
                "scope": (
                    "CPU single-layer algebra and all-input/parameter-gradient audit; no training, "
                    "GPU-memory measurement, BREC separation or sorted-reduction equivalence"
                ),
                "torch_version": torch.__version__,
                "cases": rows,
                "all_checks_passed": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
