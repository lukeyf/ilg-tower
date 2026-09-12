"""Batched, sine-factorized execution of ilg_tower's JointILG3Encoder on same-order carriers.

For target pair (i, j) each joint layer sums a nonlinear message over every replacement vertex g:

    sum_g sin(w * (u_g + a_gj + b_ig)),

with the affine routes of FactoredJointPairLayer._routes: u (object route), a (indexed [g, j]) and b (indexed
[i, g]). Writing P_ig = b_ig + u_g and A_gj = a_gj, sin(wP + wA) = sin(wP) cos(wA) + cos(wP) sin(wA), so

    sum_g sin(w * (u_g + a_gj + b_ig)) = [sin(wP) @ cos(wA) + cos(wP) @ sin(wA)]_ij

exactly: two matrix products per message channel replace the N^3 tiled nonlinear evaluations. Parameters,
routes, second message map (with its N-fold bias), update MLP, normalization and readouts are the encoder's own
modules, so construction and initialization are unchanged; only floating-point summation order differs from
the tiled implementation. The identity needs the sine message activation; other activations are refused.
"""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ilg_tower.neural.layers import Sine


def joint_layer(layer, states, codes):
    """One CheckpointedJointPairLayer update before normalization; states [B,N,N,h], codes [B,N,N]."""
    if not isinstance(layer.message_activation, Sine):
        raise ValueError("the matrix-product factorization needs the sine message activation")
    n = states.shape[1]
    w = layer.message_activation.frequency
    weight = layer.message_first.weight
    e0 = layer.object_dim
    r0 = e0 + layer.relation_dim
    r1 = r0 + layer.relation_dim
    s0 = r1 + layer.state_dim
    relations = layer.relation_embedding(codes)
    objects = states.new_ones((n, layer.object_dim))
    replacement = F.linear(objects, weight[:, :e0], layer.message_first.bias)  # [N,m] at g
    left = F.linear(relations, weight[:, r0:r1]) + F.linear(states, weight[:, r1:s0])  # [B,N,N,m] at [g,j]
    right = F.linear(relations.transpose(1, 2), weight[:, e0:r0]) + F.linear(states, weight[:, s0:])  # at [i,g]
    p = (w * (right + replacement)).permute(0, 3, 1, 2).contiguous()  # [B,m,N,N] at [i,g]
    a = (w * left).permute(0, 3, 1, 2).contiguous()  # [B,m,N,N] at [g,j]
    aggregate = (torch.sin(p) @ torch.cos(a) + torch.cos(p) @ torch.sin(a)).permute(0, 2, 3, 1)  # at [i,j]
    aggregate = F.linear(aggregate, layer.message_second.weight)
    if layer.message_second.bias is not None:
        aggregate = aggregate + n * layer.message_second.bias
    updated = layer.update(torch.cat((states, aggregate), dim=-1))
    return states + updated if layer.residual else updated


def jointilg3_forward(encoder, codes, use_checkpoint=False, sorted_readout=False):
    """Batched JointILG3Encoder.forward; codes [B,N,N] with 0 equal, 1 adjacent, 2 other; returns [B,output]."""
    parameter = next(encoder.parameters())
    batch, n = codes.shape[0], codes.shape[-1]
    if n == 0:
        raise ValueError("empty carriers are not supported by the batched path")
    replay = use_checkpoint and torch.is_grad_enabled()
    objects = parameter.new_ones((n, 1))
    ones = parameter.new_ones((batch, n, n, 1))
    states = encoder.pair_initialization(torch.cat((ones, ones, encoder.initial_relation_embedding(codes)), dim=-1))

    def pool(value, readout):
        def pooled(v):
            values = readout(v)
            if sorted_readout:
                return torch.sort(values.flatten(1, 2), dim=1).values.sum(dim=1)
            return values.sum(dim=(1, 2))

        return checkpoint(pooled, value, use_reentrant=False) if replay else pooled(value)

    summaries = [pool(states, encoder.pair_readouts[0])] if encoder.readout_layers == "all" else []
    for index, (layer, norm) in enumerate(zip(encoder.layers, encoder.norms)):
        def update(value, layer=layer, norm=norm):
            return norm(joint_layer(layer, value, codes))

        states = checkpoint(update, states, use_reentrant=False) if replay else update(states)
        if encoder.readout_layers == "all":
            summaries.append(pool(states, encoder.pair_readouts[index + 1]))
    if encoder.readout_layers == "last":
        summaries.append(pool(states, encoder.pair_readouts[0]))
    summaries.append(encoder.object_readout(objects).sum(dim=0).expand(batch, -1))
    return encoder.graph_readout(torch.cat(summaries, dim=-1))


def reference_forward(encoder, codes):
    """The encoder's own tiled recurrence one graph at a time (JointILG3Encoder.forward without its backend
    wrapper), for end-to-end audits of the batched path; codes [B,N,N] -> [B,output]."""
    parameter = next(encoder.parameters())
    outputs = []
    for graph_codes in codes:
        n = graph_codes.shape[-1]
        objects = parameter.new_ones((n, 1))
        states = encoder.pair_initialization(torch.cat(
            (objects[:, None, :].expand(n, n, 1), objects[None, :, :].expand(n, n, 1),
             encoder.initial_relation_embedding(graph_codes)), dim=-1))
        summaries = [encoder._pool(states, encoder.pair_readouts[0])] if encoder.readout_layers == "all" else []
        for index, (layer, norm) in enumerate(zip(encoder.layers, encoder.norms)):
            states = norm(layer(states, objects, graph_codes))
            if encoder.readout_layers == "all":
                summaries.append(encoder._pool(states, encoder.pair_readouts[index + 1]))
        if encoder.readout_layers == "last":
            summaries.append(encoder._pool(states, encoder.pair_readouts[0]))
        summaries.append(encoder.object_readout(objects).sum(dim=0))
        outputs.append(encoder.graph_readout(torch.cat(summaries)))
    return torch.stack(outputs)
