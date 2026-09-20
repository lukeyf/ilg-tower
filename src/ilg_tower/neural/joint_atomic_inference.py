"""Exact-real native ILG initialization/first layer from nine atomic counts.

This inference-only specialization applies to verified Fourier relabel views of
line graphs. It introduces no features or parameters: each count is the number
of replacement vertices with one of the nine ordinary relation pairs. Counts
are exact integers derived from the parent graph, without a Fourier product.
Grouped sums and three-row/nine-row MLPs change floating-point evaluation order.
Later layers and readouts use the ordinary streaming implementation.
"""

from __future__ import annotations

import numpy as np
import torch

from .relabel_fourier import FourierRelabelBackend
from .streaming_ops import PairStructure


def atomic_counts(order, equal, adjacent, source_degree, target_degree, common):
    """Return C[a,b]=#{z: rel(x,z)=a, rel(z,y)=b}, ordered a*3+b.

    Atomic types are diagonal=0, edge=1 and distinct nonedge=2. I, A, endpoint
    degrees and (A²)[x,y] determine every count by partitioning the replacements.
    """
    equal, adjacent = equal.astype(np.int64), adjacent.astype(np.int64)
    other = 1 - equal - adjacent
    return np.stack(
        (
            equal,
            adjacent,
            other,
            adjacent,
            common,
            source_degree - adjacent - common,
            other,
            target_degree - adjacent - common,
            order - 2 + equal - source_degree - target_degree + 2 * adjacent + common,
        ),
        axis=-1,
    )


class LineAtomicCounts:
    """O(parent vertices + parent edges) metadata; only one row tile of counts."""

    def __init__(self, backend):
        if not isinstance(backend, FourierRelabelBackend) or not backend.family.history:
            raise TypeError("atomic first layer requires a Fourier relabel view of a line graph")
        self.backend = backend
        history = backend.family.history
        self.endpoints = history[-1]
        self.grandparents = history[-2] if len(history) > 1 else None
        self.parent_order = (
            len(self.grandparents)
            if self.grandparents is not None
            else backend.family.original_root.order
        )
        self.degrees = np.bincount(self.endpoints.ravel(), minlength=self.parent_order)
        self.edge_keys = (
            self.endpoints[:, 0] * self.parent_order + self.endpoints[:, 1]
            if self.grandparents is None
            else None
        )
        self._torch_tables = None

    def _tables_for(self, prototype):
        """Retain compact integer metadata, never full pair-orbital arrays."""
        if self._torch_tables is None or self._torch_tables["endpoints"].device != prototype.device:
            backend, family = self.backend, self.backend.family
            # Only self-stabilizer quotients are needed to decode target vertices.
            types = family.point_types
            bases, point_basis = np.unique(family.sum_ids[types, types], return_inverse=True)
            arrays = {
                "endpoints": self.endpoints,
                "degrees": self.degrees,
                "source_vertices": backend.carrier_inverse[backend.carrier_point_representatives],
                "gauges": backend.gauges,
                "point_basis": point_basis,
                "vertex_keys": family.vertex_keys,
                "vertex_key_order": family.vertex_key_order,
            }
            if self.grandparents is not None:
                arrays["grandparents"] = self.grandparents
            else:
                arrays["edge_keys"] = self.edge_keys
            self._torch_tables = {
                key: torch.tensor(value, dtype=torch.long, device=prototype.device)
                for key, value in arrays.items()
            }
            # Original coordinates are uint16; int32 permits CUDA gathering
            # without expanding this lookup to eight bytes per group element.
            self._torch_tables["quotient_lookup"] = torch.tensor(
                family.quotient_lookup[bases], dtype=torch.int32, device=prototype.device
            )
        return self._torch_tables

    def rows_torch(self, start, stop, prototype):
        """The CPU reference's exact integer formulas, evaluated on the device.

        Only this row tile of sources, targets and cosets crosses to the device.
        Tables live on this first-layer execution context and are then released.
        """
        if not 0 <= start <= stop <= self.backend.pair_state_count:
            raise ValueError("atomic-count rows are outside the pair representation")
        table = self._tables_for(prototype)
        backend = self.backend
        source, target, relative = (
            torch.tensor(array[start:stop], dtype=torch.long, device=prototype.device)
            for array in (backend.sources, backend.targets, backend.orbitals.relative_cosets)
        )
        first = table["source_vertices"][source]
        word = relative ^ table["gauges"][target]
        local = table["quotient_lookup"][table["point_basis"][target], word].long()
        key = target * backend.group_order + local
        second = table["vertex_key_order"][torch.searchsorted(table["vertex_keys"], key)]
        a, b = table["endpoints"][first], table["endpoints"][second]
        degrees = table["degrees"]
        equal = first == second
        shares_first = (a[:, 0] == b[:, 0]) | (a[:, 0] == b[:, 1])
        adjacent = ~equal & (shares_first | (a[:, 1] == b[:, 0]) | (a[:, 1] == b[:, 1]))
        source_degree = degrees[a[:, 0]] + degrees[a[:, 1]] - 2
        target_degree = degrees[b[:, 0]] + degrees[b[:, 1]] - 2
        cross = torch.zeros(stop - start, dtype=torch.long, device=prototype.device)
        for i in (0, 1):
            for j in (0, 1):
                x, y = a[:, i], b[:, j]
                if self.grandparents is not None:
                    p, q = table["grandparents"][x], table["grandparents"][y]
                    cross += (x != y) & (
                        (p[:, 0] == q[:, 0])
                        | (p[:, 0] == q[:, 1])
                        | (p[:, 1] == q[:, 0])
                        | (p[:, 1] == q[:, 1])
                    )
                elif len(self.edge_keys):
                    keys = torch.minimum(x, y) * self.parent_order + torch.maximum(x, y)
                    positions = torch.searchsorted(table["edge_keys"], keys)
                    cross += (positions < len(self.edge_keys)) & (
                        table["edge_keys"][positions.clamp_max(len(self.edge_keys) - 1)] == keys
                    )
        shared = torch.where(shares_first, a[:, 0], a[:, 1])
        common = torch.where(
            equal, source_degree, torch.where(adjacent, degrees[shared] + cross - 4, cross)
        )
        equal, adjacent = equal.long(), adjacent.long()
        other = 1 - equal - adjacent
        counts = torch.stack(
            (
                equal,
                adjacent,
                other,
                adjacent,
                common,
                source_degree - adjacent - common,
                other,
                target_degree - adjacent - common,
                backend.order - 2 + equal - source_degree - target_degree + 2 * adjacent + common,
            ),
            dim=-1,
        )
        return adjacent + 2 * other, counts

    def _parent_adjacent(self, source, target):
        if self.grandparents is not None:
            first, second = self.grandparents[source], self.grandparents[target]
            return (source != target) & (
                (first[:, 0] == second[:, 0])
                | (first[:, 0] == second[:, 1])
                | (first[:, 1] == second[:, 0])
                | (first[:, 1] == second[:, 1])
            )
        if not len(self.edge_keys):
            return np.zeros(len(source), dtype=bool)
        keys = np.minimum(source, target) * self.parent_order + np.maximum(source, target)
        positions = np.searchsorted(self.edge_keys, keys)
        return (positions < len(self.edge_keys)) & (
            self.edge_keys[np.minimum(positions, len(self.edge_keys) - 1)] == keys
        )

    def rows(self, start, stop):
        if not 0 <= start <= stop <= self.backend.pair_state_count:
            raise ValueError("atomic-count rows are outside the pair representation")
        # Concrete representatives are in the actual view's carrier labels.
        # Parent endpoint tables use the verified original carrier labels.
        first, second = self.backend.carrier_representatives(np.arange(start, stop))
        first, second = self.backend.carrier_inverse[first], self.backend.carrier_inverse[second]
        a, b = self.endpoints[first], self.endpoints[second]
        equal = first == second
        shares_first = (a[:, 0] == b[:, 0]) | (a[:, 0] == b[:, 1])
        adjacent = ~equal & (shares_first | (a[:, 1] == b[:, 0]) | (a[:, 1] == b[:, 1]))
        source_degree = self.degrees[a[:, 0]] + self.degrees[a[:, 1]] - 2
        target_degree = self.degrees[b[:, 0]] + self.degrees[b[:, 1]] - 2
        cross = np.zeros(stop - start, dtype=np.int64)
        for i in (0, 1):
            for j in (0, 1):
                cross += self._parent_adjacent(a[:, i], b[:, j])
        shared = np.where(shares_first, a[:, 0], a[:, 1])
        # Disjoint edges: the four possible cross edges are all common neighbors.
        # Incident distinct edges: cross=2+triangle; add degree(shared)-4.
        common = np.where(
            equal, source_degree, np.where(adjacent, self.degrees[shared] + cross - 4, cross)
        )
        codes = np.where(equal, 0, np.where(adjacent, 1, 2)).astype(np.int64)
        return codes, atomic_counts(
            self.backend.order, equal, adjacent, source_degree, target_degree, common
        )


def atomic_first_layer(encoder, ops):
    """Return the first updated state and optional initial invariant summary."""
    if torch.is_grad_enabled():
        raise ValueError("atomic first layer requires an outer torch.no_grad context")
    counts = LineAtomicCounts(ops.backend)
    prototype = next(encoder.parameters())
    codes = torch.arange(3, device=prototype.device)
    initial = encoder.pair_initialization(
        torch.cat((prototype.new_ones((3, 2)), encoder.initial_relation_embedding(codes)), dim=-1)
    )
    layer = encoder.layers[0]
    a, b = codes.repeat_interleave(3), codes.repeat(3)
    relations = layer.relation_embedding(codes)
    # Native message order: object(z), rel(z,x), rel(z,y), h(z,y), h(x,z).
    inputs = torch.cat(
        (prototype.new_ones((9, 1)), relations[a], relations[b], initial[b], initial[a]), dim=-1
    )
    messages = layer.message_second(layer.message_activation(layer.message_first(inputs)))
    result = prototype.new_empty((ops.pair_state_count, encoder.hidden_dim))
    summary = prototype.new_zeros(encoder.hidden_dim) if encoder.readout_layers == "all" else None
    readout = encoder.pair_readouts[0](initial) if summary is not None else None
    relation_cache = (
        torch.empty(ops.pair_state_count, dtype=torch.uint8, device=prototype.device)
        if ops._cache_relation_codes
        else None
    )
    for start, stop in ops.rows():
        if prototype.device.type == "cuda":
            relation, multiplicities = counts.rows_torch(start, stop, prototype)
            multiplicities = multiplicities.to(prototype)
        else:
            relation, multiplicities = counts.rows(start, stop)
            relation = torch.from_numpy(relation).to(device=prototype.device)
            multiplicities = torch.from_numpy(multiplicities).to(prototype)
        if relation_cache is not None:
            relation_cache[start:stop].copy_(relation)
        old = initial[relation]
        aggregate = multiplicities @ messages
        updated = layer.update(torch.cat((old, aggregate), dim=-1))
        if layer.residual:
            updated = updated + old
        result[start:stop] = encoder.norms[0](updated)
        if summary is not None:
            summary.add_((readout[relation] * ops.weights(start, stop, prototype)).sum(0))
    # Publish only a complete cache, using the codes already computed above.
    # PairStructure owns its size guard and releases it with this execution.
    if relation_cache is not None:
        ops._relation_code_cache = relation_cache
    return result, summary


def execute_joint_atomic(
    encoder, backend, *, row_chunk_size, channel_chunk_size, cache_joint_operands=False
):
    """Explicit inference path; training and backward replay never enter here."""
    from .streaming_executor import StreamingOptions, _layer_forward, _summary

    if torch.is_grad_enabled():
        raise ValueError("atomic first layer requires an outer torch.no_grad context")
    prototype = next(encoder.parameters())
    if not backend.order:
        # Validate the supported structural interface even for an empty carrier.
        LineAtomicCounts(backend)
        return prototype.new_zeros(encoder.output_dim)
    ops = PairStructure(backend, row_chunk_size=row_chunk_size, cache_relation_codes=True)
    options = StreamingOptions(
        row_chunk_size, channel_chunk_size, cache_joint_operands=cache_joint_operands
    )
    pairs, initial_summary = atomic_first_layer(encoder, ops)
    summaries = [initial_summary] if encoder.readout_layers == "all" else []
    if encoder.readout_layers == "all":
        summaries.append(_summary(encoder, pairs, None, ops, 1))
    for index in range(1, len(encoder.layers)):
        pairs, _ = _layer_forward(encoder, index, pairs, None, ops, options)
        if encoder.readout_layers == "all":
            summaries.append(_summary(encoder, pairs, None, ops, index + 1))
    if encoder.readout_layers == "last":
        summaries.append(_summary(encoder, pairs, None, ops, len(encoder.layers)))
    summaries.append(encoder.object_readout(prototype.new_ones((1, 1)))[0] * backend.order)
    return encoder.graph_readout(torch.cat(summaries))


__all__ = ["LineAtomicCounts", "atomic_counts", "atomic_first_layer", "execute_joint_atomic"]
