"""Share a Fourier algebra across verified, independently executed relabelings.

For an abelian action A on point orbits A/H_i, changing the representative of
orbit i by s_i changes a pair coordinate c to c+s_i+s_j modulo H_i+H_j.
The multiplication algebra and its Fourier tables are unchanged. We inherit
the base point-orbit order and choose the smallest *newly labelled* vertex in
each orbit. Atomic inputs therefore use the actual relabeling's gauges; no
embeddings or learned states are shared between cohort members.

This is exact over the reals. It need not reproduce the floating-point order
of independently rebuilding point-orbit order for every relabeling. Raw RPC
and its degeneracy diagnostics must still be evaluated on all actual runs.
"""

from __future__ import annotations

import numpy as np
import torch

from ..graphs import GraphResourceError, IndexedGraph
from .fourier_backend import FourierPairBackend, _compiler, _history
from .matrix_backend import root_graph_digest


def _readonly(array):
    array.flags.writeable = False
    return array


class FourierRelabelFamily:
    """One immutable base algebra, ancestry, and budgeted quotient lookup.

    ``family_cpu_bytes`` excludes ``shared_backend.cpu_plan_bytes``. Each view
    additionally owns ``relabel_cpu_bytes``; sum those fields over unique
    owners when reserving a complete cell. All views share one CUDA cache.
    """

    def __init__(self, base_backend: FourierPairBackend, original_root: IndexedGraph):
        if type(base_backend) is not FourierPairBackend:
            raise TypeError("a relabel family needs an original FourierPairBackend")
        if base_backend.root_digest != root_graph_digest(original_root):
            raise ValueError("base Fourier plan does not belong to the original root")
        self.shared_backend = base_backend
        self.original_root = original_root
        self.history = _history(original_root, base_backend.depth, base_backend.limits)
        if (len(self.history[-1]) if self.history else original_root.order) != base_backend.order:
            raise ValueError("base Fourier order disagrees with the line ancestry")
        c = _compiler()
        point = base_backend.orbitals.point_orbits
        types = tuple(sorted(set(point.stabilizers)))
        type_index = {basis: index for index, basis in enumerate(types)}
        self.point_types = _readonly(
            np.asarray([type_index[h] for h in point.stabilizers], np.int64)
        )
        # Number of stabilizer types, not carrier vertices. Budget this before
        # allocating it; no N-by-N or Q-sized relabel table is constructed.
        self.family_cpu_bytes = sum(a.nbytes for a in self.history) + self.point_types.nbytes
        count, group_order = len(types), base_backend.group_order
        self._check_budget(8 * count**2 + 32 * base_backend.order)
        sum_ids = np.empty((count, count), dtype=np.int64)
        bases = {}
        for i, first in enumerate(types):
            for j, second in enumerate(types):
                basis = c.gf2_row_basis(first + second)
                if basis not in bases:
                    bases[basis] = len(bases)
                    self._check_budget(
                        8 * count**2 + 2 * len(bases) * group_order + 32 * base_backend.order
                    )
                sum_ids[i, j] = bases[basis]
        lookup = np.empty((len(bases), group_order), dtype=np.uint16)
        for basis, index in bases.items():
            reduced = np.arange(group_order, dtype=np.uint16)
            for row in basis:
                reduced ^= np.where(reduced & (1 << (row.bit_length() - 1)), row, 0).astype(
                    np.uint16
                )
            pivots = {row.bit_length() - 1 for row in basis}
            free = [bit for bit in range(base_backend.orbitals.beta) if bit not in pivots]
            lookup[index] = 0
            for compact, ambient in enumerate(free):
                lookup[index] |= ((reduced >> ambient) & 1) << compact
        self.sum_ids, self.quotient_lookup = _readonly(sum_ids), _readonly(lookup)
        labels = point.point_orbit_labels.astype(np.int64)
        t = self.point_types[labels]
        local = lookup[sum_ids[t, t], point.transporter_words]
        keys = labels * group_order + local
        self.vertex_key_order = _readonly(np.argsort(keys))
        self.vertex_keys = _readonly(keys[self.vertex_key_order])
        self.family_cpu_bytes += sum(
            a.nbytes for a in (sum_ids, lookup, self.vertex_key_order, self.vertex_keys)
        )
        self._check_budget(0)

    def _check_budget(self, additional):
        if (
            self.shared_backend.cpu_plan_bytes + self.family_cpu_bytes + additional
            > self.shared_backend.limits.max_cpu_plan_bytes
        ):
            raise GraphResourceError("Fourier relabel family exceeds CPU plan budget")

    def relabel(self, relabelled_root: IndexedGraph, old_to_new_root_permutation):
        """Validate the root bijection and lift it without final line edges."""
        p = np.asarray(old_to_new_root_permutation)
        n = self.original_root.order
        if (
            p.shape != (n,)
            or not np.issubdtype(p.dtype, np.integer)
            or not np.array_equal(np.sort(p), np.arange(n))
        ):
            raise ValueError("invalid root relabeling permutation")
        expected = IndexedGraph(n, np.sort(p[self.original_root.endpoints], axis=1))
        if root_graph_digest(expected) != root_graph_digest(relabelled_root):
            raise ValueError("permutation does not produce the supplied relabelled root")
        p = p.astype(np.int64, copy=True)
        for endpoints in self.history:
            mapped = np.sort(p[endpoints], axis=1)
            order = np.lexsort((mapped[:, 1], mapped[:, 0]))
            p = np.empty(len(order), dtype=np.int64)
            p[order] = np.arange(len(order))
        return FourierRelabelBackend(self, relabelled_root, p)


class _RelabelRelations:
    def __init__(self, view):
        self.view = view

    def arrays(self):
        return self.view.shared_backend.provider.arrays()

    def rows(self, targets, start, stop):
        view = self.view
        a, b = view.carrier_representatives(targets)
        z = np.arange(start, stop)[None, :]
        return view.carrier_pair_indices(a[:, None], z), view.carrier_pair_indices(z, b[:, None])


class FourierRelabelBackend(FourierPairBackend):
    """A lightweight coordinate view; Q-sized arrays belong to its base only."""

    def __init__(self, family, relabelled_root, carrier_permutation):
        base = family.shared_backend
        # Deliberately bypass the constructor, which allocates Q-sized indices.
        self.__dict__.update(base.__dict__)
        # Exposing the unshifted table under view.atomic would silently give
        # incorrect inputs to consumers that bypass the tiled access hook.
        # It also prevents accidentally serializing a view as an original plan.
        self.__dict__.pop("atomic")
        self.family, self.shared_backend = family, base
        self._root_digest = root_graph_digest(relabelled_root)
        self.carrier_permutation = _readonly(carrier_permutation)
        self.carrier_inverse = _readonly(np.argsort(carrier_permutation))
        point = base.orbitals.point_orbits
        representatives = np.full(base.node_state_count, base.order, dtype=np.int64)
        np.minimum.at(representatives, point.point_orbit_labels, carrier_permutation)
        old_representatives = self.carrier_inverse[representatives]
        self.gauges = _readonly(point.transporter_words[old_representatives].copy())
        self.carrier_point_representatives = _readonly(representatives)
        self.relabel_cpu_bytes = sum(
            a.nbytes
            for a in (self.carrier_permutation, self.carrier_inverse, self.gauges, representatives)
        )
        self.family_cpu_bytes = family.family_cpu_bytes
        family._check_budget(self.relabel_cpu_bytes)
        self.cpu_plan_bytes = base.cpu_plan_bytes + family.family_cpu_bytes + self.relabel_cpu_bytes
        self.provider = _RelabelRelations(self)
        # Never retain a snapshot of an old owner cache in a view.
        self._cuda_metadata_key = self._cuda_metadata = None

    def _cuda_metadata_for(self, value):
        return self.shared_backend._cuda_metadata_for(value)

    def _coordinates(self, a, b, word):
        family = self.family
        return family.quotient_lookup[
            family.sum_ids[family.point_types[a], family.point_types[b]], word
        ]

    def relation_codes_at(self, indices):
        """CPU atomic codes for one arbitrary index tile in view coordinates."""
        raw = np.asarray(indices)
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("orbital indices must be integers")
        if raw.size and (raw.min() < 0 or raw.max() >= self.pair_state_count):
            raise ValueError("orbital index outside the pair representation")
        a, b = self.sources[raw], self.targets[raw]
        starts = self.orbitals.point_pair_offsets[a * self.node_state_count + b].astype(np.int64)
        delta = self._coordinates(a, b, self.gauges[a] ^ self.gauges[b]).astype(np.int64)
        mapped = starts + ((raw - starts) ^ delta)
        return self.shared_backend.atomic[mapped]

    def atomic_features(self, *, dtype, device):
        # This three-channel model input is already required by canonical
        # execution. Do not additionally materialize Q atomic labels on GPU.
        output = torch.empty((self.pair_state_count, 3), dtype=dtype, device=device)
        for start in range(0, self.pair_state_count, 65536):
            stop = min(start + 65536, self.pair_state_count)
            codes = torch.from_numpy(self.relation_codes_at(np.arange(start, stop))).to(device)
            output[start:stop] = torch.nn.functional.one_hot(codes, 3).to(dtype)
        return output

    def diagonal_mask(self, *, dtype, device):
        # On a diagonal point-orbit block s_i+s_i=0, so equality is unchanged.
        return self.shared_backend.diagonal_mask(dtype=dtype, device=device)

    def carrier_pair_indices(self, rows, columns):
        """Map actual newly labelled carrier pairs to this view's orbitals."""
        point = self.orbitals.point_orbits
        old_a, old_b = self.carrier_inverse[rows], self.carrier_inverse[columns]
        a, b = point.point_orbit_labels[old_a], point.point_orbit_labels[old_b]
        word = (
            point.transporter_words[old_a]
            ^ point.transporter_words[old_b]
            ^ self.gauges[a]
            ^ self.gauges[b]
        )
        local = self._coordinates(a, b, word)
        return (
            self.orbitals.point_pair_offsets[a.astype(np.int64) * self.node_state_count + b] + local
        )

    def carrier_representatives(self, indices):
        """Concrete representatives, primarily for independent dense checks."""
        a, b = self.sources[indices], self.targets[indices]
        word = self.orbitals.relative_cosets[indices] ^ self.gauges[b]
        local = self._coordinates(b, b, word)
        key = b * self.group_order + local
        old_target = self.family.vertex_key_order[np.searchsorted(self.family.vertex_keys, key)]
        return self.carrier_point_representatives[a], self.carrier_permutation[old_target]


__all__ = ["FourierRelabelFamily", "FourierRelabelBackend"]
