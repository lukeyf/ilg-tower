"""Controlled CoSp-PPGN++ ablation using the Co-Sparsify paper neighborhoods.

This is not the authors' unpublished BREC implementation. It substitutes the
paper's connected-component/biconnected-block contraction into our existing
PPGN++ and sums its shared per-component graph embeddings (identity outer map).
No cubic neighborhood tensor is constructed. Only dense carriers are supported.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..graphs import GraphResourceError
from .backbones import PPGNPlusPlusEncoder
from .matrix_backend import DensePairBackend, _matched

COSPARSE_LABEL = "CoSp-PPGN++ (paper neighborhoods)"


def _topology(relations: Tensor) -> tuple[list[list[int]], list[list[int]]]:
    """Iterative Tarjan decomposition; bridges are not blocks of size >= 3."""
    n = len(relations)
    neighbors = [torch.where(row == 1)[0].tolist() for row in relations]
    discovered, low, parent = [-1] * n, [-1] * n, [-1] * n
    components, blocks, edges = [], [], []
    clock = 0
    for root in range(n):
        if discovered[root] >= 0:
            continue
        discovered[root] = low[root] = clock
        clock += 1
        component = [root]
        stack = [(root, iter(neighbors[root]))]
        while stack:
            u, iterator = stack[-1]
            v = next(iterator, None)
            if v is not None:
                if discovered[v] < 0:
                    parent[v] = u
                    edges.append((u, v))
                    discovered[v] = low[v] = clock
                    clock += 1
                    component.append(v)
                    stack.append((v, iter(neighbors[v])))
                elif v != parent[u] and discovered[v] < discovered[u]:
                    edges.append((u, v))
                    low[u] = min(low[u], discovered[v])
                continue
            stack.pop()
            p = parent[u]
            if p < 0:
                continue
            low[p] = min(low[p], low[u])
            if low[u] >= discovered[p]:
                block = set()
                while edges:
                    edge = edges.pop()
                    block.update(edge)
                    if edge == (p, u):
                        break
                if len(block) >= 3:
                    blocks.append(sorted(block))
        components.append(sorted(component))
    return components, blocks


class CoSpDenseBackend(DensePairBackend):
    """Dense paper-neighborhood products, with inherited carrier provenance.

    The CPU budget guards a conservative topology-construction reserve before
    allocating adjacency lists. Product guards include quadratic inputs, outputs,
    backward intermediates and block gathers. They are allocation estimates, not
    a process-wide RAM guarantee; the runners retain their CUDA allocator cap.
    """

    def __init__(self, base: DensePairBackend) -> None:
        if not isinstance(base, DensePairBackend) or isinstance(base, CoSpDenseBackend):
            raise TypeError("CoSp-PPGN++ requires a plain DensePairBackend")
        reserve = 96 * (base.order**2 + base.order)
        if base.cpu_plan_bytes + reserve > base.limits.max_cpu_plan_bytes:
            raise GraphResourceError("CoSp topology preparation exceeds the CPU plan budget")
        self._base = base
        self.components, self.blocks = _topology(base.relations)
        self.full_product = len(self.components) == 1 and (
            base.order <= 2 or any(len(block) == base.order for block in self.blocks)
        )
        self._component_backends: list[CoSpDenseBackend] | None = None
        self.cpu_plan_bytes = base.cpu_plan_bytes + 64 * (base.order + sum(map(len, self.blocks)))

    def __getattr__(self, name):
        # All ordinary dense operations, limits and immutable provenance retain
        # the original implementation. The wrapper does not duplicate its matrix.
        return getattr(self._base, name)

    def component_backends(self) -> list[CoSpDenseBackend]:
        if len(self.components) == 1:
            return [self]
        if self._component_backends is None:
            children = []
            retained = self.cpu_plan_bytes
            for component in self.components:
                nodes = torch.tensor(component, dtype=torch.long)
                # Parent and earlier child plans remain resident while this
                # child's indexed matrix, constructor copies and topology
                # workspace coexist. Check their aggregate before allocating.
                size = len(component)
                reserve = 3 * size**2 * 8 + 96 * (size**2 + size)
                if retained + reserve > self.limits.max_cpu_plan_bytes:
                    raise GraphResourceError("CoSp component plans exceed the CPU plan budget")
                child = CoSpDenseBackend(
                    DensePairBackend(self.relations[nodes[:, None], nodes], limits=self.limits)
                )
                retained += child.cpu_plan_bytes
                if retained > self.limits.max_cpu_plan_bytes:
                    raise GraphResourceError("CoSp component plans exceed the CPU plan budget")
                children.append(child)
            self._component_backends = children
            self.cpu_plan_bytes = retained
        return self._component_backends

    def _workspace_estimate(self, channels: int, itemsize: int) -> int:
        # Nontrivial block interiors are pairwise disjoint off the diagonal.
        # Their gathered/saved matrices therefore occupy O(N^2 h), never O(N^3 h).
        factor = 5 if self.full_product else 24
        return factor * self.order**2 * channels * itemsize

    def matmul(self, left: Tensor, right: Tensor) -> Tensor:
        self._pair(left)
        self._pair(right)
        _matched(left, right)
        if self.full_product:
            return self._base.matmul(left, right)
        needed = self._workspace_estimate(left.shape[-1], left.element_size())
        if needed > self.limits.hard_device_bytes:
            raise GraphResourceError("CoSp product exceeds the hard device budget")
        if len(self.components) != 1:
            # This full-shape primitive is useful for independent equation checks.
            # The encoder below instead allocates/reads out components separately.
            output = left * 0 + right * 0
            for component, child in zip(self.components, self.component_backends(), strict=True):
                nodes = torch.tensor(component, dtype=torch.long, device=left.device)
                output[nodes[:, None], nodes] = child.matmul(
                    left[nodes[:, None], nodes], right[nodes[:, None], nodes]
                )
            return output
        diagonal_left = self.diagonal(left)
        diagonal_right = self.diagonal(right)
        output = diagonal_left[:, None, :] * right + left * diagonal_right[None, :, :]
        for block in self.blocks:
            nodes = torch.tensor(block, dtype=torch.long, device=left.device)
            a, b = left[nodes[:, None], nodes], right[nodes[:, None], nodes]
            product = torch.matmul(a.permute(2, 0, 1), b.permute(2, 0, 1)).permute(1, 2, 0)
            # Replace the endpoint contribution by the full block sum. This is
            # the paper's additive correction, without subtractive cancellation.
            output[nodes[:, None], nodes] = product
        # Diagonal targets range over the ENTIRE connected component, including
        # vertices outside every block containing the target.
        diagonal = (left * right.transpose(0, 1)).sum(dim=1)
        output.diagonal(dim1=0, dim2=1).copy_(diagonal.T)
        return output


def prepare_cosparsify_backend(backend: DensePairBackend) -> CoSpDenseBackend:
    """Prepare the current carrier, retaining its root/depth binding and limits."""
    if isinstance(backend, CoSpDenseBackend):
        return backend
    prepared = CoSpDenseBackend(backend)
    # Prepare children before runner memory preflight accounts for CPU metadata.
    prepared.component_backends()
    return prepared


class CoSpPPGNPlusPlusEncoder(PPGNPlusPlusEncoder):
    """Shared component PPGN++ readouts followed by their sum.

    Constructors, parameters and state-dict keys are exactly PPGN++'s. The outer
    component map is the identity; this finite instantiation is not claimed to
    attain every paper-level Co-Sparsify distinction. Empty graphs have the
    empty sum, a zero embedding with zero parameter derivatives. Each isolate
    is encoded by the shared PPGN++ on a singleton, including its learned head.
    """

    label = COSPARSE_LABEL

    def forward(self, backend: DensePairBackend) -> Tensor:
        prepared = prepare_cosparsify_backend(backend)
        children = prepared.component_backends()
        if len(children) == 1:
            # In particular, a biconnected graph executes the original dense
            # products and readout with exactly the same weights and operation order.
            return super().forward(children[0])
        if not children:
            parameter = next(self.parameters())
            return parameter.new_zeros(self.output_dim) + sum(
                weight.sum() * 0 for weight in self.parameters()
            )
        return torch.stack([super(CoSpPPGNPlusPlusEncoder, self).forward(c) for c in children]).sum(
            0
        )


__all__ = [
    "COSPARSE_LABEL",
    "CoSpDenseBackend",
    "CoSpPPGNPlusPlusEncoder",
    "prepare_cosparsify_backend",
]
