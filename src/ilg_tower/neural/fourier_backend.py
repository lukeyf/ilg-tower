"""Real Walsh/block-matrix execution for an explicit elementary abelian action.

The fixed spatial orbitals, atomic inputs and all nonproduct primitives have
exactly the OrbitalPairBackend contract. Only multiplication changes: the
commutant of an F2 action decomposes into real character blocks. No character,
orbital identifier or CFI coordinate is passed to the learned model.

The backend accepts validated commuting involutions of the input graph.
Character-block compilation is independent of the model and benchmark.
Autograd is first order only.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from ..graphs import GraphResourceError, IndexedGraph, LineGraphLimits, index_graph, line_graph_once
from .matrix_backend import (
    MatrixBackendLimits,
    OrbitalPairBackend,
    _integer,
    _matched,
    root_graph_digest,
)


def _compiler():
    from ..symmetry import characters

    return characters


def _source_digest() -> str:
    # The endpoint construction and shared backend also determine the cached
    # carrier/metadata. Editing either must rebuild a plan, just like editing
    # the character compiler; this is a cache key, not a frozen source lock.
    package = Path(__file__).resolve().parents[1]
    sources = (
        "neural/fourier_backend.py",
        "neural/matrix_backend.py",
        "graphs.py",
        "symmetry/characters.py",
        "symmetry/cfi.py",
    )
    digest = sha256(b"ilg-fourier-sources-v1\0")
    for relative in sources:
        digest.update(relative.encode())
        digest.update((package / relative).read_bytes())
    return digest.hexdigest()


def _validate_generators(
    graph: IndexedGraph, generators: Sequence[np.ndarray]
) -> tuple[np.ndarray, ...]:
    if len(generators) > 16:
        raise ValueError("Fourier action supports at most 16 commuting involutions")
    identity = np.arange(graph.order, dtype=np.int64)
    edge_codes = graph.endpoints[:, 0] * graph.order + graph.endpoints[:, 1]
    result = []
    for raw in generators:
        action = np.asarray(raw)
        if (
            action.dtype.kind not in "iu"
            or action.shape != identity.shape
            or not np.array_equal(np.sort(action), identity)
        ):
            raise ValueError("Fourier generator must be a permutation of root vertices")
        action = action.astype(np.int64, copy=True)
        if not np.array_equal(action[action], identity):
            raise ValueError("Fourier generators must be involutions")
        edges = np.sort(action[graph.endpoints], axis=1)
        if not np.array_equal(np.sort(edges[:, 0] * graph.order + edges[:, 1]), edge_codes):
            raise ValueError("Fourier generator must preserve root adjacency")
        if any(not np.array_equal(action[other], other[action]) for other in result):
            raise ValueError("Fourier generators must commute")
        result.append(action)
    # A one-dimensional action with full kernel faithfully represents a trivial
    # image; independent generators and a faithful action are not required.
    return tuple(result) if result else (identity,)


def _action_digest(generators: Sequence[np.ndarray]) -> str:
    digest = sha256(b"ilg-fourier-action-v1\0")
    digest.update(np.asarray([len(generators)], dtype="<u8").tobytes())
    for action in generators:
        digest.update(np.asarray(action, dtype="<u8").tobytes())
    return digest.hexdigest()


def cfi_root_generators(
    index: int, side: str, graph: IndexedGraph, manifest_path: str | Path | None = None
) -> tuple[np.ndarray, ...]:
    """Load BREC CFI coordinates and validate their action on the supplied graph.

    This helper accepts the canonical dataset labelling only. For a known
    relabelling p, transport each returned action as p[g[argsort(p)]]. The
    backend factory rechecks all transported actions against the labelled root.
    """
    c = _compiler()
    from ..symmetry.cfi import CFI_BASE_GRAPH6, decode_graph6, standard_cfi_with_coordinates

    if side not in {"left", "right"}:
        raise ValueError("side must be left or right")
    if manifest_path is None:
        manifest_path = Path(__file__).resolve().parents[1] / "symmetry/cfi_coordinates.json"
    try:
        manifest = json.loads(Path(manifest_path).read_text())
        entries = manifest.get("result", manifest)["entries"]
        entry = next(entry for entry in entries if int(entry["index"]) == index)
        base = decode_graph6(CFI_BASE_GRAPH6[index])
        generated, coordinates, base_edges = standard_cfi_with_coordinates(
            base, twisted=side == "right"
        )
        if coordinates != entry["coordinate_system"]["generated_vertex_coordinates"]:
            raise ValueError("CFI coordinate source mismatch")
        name = "generated_even_to_brec_left" if side == "left" else "generated_odd_to_brec_right"
        mapping = entry["coordinate_bijections"][name]
        p = np.asarray(mapping["generated_to_dataset"], dtype=np.int64)
        mapped_graph = index_graph(
            [(int(p[a]), int(p[b])) for a, b in generated.edges()], nodes=range(len(p))
        )
        if root_graph_digest(mapped_graph) != root_graph_digest(graph):
            raise ValueError("graph does not match the manifest's indexed CFI root")
        basis = c.cycle_basis_masks(base.number_of_nodes(), base_edges)
        actions = tuple(
            c.transport_root_permutation(
                c.root_cycle_permutation(coordinates, base_edges, mask), mapping
            )
            for mask in basis
        )
    except (KeyError, AssertionError, StopIteration) as error:
        raise ValueError("invalid or unsupported CFI manifest binding") from error
    return _validate_generators(graph, actions)


class _SpatialRelations:
    def __init__(self, orbitals):
        self.orbitals = orbitals

    def arrays(self):
        o = self.orbitals
        return tuple(
            v
            for v in (
                o.source_point_orbits,
                o.target_point_orbits,
                o.relative_cosets,
                o.representative_sources,
                o.representative_targets,
                o.weights,
                o.point_pair_offsets,
                o.point_orbits.point_orbit_labels,
                o.point_orbits.transporter_words,
            )
            if isinstance(v, np.ndarray)
        )

    def rows(self, targets, start, stop):
        o = self.orbitals
        shape = (len(targets), stop - start)
        z = np.broadcast_to(np.arange(start, stop), shape)
        a = np.broadcast_to(o.representative_sources[targets, None], shape)
        b = np.broadcast_to(o.representative_targets[targets, None], shape)
        return _compiler().spatial_orbital_indices(o, a, z), _compiler().spatial_orbital_indices(
            o, z, b
        )


def _walsh(value: Tensor) -> Tensor:
    """Unnormalised WHT on axis 1, inside a custom first-order operation."""
    result = value.clone()
    width = result.shape[1]
    step = 1
    while step < width:
        blocks = result.reshape(result.shape[0], width // (2 * step), 2, step, result.shape[-1])
        left, right = blocks[:, :, 0].clone(), blocks[:, :, 1].clone()
        blocks[:, :, 0] = left + right
        blocks[:, :, 1] = left - right
        step *= 2
    return result


class _Transform(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, backend, inverse):
        ctx.backend, ctx.inverse = backend, inverse
        return backend._transform(value, inverse=inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        return ctx.backend._transform(gradient, inverse=ctx.inverse, adjoint=True), None, None


class _FourierProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, backend):
        lf = backend._transform(left)
        rf = backend._transform(right)
        ctx.backend = backend
        ctx.save_for_backward(lf, rf)
        product = backend._block_product(lf, rf)
        return backend._transform(product, inverse=True)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        lf, rf = ctx.saved_tensors
        backend = ctx.backend
        product_gradient = backend._transform(gradient, inverse=True, adjoint=True)
        dl, dr = backend._block_gradients(lf, rf, product_gradient)
        del product_gradient
        left_gradient = backend._transform(dl, adjoint=True)
        del dl
        right_gradient = backend._transform(dr, adjoint=True)
        return left_gradient, right_gradient, None


class FourierPairBackend(OrbitalPairBackend):
    """Spatial [q,h] state, with exact real character-block multiplication."""

    def __init__(
        self,
        *,
        orbitals,
        layout,
        transform_plan,
        atomic,
        order,
        depth,
        root_digest,
        limits=None,
        transform_chunk_entries=65536,
        product_channel_chunk=4,
    ):
        _integer("transform_chunk_entries", transform_chunk_entries, positive=True)
        _integer("product_channel_chunk", product_channel_chunk, positive=True)
        self.orbitals, self.layout, self.transform_plan = orbitals, layout, transform_plan
        self.transform_chunk_entries = transform_chunk_entries
        self.product_channel_chunk = product_channel_chunk
        # A backend retains structural CUDA tensors for one device/dtype only.
        # No learned values or transformed pair states enter this cache.
        self._cuda_metadata_key = None
        self._cuda_metadata = None
        self.group_order = 1 << orbitals.beta
        self.stabilizer_orders = np.asarray(
            [1 << len(h) for h in orbitals.point_orbits.stabilizers], dtype=np.int64
        )
        p, q = len(orbitals.point_orbits.sizes), orbitals.orbital_count
        transpose = np.empty(q, dtype=np.int64)
        for start in range(0, q, 65536):
            stop = min(start + 65536, q)
            a = orbitals.source_point_orbits[start:stop].astype(np.int64)
            b = orbitals.target_point_orbits[start:stop].astype(np.int64)
            local = np.arange(start, stop) - orbitals.point_pair_offsets[a * p + b].astype(np.int64)
            transpose[start:stop] = orbitals.point_pair_offsets[b * p + a] + local
        super().__init__(
            order=order,
            provider=_SpatialRelations(orbitals),
            atomic=atomic,
            weights=orbitals.weights,
            point_sizes=np.asarray(orbitals.point_orbits.sizes),
            sources=orbitals.source_point_orbits,
            targets=orbitals.target_point_orbits,
            diagonal=orbitals.point_pair_offsets[np.arange(p) * (p + 1)],
            transpose=transpose,
            limits=limits,
            depth=depth,
            root_digest=root_digest,
        )
        self.cpu_plan_bytes += (
            layout.retained_numpy_bytes
            + transform_plan.retained_numpy_bytes
            + self.stabilizer_orders.nbytes
        )
        if self.cpu_plan_bytes > self.limits.max_cpu_plan_bytes:
            raise GraphResourceError("Fourier metadata exceeds max_cpu_plan_bytes")
        if (
            max((b.quotient_order for b in transform_plan.buckets), default=0)
            > transform_chunk_entries
        ):
            raise GraphResourceError(
                "transform_chunk_entries is smaller than one quotient transform"
            )

    def cuda_metadata_bytes(self, dtype=torch.float32):
        """Resident structural cache for one CUDA device and state dtype."""
        self._floating(torch.empty((), dtype=dtype))
        indices = sum(
            b.spatial_starts.size + b.packed_indices.size + b.quotient_order
            for b in self.transform_plan.buckets
        )
        weights = sum(len(support) for support in self.layout.supports)
        return 8 * indices + torch.empty((), dtype=dtype).element_size() * weights

    def _cuda_metadata_for(self, value):
        key = value.device, value.dtype
        if key != self._cuda_metadata_key:
            self._cuda_metadata = None
            self._cuda_metadata_key = None
            if self.cuda_metadata_bytes(value.dtype) > self.limits.hard_device_bytes:
                raise GraphResourceError("Fourier CUDA metadata exceeds the hard device budget")
            buckets = tuple(
                (
                    torch.as_tensor(b.spatial_starts.astype(np.int64), device=value.device),
                    torch.as_tensor(b.packed_indices.astype(np.int64), device=value.device),
                    torch.arange(b.quotient_order, device=value.device),
                )
                for b in self.transform_plan.buckets
            )
            inverse_stabilizers = tuple(
                torch.from_numpy(1.0 / self.stabilizer_orders[support]).to(
                    device=value.device, dtype=value.dtype
                )
                for support in self.layout.supports
            )
            self._cuda_metadata = buckets, inverse_stabilizers
            self._cuda_metadata_key = key
        return self._cuda_metadata

    def _transform(self, value, *, inverse=False, adjoint=False):
        result = torch.empty_like(value)
        cached = self._cuda_metadata_for(value)[0] if value.device.type == "cuda" else None
        # Forward and inverse-adjoint map spatial -> packed; the other two
        # operations map packed -> spatial. WHT is symmetric, not orthonormal.
        to_packed = inverse == adjoint
        for bucket_index, bucket in enumerate(self.transform_plan.buckets):
            m = bucket.quotient_order
            rows = max(1, self.transform_chunk_entries // m)
            scale = 1 / self.group_order if inverse else self.group_order / m
            for start in range(0, bucket.segment_count, rows):
                stop = min(start + rows, bucket.segment_count)
                if cached is None:
                    spatial = bucket.spatial_starts[start:stop, None].astype(np.int64) + np.arange(
                        m
                    )
                    packed = bucket.packed_indices[start:stop].astype(np.int64)
                    source, target = (spatial, packed) if to_packed else (packed, spatial)
                    si = torch.from_numpy(source).to(value.device)
                    ti = torch.from_numpy(target).to(value.device)
                else:
                    starts, packed, offsets = cached[bucket_index]
                    spatial = starts[start:stop, None] + offsets
                    si, ti = (
                        (spatial, packed[start:stop])
                        if to_packed
                        else (packed[start:stop], spatial)
                    )
                result[ti] = _walsh(value[si]) * scale
        return result

    def to_fourier(self, value):
        self._pair(value)
        self._floating(value)
        return _Transform.apply(value, self, False)

    def from_fourier(self, value):
        self._pair(value)
        self._floating(value)
        return _Transform.apply(value, self, True)

    @staticmethod
    def _floating(value):
        if value.dtype not in (torch.float32, torch.float64):
            raise ValueError("Fourier execution requires float32 or float64")

    def _blocks(self, value):
        channels = value.shape[-1]
        cached = self._cuda_metadata_for(value)[1] if value.device.type == "cuda" else None
        for chi, support in enumerate(self.layout.supports):
            n = len(support)
            if not n:
                continue
            start, stop = int(self.layout.offsets[chi]), int(self.layout.offsets[chi + 1])
            invh = (
                torch.from_numpy(1.0 / self.stabilizer_orders[support]).to(
                    device=value.device, dtype=value.dtype
                )
                if cached is None
                else cached[chi]
            )
            for channel in range(0, channels, self.product_channel_chunk):
                yield (
                    start,
                    stop,
                    n,
                    slice(channel, min(channel + self.product_channel_chunk, channels)),
                    invh,
                )

    def _block_product(self, left, right):
        result = torch.empty_like(left)
        for start, stop, n, channels, invh in self._blocks(left):
            left_block = left[start:stop, channels].reshape(n, n, -1).permute(2, 0, 1)
            right_block = right[start:stop, channels].reshape(n, n, -1).permute(2, 0, 1)
            out = torch.matmul(left_block * invh[None, None, :], right_block)
            result[start:stop, channels] = out.permute(1, 2, 0).reshape(n * n, -1)
        return result

    def _block_gradients(self, left, right, gradient):
        dl, dr = torch.empty_like(left), torch.empty_like(right)
        for start, stop, n, channels, invh in self._blocks(left):
            left_block = left[start:stop, channels].reshape(n, n, -1).permute(2, 0, 1)
            right_block = right[start:stop, channels].reshape(n, n, -1).permute(2, 0, 1)
            g = gradient[start:stop, channels].reshape(n, n, -1).permute(2, 0, 1)
            a = torch.matmul(g, right_block.transpose(1, 2)) * invh[None, None, :]
            b = torch.matmul(left_block.transpose(1, 2), g) * invh[None, :, None]
            dl[start:stop, channels] = a.permute(1, 2, 0).reshape(n * n, -1)
            dr[start:stop, channels] = b.permute(1, 2, 0).reshape(n * n, -1)
        return dl, dr

    def matmul(self, left, right):
        self._pair(left)
        self._pair(right)
        _matched(left, right)
        self._floating(left)
        # Inputs, saved transforms, output gradients and transformed gradients
        # coexist. This guard bounds this operation, not whole-model training.
        if (
            10 * left.numel() * left.element_size()
            + self._workspace_estimate(left.shape[-1], left.element_size())
            + (self.cuda_metadata_bytes(left.dtype) if left.device.type == "cuda" else 0)
            > self.limits.hard_device_bytes
        ):
            raise GraphResourceError("Fourier product exceeds the hard device budget")
        if not torch.is_grad_enabled():
            # Streaming forwards need no product adjoint. Release both input
            # transforms before allocating the inverse-transform output; the
            # floating-point operations and their order are unchanged.
            lf = self._transform(left)
            rf = self._transform(right)
            product = self._block_product(lf, rf)
            del lf, rf
            return self._transform(product, inverse=True)
        return _FourierProduct.apply(left, right, self)

    def _workspace_estimate(self, channels, itemsize):
        block = max((len(s) for s in self.layout.supports), default=0)
        transform = min(self.transform_chunk_entries, self.pair_state_count) * (
            5 * channels * itemsize + 16
        )
        gemm = 4 * block**2 * min(channels, self.product_channel_chunk) * itemsize
        # Additional full pair buffers beyond the generic active-layer proxy.
        packed = 4 * self.pair_state_count * channels * itemsize
        return packed + max(transform, gemm)

    def memory_estimate(self, hidden_dim, layers, *, dtype=torch.float32, checkpoint_layers=False):
        result = super().memory_estimate(
            hidden_dim, layers, dtype=dtype, checkpoint_layers=checkpoint_layers
        )
        metadata = self.cuda_metadata_bytes(dtype)
        result["resident_metadata_bytes"] = metadata
        result["estimated_device_bytes"] += metadata
        result["within_preferred_budget"] = (
            result["estimated_device_bytes"] <= self.limits.preferred_device_bytes
        )
        result["within_hard_budget"] = (
            result["estimated_device_bytes"] <= self.limits.hard_device_bytes
        )
        result.update(
            fourier_group_order=self.group_order,
            largest_character_block=max((len(s) for s in self.layout.supports), default=0),
            product_multiply_adds_per_channel=sum(len(s) ** 3 for s in self.layout.supports),
            scope="one graph; Fourier activation proxy, not measured CUDA peak or throughput",
        )
        return result


def _history(graph, depth, limits):
    current = graph
    history = []
    bounds = LineGraphLimits(
        max_vertices=limits.max_tower_vertices, max_edges=limits.max_tower_edges
    )
    for level in range(depth):
        if current.edge_count > limits.max_tower_vertices:
            raise GraphResourceError("Fourier line carrier exceeds max_tower_vertices")
        history.append(current.endpoints)
        if level + 1 < depth:
            current = line_graph_once(current, limits=bounds)
    return tuple(history)


def _atomic(graph, history, orbitals):
    q = orbitals.orbital_count
    result = np.empty(q, dtype=np.uint8)
    codes = graph.endpoints[:, 0] * graph.order + graph.endpoints[:, 1]
    for start in range(0, q, 65536):
        stop = min(start + 65536, q)
        a, b = (
            orbitals.representative_sources[start:stop],
            orbitals.representative_targets[start:stop],
        )
        if history:
            ea, eb = history[-1][a], history[-1][b]
            adjacent = (
                (ea[:, 0] == eb[:, 0])
                | (ea[:, 0] == eb[:, 1])
                | (ea[:, 1] == eb[:, 0])
                | (ea[:, 1] == eb[:, 1])
            )
        else:
            pair = np.minimum(a, b).astype(np.int64) * graph.order + np.maximum(a, b)
            adjacent = np.isin(pair, codes)
        result[start:stop] = np.where(a == b, 0, np.where(adjacent, 1, 2))
    return result


def fourier_cache_path(cache_dir, graph, root_generators, *, depth):
    actions = _validate_generators(graph, root_generators)
    binding = f"{root_graph_digest(graph)}-{_action_digest(actions)}-{_source_digest()}"
    return Path(cache_dir) / f"fourier-v1-{sha256(binding.encode()).hexdigest()}-r{depth}.npz"


def _pack(backend):
    o, point, layout = backend.orbitals, backend.orbitals.point_orbits, backend.layout
    arrays = {
        name: getattr(o, name)
        for name in (
            "source_point_orbits",
            "target_point_orbits",
            "relative_cosets",
            "representative_sources",
            "representative_targets",
            "weights",
            "point_pair_offsets",
        )
    }
    arrays.update(
        atomic=backend.atomic,
        point_labels=point.point_orbit_labels,
        point_words=point.transporter_words,
        layout_offsets=layout.offsets,
    )
    for chi, (support, local) in enumerate(zip(layout.supports, layout.local_indices, strict=True)):
        arrays[f"support_{chi}"] = support
        arrays[f"local_{chi}"] = local
    for i, bucket in enumerate(backend.transform_plan.buckets):
        arrays[f"starts_{i}"] = bucket.spatial_starts
        arrays[f"packed_{i}"] = bucket.packed_indices
    meta = dict(
        schema="ilg-neural-fourier-v1",
        source_sha256=_source_digest(),
        root_digest=backend.root_digest,
        depth=backend.depth,
        order=backend.order,
        pair_states=backend.pair_state_count,
        line_orders=backend._line_orders,
        beta=o.beta,
        representatives=point.representatives,
        sizes=point.sizes,
        stabilizers=point.stabilizers,
        quotient_orders=[b.quotient_order for b in backend.transform_plan.buckets],
    )
    return meta, arrays


def _payload_digest(meta, arrays):
    digest = sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode())
    for name, array in sorted(arrays.items()):
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _save(path, backend, action_digest):
    meta, arrays = _pack(backend)
    meta["action_digest"] = action_digest
    meta["payload_sha256"] = _payload_digest(meta, arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez(temporary, metadata=np.asarray(json.dumps(meta)), **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load(path, graph, depth, actions, options):
    c = _compiler()
    limits = options["limits"]
    with ZipFile(path) as archive:
        if sum(info.file_size for info in archive.infolist()) > limits.max_cpu_plan_bytes:
            raise GraphResourceError("Fourier cache exceeds CPU plan budget")
    with np.load(path, allow_pickle=False) as stored:
        meta = json.loads(str(stored["metadata"]))
        if meta.get("schema") != "ilg-neural-fourier-v1":
            raise ValueError("unsupported Fourier cache schema")
        line_orders = tuple(meta["line_orders"])
        if max((meta["order"], *line_orders)) > limits.max_tower_vertices:
            raise GraphResourceError("cached Fourier carrier exceeds max_tower_vertices")
        if max(line_orders[1:], default=0) > limits.max_tower_edges:
            raise GraphResourceError("cached Fourier predecessor exceeds max_tower_edges")
        q, p, beta = int(meta["pair_states"]), len(meta["sizes"]), int(meta["beta"])
        if q > limits.max_orbitals:
            raise GraphResourceError("cached Fourier orbital count exceeds max_orbitals")
        if not 1 <= beta <= 16 or q < 0:
            raise ValueError("invalid Fourier cache dimensions")
        if 120 * q + 32 * p**2 + 16 * (p + 1) * (1 << beta) > limits.max_cpu_plan_bytes:
            raise GraphResourceError("Fourier cache loading/copy estimate exceeds CPU budget")
        arrays = {name: stored[name] for name in stored.files if name != "metadata"}
    payload = meta.pop("payload_sha256", None)
    if payload != _payload_digest(meta, arrays):
        raise ValueError("Fourier cache payload digest mismatch")
    if (
        meta["source_sha256"] != _source_digest()
        or meta["root_digest"] != root_graph_digest(graph)
        or meta["depth"] != depth
        or meta["action_digest"] != _action_digest(actions)
    ):
        raise ValueError("Fourier cache binding mismatch")
    beta = meta["beta"]
    points = c.OrbitData(
        tuple(meta["representatives"]),
        tuple(meta["sizes"]),
        tuple(tuple(x) for x in meta["stabilizers"]),
        arrays["point_labels"],
        arrays["point_words"],
    )
    orbitals = c.SpatialOrbitals(
        beta,
        points,
        *(
            arrays[name]
            for name in (
                "source_point_orbits",
                "target_point_orbits",
                "relative_cosets",
                "representative_sources",
                "representative_targets",
                "weights",
                "point_pair_offsets",
            )
        ),
        None,
    )
    layout = c.CharacterBlockLayout(
        beta,
        tuple(arrays[f"support_{chi}"] for chi in range(1 << beta)),
        tuple(arrays[f"local_{chi}"] for chi in range(1 << beta)),
        arrays["layout_offsets"],
    )
    buckets = tuple(
        c.CharacterTransformBucket(m, arrays[f"starts_{i}"], arrays[f"packed_{i}"])
        for i, m in enumerate(meta["quotient_orders"])
    )
    plan = c.CharacterTransformPlan(layout, buckets, orbitals.orbital_count)
    backend = FourierPairBackend(
        orbitals=orbitals,
        layout=layout,
        transform_plan=plan,
        atomic=arrays["atomic"],
        order=meta["order"],
        depth=depth,
        root_digest=root_graph_digest(graph),
        **options,
    )
    backend._line_orders = line_orders
    backend._cache_hit = True
    return backend


def build_fourier_backend(
    graph: IndexedGraph,
    root_generators: Sequence[np.ndarray],
    *,
    depth: int,
    limits: MatrixBackendLimits | None = None,
    transform_chunk_entries: int = 65536,
    product_channel_chunk: int = 4,
    cache_dir: str | Path | None = None,
) -> FourierPairBackend:
    """Compile a fixed F2-action plan; never construct unused final edges.

    max_orbitals and a conservative CPU allocation proxy are checked before
    the large spatial/transform arrays are allocated. Preparation time is not
    bounded internally; production callers should use a process timeout.
    """
    _integer("depth", depth)
    _integer("transform_chunk_entries", transform_chunk_entries, positive=True)
    _integer("product_channel_chunk", product_channel_chunk, positive=True)
    limits = limits or MatrixBackendLimits()
    if graph.order > limits.max_tower_vertices or graph.edge_count > limits.max_tower_edges:
        raise GraphResourceError("Fourier root exceeds configured graph limits")
    actions = _validate_generators(graph, root_generators)
    options = dict(
        limits=limits,
        transform_chunk_entries=transform_chunk_entries,
        product_channel_chunk=product_channel_chunk,
    )
    path = (
        fourier_cache_path(cache_dir, graph, actions, depth=depth)
        if cache_dir is not None
        else None
    )
    if path is not None and path.exists():
        return _load(path, graph, depth, actions, options)
    c = _compiler()
    history = _history(graph, depth, limits)
    lifted = c.lift_generators(actions, history)
    order = len(history[-1]) if history else graph.order
    points = c.orbit_stabilizers(lifted, order)
    if order:
        work = c.fourier_work(len(actions), points.stabilizers)
        q = int(work["Q_A"])
    else:
        q = 0
    if q > limits.max_orbitals:
        raise GraphResourceError(f"Fourier orbital count {q} exceeds max_orbitals")
    # Parent primitive metadata uses int64; compiler and cache arrays remain
    # compact. Reserve construction temporaries, including pair offsets.
    if (
        120 * q
        + 32 * len(points.sizes) ** 2
        + 16 * (len(points.sizes) + 1) * (1 << len(actions))
        + sum(x.nbytes for x in history + lifted)
        > limits.max_cpu_plan_bytes
    ):
        raise GraphResourceError("Fourier plan construction estimate exceeds CPU budget")
    orbitals = c.compile_spatial_orbitals(lifted, points, retain_key_index=False)
    layout = c.compile_character_block_layout(orbitals)
    plan = c.compile_character_transform_plan(orbitals, layout=layout)
    backend = FourierPairBackend(
        orbitals=orbitals,
        layout=layout,
        transform_plan=plan,
        atomic=_atomic(graph, history, orbitals),
        order=order,
        depth=depth,
        root_digest=root_graph_digest(graph),
        **options,
    )
    backend._line_orders = tuple(len(pairs) for pairs in history)
    if path is not None:
        _save(path, backend, _action_digest(actions))
    return backend
