# Real Fourier execution of line-graph matrix networks

`FourierPairBackend` evaluates the same spatial pair program as
`OrbitalPairBackend`. It accelerates matrix multiplication when an explicitly
supplied group of commuting involutions acts on the root. It works with both
`PPGNPlusPlusEncoder` and `G2N2Encoder` through their existing backend interface.
All learned inputs remain equality, adjacency and nonadjacency; the group,
character and orbital indices are execution metadata only.

This implementation is optional and exact in real arithmetic. Floating-point
outputs and first-order gradients match independent dense execution up to
rounding. It does not make a finite network injective, train a model by itself,
or recognize suitable actions on arbitrary graphs. The general orbital backend
remains the fallback chosen explicitly by the caller.

## Construction and reuse

```python
from ilg_tower.neural.fourier_backend import (
    build_fourier_backend,
    cfi_root_generators,
)
from ilg_tower.neural.matrix_backend import MatrixBackendLimits

# graph must use the pinned BREC indexing for this one-time coordinate lookup.
generators = cfi_root_generators(index, "left", graph)
backend = build_fourier_backend(
    graph,
    generators,
    depth=3,
    limits=MatrixBackendLimits(
        max_orbitals=60_000_000,
        max_cpu_plan_bytes=16_000_000_000,
    ),
    transform_chunk_entries=65_536,
    product_channel_chunk=4,
    cache_dir=".cache/neural-fourier",
)
embedding = encoder(backend)
```

The shipped default manifest is
`publication/evidence/brec_cfi_backbone_manifest_v2.json`. Its supported CFI
indices are 320–359. The helper checks the manifest checksum, reconstructs the
appropriate CFI mate, and verifies the stored coordinate bijection against the
exact indexed root. There is no graph-isomorphism search. Every supplied
permutation is checked for adjacency preservation, involution and pairwise
commutation. Independent generators and a faithful action are unnecessary:
stabilizers are computed in the same abstract group throughout.

For a known vertex permutation `p`, conjugate each action `g` as
`p[g[np.argsort(p)]]`. The factory verifies these actions on the relabelled
root. The training runner retains each augmentation permutation, registers its
conjugated generators, and uses a dense root branch and a Fourier line branch.
It does not repeatedly rediscover CFI coordinates.

The endpoint history stops before constructing the unused final edge table.
Pair and node tensor shapes are `[q,h]` and `[p,h]`. All matrix primitives,
provenance fields `depth`/`root_digest`, and `memory_estimate` have the ordinary
orbital backend contract. `to_fourier` and `from_fourier` expose the linear
transforms for numerical audits. Products and transforms support float32 and
float64 and first-order autograd; double backward is deliberately unsupported.

Compilation reuses `experiments/brec/audit_cfi_cycle_wht.py` and the coordinate
constructor in `experiments/brec/audit_cfi_backbones.py`. An editable checkout
with the optional experimental dependencies is required. Importing the neural
package alone does not import those experimental modules.

Caches contain JSON metadata and NumPy arrays, loaded with `allow_pickle=False`.
Their keys bind the exact indexed root, depth, ordered generator basis, and a
combined SHA-256 of this backend and both reused source modules. A separate
payload digest covers every stored array and its shape/dtype. Relabellings or
source changes produce different caches; `.cache_hit` reports actual reuse.

## Why multiplication and its gradient are correct

Let the abstract group be `A = F2^beta`, with order `g`, and write its point
orbits as `A/H_i`. An invariant `(i,j)` block is a function on
`A/(H_i+H_j)`, whose order is `m`. The compiler supplies consistent quotient
coordinates and their characters, including all required packing permutations.
For each such spatial block the full-group Fourier transform and its inverse
are

`F = (g/m) WHT`, and `S = (1/g) WHT`.

The Walsh transform is unnormalised and satisfies `WHT^2 = m I`. The additional
factor `g/m` accounts for repeating a quotient function over the full group.
Only characters annihilating the point stabilizers have block entries. In
character `chi`, matrix multiplication becomes

`P_chi = L_chi diag(1/|H_j|) R_chi`.

The stabilizer factor converts a sum over the full group into the required sum
over the middle point orbit. Omitting it is incorrect for a nonfree action.
The implementation uses bounded batches of ordinary real matrix products;
there is no modular arithmetic in the learned model.

Backward applies the exact adjoints of these linear maps. First compute
`dP = S^T(dout)`, then

`dL = dP R^T diag(1/|H_j|)` and
`dR = diag(1/|H_j|) L^T dP`,

and finally apply `F^T` to both gradients. Because the Walsh matrix is
symmetric, `F^T` and `S^T` use the same butterflies with reversed packing and
the original scale factors. The custom product saves only its two transformed
operand tensors; it regenerates bounded transform indices in backward.

## Resources and the unresolved large-instance experiment

The spatial and packed representations each have
`q = sum_chi |I_chi|^2` entries. Product arithmetic becomes
`sum_chi |I_chi|^3` multiply-adds per channel, instead of the general streamed
orbital algorithm's `q N` replacement terms. Only bounded CPU index chunks are
copied to the device. `transform_chunk_entries` bounds each Walsh gather/scatter;
`product_channel_chunk` bounds simultaneous character-block channels. Pointwise
layers and spatial features still retain `q h` floating-point entries.

Root/line carrier limits and the exact orbital count are checked before large
plan allocation. A conservative CPU construction/copy proxy is checked before
compilation and cache loading; retained NumPy payload is checked again after
construction. These checks are not an operating-system resident-memory cap.
Preprocessing has no internal wall-clock timeout; production callers must use a
bounded worker process. Cache files may be several GB on difficult instances.

For BREC 324 at depth three, existing exact action artifacts give `N=44,760`,
`p=1,696`, and `q=57,734,610` on each side. The largest character block has order
1,696 and the product cost is 77,567,595,390 multiply-adds per channel, about
33.3 times fewer scalar summands than `q N`. This is an arithmetic comparison,
not a measured GPU speedup. The factory's default two-million-orbital cap must
be raised explicitly to compile this instance. The two retained Fourier plans
are estimated from their array shapes to occupy about 8.6 GB of CPU memory
combined, before other process memory. The default 8 GB *pair* plan guard
therefore also needs raising: use `max_cpu_plan_bytes=16_000_000_000`, or
`--cpu-plan-gb 16` in the training runner. This is separate from the GPU budget.

For four checkpointed layers in float32, the current conservative activation
proxy combines retained inputs/readout masks from both graphs with one active
backward layer. The Fourier workspace adds four full pair states and the larger
of a bounded Walsh workspace and a four-buffer block-product workspace:

| Hidden width | One pair state | Two-graph estimated peak |
|---:|---:|---:|
| 4 | 0.924 GB | 39.91 GB |
| 8 | 1.848 GB | 71.31 GB |
| 16 | 3.695 GB | 134.13 GB |

These decimal-byte estimates exclude CUDA context, allocator fragmentation,
model parameters and optimizer state. Width four has little headroom within
40 GB; width eight is a candidate for an 80 GB device. Neither fitting memory
nor using this width guarantees that training will distinguish the pair.
Checkpointing changes memory, not expressivity. No BREC-324 neural training or
CUDA benchmark has been run in the local CPU-only environment.

## Validation

`tests/test_fourier_backend.py` compares every primitive and its gradients with
independent dense execution on K4 and actual CFI(K4), at depths zero through
three, including asymmetric pair features and unequal stabilizers. Tests also
check transform inverses, numerical autograd gradcheck, bounded saved state,
empty/singleton/disappearing carriers, arbitrary trivial actions, cache
integrity and the shipped manifest's coordinate binding. Both complete
backbones match dense outputs and every parameter gradient with checkpointing
on and off. A CUDA parity test is present and skipped when CUDA is unavailable.

The training-runner tests additionally exercise independent relabellings,
conjugated generators, root/line branches, optimisation and held-out pair
statistics. These are implementation validation, not publication benchmark
results or evidence of full hard-cohort coverage.
