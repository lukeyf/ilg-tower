# Exact coherent/GEMM refinement and an ILG-3-WL neural blueprint

Status: implementation and research contract, 2026-08-12.

## Executive answer

The coherent/GEMM idea supports two related deliverables, but they require
different guarantees.

1. **Deterministic distinguisher.**  On every carrier `L^r(G)`, one pair-state
   folklore-WL round can be computed from exact color-pair count tables.  A
   count-table route and the existing sorted-multiset route induce the same
   partition, so an adaptive implementation may switch between them using the
   color count entering each round.  The reference path remains a collision-
   free certificate and fallback.
2. **Neural architecture.**  A matrix-product pair network can expose the same
   count tables through `C^2` channels when the current pair coloring has `C`
   classes.  With atomic initialization, sufficiently many rounds, and
   injective update and readout maps on a bounded input domain, this simulates
   pair 2-FWL and therefore has ordinary 3-WL graph-separating power.  This is
   an architecture-class result, not a claim that arbitrary learned weights
   or the repository's default finite-width checkpoint are exact WL oracles.

The finite-depth tower invariant is cumulative: it uses levels `0, ..., r`.
Deepest-only line graphs can forget isolates and Whitney-exceptional component
choices.  No existing line-graph ML result proves that one universal fixed
depth separates every graph pair.  That eventual claim belongs to the tower
theorem under formal development, not to the systems optimization below.

## Why the count table is exactly one 2-FWL round

Let `c(i,j)` be the current color of ordered pair `(i,j)` and let there be `C`
colors.  Pair 2-FWL refines `(i,j)` by its old color and the joint multiset

```text
{{ (c(i,g), c(g,j)) : g in V }}.
```

For colors `b,a`, define the indicator matrices

```text
R_b[i,g] = 1[c(i,g)=b],      R_a[g,j] = 1[c(g,j)=a].
```

Then ordinary matrix multiplication gives

```text
N_ba(i,j) = (R_b R_a)[i,j]
          = #{g : c(i,g)=b and c(g,j)=a}.
```

The multiset is over a finite `C x C` alphabet, so it is uniquely determined
by the full table `N(i,j)`, and the table is uniquely determined by the
multiset.  Consequently

```text
(c(i,j), sorted joint multiset)  <-->  (c(i,j), vec N(i,j))
```

is a bijection.  Canonical grouping by either side produces the same next
partition.  The argument is local to one carrier and one coloring; therefore
it applies unchanged to every iterated line graph `L^r(G)`.

For graph comparison, both graphs must be refined in one color namespace.
Running them independently and comparing locally assigned integer labels is
not a valid substitute.

## Deterministic adaptive algorithm

The safe dispatcher is:

```text
input: two pair-color matrices in one namespace, incoming color count C

if the estimated count working set fits and the calibrated count cost wins:
    compute every N_ba by matrix products
    reconstruct the final row and column from exact marginals
    group exact (old_color, count_table) records jointly
else:
    build packed joint messages
    sort each replacement multiset exactly
    group the full exact rows jointly

return the joint next coloring and route telemetry
```

The decision uses the **incoming** `C`.  A large number of colors produced by
the round does not retroactively make that round expensive.

### Exact low-color route

Only `(C-1)^2` interior products are necessary.  The omitted row and column
follow from

```text
sum_b N_ba(i,j) = #{g : c(g,j)=a},
sum_a N_ba(i,j) = #{g : c(i,g)=b}.
```

The implementation chunks target rows and batches interior color planes so
its count workspace is bounded by
approximately `q * N * C^2 * sizeof(count)`, where `q` is the row chunk.
Counts can be stored as `uint8`, `uint16`, `uint32`, or `uint64` according to
the larger of the two compared carrier orders.  The old color is encoded
separately; choosing its dtype from `N` would be unsound once `C > N`.

Floating GEMM is an implementation contract, not an algebraic shortcut.
Nonnegative binary products accumulated and returned in IEEE fp32 are exact
while all counts are at most `2^24`; fp64 extends that envelope to `2^53`.
Accelerator modes that silently use TF32, fp16, or bfloat16 do not inherit
that guarantee.  Outside an explicitly checked envelope, use integer
accumulation or the exact multiset fallback.

The public comparison engine accounts for indicator planes, marginals, count
chunks, and GEMM/reconstruction temporaries before each round. Adaptive mode
falls back to the multiset route if count workspace would exceed the declared
memory budget; forcing count instead raises a resource error. Retained exact
signature keys are bounded independently by the signature-byte limit and the
memory remaining after core/workspace arrays.

### Exact high-color route

The packed message at replacement `g` is the ordered color pair
`(c(i,g),c(g,j))`. The implementation builds target-column tiles, sorts each
complete replacement row in compiled NumPy code, and jointly groups the full
byte payload. This is deterministic and exact; Python hashing is only a
dictionary lookup accelerator, so unequal signatures cannot merge.

Checking only adjacent rows after sorting by hash is insufficient.  Under a
collision, a bucket ordered `A, B, A` would split two equal `A` signatures.
A future candidate-hash implementation must exact-group the entire bucket,
for example with a bucket-local dictionary keyed by full rows. A constant-hash
test would then be part of its acceptance suite.

### Complexity

For carrier order `N`, incoming color count `C`, and classical multiplication,
the low-color route uses

```text
time  Theta((C-1)^2 N^3 + C^2 N^2),
state Theta(C N^2 + q C^2 N)
```

up to grouping overhead.  Fast multiplication changes the product term to
`O(C^2 N^omega)`. The exact multiset route performs one length-`N` sort per
pair state, but constructs and sorts many target columns per compiled tile.
Neither route removes the intrinsic `Theta(N^2)` pair-state barrier.

The count route is attractive precisely on coherent families where `C`
stays small.  It becomes a bad choice on CFI-like inputs whose color count
quickly reaches hundreds or thousands; adaptive routing is essential.

## Adversarial correctness protocol

Optimization is accepted only after the following invariant test passes.

- Compare sorted-multiset, count-table, and a simple scatter/count oracle.
- Refine two graphs jointly to stability under each backend.
- Add an adversarial schedule that changes backend every round.
- Compare partitions up to relabeling after **every** round, not just the
  final graph decision.
- Include at least 200 seeded random graph pairs of unequal orders and a wide
  density range, plus order zero, order one, empty, complete, disconnected,
  and isolate-containing graphs.
- When the pinned BREC artifact is available, repeat the schedule test on a
  bounded selection at depths zero, one, and two and retain artifact digest,
  selected indices, color trajectories, and partition digests.

Different exact encodings may assign different numeric color IDs.  Equality
of raw IDs or ID-dependent histogram digests is therefore stronger than, and
not required for, equality of refinement partitions.

`experiments.scaling.run_coherent` makes crossover measurement reproducible:
it forces both routes on identical seeded `N x C` cases, checks joint
partition equality, and only then records timings, workspace telemetry,
source/config hashes, and a hardware-specific threshold for the tested grid.
The committed default grid (`N` 16/32/64 and `C` 2/4/8/16) is designed to
calibrate the configurable routing limit, whose portable conservative default
is currently `C <= 8`. The retained run on this host recommends `C <= 2` for
that small synthetic grid. The generated JSON—not either default—is the
evidence to use when selecting a threshold on another host or workload.

The optional `experiments.brec.audit_kernel_parity` runner implements the
pinned-dataset part of this protocol. The retained development record
[`brec_kernel_parity_v1.json`](../publication/evidence/brec_kernel_parity_v1.json)
passes the committed 24-pair bounded selection at all 72 requested depth
records (0/1/2), two rounds, and all four forced/alternating schedules. It
binds the exact artifact, source, config, carrier, trajectories, and partition
digests. Its source manifest is the authority for the tested checkpoint;
rerun after changes to covered source files.

## Neural structure with 3-WL separating power

Let `X_t[i,j,c]` be a one-hot representation of the current pair color.  The
protected coherent-count block computes

```text
M_t[i,j,b,a] = sum_g X_t[i,g,b] X_t[g,j,a].
```

This is a batch of matrix products and exposes the complete 2-FWL joint
multiset as `C^2` count channels.  An exact bounded-domain simulation uses an
injective map

```text
X_(t+1)[i,j] = Encode_t(X_t[i,j], M_t[i,j]),
```

where `Encode_t` is injective on the finite set of signatures that can occur
for the declared maximum carrier order.  The graph readout must likewise be
injective on the pair-color histogram.  Applying this at every line level and
using an injective cumulative readout over `0, ..., r` gives a finite-depth
ILG^r-3-WL simulation.

A practical trainable layer replaces the protected encoder with learned
maps, for example

```text
M_t(i,j) = sum_g phi_t(H_t(i,g)) odot chi_t(H_t(g,j)),
H_(t+1)(i,j) = psi_t(H_t(i,j), M_t(i,j)).
```

This is the 2-FGNN/PPGN matrix-product family.  On bounded domains, adequate
width and injective parameters exist, so the architecture class has 3-WL
separating power.  Training does not guarantee that optimization discovers
those parameters.  The strongest deployable design therefore keeps a
nonlearned exact color/count stream and compares its certificate directly
alongside the learned output.  Merely exposing exact coordinates to an
unconstrained scalar head is insufficient: a constant or feature-ignoring
head can erase them.  Alternatively, the certificate head itself must be
proved injective on the bounded signature domain.

For two-graph comparison, the one-hot channels entering each protected layer
must already be aligned, and next colors must be canonicalized in one shared
namespace.  Applying a single-tensor helper separately to two graphs does not
establish this joint-color contract.

The repository's two current backends fit into this picture:

- the factored joint-message layer is an exact algebraic factorization of its
  own unrestricted two-affine-layer message MLP, reducing comparable leading
  work from `O(N^3 h^2)` to `O(N^2 h^2 + N^3 h)`;
- the bilinear layer uses channelwise matrix products and has the PPGN/2-FGNN
  structure without materializing all triples.

Neither a default width `h`, a fixed three layers, nor arbitrary trained
weights establishes exact 3-WL equivalence by itself.

## One-GEMM coherent refinement: promising, but certified

Skresanov's probabilistic coherent-closure algorithm evaluates the bivariate
count polynomial at random weights, replacing the explicit `C^2` table by a
small number of weighted matrix products.  Its published bound is Monte Carlo
`O(N^(1+omega) log^2 N)` time and `O(N^2 log N)` space.

For this project, that suggests a future zero-error wrapper:

1. use reproducible weighted products to propose a refinement;
2. certify that the result is an input-refining coherent configuration;
3. if certification fails, add projections or fall back to exact packed
   refinement.

The final output is exact because the candidate is certified or replaced by
the deterministic oracle.  The speedup remains typical-case/probabilistic;
the deterministic worst case is still the fallback.  Collision-free base-
`B` encodings exist algebraically but require integers with
`Theta(C^2 log N)` bits and defeat ordinary hardware GEMM.

## Evidence and unresolved scaling boundary

The supplied coherent/GEMM plan reports large speedups on low-color strongly
regular and distance-regular BREC carriers, but only modest gains on CFI
families.  Those measurements were produced by external trial code and are
not treated as reproduced repository results until a pinned benchmark record
and comparison harness are committed.

Local diagnostics followed the expected low-color direction, but no timing
record is committed. Use the content-addressed scaling runner—not anecdotal
development timings—for any publication performance claim.

At stability, a coherent configuration can be described by intersection
numbers `p^c_ab` with

```text
R_a R_b = sum_c p^c_ab R_c.
```

This compresses stable algebraic data to `O(C^3)` scalars, independent of
`N`, and explains why low-class association schemes are favorable.  It does
not yet show how to construct the initial pair coloring or refinement algebra
of `L^(r+1)(G)` from the quotient at `L^r(G)` without materializing the next
carrier.  A line-graph vertex is an edge of the preceding graph, so its pair
atomic type depends on four preceding vertices.  Quotient-first line lifting
past the `N^2` wall remains an open research problem.

## Primary references

- Azizian and Lelarge, *Expressive Power of Invariant and Equivariant Graph
  Neural Networks*, ICLR 2021: [OpenReview](https://openreview.net/forum?id=lxHgXYN4bwl).
- Maron et al., *Provably Powerful Graph Networks*, NeurIPS 2019:
  [proceedings](https://proceedings.neurips.cc/paper/2019/hash/bb04af0f7ecaee4aae62035497da1387-Abstract.html).
- Piquenot et al., *G2N2: Weisfeiler and Lehman Go Grammatical*, ICLR 2024:
  [proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8ece25974724edad00c8d0bcc8a235e8-Abstract-Conference.html).
- Skresanov, *A probabilistic algorithm for computing coherent
  configurations*, [arXiv:2112.13045](https://arxiv.org/abs/2112.13045).
- Babel et al., coherent/cellular algebra stabilization:
  [arXiv:1002.1921](https://arxiv.org/abs/1002.1921).
- Wang and Zhang et al., *BREC*, ICML 2024:
  [PMLR](https://proceedings.mlr.press/v235/wang24cl.html).
- *Co-Sparsify*, AAAI 2026:
  [AAAI proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/39110).
- Yang and Huang, empirical line-graph expressivity study, NeurIPS 2024
  workshop: [workshop page](https://neurips.cc/virtual/2024/101444).

The last two results are complementary research inputs, not substitutes for
the repository's round-for-round exact oracle or for the Lean tower theorem.
