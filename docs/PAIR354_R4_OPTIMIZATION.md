# Pair 354 at depth four: exactness-preserving optimization plan

Status: engineering and certification contract, 2026-08-14.

## Objective and non-negotiable invariant

Pair 354 is the only BREC pair without a certified minimum line depth.  The
current evidence proves exact pair-refinement nonseparation through depth
three, so any sound positive certificate at depth four establishes its exact
minimum.

The reference invariant remains canonical joint pair 2-FWL.  Optimizations
are divided into two explicitly labelled classes:

1. **Lossless execution changes** such as automorphism quotients, compact
   carriers, deterministic external sorting, exact modular arithmetic with a
   proved range, and fresh-worker parallelism.  These may implement the full
   canonical algorithm.
2. **One-sided certifying screens** such as fixed modular coarsenings and a
   finite treewidth-two witness bank.  A mismatch is an exact positive
   certificate; equality is inconclusive and must never be reported as
   canonical nonseparation.

## Measured state barrier

For pair 354, the depth-four carrier has

```text
|V(L^4 G)| = 400,110
|E(L^4 G)| = 16,107,534
```

The cycle group `A = C_2^9` has 25,470 point orbits on the carrier.  Its
spatial/Fourier layout has

```text
Q_A = 3,533,454,834 entries per side
P_A = 42,819,791,787,582 scalar block-product terms per side
```

Here `P_A = sum_chi d_chi^3` is Fourier multiplication work.  It is **not**
the Burnside number of orbits on ordered triples.  These quantities must not
be interchanged.

The full root automorphism group has order 18,432 and contains `A` with index
36.  The exact Burnside census has now been completed.  On each mate it gives

```text
point orbits on L4             1,061
ordered-pair orbits      100,668,625
ordered-triple orbits 17,952,289,299,350
```

The point-orbit count was independently recovered by direct generator-orbit
traversal.  The earlier index bound

```text
q_full >= ceil(Q_A / 36) = 98,151,524 per side,
```

is nearly sharp for ordered pairs, but the tailored column certificate benefits
from the much smaller point-orbit count.  A literal representative-by-vertex
replacement pass still has at least
78,542,812,535,280 joint cells per round.  This rules out a straightforward
canonical depth-four scan on the current machine; it does not rule out a
tailored exact certificate.

## Lossless compact carrier

`CompactUpperGraph` stores the sorted upper triangle with one integer per
undirected edge.  The pair-354 depth-four carrier retains 67,631,024 bytes and
was constructed from the depth-three endpoint table in about 1.3 seconds.
The builder avoids NetworkX objects, a two-column output edge table, and a
global output lexicographic sort.

This representation is the common validation substrate for sparse screens.
It does not hide the quadratic pair-state barrier.

## Primary route: a tailored treewidth-two certificate

The generic 639-pattern depth-four bank has cyclomatic number at most three
and is provably blind to this treewidth-four CFI base.  The correct search
sector has cyclomatic number at least four; the implemented candidate keeps
the base's full cyclomatic number nine.

An explicit four-step leading-support chain ends in a graph `Q4` with 54
vertices, 62 edges, and a checked width-two decomposition.  Suppressing its
degree-two paths gives the following exact matrix circuit on a host with
adjacency `X`:

```text
K2 = X^2
K6 = X^6
U  = K2 .* K6 .* K6
F2 = K2 @ U
F6 = K6 @ U
hom(Q4, host) = sum_(x,m) F2[x,m] * F6[x,m]^2 * K6[m,m]
```

This identity was checked independently against generic width-two factor
elimination on small hosts.  Since `tw(Q4) <= 2`, a modular residue mismatch
between the two depth-four carriers is an exact pair-2-FWL positive
certificate.

### Push the circuit down one line level

Let `H=L^3(G)`, let `B` be its unsigned vertex-edge incidence matrix, set
`Q=B B^T`, and let `X=B^T B-2I` be the adjacency of `L(H)`.  Then

```text
X^k = (-2)^k I + B^T P_k(Q) B,
P2(t) = t - 4,
P6(t) = t^5 - 12t^4 + 60t^3 - 160t^2 + 240t - 192.
```

For one depth-four vertex `m`, represented by one edge of `H`, the complete
`K2[:,m]` and `K6[:,m]` columns therefore require only sparse signless-
Laplacian Krylov steps on the 19,926-vertex predecessor.  After forming `U`,
the same identity gives `F2[:,m]` and `F6[:,m]`.  Sharing powers between `P2`
and `P6` takes five sparse `Q` matvecs per seed, hence ten per representative
column rather than twelve.

### Exact locality before global sparse algebra

The circuit has a stronger support bound that should be tested before any
global matrix--block multiplication.  For a fixed column `m`, `K2[:,m]` is
supported in the radius-two ball.  Consequently `U[:,m]` is supported there,
and `F2[:,m]` is supported in the radius-four ball.  An intermediate vertex
at time `t` on a length-six walk from `supp(U)` to `supp(F2)` has distance

```text
at most min(2 + t, 4 + 6 - t) <= 6
```

from `m`.  Thus the complete scalar contribution of `m` is determined by its
induced radius-six rooted neighbourhood.  This gives an exact hybrid backend:

- preflight radius-six ball sizes on point-orbit representatives;
- use a compact local integer kernel when the ball is small;
- switch to batched global Krylov multiplication when the ball is dense; and
- verify both routes against each other on every calibration graph.

Rooted radius-six isomorphism types may also be shared even when their roots
lie in different global point orbits.  Such sharing is sound only after an
exact rooted-certificate check; heuristic neighbourhood hashes may route
candidates but may not decide equality.

The same locality supports exact cross-mate cancellation.  The two standard
CFI mates share a coordinate system and differ by one switched base-edge
gadget.  Lift the largest verified partial history isomorphism through the
line tower; whenever it maps an entire radius-six rooted neighbourhood, the
two corresponding column contributions are identical and may be removed
before arithmetic.  This is a proof-carrying optimization: every cancelled
root must carry the complete local adjacency-map check.  Its payoff should be
measured before implementation because the affected region may already cover
most of the small-diameter carrier.

The scalar column contribution is invariant on every automorphism point
orbit.  Evaluate one representative, multiply by its exact orbit size, and
sum modulo a public prime.  This needs only a handful of 400,110-entry vectors
and predecessor CSR/incidence arrays; it never creates a depth-four pair
matrix or pair-orbital vector.

### Parallel execution policy

- Partition point-orbit representatives into deterministic chunks.
- Use fresh processes and memory-mapped read-only endpoint/CSR arrays.
- Reduce chunk residues in orbit-index order, independently of scheduling.
- Benchmark one, two, and four workers; do not run both graph sides
  concurrently on an 8 GiB machine.
- Give every worker an RSS cap and the parent a whole-job watchdog.
- Start with one exact small prime.  Add primes only after an equal residue;
  any first mismatch already proves an integer mismatch.

This column-streaming evaluator is the highest-priority production prototype.
If its residue is equal, extend it as a compiled beta-nine circuit bank rather
than reverting immediately to generic WL.  Candidate profiles reuse the same
`X^k[:,m]` Krylov columns; group patterns by their Hadamard bundle, reuse
`B U`, and evaluate all requested outer path lengths from one Krylov sequence.
This amortizes most sparse work across a source bank while every individual
treewidth-two residue remains independently certifying.

Candidate-bank compilation should be column-major: compute the required
`X^k[:,m]` family once, group candidates with the same Hadamard bundle, and
accumulate many scalar residues before releasing the block.  The source bank
then increases cheap pointwise work rather than repeating graph scans.

### First production result

The audited full-automorphism evaluator completed the `Q4` circuit under
three public primes.  The two mates produced the same residues 13,240 modulo
524,287, 91,800 modulo 131,071, and 57,737 modulo 65,521.  At every prime the
1,061 retained per-orbit contribution vectors were byte-identical.  This is a
rigorous miss for this one treewidth-two witness, not a depth-four
nonseparation result.

Each side used 67 blocks of width 16, 670 physical sparse block matvecs, and
10,610 scalar-equivalent column matvecs.  The exact evaluation kernels took
18.04 and 17.83 seconds; complete side processes took 20.23 and 20.00 seconds
and peaked at 466,829,312 and 470,384,640 bytes.  The preflight's launch
estimate was 459--471 MB, below the 896 MiB cap.  Physical contribution
receipts were retained and the cached result was revalidated by recomputing
the orbit-weighted sums.

The next certifying step is therefore the compiled beta-nine bank described
above: reuse the same sparse Krylov columns across many independently
certified series-parallel source graphs, stop at the first residue mismatch,
and retain every equal result only as an inconclusive screen outcome.

### Compiled bank and rooted-closure results

The first compiled bank contains 32 pairwise non-isomorphic explicit
treewidth-two graphs: twelve nested path--Hadamard circuits and twenty
low-symmetry four-round theta descendants.  All are simple, connected, and
have cyclomatic number nine.  They share `K2` through `K6`, four parallel
kernels, and exactly 32 series recurrences.

The production `p=524287` backend compiles one audited C++20 kernel in an
isolated, RSS-monitored process group, promotes the hashed binary once, and
then runs the two mates sequentially.  Native `uint32` output is widened to
the backend-independent canonical `uint64` contribution receipt before any
comparison.  Relative to the canonical NumPy implementation on a
pair-shaped synthetic carrier, the native path measured a 14.3-fold speedup.

On pair 354, each side used 133 batches of width eight, 103,978
scalar-equivalent `Q` matvecs, 185,938,318,980 edge-column updates, and
13,584,534,720 candidate-row updates.  The native evaluations took 73.51 and
73.34 seconds and peaked at 612,171,776 and 643,596,288 bytes.  The recorded
parent-plus-maximum-child envelope was 822,378,496 bytes, below one GiB.
All 32 modular residues agreed.  More strongly, the two complete
`32 x 1,061` rooted contribution matrices were byte-identical, with canonical
digest `914ef543...a79a495`.  This is an exact miss for the finite bank, not a
depth-four nonseparation certificate.

The retained rooted matrix supports a much larger exact postpass without
another graph scan.  Identifying the fixed roots of two, three, or four bank
members gives respectively 528, 5,984, and 52,360 explicit one-point-union
witnesses.  A shared-prefix evaluator checked all 58,872 witnesses using
62,497,144 modular multiplications instead of the literal 242,383,328, with
under one MiB of active state.  No residue differed.  The next banks must
therefore change the rooted information---for example through asymmetric
rerooting, rooted tree/cycle tags, odd path profiles, or alternative local
spanning-tree supports---rather than forming more polynomials of the same
rooted vectors.

## Exact first-round screen

For `G=L(H)`, the complete first pair-refinement signature of `(e,f)` is
determined by

```text
(atomic(e,f), degree_G(e), degree_G(f), |N_G(e) intersect N_G(f)|).
```

The implemented engine has two exact routes:

- With automorphisms, evaluate one complete row for each point-orbit
  representative and multiply by its orbit size.  This costs
  `O(number_of_point_orbits * |E(H)|)` and uses bounded vectors.
- Without automorphisms, generate disjoint-edge cross events into private
  radix partitions, sort and run-length encode each partition, and recover
  zero-common-neighbour counts analytically.

Both routes emit the same canonical sorted histogram and are checked against
literal pair refinement.  This is a cheap rigorous screen and a compact-
carrier validation control.  Equality after one round says nothing about
later rounds.

The audited production run evaluated all
`160,088,012,100` ordered pairs per mate through the exact full-automorphism
quotient.  Each side required `424,516,710` representative-row evaluations
and produced the same 1,796 literal signature rows, with histogram digest
`096d06fb...f8f5d6`.  The side kernels completed in 9.09 and 8.92 seconds and
peaked at 173,457,408 and 149,864,448 bytes; the conservative recorded
parent-plus-child envelope was 285,163,520 bytes.  A content-valid cached
replay reopened the physical histogram receipt and revalidated the terminal
semantics.  Therefore pair 354 is not separated in the first exact
pair-refinement round on `L^4`; later rounds remain completely open.

## Full-group Burnside and representation preflight

The completed Burnside census enumerates the automorphism group only on the
136-vertex root, classifies conjugacy classes there, and lifts one class
representative at a time through endpoint tables.  It returns exact point,
pair, triple, and cross-carrier orbit counts without constructing any
orbital.

For pair 354 it found 120 conjugacy classes and the same 1,061 point,
100,668,625 ordered-pair, and 17,952,289,299,350 ordered-triple orbits on both
mates.  The two fresh side processes took 11.94 and 11.66 seconds and peaked
at 251,215,872 and 257,867,776 bytes, respectively, under a 640 MiB watchdog.
The exported point-orbit partitions retain 5.30 MB per side and are
content-addressed; their validators recompute exact generator reachability
and bind them to the root certificates, coordinate maps, complete carrier
history, and compact depth-four graph.

For carriers `X_i,X_j`, the cross count

```text
C_ij = (1/|G|) sum_g fix_Xi(g) fix_Xj(g)
```

is the exact dimension of the invariant rectangular `X_i x X_j` state.  It
is useful for sizing incidence-pushed circuits.  Neither `C_ij` nor the
Burnside triple-orbit count is a Fourier multiplication count.

The representation-level census is also exact.  The 512 cycle-space
characters form only 36 orbits under `Aut(B) = S3 x S3`, but selecting one
raw block per character orbit reduces state from 3,533,454,834 to
1,094,635,467 entries and cubic work by only about twofold: fixed characters
dominate.  Full little-group commutants reach the measured 100,668,625 state
entries, a 35.10-fold reduction from the cycle algebra.

The dominant trivial character illustrates why irreducible decomposition is
essential.  Its 25,470-dimensional permutation representation has nine
irreducible multiplicities

```text
1061, 838, 1876, 515, 458, 961, 1561, 1283, 2809.
```

The associated commutant has 18,719,142 entries instead of 648,720,900, and
its decomposed cubic work is 37,585,401,094 instead of
16,522,921,323,000.  This makes a projective little-group backend credible as
a later fallback, but it is still larger than the tailored orbit-column
screens.  The odd mate requires its measured projective cocycle, not an
ordinary semidirect shortcut.

A less ambitious lossless intermediate is point-stabilizer compression.  For
a representative `m`, every intermediate column is constant on orbits of
`Aut(L4)_m`.  A weighted quotient operator therefore evaluates the same
column with one state per stabilizer orbit.  Quotients can be cached by
stabilizer conjugacy type while the global batched kernel remains an oracle.
Summed over all representatives this state count is the full pair-orbital
count, so it does not eliminate the worst-case barrier, but it can reduce the
tailored column workload without changing the invariant.

## Further implementation opportunities

### Arithmetic and vectorization

- Use a public ladder of small primes and stop on the first mismatch.  Primes
  such as 65,521, 131,071, and 524,287 keep sparse row sums in narrow exact
  lanes for the observed maximum degree; each backend must still prove its
  own accumulation bound.
- For dense tiles, use float64 GEMM only when the complete dot-product bound
  is below `2^53`; otherwise use limb splitting or integer kernels.
- For sparse `Q` matvecs, share the Krylov sequence for `P2` and `P6`.
- Fuse incidence gather, modular multiply, and endpoint scatter in a native
  kernel; avoid Python loops and `np.add.at` in production.
- Exploit Mersenne reduction for `p=131071` or `p=524287` in the native
  screen, while retaining a scalar reference implementation.
- Benchmark contiguous batch widths 4, 8, 16, and 32.  On the current ARM
  host, a native row kernel should vectorize across columns with NEON, avoid
  scatter atomics, and reuse the predecessor adjacency from cache.
- A Metal integer kernel is a later option, not a default dependency.  It is
  admissible only with integer modular operations or a complete floating-
  point exactness proof, and must match the CPU oracle bit for bit.

### Scheduling and concurrency

- Prefer one wider sparse block to several narrow concurrent blocks until
  memory bandwidth saturates.  Threads help only when the sparse backend
  releases the GIL and does not start an opaque nested thread pool.
- Above saturation, use coarse fresh-process chunks with shared read-only
  memory maps.  Pin deterministic orbit ranges to workers and merge residues
  in range order.
- Never evaluate both mates concurrently on the 8 GiB host.  Releasing the
  first carrier and allocator arena before spawning the second side is more
  valuable than side-level parallelism.
- Record physical edge scans, scalar-equivalent edge-column updates, modular
  operations, peak RSS, and time per orbit.  Choose batch and worker counts
  from measured bandwidth, not from core count alone.

### Native-kernel calibration

A dependency-free C++20 prototype implements exact `p=524287` CSR `Q`
blocks, incidence blocks, paired transpose projection, modular Hadamard
products, and deterministic weighted reduction.  On a synthetic predecessor
matched to the pair-354 dimensions (19,926 vertices and 398,520 edges), batch
16 with four threads measured:

```text
Q block            0.53 ms native   3.29 ms SciPy   443 ms NumPy
incidence block    1.48 ms native   4.70 ms SciPy   432 ms NumPy
transpose pair     2.89 ms native                  57.2 ms NumPy
Hadamard bundle    3.69 ms native                  42.6 ms NumPy
```

The modeled major-kernel time is about 20.9 ms per orbit batch, with roughly
160 MiB of conservatively accounted state at batch 16.  Extrapolating even
the larger 25,470-orbit cycle-subgroup partition gives about 67 seconds for
both sides before orchestration margin.  The exact full-group partition has
only 1,061 representatives per side, so the same kernel-only extrapolation is
about 2.8 seconds jointly.  These remain synthetic kernel numbers, not a
pair-354 residue.  Production integration should fuse each Horner chain,
reuse a persistent thread pool, and retain the audited SciPy path as a
portable bit-exact oracle.

### Storage and I/O

- Use little-endian `uint32` residues and carrier indices where proved safe,
  `uint64` offsets, and content-addressed `.npy`/raw streams.
- Delete derived stages only after the next stage is atomically committed and
  validated.
- Use sequential access advice and fixed-size double buffers for external
  radix or matrix tiles.
- Never retain both graph sides' large mutable state in one process.

### Adaptive certifying screens

- Stage channels from cheapest to most expensive and stop on the first
  weighted-histogram mismatch.
- Use modular WHT/moment refinement only as a labelled positive screen.
- Use the exact `Q4` residue before a general four-round WHT scan: the witness
  needs two pushed-down products instead of roughly twenty-four generic
  fingerprint products.
- Keep literal-signature verification as the collision-free fallback whenever
  an equality or exact canonical partition is claimed.

### If full canonical refinement is eventually required

The next lossless implementation ladder is:

1. compile the full automorphism action and two-point stabilizer types;
2. retain colors and weights in fixed-width memory-mapped arrays;
3. route exact signatures by modular fingerprints, but include the old color
   and resolve every non-singleton bucket by literal sorted signatures in one
   joint namespace;
4. stream one exact bucket at a time and discard it only after atomic color
   commit;
5. use semidirect Fourier blocks with little-group multiplicity spaces where
   they are smaller than the full-group orbital stream; and
6. distribute deterministic orbital or character ranges, never the shared
   color-namespace decision itself.

These changes can lower constants and peak memory, but they cannot erase the
measured depth-four pair-state lower bound.  They are fallback engineering
after the exact local witness routes, not a reason to allocate quadratic
state optimistically.

## Acceptance protocol

Every optimized backend must pass all of the following before a pair-354 run:

1. exact agreement with a literal oracle on randomized small graphs;
2. identical results for one, two, and four workers;
3. forced-collision, zero-size, disconnected, and high-multiplicity controls;
4. pre-allocation refusal under memory, work, disk, and index-width caps;
5. content/source/config digests and atomic artifacts;
6. fresh-process RSS monitoring and no unaccounted child process;
7. explicit result semantics: exact positive, exact equality, or inconclusive.

The Burnside metadata stage is complete.  The remaining execution order is:
asymmetric rerooted and rooted-tag banks, then progressively richer shared
path--Hadamard circuits with alternative core collapses.  The exact `Q4`
residue, the 32-member beta-nine bank, its 58,872-member rooted closure, and
the exact first-round control are complete and equal on the two mates.  A
representation-level little-group backend remains the lossless fallback if
the targeted banks miss; a direct pair-orbital or cycle-WHT materialization
remains outside the machine envelope.
