# Pair 354: exact depth-four optimization roadmap

## Objective and correctness contract

Pair 354 is the only BREC pair without an exact minimum separating line
depth.  Exact joint pair refinement is stable and nonseparating through
`L^3`, so any sound positive result on `L^4` certifies the exact minimum
`r = 4`.

The optimization objective is therefore narrower than full materialized
2-FWL:

1. find any exact positive certificate on `L^4`;
2. preserve the canonical joint-pair semantics whenever refinement is used;
3. keep the complete live process tree strictly below 1 GiB; and
4. persist enough source, input, configuration, and raw-result evidence to
   revalidate every terminal claim.

A modular mismatch is an exact positive certificate because unequal residues
imply unequal integer quantities.  Equality of a finite witness bank, a fixed
set of public moments, or a finite set of moduli is always reported as
inconclusive.

## Fixed problem geometry

The current audited artifacts establish the following dimensions.

| Quantity | Exact value |
| --- | ---: |
| `|V(L^4)|` | 400,110 |
| `|E(L^4)|` | 16,107,534 |
| root automorphism-group order | 18,432 |
| full-automorphism point orbits on `L^4` | 1,061 |
| full-automorphism ordered-pair orbits | 100,668,625 |
| full-automorphism ordered-triple orbits | 17,952,289,299,350 |
| representative rows in one full point-orbit pass | 424,516,710 |

The two `L^4` carriers share 396,526 of 400,110 endpoint edges (99.1042%).
Only 3,584 edges per side differ, incident to 1,760 `L^3` vertices.  Their
degree vectors, point-orbit representatives, orbit sizes, and representative
endpoint rows align exactly.  This is valuable for paired execution, but it
is not by itself a valid skip rule: the affected radius reaches every root by
distance six.

The full canonical first pair-refinement round has already been evaluated
exactly.  Both sides have the same literal histogram (1,796 signatures), so a
separator must use a later refinement round or a more global width-two
homomorphism witness.

## Ranked execution plan

### 1. Reuse explicit width-two witness circuits

This is the cheapest exact route because a single unequal homomorphism count
already proves joint-pair separation.

- The first 32 path-Hadamard circuits and their 58,872 degree-two-to-four
  rooted-gluing closure were equal modulo 524,287.
- The 108 right-root tags crossed with those 32 circuits added 3,456 explicit
  witnesses.  They were equal modulo 524,287 in about 35 seconds per side,
  with a 296 MB maximum child peak.
- The next bank completes the remaining 164 four-round theta profiles and
  evaluates both the attachment root and a genuinely different adjacent
  six-cycle root.  Its expensive recurrences are shared across all candidates.

Engineering rules:

- materialize and certify each small witness graph, not `L^4`;
- require an explicit width-two decomposition;
- stream one side at a time and retain only orbit-indexed contributions;
- reuse path powers, series recurrences, Hadamard nodes, and rooted closures;
- store raw per-orbit contributions so later gluing closures require no sparse
  graph pass; and
- use a compiled native kernel only through a content-addressed, self-tested,
  process-isolated build receipt.

### 2. Run the sparse canonical second-round screen

For `G = L(H)`, the first-round colour of `(e,f)` is determined by its atomic
type, the two line degrees, and the common-neighbour count.  For an anchor
`e`, this feature differs from its degree baseline only on the closed
radius-two set `D_e`.

The exact second-round row can therefore be evaluated as a baseline plus
sparse corrections.  For pair 354, the fixed full-automorphism representatives
give:

| Work item per side | Exact count |
| --- | ---: |
| representative deviation entries | 1,809,046 |
| nested sparse corrections | 3,469,155,678 |
| radius-four targets | 69,240,429 |
| maximum `|D_e|` | 2,603 |
| maximum radius-four target set | 100,997 |

The native pair-shaped benchmark sustains about 243 million exact nested
updates per second at roughly 253 MB RSS, projecting about 14.3 seconds per
side for the correction phase of the first public channel.  Four public power
sums modulo 524,287 are accumulated without writing the 13.58 GB direct key
stream.  A moment mismatch is a rigorous positive certificate for the literal
second-round histogram; equality remains inconclusive.

Implementation priorities:

1. generate deviations directly from endpoint incidence, never from a dense
   `400110 x 400110` matrix;
2. precompute the small degree/palette/token tables;
3. use work-balanced representative ranges and thread-private scratch;
4. initialize dense degree-bin baselines vectorially;
5. regenerate `D_g` in output-linear time with generation stamps rather than
   binary searches or hash tables;
6. reduce each completed representative row immediately with its exact orbit
   weight; and
7. merge thread partials in fixed range order.

### 3. Increase sketch discrimination without changing refinement semantics

If the first public channel is equal, the next cheapest steps reuse the same
canonical sparse row computation:

- add independent public token maps at the same prime;
- add safe odd primes with independently derived overflow bounds;
- evaluate several token channels in SIMD lanes so neighbourhood generation
  is shared;
- add higher power sums only when the modular reduction bound remains safe;
  and
- cache carrier- and palette-dependent tables across channels, not result
  claims.

Every channel is a deterministic pushforward of the literal second-round
signature.  Different pushed-forward histograms prove literal inequality.
No number of equal channels is silently promoted to exact equality.

### 4. Resolve only ambiguous literal buckets

If many public channels remain equal, retain their compact row fingerprints
and identify only cross-side buckets that could still differ.  For those
buckets:

- reconstruct complete contingency tables one representative row at a time;
- hash-partition to bounded external runs;
- compare old colour plus sorted literal message multiplicities;
- maintain one joint namespace across both graphs; and
- let hashes route work but never decide equality.

This preserves canonical pair refinement while avoiding a global retained
signature table.  The cap must apply to the largest active literal bucket,
not to the cumulative bytes processed.

### 5. Exploit the shared carrier cautiously

The 99.1042% edge overlap suggests a paired kernel:

- build the common endpoint/incidence substrate once;
- encode each mate as a sparse signed edge delta;
- share degree baselines, point representatives, orbit weights, and public
  token tables;
- compute the common contribution once; and
- propagate side-specific corrections only from explicitly affected supports.

This optimization needs a formal support proof for every skipped term.  A
radius-six affected set covers the whole root, so locality alone cannot justify
cancellation.  Until a termwise bijection is validated, sequential independent
sides remain the production reference.

### 6. Improve low-level throughput

The native kernels should be profiled for the following independent gains:

- structure-of-arrays endpoint and deviation storage;
- 32-bit indices and residues wherever bounds prove them safe;
- cache-sized target tiles and first-touch allocation per worker;
- branch-free token-table lookups for the small first-colour palette;
- fused correction, modular reduction, and moment accumulation;
- explicit NEON/AVX lanes for multiple token channels;
- prefetching sequential deviation ranges;
- hot-support caching only when its measured reuse outweighs memory traffic;
- thread affinity and work partitioning by exact nested-update prefix sums;
- eager release of dead planes in witness-circuit evaluation; and
- compile once, private-load per worker, with compiler/source/binary receipts.

More threads are not automatically better.  Four workers currently balance
memory bandwidth and scratch replication; every alternative worker/batch
choice must be benchmarked at pair-shaped dimensions and pass the same exact
differential tests.

### 7. Keep representation-theoretic refinement as a fallback

The cycle-space Fourier route is mathematically exact, but a direct `L^4`
implementation is too large: the cycle subgroup alone has billions of pair
states and tens of trillions of product terms.  Full little-group reduction
is meaningful, but its compiler is substantially more complex than the sparse
second-round screen.

Use representation theory only if the sparse canonical route remains equal or
if it supplies a small parity-targeted circuit.  Never allocate the complete
orbital or transporter state under the current resource contract.

### 8. Hardware accelerators are optional, not the first dependency

GPU/Metal execution could accelerate the regular correction stream, but it
adds transfer, deterministic-reduction, compiler, and resource-accounting
complexity.  The CPU-native benchmark already makes the canonical positive
screen practical.  A hardware backend is justified only after:

- freezing a scalar and CPU-native exact oracle;
- measuring a genuinely compute-bound phase;
- preserving fixed modular arithmetic and reduction order; and
- extending the process/resource receipt to device memory and compilation.

## Production gates

Every runnable stage must satisfy all of the following before pair 354 is
opened:

1. exact synthetic differential tests against a literal oracle;
2. independent frozen-hash hostile audit;
3. strict source/import, input, plan, compiler, and configuration bindings;
4. fresh process-isolated build and side workers;
5. recursive live RSS monitoring, timeout, TERM/KILL/join, and no-linger proof;
6. conservative parent plus maximum-child peak strictly below 1 GiB;
7. physical raw-result receipts and semantic recomputation on resume; and
8. explicit positive/equal claim semantics.

## Decision tree

1. If any explicit width-two witness differs, persist its graph and
   decomposition and conclude the exact minimum is `r = 4`.
2. Otherwise run the first-channel sparse canonical second-round screen.
3. If its moments differ, persist the public token contract and residues and
   conclude the exact minimum is `r = 4`.
4. If they agree, add SIMD token channels/moduli before attempting literal
   bucket resolution.
5. If all bounded screens agree, resolve ambiguous buckets exactly or move to
   the representation-theoretic fallback.  Do not report depth-four
   nonseparation without a complete exact stable refinement certificate.
