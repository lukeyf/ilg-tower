# Pair 354: a contracted third-round positive screen

## Decision

A complete third-round replacement signature is not a credible next kernel:
even after exploiting the second-round baseline and full automorphisms, its
worst sparse cross term has trillions of updates.  There is, however, a sound
and inexpensive third-round **positive screen** that can be fused into the v2
second-round pass.  It contracts all third-round replacement messages before
forming per-state colors.  A mismatch is exact; equality remains
inconclusive.

No pair-354 computation is reported here.  All counts below are source-only
consequences of the frozen v2 preflight dimensions.

## Sound contraction

Let `c2` be the literal canonical second-round color and let

```text
kappa(x,y) = (h_1(c2(x,y)), h_2(c2(x,y)), h_3(c2(x,y)))
```

be the fixed v2 residue tuple.  Collisions only merge literal colors.  For
channel `c`, map the complete tuple through a fixed public domain-separated
token `tau_c(kappa) in Z/p_c Z`.  For powers `a,b in {1,2,3,4}`, define

```text
T[c,a,b] = sum_{x,y,z}
           tau_c(kappa(z,y))^a tau_c(kappa(x,z))^b  (mod p_c).
```

The source first encodes the three residue tuple injectively as the mixed-radix
integer `((h_0 p_1)+h_1)p_2+h_2 < 2^52`, then applies one fixed
domain-4 SplitMix64 permutation and reduces modulo `p_c`.  It therefore uses
all three v2 residues in every channel instead of screening the components
independently, while avoiding repeated coordinate-wise hashing in the hot loop.

For state `(x,y)`, the coarse third-round replacement multiset is

```text
M(x,y) = multiset_z (kappa(z,y), kappa(x,z)).
```

Thus `T[c,a,b]` is exactly the sum of the deterministic message function
`(u,v) -> tau_c(u)^a tau_c(v)^b` over every `M(x,y)`.  The histogram of
literal third-round signatures determines this sum.  Consequently:

```text
T(G) != T(H)  =>  the literal third-round histograms differ.
```

The converse is not claimed.  Equal residues, equal contracted moments, or
collisions in `kappa` are all inconclusive.

## Full-automorphism contraction

Let the point orbits be `O_i`, with representative `r_i` and size `w_i`.
Define outgoing and weighted incoming power sums

```text
R[i,c,a] = sum_y tau_c(kappa(r_i,y))^a,

I[i,c,b] = sum_j w_j sum_{z in O_i} tau_c(kappa(r_j,z))^b.
```

Automorphisms make the outgoing sum constant on each `O_i`.  Expanding the
incoming rows by their exact orbit weights gives

```text
T[c,a,b] = sum_i R[i,c,a] I[i,c,b]  (mod p_c).
```

Each graph performs this contraction in its own orbit namespace; no
cross-graph orbit label is compared as though it were a canonical color.
The only required orbit facts are the validated partition, representatives,
and weights.

The existing v2 raw row moments are componentwise and therefore contain
neither these joint-token `R` values nor `I`.  The current receipts also
aggregate targets without retaining their point-orbit bins.  This screen needs
a small fused re-evaluation; it cannot be recovered from the present aggregate
histogram and row moments.

## Baseline-plus-touched implementation

For representative row `j`, v2 has a baseline fingerprint determined by that
complete outer point orbit and the target point orbit outside its radius-four
candidate set.  (The row's dense correction is not determined by anchor
degree alone.)  The physical evidence block

```text
B[j,i,c,a] = sum_{z in O_i} tau_c(kappa(r_j,z))^a
```

can therefore be built exactly as follows:

1. initialize all `1,061^2` ordered orbit blocks from the v2 baseline and
   target-orbit sizes;
2. for every observed unique touched target, subtract its baseline power and
   add its actual v2 power in the target's orbit bin; and
3. persist the unweighted little-endian uint32 block in canonical
   `j,i,c,a` order.

There are 12 channel-power lanes.  Each of the `1,061^2` ordered point-orbit
baselines needs three joint-token evaluations.  A worker retains just the
current row's `1,061 x 3` baseline tokens.  Each observed touched target then
needs three actual joint-token
evaluations before its 12 powers are accumulated.  The frozen
`69,240,429` radius-four count is an admission cap, not an observed executed
replacement count, so the source-only work inventory is deliberately stated
as an upper bound:

| work | count |
|---|---:|
| joint tuple token evaluations, upper | 211,098,450 |
| baseline lane initializations | 13,508,652 |
| signed touched-lane replacements, upper | 830,885,148 |
| touched modular subtract/add operations, upper | 1,661,770,296 |
| total modular accumulator operations, upper | 1,675,278,948 |

These operations have a different mix from the old nested-correction
benchmark: they add joint tuple tokenization, orbit-bin writes, and modular
weighting.  No elapsed-time projection is admitted without a new synthetic
benchmark.

Persisting all `1,061 x 1,061 x 3 x 4` block residues costs 54,034,608 bytes
per side.  This is preferable to persisting only `I`: Python can independently
recompute the outgoing rows, apply every outer orbit weight, and derive all 48
contractions on fresh and cached validation.

## Numeric envelope

Starting from the optimized channels-three v2 envelope of 317,798,076 bytes, the
direct-output implementation adds

| payload | bytes |
|---|---:|
| four worker baseline-power, signed-delta, and full-token rows | 713,088 |
| native orbit-block staging | 0 |
| caller orbit-block output | 54,034,608 |
| 48 contraction residues | 192 |
| observed worker completion counters | 32 |
| native-result plus caller joint-histogram sketches | 48 |
| **total addition** | **54,747,968** |
| **combined numeric peak** | **372,546,044** |

The numeric payload is comfortably below the 960 MiB allocation budget.  A
production runner must still enforce recursive parent-plus-child RSS strictly
below 1 GiB, compile/load privately, bind the v2 descriptor and orbit inputs,
validate the exact block length and digest, recompute reductions from the
physical block, and fail closed on every timeout or cache inconsistency.

An aggregate-only variant needs only a small moment accumulator, but it gives
up independently reducible orbit-block
evidence.  It is not the recommended production receipt.

## Why complete round three is deferred

Materializing the v2 coarse color on all ordered pairs needs
1,280,704,096,800 bytes.  Even one uint64 per 100,668,625 full ordered-pair
orbit costs 805,349,000 bytes; coexisting with the v2 engine reaches
1,123,147,076 bytes, already 49,405,252 bytes above 1 GiB before indices,
allocator overhead, or a parent process.  Retaining three uint32 residues for
the 424,516,710 representative-row states alone costs 5,094,200,520 bytes.

Streaming avoids those allocations but not the work.  Write the v2 row as a
baseline plus its radius-four candidate set.  A direct third-round correction
over all representative rows has the conservative upper bound

```text
1,061 * 29,381,477,814 = 31,173,747,960,654
```

scalar replacements.  Splitting both second-color factors into baseline and
touched parts and using orbit compression gives the smaller cross-term upper
bound

```text
69,240,429 * 100,997 = 6,993,075,607,713
```

updates for one lane, or 83,916,907,292,556 updates for the 12-lane bank.  Even
an unrealistically favorable 225-million-update/s rate would require about
8.6 hours for one lane and 104 hours for all lanes per side, before
transporter, lookup, and I/O costs.  This is an obstruction scale, not a
runtime projection.  The 17,952,289,299,350 ordered-triple orbits give the
same warning from the symmetry side.

The 99.1% common carrier does not invalidate these bounds.  Shared endpoints
do not imply shared radius-four fingerprints; a delta kernel may cancel a term
only after comparing its complete v2 key.  If both mates have byte-identical
baseline tables, a fused contracted screen can cancel the 27,017,304 two-side
baseline lane initializations and then process the union of observed touched
replacements.
That is a modest safe optimization, not a locality proof for full round three.

## Recommended next step

If v2 itself remains equal, add the 54,034,608-byte orbit-block output to a
new isolated ABI revision, fuse its updates into the existing baseline and
touched loops, and benchmark only a synthetic pair-shaped schedule.  Run pair
354 only after the same source/input/configuration, process-group, RSS,
timeout, raw-evidence, and cache-mutation audit used for v2.  Do not implement
the complete per-state third-round kernel unless a later block profile proves
the trillions-update bound to be dramatically loose.
