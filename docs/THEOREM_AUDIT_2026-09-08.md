# Theory, adapter, and depth-six certificate audit

Audit date: 2026-09-08. This records an independent review of the graph-learning
rewrite, its preserved theory appendices, the adapter contracts, and the
retained certificate for BREC pair 354. It is a scoped audit, not a claim that
the Python/CUDA implementation or every manuscript sentence is Lean-verified.

## Verdict and changes recovered

The graph-learning rewrite preserves the mathematical route to completeness
and the strict hierarchy. The main presentation correctly distinguishes
stable encoder-family expressivity from the outcome of training a particular
finite network. The two recommended adapter modes are mathematically valid:

- All finite simple graphs: concatenate root and final graph encodings.
- All nonempty connected finite simple graphs: append the exact root order to
  the final graph encoding.

The new `../ilg-tower-iclr-paper/sections/theorem-details.tex` restores these
supporting labels removed with the old main text:

| Restored statement | Complete supporting argument |
| --- | --- |
| `thm:backward` | Companion backward transfer and the Whitney-exception completion in `app:backward-complete` |
| `thm:all-graph-one-step` | Component matching and residual degree counts in `thm:all-graph-one-step-appendix` |
| `cor:bounded-order` | Finite enumeration and termination from all-depth completeness |
| `cor:interval-endpoints` | Apply endpoint sufficiency to the initial line graph of an interval |
| `lem:ancestry-stabilizer` | New elementary proof of the root-based stabilizer preparation used by the executor |

The existing strictness proof, hard-prefix proof, connected completeness proof,
and disconnected matching argument remain in the preserved appendices. They
were not replaced by proof sketches or silently deleted. The old main
coordinate-construction overview is retained separately in
`sections/proof-overview.tex`.

## Mathematical chain and its limits

1. **WL convention.** The manuscript's separate-coordinate 3-WL has the
   graph-distinguishing power of joint ordered-pair 2-FWL, equivalently
   three-variable counting logic. Both graph runs use a shared color encoding,
   but each replacement ranges only over its own graph. All neural-family
   comparisons use this convention.
2. **Backward transfer.** On connected roots, stable equivalence of the line
   graphs reflects to stable equivalence of the roots, except for the
   triangle/claw pair. If one line graph is a triangle, order and degree
   invariance force the other to be a triangle, leaving exactly the Whitney
   ambiguity. On arbitrary roots one must additionally account for isolates.
3. **Stable-prefix compression.** The completeness proof needs the companion's
   transported unsigned-incidence compression identity, not just its abstract
   backward-equivalence statement. The current manuscript explicitly records
   this stronger interface. Membership and transport of the ancestry Gram
   matrices follow by iterating it with compatible stable-algebra maps.
4. **High-degree identification.** The tuple construction gives a physical
   partial coordinate domain containing one prescribed source enumeration.
   Equality and adjacency matrices are transported jointly in the ordinary
   stable algebra. A nonzero diagonal selector for the source enumeration
   transports to a nonzero target selector and hence to an isomorphism. This
   avoids assuming the existence of a full tuple cover or an abstract
   extraction map.
5. **All connected graphs.** Classical eventual minimum-degree growth shifts
   prolific connected graphs into the high-degree case. Paths, cycles and the
   claw are already identified by stable root refinement. Whitney descent
   returns an isomorphism to the root; a triangle/claw collision cannot precede
   a high-degree tail.
6. **Disconnected graphs.** Stable pair refinement preserves the multiset of
   component equivalence types. The finite sets of compatible component
   matchings are nested with depth. A matching in their intersection reduces
   completeness to the connected case. Isolates and disappearing paths require
   the explicit component bookkeeping; they cannot be discarded.
7. **Strictness.** The compact-history interpretation pulls counting-logic
   equivalence of width `q(r+1)` back to width `q` at line depth `r`. Cubic CFI
   pairs give arbitrarily long hard prefixes. On the line-closed class of
   connected regular graphs of degree at least three, equality of two
   successive depth relations would propagate to every later depth, contrary
   to completeness and the hard-prefix examples. This proves strictness at
   every depth, without asserting that every hard pair improves after one step.
8. **Bounded-order completeness.** A uniform depth exists and is computable
   for each finite order bound by finite exhaustive search. This supplies
   neither a useful running-time bound nor a universal depth independent of
   graph size. The large literal CFI carriers are a cost statement about this
   construction, not a lower bound for every isomorphism algorithm.

The cited cubic CFI representative is supported by the uncolored construction
in [Chen, Flum and Liu](https://arxiv.org/html/2507.01459v1); merely attaching
arbitrary color-removal gadgets would not justify the cubic claim. The growth
input is [Hartke and Higgins](https://combinatorialpress.com/ars-articles/volume-069-ars-articles/minimum-degree-growth-of-the-iterated-line-graph/).
The finalized companion manuscript was read for the actual compression
interface and was not edited.

## Adapter quantifiers and domain corrections

Let a nonempty encoder family satisfy
`(forall theta, f_theta(X) = f_theta(Y)) iff X equivalent_3WL Y`.
With shared parameters, equality of
`(f_theta(G), f_theta(L^r(G)))` for every parameter is exactly the conjunction
of root and final stable equivalence. Endpoint sufficiency then identifies it
with the whole prefix. Independent branch parameters give the same relation.
No simultaneous choice separating every graph pair is required for this
family-level statement.

For connected roots, a final empty graph means that the root is a path on at
most `r` vertices. Root order resolves this case. For nonempty final graphs,
backward descent cannot encounter a positive-depth claw, and equal root order
excludes the remaining triangle/claw root pair. Thus one scalar protects all
nonempty connected roots, including paths and the Whitney exceptions.

The final encoder alone is valid on connected graphs that are neither paths
nor claws, or, for a prescribed depth, on connected non-claw graphs whose
final graph is nonempty. Excluding only the triangle and claw is insufficient:
`P_1` and `P_2` have the same empty second line graph. At depth zero the shared
root encoder is evaluated once and repeated in general mode to retain a
consistent output dimension.

These are stable family statements. They do not promise that a fixed width,
fixed neural depth, one trained parameter setting, average over branches, or
learned gate realizes the invariant. The results concern unattributed graph
classification; arbitrary attributed-graph and node-level versions need
additional transport assumptions. Exact root order is mathematical integer
metadata; the implementation guards the consecutive exact-integer range of
the output floating dtype.

## Backbone and compressed execution audit

The PPGN++ equation follows equation (10) of
[Puny et al.](https://proceedings.mlr.press/v202/puny23a/puny23a.pdf), including
the transpose input to its first map and separate diagonal/off-diagonal maps.
Its polynomial augmentation variants are not automatically interchangeable
with the chosen 3-WL-equivalent family. The G²N² update follows equations
(3)--(4) of the [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/8ece25974724edad00c8d0bcc8a235e8-Paper-Conference.pdf),
using the old pair and node states for both simultaneous updates. Explicit
identity and adjacency initialization follows the base case of its
expressivity theorem. Family lower bounds require the capacity assumptions of
those primary papers, not every finite hyperparameter choice.

For any automorphism subgroup of the input graph, its ordered-pair orbits are
a coherent configuration. Intersection numbers count the full replacement
multiset. Hence pointwise maps, transpose, Hadamard products, matrix products,
diagonal operations, matrix-vector products and multiplicity-weighted readouts
commute with expansion. This proves exact execution for every parameter
setting in real arithmetic. Floating accumulation orders can differ.

The new ancestry graph contains the original root plus at most `2^r - 1`
level-colored ancestor vertices. Its color-preserving automorphisms restrict
exactly to the selected line vertex's stabilizer in the lifted root group.
Shared ancestors are merged by `(level, vertex)`. A line vertex has a unique
unordered parent pair, so the construction has no additional automorphisms
fixing the root pointwise. The induced root group may be smaller than the full
automorphism group of the final line graph; this increases class count rather
than invalidating closure.

Read-only implementation review covered `_ancestry_stabilizer`,
`_root_lifted_backend`, `_RootLiftedRelations.images/rows/transpose_indices`,
weighted pair/node reductions, and `_OrbitalProduct` forward/backward. The
root transporter composition maps each carrier vertex to its point-orbit
representative. Both operands' relation rows and transpose indices follow
from this action. Product backward sums every repeated occurrence into the
correct compressed input gradient. Orbital IDs are never neural input
features, so automorphism preprocessing does not add expressivity to the
evaluated dense function. First-order autograd is supported; double backward
is explicitly unsupported.

Residuals and channelwise pointwise normalization preserve closure. Statistics
across pairs or nodes need multiplicity weights. Independent dense-pair
dropout does not preserve class constancy; deterministic comparison or an
explicit shared-mask convention is required.

The count-table bound `O(s h + q h^2)` differs from this executor's streamed
`q N` replacement visits and `O(q N h + q h^2)` neural arithmetic. CPU
relation reconstruction, partition preparation, ancestry-depth factors, and
host/device transfers are additional. No general claim that `q` or `s` is
small is justified. One pair-state tensor and a memory estimate are not a
measured end-to-end CUDA training peak.

The latest main-text memory numbers were independently recomputed against
`experiments/neural/orbital_gnn_r3_selected_preflight.json`. For pair 354,
two width-64 float32 dense pair tensors take 189.326 GiB. At width 32,
the per-graph dense GB/class MB numbers are 50.82/36.19 for pair 354,
159.32/4.14 for pair 356, and 79.74/35.11 for pair 359. The latter's right
side has 274,257 classes, three fewer than the left. The reported CPU
preparation times agree with their retained records. For pair 324,
`ceil(44760^2/128) = 15,652,013` is the valid Burnside lower bound on pair
orbits for the lifted root group. These numbers support the stated storage
comparison and resource refusal, not a claim of full BREC neural coverage.

## LayerNorm can preserve the full family bound

The additional normalization argument is now proved in
`sections/theorem-details.tex`, under explicit width/capacity assumptions.
For a finite input collection and fixed finite original network, only
finitely many pair/node states occur. Encode each value as a padded one-hot
vector with a zero anchor and a one anchor. Every such vector has exactly
two unit entries, so its LayerNorm mean and variance are independent of the
encoded value. A normalized coordinate is recovered linearly by subtracting
the normalized zero anchor and multiplying by the common scale. A linear
combination then decodes any original state vector exactly.

Compose branch maps with these linear decoders, including the bias-free
G²N² branch maps. Each update MLP maps the finitely occurring inputs exactly
to the desired next one-hot code and anchors: generic linear projection
followed by piecewise-linear interpolation gives a one-hidden-layer ReLU
construction. Weighted graph sums commute with the linear decoder,
including initial/intermediate readouts and empty inputs. Thus a wider
normalized network exactly simulates any given finite unnormalized
computation on the prescribed graph collection. In particular it simulates
any separating two-graph computation. Shared pointwise LayerNorm also
preserves the 3-WL upper bound, yielding family equivalence.

This does not prove unchanged expressivity at one fixed hidden width or
that training discovers these anchored codes. It does not approximate an
inverse by a universal approximation theorem: constant code variance is
what makes the required decoder exactly linear. The nonlinear anchor-ratio
identity alone would have been insufficient for G²N²'s linear branches.

## Lean coverage

- `Theorem/HighDegreePartialIdentification.lean` constructs the high-degree
  identification theorem from the physical partial-coordinate compiler.
- `Theorem/PartialFrameFinalAssembly.lean` discharges high-degree
  identification and component matching internally. Its final export retains
  the classical eventual-growth and connected Whitney dichotomy as explicit
  hypotheses. A standard axiom audit does not remove those hypotheses.
- `Theorem/EndpointSignatureCriterion.lean` exports the concrete root/final
  equivalence after discharging the component-descent premises.
- `Neural/UniversalAdapter.lean` checks the logical family-level consequences
  with endpoint sufficiency and the connected order criterion supplied as
  explicit assumptions. Its four exported lifting results have no axiom
  dependencies. It does not freshly formalize the connected graph proof or
  the PyTorch implementation.
- `Neural/FiniteQuotient.lean` supports finite weighted quotient identities.
  This is not a formal verification of every implemented backbone primitive,
  cache, floating-point computation, or CUDA kernel.
- `Neural/LayerNormalization.lean` checks the zero-anchor linear decoder,
  two-anchor ratio decoder, and finite one-hot linear combination identities.
  Mean/scale are symbolic parameters with nonzero scale explicit. This does
  not formally derive LayerNorm's constant variance or verify the ReLU
  interpolation and network-simulation proof; those are paper arguments.
- The pair-354 mathematical certificates use checked reflection/arity-shift
  interfaces, but their game strategy and macro extraction are not complete
  end-to-end Lean certificates.

The integration owner reports that the complete `ILGTower` build passed
3,071 jobs and that the newly imported adapter module and guarded
`NeuralAdapterAudit.lean` checks passed. This audit independently read the
final theorem hypotheses; it did not repeat that complete build.

## Exact minimum six for BREC pair 354

The retained aggregate certificate is
`publication/evidence/brec_pair354_exact_minimum_v1.json`, content hash
`96d58ae560ac36e8d0e0b7bea28600f39dde58588b3d6411b25fc58d781c2409`.

The lower-bound proof is an unbounded bijective three-pebble strategy at depth
five on the pinned CFI pair. Its support/gauge argument preserves the two
surviving history positions while moving the parity defect in the connected
remaining base. The finite audit records 39,094 valid gauge states and
2,580,204 replacement obligations. Backward transfer supplies equality at
all earlier line depths. Equality in an incomplete refinement screen is not
used as the negative certificate.

The upper bound uses a coherently selected graph inside depth six. The roots
are connected with 136 vertices, 378 edges and minimum degree three, so all
six descents satisfy the companion interface and avoid its finite exceptional
roots. The ancestry-energy audit enumerates all 52 connected simple support
graphs with at most six edges and all 405,693 local sixth-level histories.
Its minimum is 924, attained only by the six-edge path history. The middle
energy selector isolates the required nonbacktracking macro wedges. The
selected graphs have 20,544 vertices and 819,264 edges. A deterministic
modular coarsening of joint pair refinement has different weighted color
histograms at round three. Such a mismatch is an exact positive witness;
matching coarsened histograms at earlier rounds are inconclusive.

Stable-algebra membership and transport of the selector reduce hypothetical
depth-six equivalence to equivalence of these selected graphs, contradicting
that witness. The 1,301,929,854-vertex sixth line graphs were not materialized.
This proves exact minimum depth six; it is not a depth-six trained-GNN result.
Together with the retained earlier ledger the cumulative exact profile is
270, 359, 360, 399, 399, 399, 400 for depths zero through six. The historical
first 399 records were not all freshly recomputed during this audit.

Validation rerun on 2026-09-08:

```text
validate_retained_exact_minimum(..., require_live_sources=True): passed
tests/test_publication_evidence.py: 6 passed
```

The smaller ancestry-energy enumeration was independently rerun during this
review and reproduced the 52 support graphs, 405,693 histories and unique
minimum 924. The multi-million-obligation game and full macro refinement were
reviewed through their pinned executable source, proof documents and retained
receipts; this audit does not present their entire expensive computations as
freshly rerun.

## Minimal existing-dirty dependency closure for releasing the r6 claim

These 13 currently new files are required beyond the repository's existing
tracked support code:

```text
docs/PAIR354_R4_CFI_GAME_CERTIFICATE.md
docs/PAIR354_R5_CFI_GAME_CERTIFICATE.md
docs/PAIR354_R6_MACRO_SEPARATOR_CERTIFICATE.md
experiments/brec/audit_pair354_r4_cfi_game.py
experiments/brec/audit_pair354_r5_cfi_game.py
experiments/brec/audit_pair354_r6_history_energy.py
experiments/brec/audit_pair354_r6_macro_separator.py
experiments/brec/promote_pair354_exact_minimum.py
publication/evidence/brec_cfi_backbone_manifest_v2.json
publication/evidence/brec_pair354_exact_minimum_v1.json
publication/evidence/brec_pair354_r5_cfi_game_v1.json
publication/evidence/brec_pair354_r6_history_energy_v1.json
publication/evidence/brec_pair354_r6_macro_separator_v2.json
```

The direct publication integration also requires these four modified files:

```text
experiments/brec/build_min_depth_ledger.py
results/brec_min_depth_ledger.json
publication/evidence/README.md
tests/test_publication_evidence.py
```

The current whole evidence test additionally checks privacy sanitization of
every publication JSON. Include the narrow existing sanitization of
`publication/evidence/coherent_scaling_v1.json` if committing that whole test
file. Its host/PID redaction and corresponding content receipt are the only
reason it enters this closure. The total is then 18 existing dirty files.

The manifest's other imports, graph code, provenance helpers and four Lean
interfaces are already tracked. No exploratory exact-delta, second-moment,
third-round-screen or native C++ kernel changes are needed for this release
claim. New adapter/backbone/protocol files are separate task-owned work.

## Small corrections communicated to the integration owner

1. Connected concatenation order should agree between the main equation,
   appendix and API: final embedding followed by root order. This has no
   expressivity consequence but avoids an implementation/documentation split.
2. The main cost table was corrected to distinguish coalesced count-table work
   from the actual streamed executor. Its neural arithmetic bound should
   explicitly exclude CPU relation-index reconstruction.
3. The preserved homomorphism-pullback proof should say that Boolean formulas
   are expanded as exact indicator polynomials. A disjunction cannot generally
   be expanded as an uncorrected sum of its alternatives.
4. The complexity appendix refers to a maximum-degree bound formerly in the
   main text. Restore the bound there or state it directly in that appendix.
5. Historical certificate documents call imported compression clause `(P.4)`;
   the rewritten manuscript calls the same interface `(P2)`, and the current
   finalized companion locates it at equation `(A.16)` in its transport lemma.
   Preserve the content-pinned certificates and reconcile the names in release
   prose, rather than silently changing hashed proof documents.
6. The root-lifted implementation's recursive image evaluation expands
   `2^r` ancestry occurrences even when distinct ancestors remain few. Its
   owner added a guard on the broadcast size times `2^r` before recursive
   allocation; the excessive depth-30 triangle case is tested. Depths zero
   through three are unaffected.

## Training, reliability, and cost-runner follow-up

Read-only review of `experiments/neural/train_brec.py` and `brec_rpc.py`
confirmed fresh per-cell initialization, the same permutation streams across
depths/backbones, fitting only the main cohort, an independent same-graph
reliability cohort, and loss accumulation equal to a mean minibatch objective
for the implemented deterministic networks. Failed/resource-limited cells
remain in the planned denominator. Raw RPC uses the unbiased covariance and
the pinned pseudoinverse formula without a sample-count multiplier, preserving
the embedding dtype; the separate ridge diagnostic uses float64 and a linear
solve. A diagnostic failure does not erase a valid raw result.

Resume validates completed JSON content, configuration, dataset/root digests,
source manifest and Torch version. The review identified missing checkpoint
verification; its owner added existence/SHA checks and a test that corrupts
the checkpoint and requires resume rejection. The RPC/runner suite then passed
24 tests, including genuine tiny dense and orbital optimization for both
backbones. Completed-cell reuse is distinct from resuming incomplete epochs.

The general depth-zero baseline repeats an eight-output root branch to retain
a 16-coordinate RPC interface, so its rank is at most eight. Connected mode
has fifteen learned coordinates and protected order. The runbook correctly
describes this as an adapter ablation, not a native sixteen-output backbone
reproduction or a parameter-matched comparison of the two modes. Equal root
order is omitted only from the connected cosine training loss and retained in
the outputs/statistics.

Read-only review of `experiments/neural/benchmark_backbones.py` confirmed that
the CUDA allocator cap precedes model creation, both executor choices use the
same initialization, all root/final branch plans are preflighted, and timed
steps include forward, backward and Adam work. Prepared plans remain resident;
preparation/cache I/O are outside the neural phase and reported separately.
CUDA timings are synchronized and peaks include model, warmup and Adam state.
With zero warmup, the first measured Adam step also includes state creation.
No timing is used as a learned expressivity result.

One robustness repair was sent to the integration owner: guard final CUDA
statistic queries with a flag indicating successful device initialization.
Otherwise an invalid device index can cause the cleanup path to rethrow after
the failed cell was caught. This does not affect the reviewed CPU runs or
valid-device mathematics. Final checkpoint-aware estimate changes were also
reviewed: checkpoint inputs/readout masks sum across branches, while only
the largest active layer/product workspace is added because execution is
sequential. The estimate assumes the current branch widths do not exceed
the hidden width. Neither it nor observed allocator peaks supplies a
device-wide allocation guarantee.

No missing main theorem premise or fatal gap was identified in the reviewed
dependency chain. The remaining empirical limitation is explicit: trained
PPGN++/G²N² BREC scores and actual CUDA peaks are pending measurements and
must not be substituted by exact-WL scores or CPU parity tests.
