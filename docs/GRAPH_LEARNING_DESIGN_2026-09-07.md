# From line-depth completeness to a graph-learning method

Research assessment and prototype, 7 September 2026.

## Recommendation

Rebuild the main paper around a graph encoder whose expressivity increases
with line depth while its pair-message rule stays fixed. Keep the central
theorem statements and their consequences in the main text; move the full
coordinate construction, isomorphism extraction, and exceptional-component
proofs to the appendix. The learning question is whether the information
made available by transformation can be learned within a useful resource
budget.

The strongest immediate design combines:

1. A PPGN-family encoder at a prescribed final line depth, with the root
   component counts required by the endpoint theorem.
2. Exact execution on finite-round pair classes, so repeated neural states
   and messages are evaluated once with their multiplicities.
3. Optional intermediate-depth features as a learning ablation, while the
   final-depth representation supplies the architecture-family guarantee.
4. A proposed structural input stage that computes the first pair-refinement
   statistics directly from parent endpoints, then learns their encoding.
   This is a concrete way to turn existing exact algorithms into a neural
   component; its learned benefit still needs evaluation.

The new prototype implements the first two components. It is an executable
research candidate, not a completed learned benchmark or a demonstrated
globally fastest 3-WL architecture. A first fixed-configuration training
pilot did not exploit the available distinction. The next research priority
is neural realization and optimization, before promoting the architecture
to the paper's leading empirical claim.

## Why the learning problem is substantive

Yang and Huang already evaluated PPGN on roots and first line graphs. On
their CFI set, exact 3-WL separated 60/100 pairs in both representations,
whereas PPGN went from 22/100 to 15/100. Their discussion attributes this to
the additional difficulty of learning on the enlarged graphs. The question
is therefore how to realize available expressivity, not simply whether to
attach PPGN to a line graph. [Yang–Huang, Table 1 and Section 5](https://arxiv.org/html/2410.16138v2)

The present completeness theorem establishes what a fixed refinement rule
can eventually express. It does not establish that a small trained network
finds the distinguishing parameters, that useful depths are always small,
or that transformation improves generalization. These are distinct
experimental questions.

## Candidate audit

Throughout, paper 3-WL means joint ordered-pair 2-FWL at stability.

| Candidate | Established role | Assessment for this paper |
|---|---|---|
| PPGN | Pair tensors and channelwise matrix multiplication admit 3-WL expressive realizations | Clean reference and the basis of the working prototype |
| PPGN++ | Adds transpose and diagonal/off-diagonal handling, improving polynomial behavior at the same simple-graph WL level | Preferred richer reference for the full architecture study; exclude its optional higher-degree polynomial input features when claiming exactly 3-WL |
| G²N² | Reduced MATLANG grammar, with matrix, Hadamard, diagonal and matrix-vector operations; graph-level 3-WL theorem | Strong practical competitor; the number of costly matrix-product branches can be controlled independently of the overall feature width |
| Co-Sparsify | Restricts work using connected and biconnected components; claims stable graph-level 2-FWL power | Potential peripheral optimization on graphs with articulation structure; little help on deep hard ILG carriers |
| Order-2 GNN-b | Smaller equivariant basis and a Boolean counting construction | Do not adopt its claimed exact simulation without repairing the color-encoding argument described below |
| Classic partition refinement | Efficient exact stable-WL evaluator | Use as an exact oracle; dynamic splitting and sorting do not directly define a differentiable network |

Primary references:

- [PPGN, Theorem 2](https://proceedings.neurips.cc/paper/2019/file/bb04af0f7ecaee4aae62035497da1387-Paper.pdf), [official implementation](https://github.com/hadarser/ProvablyPowerfulGraphNetworks_torch).
- [PPGN++, Equation (10), Proposition 3.6 and Theorem 3.7](https://proceedings.mlr.press/v202/puny23a/puny23a.pdf), [official implementation](https://github.com/omri1348/Equivariant-Polynomaials).
- [G²N², Theorem 3.3 and Equations (3–4)](https://proceedings.iclr.cc/paper_files/paper/2024/file/8ece25974724edad00c8d0bcc8a235e8-Paper-Conference.pdf), [official implementation](https://github.com/JPiquenot/Wesfeiler-and-Lehman-go-grammatical).
- [Co-Sparsify, Theorem 4](https://arxiv.org/html/2511.12838v1).
- [GNN-b, Section 5.2 and Theorem 5](https://www.jmlr.org/papers/volume26/23-0178/23-0178.pdf).
- [Immerman–Sengupta, Algorithm 2 and Claim 3.5](https://arxiv.org/pdf/1907.09582).

### Costs and qualifications

Let the final graph have order N and the neural width be h. For comparable
fixed-depth MLPs, our operation-count derivation gives dense PPGN-family
work O(N³h + N²h²) per layer and pair activations O(N²h). G²N² replaces the
first coefficient h by its chosen number of matrix-product branches,
alongside the other grammar operations. Neither observation is a measured
ranking of implementations. Channel width, backward storage, batching,
precision and hardware must be included in comparisons.

The classic exact stable joint-pair algorithm has O(N³ log N) total time;
it should not be compared using a naïve cubic-per-round bound multiplied by
the largest possible number of rounds. Skresanov's numerical matrix
alternative is Monte Carlo and has O(N^(1+ω) log²N) total complexity, so it
is not an asymptotically faster deterministic replacement. [Primary paper](https://arxiv.org/pdf/2112.13045)

Two independent audits found a specific gap in the GNN-b encoding step.
Counting Boolean patterns independently in bit channels loses cross-bit
correlations: the color-pair multisets {(00,00),(11,11)} and
{(01,01),(10,10)} differ but have the same per-bit pattern counts. This
challenges that proposed simulation, not every possible realization of the
architecture. A repaired joint encoding would need its width and cost
accounted for.

Co-Sparsify also needs care: its appendix asserts matching partitions at
each round. With ordinary equality/adjacency initialization on P7, pairs
(1,3) and (1,4) have the same first sparse signature but full pair refinement
distinguishes their one versus zero common neighbors. This invalidates
that roundwise proof step; it does not disprove eventual graph-level
equivalence.

There is an additional ILG-specific limitation independent of that proof
issue. If G is connected and has minimum degree at least three, every edge
of L(G) lies in a triangle formed by three edges at a common root vertex.
Thus L(G) is bridgeless and L²(G) is biconnected. Its biconnected-block
sparsification consequently has a single block from depth two onward. For
bridgeless roots the same obstruction appears at depth one. Connectivity
sparsification is therefore unlikely to be the central efficiency mechanism
for the regular and CFI hard cases.

## Architecture and its precise guarantee

Use the working description **endpoint ILG pair network**; defer a new
brand name until the architecture and experiments have settled. At prescribed
depth r, let X=L^r(G). Define

    z_θ(G) = concat(D_r(G), PairReadout_θ(PairGNN_θ^T(X))).

D_r is the claw/short-path component vector already defined in the paper;
it is empty at r=0. The prototype concatenates these exact integers after
the learned graph embedding. A downstream prediction head may then use the
embedding. Such a head is free to ignore information; no guarantee says
every trained prediction separates every distinguishable pair.

Only the final graph receives a pair encoder. Its vertices can be supplied
as the parent-endpoint rows of the preceding line graph, avoiding an unused
final edge table and every intermediate pair tensor. This does not eliminate
the growth in the number of line histories.

**Architecture-family statement.** Fix r and a bound on root graph order.
With injective structural initialization, sufficient neural rounds and
width, and a readout capable of encoding pair-color histograms, this family
has exactly the distinguishing power of (D_r,S_r), hence S_≤r by the
endpoint theorem. The upper bound holds for every permitted parameter
setting. The lower bound is an existence statement: suitable shared
parameters exist on the bounded graph class. A fixed practical choice of
T and h need not attain it. The width needed by this existence proof is not
a practical efficiency bound.

The proof is short enough for the main text: the pair backbone is bounded
by top 3-WL; an injective realization attains that invariant; the endpoint
theorem supplies exactly the missing root information. Keep the detailed
realization argument in the appendix. This is a new neural corollary of the
paper's theorem, not a replacement for its full mathematical proof.

The stable endpoint theorem does not identify fixed-T neural embeddings at
different depths. For learning, one can concatenate encoders at a chosen
set of depths containing r, while retaining D_r. These intermediate
features can help finite-width optimization even though intermediate
stable invariants are redundant. Compare final-only and multidepth models
experimentally. Do not silently replace this concatenation by a gate or
average and claim that every resulting representation is injective.

The prototype handles uncolored graphs. Attribute propagation and root-node
or root-edge prediction require an explicit equivariant feature transport
and their own guarantees. Continuous features may destroy most compression.

### A structural input stage adapted to line graphs

There is a more specific research direction than replacing one generic
matrix network with another. Existing `src/ilg_tower/line_pair_round.py`
already computes the first joint-pair signature on X=L(H) from

    (atomic(e,f), degree_X(e), degree_X(f), common_neighbors_X(e,f)).

For e={a,b}, degree_X(e)=degree_H(a)+degree_H(b)-2. For distinct incident
edges e={a,b}, f={a,c}, their common-neighbor count is
degree_H(a)-2+1[{b,c} is an edge of H]. For disjoint e={a,b}, f={c,d}, it is
the sum of the four adjacency indicators between {a,b} and {c,d}. Diagonal
counts equal the line degree. Thus all pair statistics can be computed
with O(N²) constant-time endpoint queries after constructing a suitable
adjacency lookup for H, rather than a dense cubic multiplication on X.
Account for that lookup's memory or expected hashing cost explicitly.

Feed these statistics, including graph order where needed to reconstruct
the full signature, into shared learnable maps, retaining atomic relations.
On nonadjacent line pairs the common-neighbor count is always in {0,...,4};
five fixed spline/indicator channels can make this information numerically
accessible before learned mixing. This finite alphabet is independent of
line depth, since every positive-depth carrier is itself a line graph.

These inputs are available to one joint-pair refinement round on X. They
therefore do not exceed top-level stable 3-WL, and an adequate subsequent
pair backbone retains the architecture-family guarantee. This improves
the first structural stage only; it does not make all subsequent refinement
rounds quadratic, prevent line-graph growth, or guarantee that gradient
descent learns the right downstream function. The current prototype starts
from atomic relations; integrating and evaluating this stage is a next
architecture experiment. The endpoint formulas themselves are existing
repository work, not a new novelty claim.

## Exact neural execution on pair classes

For a fixed neural horizon T, construct exact pair-refinement partitions
P_0,...,P_T on the actual final graph. A class c at round t+1 has a parent
class η(c) at round t. For any representative (u,v) in c, record

    p_c(a,b) = #{w : (u,w) belongs to a and (w,v) belongs to b at round t}.

Exact refinement makes this number independent of the representative.
Initialize only from equality and adjacency, then execute

    m_c = Σ_(a,b) p_c(a,b) φ(h_a) ⊙ ψ(h_b),
    h'_c = U(h_η(c), m_c).

Graph readout uses each final class's number of represented ordered pairs.
Refined class IDs are metadata; they are never learned input embeddings.

**Execution statement.** Expanding every class state onto its represented
pairs yields the dense network state at every layer, for every parameter
choice. Initialization is constant on classes. The weighted sum is exactly
the dense replacement sum grouped by equal messages. Applying the same
update preserves equality, completing the induction. Weighted pooling then
reproduces the dense graph embedding. For differentiable parameterizations,
the mathematical functions have the same parameter derivatives; at ReLU
kinks the chosen automatic-differentiation convention must also agree.
Floating-point evaluations can differ through summation order.

The new Lean file `lean/ILGTower/Neural/FiniteQuotient.lean` checks the finite
weighted-sum identity, dense/quotient update commutation, and weighted pair
readout. It permits arbitrary message and update functions in an additive
commutative monoid. Its assumptions are validated parent routing and
intersection counts. It does not formalize the Python planner, the neural
WL lower bound, floating-point arithmetic, or computational complexity.

If round t has q_t classes and s_t nonzero message tokens, neural work is
approximately O(q_t h² + s_t h + q_(t+1) h²). This can be much smaller than
dense pair computation. The current planner nevertheless performs exact
refinement and retains O(T N²) audit color storage plus token tables.
Measure setup cost separately and amortized over training. Weighted
normalization is required if normalization is added; independent dropout
on represented dense pairs is not lossless quotient execution.

### Prior work and the irreducible information requirement

Exact training compression for ordinary message-passing GNNs already exists.
[Bollen et al., Theorem 3.11](https://arxiv.org/pdf/2304.14793) relate the
compressed and uncompressed learning objectives. Our finalized `ilg-wl`
also contains an exact pair-color quotient for its unrestricted ILG-3
message function. This is therefore not a claim to have invented exact
GNN compression.

Relevant history:

- `ilg-wl` a5b9fd8: rank-factorized line-pair neural layer.
- `ilg-wl` c7b14c7 and 010154d: exact color-quotient execution, optional
  token caching, streaming, and checkpointing.
- `ilg-tower` ed489ba: factored and bilinear neural backends.
- `ilg-tower` ccf9243: coherent counts and the protected count layer.
- `ilg-tower` 7b91b97: exploratory BREC neural executor.

The defensible new work is the endpoint architecture consequence,
arbitrary-depth implementation, and a demonstrated learning/resource
benefit. A much stronger future contribution would construct the required
deep classes directly from compact endpoint histories. One cannot simply
iterate the root stable 3-WL quotient: root-3-WL-equivalent graphs can have
distinguishable line graphs, so the old quotient alone cannot contain all
the information needed to build the next representation.

## What the prototype establishes

New implementation: `src/ilg_tower/neural/quotient_endpoint.py`.
New tests: `tests/test_quotient_endpoint.py`.
Pilot: `experiments/neural/quotient_endpoint_pilot.py`.
Recorded output: `experiments/neural/quotient_endpoint/pilot_cpu_float64.json`.

The 17 new tests cover layer-by-layer expansion, graph embeddings, every
parameter gradient, independent relabelings, independence from the other
graphs in a jointly prepared plan, empty/path/claw cases, invalid class
merges, and resource guards. Together with the existing neural/coherent
suites, 43 tests pass. Ruff checks pass. The new Lean file compiles with
warnings treated as errors and uses only standard logical axioms.

The small pilot uses one CPU thread, float64, width 8, three neural layers,
one warmup and three measured forward/backward repetitions. It uses the
same parameters in dense and quotient execution. It does not optimize a
task loss over training epochs or report learned accuracy.

| Pair and line depth | Dense pair states, both graphs | Joint final classes | Dense forward/backward | Quotient forward/backward | Setup |
|---|---:|---:|---:|---:|---:|
| Rook/Shrikhande, 0 | 512 | 3 | 2.85 ms | 0.74 ms | 4.38 ms |
| Rook/Shrikhande, 1 | 4,608 | 25 | 6.60 ms | 0.98 ms | 36.68 ms |
| Shared-wire CFI(K4), 0 | 1,568 | 10 | 4.33 ms | 1.36 ms | 11.60 ms |
| Shared-wire CFI(K4), 1 | 4,608 | 9 | 7.38 ms | 0.91 ms | 35.43 ms |
| Shared-wire CFI(K4), 2 | 28,800 | 117 | 32.38 ms | 1.64 ms | 292.67 ms |

The last case gives about 19.8× faster execution in this host-local pilot;
charging the full setup cost breaks even after about ten such steps.
Maximum parameter-gradient error divided by the maximum gradient magnitude
is below 3.4e-14. The code uses tolerance checks, not bitwise identity.

These numbers compare the prototype's per-graph dense calls with a jointly
compiled quotient. They are not a comparison against the fastest batched
or GPU PPGN. Peak training memory has not been measured. The small width,
highly symmetric inputs and small repeat count make these feasibility
results, not a final efficiency benchmark.

## A learning experiment with a provable baseline limitation

The new `experiments/neural/structural_task_probe.py` validates a concrete
structural regression task. Take s disjoint modules, each either the
16-vertex rook graph or Shrikhande graph, and join one new universal hub to
every module vertex. Let a be the number of rook modules. Predict the
number of K4 subgraphs in the connected root graph.

Every module has 32 triangles. Each supplies 32 hub-containing K4s; each
rook module additionally has eight internal K4s, while Shrikhande has none.
Thus the target is

    y(G_(s,a)) = 32s + 8a.

For fixed s, order and degree histogram do not depend on a. A common
coherent partition has six relations for s=1 and seven for s>1: the two
diagonal types, both hub/module directions, within-module adjacency and
nonadjacency, and cross-module pairs. Its sizes and intersection numbers
depend on s and the shared SRG parameters, not on the mixture. Hence root
3-WL cannot distinguish different a values for fixed s.

For uniformly sampled a in {0,...,s}, every root-3-WL-bounded predictor
therefore has optimal constant prediction 36s and squared-error floor

    MSE >= (16/3) s(s+2).

This lower bound holds even with unlimited optimization and capacity within
the root-3-WL-bounded model class. It provides a direct test of whether line
transformation makes useful target information learnable.

The probe checks all four distinct-mixture comparisons for s=1 and s=2.
Roots of order 17 and 33 reach 3-WL stability without separation; their
first line graphs of order 64 and 128 separate in one joint-pair round.
Exact K4 enumeration confirms targets 32/40 and 64/72/80. Every integer
product of the proposed root relation matrices was checked independently.
No neural training was performed in this probe.

Train/test splits must use different compositions or module counts, not
different permutations of the same graph. There are only s+1 isomorphism
classes at a fixed s. This measures compositional size generalization with
two known motifs, not generalization to new motif types. It should be
broadened with further certified SRG pairs or other structural families,
and accompanied by BREC realized-discrimination experiments.

### The first training pilot: a negative result

`experiments/neural/structural_learning_pilot.py` trains on all nine
isomorphism classes with s in {1,2,3} and evaluates on the five classes
with s=4. Train and test plans are constructed separately. The target is
the normalized residual a/s; its root-3-WL test MSE floor is exactly 0.125.
The network uses only atomic relation inputs, with an additional size
feature obtainable from the root order. Class IDs are never neural inputs.

The configuration was fixed before evaluation: width 16, two bilinear
layers, a width-32 prediction head, 1,000 full-batch Adam steps at learning
rate 0.001, three seeds, single-thread CPU float64. Pair pooling is divided
by the final graph's order squared. Only the final training step is
evaluated; no checkpoint selection or test-driven tuning was performed.

| Model | Seed 0 test MSE | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Root pair network | 0.126148 | 0.125197 | 0.125071 |
| First-line pair network | 0.139271 | 0.190989 | 0.130932 |

All training losses remain near 0.1728395, the optimal constant-0.5
prediction loss on this training set. The line network did not learn the
available distinction in this configuration. This is not evidence against
the expressivity theorem: existence of separating parameters is different
from finding them by optimization. It is also not a successful learning
experiment. Both the complete predictions and training histories are
retained in `experiments/neural/structural_learning_pilot.json`.

One conditioning issue to investigate is that the bilinear layers use
unnormalized replacement sums internally. Normalizing only the final
readout does not control intermediate activations as graph order grows.
Normalization must preserve count information, for example by retaining
the relevant sizes as separate channels, and quotient normalization must
respect multiplicities. The current results do not diagnose the cause of
the failure: trained gate activations and checkpoints were not retained.

Further architecture selection must use a designated validation split,
with a new untouched test set for the final study. The present s=4 results
are now development evidence and must not become a repeatedly consulted
test target.

### An explicit representability diagnostic

The target has a particularly short representation. Let A be the adjacency
matrix of L(G), and let J be the all-ones matrix. Then, for every finite
simple root graph,

    #K4(G) = (1/6) Σ_(e,f) (J-I-A)_(e,f) ReLU((A²)_(e,f)-3).

For a nonadjacent line pair, the root edges are disjoint and have four
possible cross-edges. All four exist exactly when their endpoints form a
K4. Each K4 has three choices of two disjoint edges, or six ordered choices.
On these pairs the common-neighbor count is at most four, so ReLU(c-3)
is exactly the indicator c=4. This proves the formula.

Consequently a shallow pair network can represent the target explicitly;
the training pilot's failure is not forced by the available structural
information or by a need for many refinement rounds. The formula is also
a positive control for implementations. Hand-setting this channel, or
training a head on it, is an engineered-feature calibration, not evidence
that a generic GNN learned to discover the structural rule. It motivates
the line-specific input stage above while reinforcing the need for matched
structural-feature baselines and broader targets.

`experiments/neural/k4_representation_certificate.py` implements explicit
weights in the actual prototype: width four, one bilinear layer, and a
declared bound of 256 line vertices. Its ReLU gate computes
ReLU(c + 256*b - 259), where b indicates a nonadjacent line pair. For b=0
the gate is zero under the bound; for b=1 it is ReLU(c-3). All 80 declared
test graphs match independent K4 enumeration exactly, including all 14
module graphs, 53 graph-atlas graphs of order at most five, nine fixed-seed
random roots and four complete-graph controls. Seven representative dense
and quotient evaluations also agree exactly in float64. These are explicit
representation checks, not training results; source hashes and the complete
results are recorded in the adjacent JSON file.

## Experimental package and manuscript redesign

The architecture paper should answer three questions.

1. **Available versus realized expressivity.** On a pinned BREC cohort,
   show exact separation by line depth and learned discrimination at those
   same depths. Compare root PPGN/PPGN++, dense line PPGN, quotient line
   PPGN, and G²N². Report several seeds, relabeling reliability, fixed
   architecture budgets and fixed compute budgets separately. Include
   root GNNs with extra layers: extra rounds cannot defeat a stable-WL
   obstruction. Exact certificates and literal runs must be identified.
2. **Structural prediction on new graphs.** Use K4 counting with the
   certified root-WL limitation, reporting held-out compositions and sizes.
   Broaden the graph vocabulary before making a general learning claim.
   Compare with the analytic error floor, not only trained baselines.
   Pairwise BREC fitting is not a substitute for this generalization test.
   Include an exact-WL kernel or structural-count features with a shallow
   regressor, charging the same preprocessing. Because the planner already
   computes refinement partitions, a neural advantage over that simpler
   alternative must be demonstrated. Fix feature matching and treatment of
   previously unseen signatures using training/validation data; do not use
   test labels or arbitrary per-batch color IDs as predictive features.
   Include the five-bin line common-neighbor histogram and an untrained
   pair encoder with a ridge readout. The former remains comparable across
   sizes, whereas full degree-dependent WL signatures can be unseen at
   test time.
3. **Efficiency of the new executor.** Compare the same dense/quotient
   weights and training objective, including complete forward/backward,
   optimizer, preprocessing, peak memory, batching and precision. Report
   amortization over epochs and the graph classes where compression fails.
   Ablate final-only versus all-depth encoding. A quotient should preserve
   the optimization trajectory up to numerical variation; its benefit is
   enabling a larger useful depth or width under a fixed resource budget.

At least one learned experiment should require line depth two or greater;
otherwise the study mainly supports first-line results already available
in the earlier work. A candidate is twist prediction on a certified CFI
cohort, holding out base graphs and checking each claimed depth with an
exact oracle or certificate. The minimum useful depth cannot be assumed
uniform across that family. The K4 task is a clean first-line calibration,
not sufficient evidence for the usefulness of iteration by itself.

Feng's exact (2,t)-FWL belongs in the exact resource comparison. N²-GNN is
a separately trained architectural baseline. Neither is interchangeable
with the other, and t should not be equated with line depth r.

A proposed main-text allocation, subject to the final venue limit:

| Part | Approximate space | Purpose |
|---|---:|---|
| Introduction and learning motivation | 1.25 pages | Structural simplification, retained distinctions, neural realization gap |
| Definitions and main consequences | 0.75 page | Precise depth invariant and two central theorem statements |
| Architecture | 1.5 pages | Final-depth encoder, component counts, optional depth features |
| Exact neural execution and cost | 1 page | Weighted pair classes, one short equivalence argument, setup costs |
| Learning and expressivity experiments | 2 pages | Availability, realized discrimination, structural generalization, resource frontier |
| Discussion, related work and limitations | 1–1.5 pages | Scope, comparison with other completeness routes, remaining growth barrier |

The coordinate construction remains fully available in the appendix. Lean
coverage belongs in reproducibility and the relevant proof appendix, not
as the central motivation for a learning audience.

Two-week priority: freeze the architecture and exact equivalence in days
1–3; run a small learned pilot and validate the structural split in days
4–6; run the selected BREC and efficiency comparisons in days 7–10; reserve
days 11–14 for broader structural tests, reproducibility and rewriting.
If the neural study does not show a robust gain, report that outcome and
retain the theory contribution rather than turn pilot timings into an
unsupported general-purpose learning claim.

## Reproduction

From the repository root, with the neural and experiment dependencies:

```sh
PYTHONPATH=src:. python -m pytest tests/test_quotient_endpoint.py
PYTHONPATH=src:. python -m experiments.neural.quotient_endpoint_pilot \
  --output experiments/neural/quotient_endpoint/pilot_cpu_float64.json
PYTHONPATH=src:. python -m experiments.neural.structural_task_probe
PYTHONPATH=src:. python -m experiments.neural.structural_learning_pilot
PYTHONPATH=src:. python -m experiments.neural.k4_representation_certificate
```

From `lean/`:

```sh
lake env lean -DwarningAsError=true ILGTower/Neural/FiniteQuotient.lean
```

The current manuscript and its pre-existing figure edits were not used as
a destination for unvalidated neural performance claims. This document and
the new prototype provide the concrete basis for the proposed redesign.
