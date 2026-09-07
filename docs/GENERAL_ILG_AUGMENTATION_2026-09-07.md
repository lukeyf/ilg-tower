# General ILG augmentation and an expressivity-only experiment design

Research and implementation, 7 September 2026. This refines the earlier
graph-learning design in response to the preference for a general augmentation
of established 3-WL encoders and hard-graph isomorphism experiments.

## The central construction

An elegant backbone-independent construction is possible. For a graph encoder
family F, write G equiv_F H when f(G)=f(H) for every f in F. Assume this
relation is exactly stable 3-WL equivalence, using the paper's convention
(joint ordered-pair refinement, also called 2-FWL).

For r>=1, retain D_r(G)=(kappa(G),p_1(G),...,p_r(G)); set D_0=(). Define

    ILG_r(F) = { G -> (D_r(G), f(L^r(G))) : f in F }.

Then the endpoint theorem gives

    G equiv_ILG_r(F) H  iff  S_{<=r}(G)=S_{<=r}(H).

The proof is one line: equality of every augmented encoder is equality of
D_r together with stable 3-WL equivalence of the final line graphs; apply
endpoint sufficiency. The strict hierarchy and pair-dependent completeness
therefore transfer to these augmented architecture families.

This avoids a new internal expressivity proof for each backbone. Use the
description **ILG augmentation**, with instances such as **ILG-PPGN**,
**ILG-PPGN++**, and **ILG-G2N2**. The meaningful theorem is inherited
expressivity with an unchanged backbone interface, not novelty of function
composition by itself. Earlier work already studies first-line PPGN and
architecture-independent graph transformations:
[Yang and Huang](https://arxiv.org/html/2410.16138v2),
[Li, Grossmann and Wolf](https://arxiv.org/abs/2410.08759).

The statement concerns the whole permitted model family. It neither says
that every parameter setting distinguishes every eligible pair, nor that
fixed practical width and neural depth attain stable 3-WL. A backbone that
is only bounded above by 3-WL inherits only the upper bound. Attributes,
positional encodings that exceed the invariant, and arbitrary root-task
feature transport require separate statements.

On connected BREC hard instances, the ledger vanishes: these graphs are
neither paths nor claws. Improvements there come from the transformed graph
representation, not from appending component labels.

Optional intermediate-depth branches can be concatenated with the final
branch. This retains the same stable family expressivity, assuming adequate
capacity in the final branch, and may help training. Averaging or gating is
an empirical choice that can lose information. Independently trained models
need not improve monotonically with line depth. A union of their successful
pair tests is an ensemble result, not automatically one cumulative encoder.

## A generic adapter is now implemented

`src/ilg_tower/neural/line_adapter.py` provides:

```python
prepared = prepare_line_input(graph, depth=r, max_order=1024)
model = LineGraphAdapter(backbone, depth=r, encode=call_existing_backbone)
embedding = model(prepared)
```

The optional conversion function receives `(backbone, relation_codes)` and
calls the existing model using its expected input format. Encoders that
already accept a relation matrix need no converter. Learned parameters
remain registered in the backbone. The output contains its graph embedding
followed by D_r.

The implementation uses intermediate parent-edge tables and constructs only
the final atomic pair matrix. It supports explicit empty-carrier handling,
device transfer and optional endpoint metadata, enforces construction limits,
and preserves the ledger as Python integers. It rejects a ledger cast outside
the output dtype's guaranteed exact-integer range. Raw endpoint identifiers
are never supplied as neural features.

Seventeen new tests cover two distinct encoder interfaces, including the
existing bilinear PPGN-family model, with no model-layer edits. Checks include
direct-output and parameter-gradient agreement, permutation invariance,
literal line construction through r=3, parameter sharing, exceptional
components, empty carriers and resource limits. The adapter and previous
quotient suites pass together: 34 tests. This is a tested general input/readout
adapter; it is not a completed PPGN++ or G2N2 benchmark integration.

## General augmentation and general efficient execution

The augmentation theorem is independent of implementation details. Exact
compressed execution needs an explicit interface of supported operations.

For stable coherent pair classes R_c of X=L^r(G), write B_c for their
indicator matrices and E(h)=sum_c B_c tensor h_c for expansion. The counts

    p_ab^c = #{w : (u,w) in R_a and (w,v) in R_b},  (u,v) in R_c

give B_a B_b=sum_c p_ab^c B_c. Transpose permutes classes; Hadamard products
and shared pointwise maps act directly on their feature vectors. Diagonal
classes and relation valencies handle node vectors, diagonal insertion,
row/column operations and weighted graph readout. Consequently the same
structural execution interface can cover the matrix primitives used by
PPGN, PPGN++ and G2N2:

    E(compressed_F_theta(h)) = F_theta(E(h)) for every theta.

The proof is induction over the computation graph, once each primitive is
shown to commute with expansion. It preserves the original neural function
and its mathematical derivatives. Floating-point summation order remains
a source of small numerical differences.

Pivot attention also permits exact regrouping. If score s and value v depend
on the target and two pivot states, use

    m_c = [sum_ab p_ab^c exp(s(h_c,h_a,h_b)) v(h_c,h_a,h_b)]
          / [sum_ab p_ab^c exp(s(h_c,h_a,h_b))].

Multiplicities are essential in both numerator and denominator. A finite-round
executor uses the predecessor target state. This is an execution identity,
not a proof that normalized attention attains 3-WL.

The previous `quotient_endpoint.py` implements the bilinear recurrence only.
It does not yet implement this full primitive interface. The most economical
next implementation step is to support a second genuine backbone through the
same primitives, then validate its states, outputs and gradients against its
original dense execution. That would substantiate generality more strongly
than adding several independently rewritten models.

Stable classes support arbitrary network depth. Finite-horizon partitions
must instead follow the actual operator dependencies: a product can require
another refinement step, sequential products can require several steps per
neural block, and merged branches need a common refinement.

Per-pair channel LayerNorm and residuals fit directly. Reductions over pairs
need multiplicity-weighted normalization; per-graph statistics may require
graph-specific state even when classes are shared across a batch. Independent
dropout on dense pairs does not preserve classwise equality. Attribute values
can remove most compression. These are implementation conditions, not reasons
to complicate the main model definition.

For q classes and s nonzero count triples, bilinear work can be approximately
O(q h^2+s h). An arbitrary joint message MLP can instead cost O(s h^2).
Neither bound eliminates the worst case q~N^2 and s~N^3. Preprocessing and
line-graph growth must be measured. The current planner still stores pair
matrices; it cannot execute enormous carriers merely because a short exact
separation certificate exists for them.

The existing endpoint formulas also provide an optional common structural
input stage: (N, relation, two line degrees, common-neighbor count). It is
available in one pair-refinement round, stays within stable 3-WL, and can be
computed with quadratic endpoint-query work after adjacency preprocessing.
Treat it as an optimization/initialization ablation; it need not become a
special task-dependent feature in the main definition.

## Which backbones to instantiate

Use two different established mechanisms first: PPGN++ and G2N2. Keep the
existing PPGN-family implementation as the integration reference. Preserve
each backbone's initial relations, readout and normalization, and disable
extra inputs that would exceed the claimed 3-WL baseline.
[PPGN++](https://proceedings.mlr.press/v202/puny23a/puny23a.pdf),
[G2N2](https://proceedings.iclr.cc/paper_files/paper/2024/file/8ece25974724edad00c8d0bcc8a235e8-Paper-Conference.pdf).

A newer optional comparator is FloydNet. Its January 2026 paper reports
270/400 on BREC and supplies a public implementation. The claimed lower-bound
argument does not explicitly establish injective multiset encoding; we should
audit that before treating it as an exactly equivalent backbone. Its pivot
attention nevertheless fits weighted exact execution.
[Paper](https://arxiv.org/html/2601.19094v1),
[official code](https://github.com/ocx-lab/FloydNet).

## Experiments can remain entirely about isomorphism and expressivity

BREC is the strongest directly comparable standard benchmark located in this
search. It has 400 nonisomorphic pairs; the reported exact root 3-WL score is
270/400. Its pair-specific fitting and permutation reliability protocol
measures realized discrimination, not generalization to unseen graphs.
[Primary paper](https://arxiv.org/html/2304.07702v4),
[official protocol](https://github.com/GraphPKU/BREC).

For each backbone and depth, separate:

1. Newly distinguished pairs among the 130 root-3-WL-hard pairs.
2. Successful realization among the 270 already distinguishable at the root.
3. Isomorphic-pair reliability failures.
4. Resource-limited or otherwise unevaluated cases.

Report total scores for comparability, but the first quantity tests the paper's
expressivity gain most directly. Use the official protocol as the primary
BREC comparison; label any altered training or stopping rule separately.
Hold training settings constant across depth in the controlled comparison,
and run a separately declared equal-compute comparison. Neural layer count
and line depth are different variables.

The minimum additional study should generate fresh CFI pairs, with declared
construction variant, base graphs, random seeds and hardness certificates.
Use multiple sizes and certified depth requirements, not the assumption
that every object named CFI is root-3-WL-hard. Sparse cubic-root examples
are especially useful for deeper experiments. The classical lower-bound
source is [Cai, Fuerer and Immerman](https://people.cs.umass.edu/~immerman/pub/opt.pdf).
Modern treatments explicitly distinguish gadget variants:
[ICALP 2025, Theorem 27](https://drops.dagstuhl.de/storage/00lipics/lipics-vol334-icalp2025/html/LIPIcs.ICALP.2025.129/LIPIcs.ICALP.2025.129.html).

For additional breadth, use a larger SRG collection with comparisons confined
to one parameter block. Spence provides 41 SRG(29,14,6,7), 28 SRG(40,12,2,4),
78 SRG(45,12,3,3), and a much larger collection of 32,548 SRG(36,15,6,6).
[Original collection](https://www.maths.gla.ac.uk/~es/srgraphs.php).
These offer genuinely different graph identities. Dense SRGs are chiefly a
first-line breadth test because iteration enlarges them quickly. Pair samples
must be fixed independently of model outcomes; many pairs from the same
graphs are not statistically independent observations.

A stronger optional learning test remains within isomorphism: train one shared
encoder on some graph identities/bases, freeze it, then evaluate discrimination
on unseen identities/bases and their permutations. Put every isomorphic copy
in one split and fix decision thresholds on validation data. Alternatively,
CFI parity prediction can test transfer across base graphs, with a 50% ceiling
for root-3-WL-bounded predictors on balanced opposite-label equivalent pairs.
Neither is required merely to claim improved BREC realized expressivity;
they support a broader claim about learned representations.

EXP/CEXP are useful optimization checks but their essential collisions are
already resolved at the PPGN pair level; they are poor primary evidence for
exceeding that level. The terminology differs across papers.
[Original EXP/CEXP paper](https://www.ijcai.org/proceedings/2021/0291.pdf).
Practical graph-isomorphism challenge collections often target canonization
or automorphism search, and need further curation into nonisomorphic WL-hard
pairs. Solver difficulty by itself is insufficient.
[DejaVu benchmark collection](https://automorphisms.org/graphs_benchmarks/graphs/).

QM9/MUTAG are unnecessary for the present claim. Better prediction on an
already 3-WL-separable dataset could reflect optimization or inductive bias,
but would not isolate the mechanism studied here. We have not established
the blanket assertion that every graph in those datasets is 3-WL separable.
The earlier K4 regression pilot can remain an internal calibration or an
optional appendix study; it need not dictate the main experiment section.

## A completed carrier-size census changes the practical plan

`experiments/neural/line_depth_size_census.py` computes exact orders through
depth four for all 400 pinned BREC pairs without constructing their line
graphs. The integer degree identities agree with literal iteration on all
19 atlas graphs of order at most four. Results are stored in the adjacent
JSON file, with dataset and source hashes.

| Depth | Largest carrier | Pairs with both carriers <=1024 | Pairs with both carriers <=4096 |
|---|---:|---:|---:|
| 0 | 198 | 400 | 400 |
| 1 | 945 | 400 | 400 |
| 2 | 27,405 | 283 | 362 |
| 3 | 1,562,085 | 200 | 259 |
| 4 | 176,515,605 | 28 | 86 |

These are size bounds, not training feasibility predictions. For example,
two 4096-vertex carriers need 8 GiB for just one float32 width-64 pair
activation. Full training retains more than one such tensor.

The current workspace depth ledger records first-separation counts
270,89,1,39,1 at depths 0,1,2,3,6, respectively. This is an existing
exact/certificate result, not a neural result generated by this adapter pass.
The singleton at depth two is pair 380; the depth-six case is pair 354.
Only two of the 39 depth-three cases have both carriers <=1024; ten have
both <=4096. Thus the broad depth-three goal needs a compressed execution
path, not merely increasing the default adapter limit.

For pair 354, the exact carrier orders at depths 0,...,4 are
136,378,1974,19926,400110. At depth three, a single width-64 float32 pair
activation for both graphs occupies about 189.3 GiB. Its deeper separation
certificate should be reported as an exact stress result unless an actual
neural execution is completed. A certificate and a trained forward pass are
different experimental outcomes.

For a d-regular root, d_(r+1)=2d_r-2 and n_(r+1)=n_r*d_r/2. Cubic roots have
orders n,1.5n,3n,9n,45n through depth four. This explains why independently
generated sparse hard instances are valuable complements to BREC's dense
and high-degree hard cases.

## Recommended main-text experiment layout

Use one cross-backbone result table and two figures:

- Table: each backbone at each prescribed depth; all-pair score, newly solved
  root-hard pairs, reliability failures and coverage under the declared budget.
- Figure: exact available discrimination and neural realized discrimination
  against line depth, with unresolved/resource-limited cases visible.
- Figure: discrimination against total time and peak memory, with generated
  CFI size/depth cohorts supplying scaling and repeated-instance evidence.

Include preprocessing and backward execution in cost comparisons. Compare
identical parameters between dense and compressed execution. Separate exact
k-WL/(2,t)-FWL algorithm costs from trained GNN costs; a theorem certificate,
an exact evaluator and a learned model should not share one accuracy column.

The central empirical claim can remain precise: ILG augmentation increases
the realized distinguishing power of established 3-WL graph encoders on
certified hard graphs, and its implementation exposes the cost of that gain.
This requires positive neural results; the present adapter tests and resource
census establish implementation correctness and feasibility limits only.

## Reproduction

```sh
PYTHONPATH=src:. python -m pytest tests/test_line_adapter.py tests/test_quotient_endpoint.py
PYTHONPATH=src:. python -m experiments.neural.line_depth_size_census
```

The census requires the already pinned official BREC artifact in the repository
cache. No full BREC training sweep was run in this research pass.
