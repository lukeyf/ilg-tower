# Co-Sparsify: primary-source audit and controlled BREC inclusion

Co-Sparsify belongs in the experiments as a controlled connectivity-sparsification
ablation. It does not provide a general method for executing our existing
same-weight network more cheaply on every line carrier. The distinction is
testable, and the retained topology census establishes where savings are possible.

The paper is [arXiv:2511.12838v1](https://arxiv.org/html/2511.12838v1), accepted
at AAAI 2026; the arXiv record lists only this version. Its Theorem 4 claims
2-FWL expressivity under injective aggregation and consistent initialization.
The appendix additionally claims matching pair partitions at each layer.
The experiments concern counting, QM9, ZINC, and TUD; **there is no published
BREC score or BREC evaluation protocol in this version**.

The official repository redirects to
[RongqinChen/Co-Sparsify](https://github.com/RongqinChen/Co-Sparsify), inspected
at commit `505f6b50f019dc78edc88653d771667c0c561f5f`. The local read-only clone
is `../tmp/HOGNN-Sparsify-review-20260908`. No upstream code was modified.

## What can and cannot be inherited

Expressive equivalence of architecture families does not imply equality of
their outputs for the same parameters. For example, let both matrix-product
branches output one on every ordered pair of the three-vertex path. A full
product contributes three to each off-diagonal output. The paper neighborhood
contributes two, since this tree has no three-vertex biconnected block. Thus
even a single same-weight contraction changes.

There is also a concrete problem with the stated layerwise partition argument.
On the seven-vertex path numbered 0 through 6, with equality/adjacency/nonedge
initialization, the paper neighborhoods give pairs `(1,3)` and `(1,4)` the same
first sparse signature. Full pair refinement distinguishes them because only
the first pair has a common neighbor. The executable regression test retains
this example. It invalidates that induction step; it does **not** disprove
eventual graph-level equivalence. We should not silently replace the audited
backbone theorem by this unverified step. Initial random-walk features would
change the finite-round comparison and must be reported separately.

## Exact block contraction for the paper neighborhood

Let `A[u,v,h]` and `B[u,v,h]` be arbitrary outputs of the two learned pointwise
branches. Products below act independently in each feature channel. All
components and blocks refer to the **current carrier** `L^r(G)`.

For each connected component `C`, start with

\[
Y_{uv}=A_{uu}B_{uv}+A_{uv}B_{vv}\quad(u\ne v),\qquad
Y_{uu}=\sum_{t\in C}A_{ut}B_{tu}.
\]

For each biconnected block `S` of order at least three, add to the off-diagonal
positions indexed by `S` the corresponding entries of

\[
A_S B_S-\operatorname{diag}(A_S)B_S-A_S\operatorname{diag}(B_S).
\]

Here `diag(A_S)` denotes the diagonal matrix formed from the diagonal of `A_S`.
Do not add its diagonal entries. Distinct blocks share at most one vertex, so
no off-diagonal output is counted twice. The first formula accounts for both
endpoint pivots and all diagonal-target pivots; the correction supplies exactly
the remaining, distinct-vertex triples in each block. Cross-component entries
are absent. Singleton components retain their one self-pair interaction.

For channel width `h`, the arithmetic cost is

\[
O\!\left(h\sum_C |C|^2+h\sum_S |S|^3\right),
\]

with `sum_C |C|²` pair positions and no materialized cubic triple tensor. The
quadratic term remains on trees. This expression is an operator identity; it
does not depend on injectivity, training success, or a WL equivalence theorem.
It applies to matrix-product backbones, not arbitrary nonlinear joint-message
functions without an additional separable realization.

If the carrier is connected and biconnected, it has one block `S=C`; the formulas
reduce exactly to `Y=AB`. Consequently, using the same remaining layers and
readout gives the same mathematical output as the dense backbone. This also
holds for connected carriers with one or two vertices, where every pivot is
already an endpoint or diagonal-target pivot. A direct dense fallback is the
appropriate implementation on these cases.

For disconnected graphs, the paper readout is a shared component map followed
by graph aggregation:

\[
z(G)=\rho\!\left(\sum_C
 \phi\!\left(\sum_{u\in C}H_{uu},
              \sum_{u\ne v\in C}H_{uv}\right)\right).
\]

Applying the same PPGN++ encoder to each component and summing its graph
embeddings is a controlled choice with identity outer `rho`. State this choice
explicitly, retain singleton components, and use the declared empty-graph
convention. It generally changes a globally evaluated dense network on a
disconnected graph. Node labels and component ordering must not enter features.

## Differences in the released implementation

The pinned
[neighborhood transform](https://github.com/RongqinChen/Co-Sparsify/blob/505f6b50f019dc78edc88653d771667c0c561f5f/transforms/compute_2fwl_connsp.py)
includes only the source-endpoint pivot for off-diagonal pairs, although the
paper specifies both endpoints. On a single biconnected carrier of order `n`,
its list therefore contains `n³−n²+n` triples, compared with the paper's `n³`.
The reference tests check both variants independently. The transform also
allocates all `n²` pair positions, including disconnected pairs.

The pinned
[sparse network](https://github.com/RongqinChen/Co-Sparsify/blob/505f6b50f019dc78edc88653d771667c0c561f5f/models/network/sppgn1.py)
materializes a feature vector for every retained triple before scatter summation.
It uses BatchNorm, residual updates, signed square roots, and a graph-level
pool over all pair states rather than the stated nested component readout.
It is a distinct model configuration from our PPGN++ backbone.

The released
[network registry](https://github.com/RongqinChen/Co-Sparsify/blob/505f6b50f019dc78edc88653d771667c0c561f5f/models/network/__init__.py)
imports five missing files: `grit.py`, `ppgn_brec.py`, `sppgn2.py`,
`sp2fwlgin.py`, and `classic_gnns.py`. There is no BREC runner or retained BREC
result in the checkout. The
[environment instructions](https://github.com/RongqinChen/Co-Sparsify/blob/505f6b50f019dc78edc88653d771667c0c561f5f/readme.md)
require SageMath, PyG, torch-scatter, and torch-sparse. A BREC adaptation needs
its own protocol and source binding; a missing registry name is not evidence
of a published experiment.

## Measured topology of the pinned BREC population

[The retained census](../publication/evidence/cosparsify_brec_topology_v1.json)
binds the BREC artifact SHA-256 and audit source files. These are exact
interaction-count opportunities, **not measured speedups or neural scores**.
Each pair contributes two carriers. The four reporting groups combine the
three regular-graph artifact segments; finer segments remain in the JSON.

| Reporting group | Carriers | Root permits fewer triples | `L(G)` permits fewer triples | From `L²(G)`: within-component reductions |
|---|---:|---:|---:|---:|
| Basic | 120 | 18 | 2 | 0 |
| Regular | 280 | 1 | 1 | 0 |
| Extension | 200 | 22 | 2 | 0 |
| CFI | 200 | 3 | 3 | 0 |
| Total | 800 | 44 | 8 | 0 |

There are 27 root pairs and 7 depth-one pairs with at least one carrier allowing
any reduction. The latter are `17,82,220,227,265,278,297`. Only three depth-one
carriers permit reductions **within** a connected component; the other savings
come entirely from separate components.

From depth two, 797 of the 800 carriers are a single biconnected component.
The remaining three are left carriers `265,278,297`, each a disjoint union of
two cycles, of orders 9, 15, and 21 respectively. Their only savings are
component separation. Every active component is biconnected thereafter.

Only root and first-line graphs were constructed. The certificate uses this
elementary fact: for connected `H`, a vertex of `L(H)` associated with edge `uv`
is a cut vertex exactly when `uv` is a bridge and both components of `H−uv`
contain an edge. For a bridge this is equivalent to `deg(u),deg(v)>1`.
Consequently a connected bridgeless predecessor has a biconnected line graph
once the line graph has at least three vertices. Biconnectivity implies
bridgelessness, so the property persists under further line transformations.
Isolated predecessor vertices disappear; smaller components are handled
explicitly. The test compares these certificates against literal second and
third line graphs on every atlas graph up to order six.

## Experiment inclusion and validation

Use the name **CoSp-PPGN++ (paper neighborhood)**. Pair it with the same dense
PPGN++ parameterization, feature policy, initialization seeds, layer count,
optimizer and BREC decision rule. Report original and ILG depths by category.
This is our controlled neighborhood ablation, not a reproduction of an
unavailable official Co-Sparsify BREC result. Preserve a separate atomic-feature
configuration; if RRWP is added, match it in the dense control and account for
its preprocessing cost and finite-round information.

Before execution, require literal-neighborhood and block-product parity on
disconnected graphs, articulation graphs and asymmetric feature arrays;
gradient and permutation checks for the implemented network; exact dense
fallback parity on biconnected carriers; and explicit component readout tests.
The existing reference audit passes seven tests, including both paper/code
variants on all 209 atlas graphs up to order six. Actual neural tests and
measurements belong to the implementation and must be reported separately.

The topology results predict equality to the matched dense computation on
the large connected hard line carriers. They justify testing Co-Sparsify and
reporting its limited benefit here. They do not justify promising an 80-GB
solution for every depth-three carrier, or presenting an unrun ablation as a
measured result.

Regenerate the nontraining evidence with:

```sh
PYTHONPATH=src python -m experiments.neural.cosparsify_topology_audit
PYTHONPATH=src python -m pytest -q tests/test_cosparsify_topology_audit.py
```
