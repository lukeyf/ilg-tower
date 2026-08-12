# Tower Theorem Lean verification DAG

Status date: 2026-08-12.

This file records the actual kernel-checked dependency boundary.  A box marked
**checked** has a compiled Lean declaration and no placeholder/custom axiom.
A box marked **next** describes work still required; prose proofs and finite
Python audits are not treated as Lean dependencies.

## Checked foundation

```text
vendored exact paper-3-WL / coherent bridge / one-step backward transfer
                  │
                  ├── dependent iterated line graph + line geometry
                  ├── exact minimum-degree growth
                  ├── finite descending perfect matching
                  └── full-width tuple completeness
```

The full-width result is deliberately direct: for equal-order finite graphs,
an atomic tuple containing every source vertex determines equality and
adjacency on all coordinate pairs, hence a graph isomorphism.  This removes
the need to formalize the general Evdokimov--Ponomarenko strong-isomorphism
theorem at the final extraction step.

## Checked high-degree reflection layer

```text
L²(G) vertex = unordered pair of incident root edges
                  │
                  ▼
canonical root centre and centre fibres W_u                    [checked]
                  │
four-common-neighbour relation D
  = disjoint Kneser pairs inside one W_u                       [checked]
                  │  degree(u) ≥ 5
                  ▼
support(I + D + D²) = ⋃_u W_u × W_u                           [checked]
                  │
                  ├── E A E masked support = inflated A_G      [checked]
                  ├── |W_u| = choose(degree(u), 2)              [checked]
                  ├── reciprocal nonuniform normalizers         [checked]
                  ├── normalized block multiplication           [checked]
                  └── masked A E row = two outer centre fibres  [checked]
```

The same matrices are explicit coherent terms.  The stable relation-basis
bridge transports arbitrary entrywise scalar functions, ordinary and
Hadamard multiplication, transpose, identity, all-ones, and adjacency.
Consequently the centre parabolic and root-adjacency mediator are transported
without choosing a centre class or vertex representative.  The arbitrary
entrywise-function constructor is noncomputable oracle data; only explicit
support/equality/reciprocal functions are used in this proof layer.

## Checked recurrence and compact-history carrier

The endpoint stencil recurrence is checked for every depth:

```text
u' = (1+z)²v - zu       v' = u' - zv

u_{2m} = 1 + z^(2m)
v_{2m} = Σ_{i=0}^{2m} (-z)^i
(1+z)v_{2m} = 1 + z^(2m+1).
```

The same two-state recurrence is now also realized as a finite coherent term
at every fixed even depth.  Centre-block inflation is compiled structurally:
identity becomes the same-centre parabolic, adjacency becomes the checked
root-adjacency mediator, and every ordinary product receives the exact
reciprocal middle-fibre normalizer.  The arm transfer

```text
(2I + P D) ι(M)
```

is checked pointwise for high-degree irregular roots: its row is the
source-outer row, twice the centre row, and the target-outer row.  Every term in the recurrence
is transported by the stable basis-algebra bridge without selecting a centre
class or representative.  Evaluating these terms on the literal dependent
carriers `L^(2m)(G)` gives checked pointwise successor equations for both the
endpoint and alternating matrices; this statement uses only the local
degree-five hypothesis at the two-line step.

The dependent graph/block skeleton beneath that realization is checked:
the even levels are definitionally `L^(2m)(G)`, their two-step centre maps
compose to a root projection, the nested same-root parabolic is the inflated
root identity, and both direct and one-step inflations obey exact normalized
multiplication.

One-line forward incidence is also checked independently.  For the unsigned
incidence matrix `B_G`, the entry of `B_Gᵀ M B_G` is exactly the sum of `M`
over the four ordered endpoint pairs.  Predicate matrices therefore count
endpoint paths, and the maximum value four is characterized exactly.  This
construction is natural under an explicit incidence relabeling.  Its stable
algebra transport theorem deliberately assumes both that relabeling and
source coherent membership; a bare basis-algebra bridge still does not
supply the missing rectangular provenance data.

The actual dependent ancestry product is now checked as well.  There is a
matrix `C_r` from the root carrier to the literal carrier of `L^r(G)`, every
column has nonnegative entries of total mass `2^r`, and its congruence lift obeys
the exact genuine-line recurrence

```text
C_(r+1)^T M C_(r+1) = B_r^T (C_r^T M C_r) B_r.
```

For even depths, the rectangular object is now eliminated from the transport
interface.  A checked square two-line compiler realizes one congruence step
using the normalized centre-arm transfer, and its iteration has exact matrix
semantics `C_(2m)^T M C_(2m)`.  Finite coherent exact-distance terms feed this
compiler.  Because the result is ordinary `CoherentTerm` syntax, every fixed
even-depth ancestry sandwich is carried structurally by a basis-algebra
bridge; no rectangular incidence relabeling is used in that theorem.

The corresponding odd-depth algebraic/provenance ingredients are now checked
without asserting a bare rectangular transport.  Every matrix in a
graph-generated stable coherent algebra, including an explicitly supplied
stabilization round, has an existential noncomputable coherent-term
representative.  Inside the full residual backward-transfer context, a
recovered root compression is therefore represented by one shared square
term on the two line graphs; at the unsigned choices its values are exactly
`B_G^T M B_G` and `B_H^T Omega(M) B_H`.  Separately, an explicit carrier
equivalence and ancestry calculation prove

```text
C_(2m+1)^G = B_G C_(2m)^(L(G)).
```

Consequently, any supplied square first-forward-lift term feeds the checked
even compiler rooted at `L(G)` and realizes the genuine odd ancestry
sandwich, under the strict degree-five prefix on that line-rooted tower.  The
root-profile distance induction now supplies one shared such term for every
exact distance in a residual context; connectedness is used precisely to
identify natural distance with the reachable `Exact` relation.  A separate
supplied-term theorem proves that diagonal positivity/nonvanishing is exactly
odd shortest-path saturation and that the masked selector is its zero--one
diagonal matrix.  At depth one the selector is identity while the raw ordered
endpoint score is two.

The geometric and stencil inputs for that endpoint step are now checked too.
A saturated odd history's two literal depth-`2m` parents have supports equal
to the consecutive windows `[0,2m]` and `[1,2m+1]` of one shortest root path,
up to swapping the chosen parent order.  Independently, the two corresponding
alternating stencil rows cancel at every internal position and leave exactly
the two outer endpoint indicators.  Both results include `m=0`; neither uses
a degree hypothesis.  Their combination with the nonuniform root-centre
normalizer is now checked: the odd row is `Bᵀ V`, its normalized Gram is
`Bᵀ(V D Vᵀ)B`, and on saturated odd histories value two is exactly
equality of the unordered outer endpoint pairs, uniformly including `m=0`.

The recursive odd carrier is also explicitly identified with the line graph
of the current recursive even carrier.  This turns the odd Gram into the
pullback of a square current-level forward lift without transporting a
rectangular incidence matrix.  Two-sided saturation masking followed by
value-two selection and the complementary diagonal gives a checked global
odd endpoint equivalence from supplied distance and Gram terms.  A root
residual context supplies the shared distance term; a separate current-even
residual context supplies the shared Gram term.  A generic recovered
coherent-term theorem packages the fixed alternating-Gram syntax into the
required element `Z` and proves its `Omega(Z)` equation, including the
entrywise reciprocal normalizer.  Under the four explicit prefixes, one
coherent syntax term then realizes the completed odd endpoint equivalence on
both odd carriers.  The current-even residual context is now constructed at
each fixed `m` from the root residual context, the two line-rooted degree-five
prefixes, and paper-3-WL equivalence at odd depth `2m+1`.  Thus the shared term
no longer needs a separately supplied current context.  The root residual
context and all four finite prefixes remain explicit, and this fixed-level
compiler still constructs no quotient or tuple frame.

The compact-history part is checked as well.  The root footprint of a
depth-`r` line history induces a connected root subgraph, has at most `r+1`
vertices, and, whenever it contains two vertices at root distance `r`, is
exactly the support of a shortest root path between them.  Conversely, every
simple root path of length `r` is now constructed as the exact root support of
a genuine depth-`r` history; an exact even-carrier corollary covers length
`2m`.  An explicit recursive-even/literal-history adapter and the exact
two-step support identity

```text
support(successor) = support(source) ∪ support(centre) ∪ support(target)
```

are checked.  Consecutive-window alignment is now checked too: for a
saturated history, the centre is the middle path window and the two outer
histories are the side windows, up to reversal and swap.  The proof isolates
the positive-depth interval rigidity and handles depth zero separately using
actual centre--outer adjacency.

The corresponding semantic path selector is checked directly from the
nonnegative ancestry sandwich.  Its diagonal is positive exactly when the
history support contains a prescribed ordered root-relation pair; if that
relation is concentrated at distance `r`, the selected history is exactly a
shortest path.  This general result is an actual-matrix theorem and does not
infer arbitrary rectangular provenance.  For the even exact-distance case,
however, the square compiler above now supplies the coherent term and its
stable transport.  Its diagonal nonzero selector is proved to be exactly the
saturated-history predicate, uniformly including depth zero.

The graph evaluator that sends polynomial coefficient `i` to the `i`th
geodesic position is checked, including the real `1,2,1` transition,
alternating transition, width-zero endpoint multiplicity, and even reversal
invariance.  A simultaneous induction now identifies the actual endpoint and
alternating matrices with those rows on every saturated even history.  Thus
the endpoint row is exactly the sum of its two root-endpoint indicators.

The nested coherent compiler is also checked through every even depth, as is
the reciprocal normalizer for the composite nonuniform root-centre fibres.
The normalized endpoint-row Gram is now checked as the coherent term
`U D Uᵀ`.  On two explicitly saturated positive-depth histories its value is
the number `0,1,2` of common root endpoints, and value two is equality of the
unordered endpoint pairs.  At depth zero the checked value is `4I`.  The
checked saturation selector now masks this Gram on both sides.  Selecting
value two at positive depth and adding the complementary diagonal produces a
global equivalence relation: saturated histories are grouped by their
unordered geodesic endpoints, nonsaturated histories are singleton classes,
and the depth-zero branch is identity.  Its matrix term is transported by the
ordinary basis-algebra bridge.

Under the strict degree-five prefix, the masked square endpoint-incidence term
`S U` is also checked.  It is zero on nonsaturated rows and is exactly the two
endpoint indicators on saturated rows, with the correct doubled value at
depth zero.  Its rows are constant on the completed endpoint equivalence and
its columns on the nested same-root equivalence.  Reciprocal root-fibre
summation therefore gives normalized same-root-class incidence mass two on
saturated rows and zero otherwise; at depth zero the value two is
multiplicity on the single root class.  This is only the constancy needed for
an unoriented descent: it does not yet construct quotient carrier types,
identify all quotient blocks across a bridge, or choose either endpoint.

## Remaining central compiler

The next theorem chain must be Lean-checked in this order:

1. derive the root residual context used by the checked odd compiler from the
   global graph reduction; the current-even context is now discharged by the
   checked fixed-level prefix/odd-WL bridge;
2. turn the now-checked simple-path coverage and unoriented endpoint/root-
   centre incidence into explicit quotient carriers and an orientation
   gadget, without inferring a quotient-block bijection from constancy alone;
3. align the checked even and odd endpoint carriers, then align carriers from
   different depths through canonical padding paths;
4. build common endpoint anchors and aligned finite tags;
5. recursively construct tuple-class parabolics with every coordinate
   incidence and adjacency/equality cylinder;
6. descend through the normalized tuple quotient and derive equality of the
   full-width atomic tuple signatures at one finite top depth; and
7. apply the checked full-width extraction theorem to obtain an isomorphism
   in the connected high-degree regime.

Only after that compiler is checked can the global reduction be closed:
eventual high degree, inverse line-graph descent, component-parabolic
transport, isolated vertices, triangle/claw ambiguity, and synchronized
component matchings.

## Trust rule

The target `ILGTower.LineWLTowerStatement` remains a proposition definition,
not a theorem.  It may be promoted to a verified theorem only when a
declaration of exactly that type compiles and `#print axioms` reports no
dependency beyond Lean's standard `propext`, `Classical.choice`, and
`Quot.sound`.  Conditional reducers and theorem arguments are never counted
as discharging their own hypotheses.
