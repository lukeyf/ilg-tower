# Tower Theorem Lean verification DAG

Status date: 2026-09-07. The historical component inventory below is retained;
the current completeness route is the partial-coordinate construction.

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

The paper's stable finite-prefix naturality theorem iterates precisely this
residual-context compression square: after each absolute reflection it keeps
the checked restriction of `Omega` to the graph-generated stable root
algebras, then uses the unsigned compression identity for the next forward
Gram.  This is stronger than a bare basis-algebra bridge because the full
one-step reconstruction context is present, but it never asks Lean (or the
paper) to reflect an auxiliary coherent algebra finer than the stable one.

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
compiler itself still constructs no quotient or tuple frame.  Separately, the
completed odd endpoint relation is now used as an actual finite quotient.
Under the even-root degree-five prefix, the masked odd endpoint/root matrix is
constant on its completed row classes and same-root column classes, so its
unique rectangular descent has the two outer endpoints on saturated rows and
zero on nonsaturated singleton rows.  Under exactly the supplied distance,
Gram, and two-prefix hypotheses above, the checked odd parabolic is the
identity inflated from this quotient.  This does not orient the quotient or
transport it across a bridge.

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
multiplicity on the single root class.  A generic two-sided block theorem now
turns this row/column constancy into an actual quotient: the completed endpoint
setoid is the row carrier, the surjective root-centre map supplies the column
carrier, and one unique rectangular matrix inflates to the ambient incidence.
Every saturated quotient row consists of exactly the two root endpoints;
nonsaturated singleton rows are zero.  The checked even endpoint parabolic is
the identity inflated from this quotient.  This is still unoriented and does
not yet identify quotient blocks across a bridge.

The orientation and finite-top layers are now separated cleanly.  A normalized
rectangular-product theorem evaluates quotient Grams without representative
choices.  On both parity carriers, the typed score and score-one selector have
their exact quotient semantics.  In the connected minimum-degree-five branch,
the odd score/selector is realized by one shared coherent term for every
coherent root term.  The selector chooses a carrier class; it does not order
that class's two endpoints, and at depth zero its disjoint typed premises are
inconsistent.

The first complete physical tag step is also checked.  Actual vertices of
`L⁴(G)` give a surjective class map to `V(G) × Bool`; its diagonal Gram has
values four and one on the two tag types and never two.  The four normalized
ordered rectangles have exact old-matrix values.  One arbitrary root coherent
term, or any finite family, is recovered by shared syntax on the two roots and
uses this same canonical class map.  This proves one jointly aligned tag
round, not the binary carrier product.  Applying the physical construction a
second time is now checked semantically on actual `L⁸(G)` vertices: all four
two-bit words exist over every root, the forgetful map is injective, twice-
lifted matrices retain exact root values, and the resulting class parabolic is
literal identity inflation.  Taking the literal range subtype produces a
surjective `V(G) × Bool²` fine grid and instantiates the checked normalized
product identity without an abstract cover premise.  This is not yet the
surjective `V(G) × V(G)` endpoint-pair cover needed by the binary compiler.
A simultaneous two-root coherent recovery of this second round also remains
outside the strict public build.

Independently of the tag grid, the per-relation geometric cover is now
checked.  For any connected root and any disjointly typed relation
concentrated at distance `r`, the shortest-path selector cuts out a literal
subtype of `L^r(G)` and its ordered relation-pair map is surjective.  A
parity-independent uniqueness theorem shows that two full-distance pairs in
one history agree unordered; disjoint typing rules out reversal.  This does
not yet pad the finitely many stable cross relations to one common level or
transport their combined cover across two roots.

The abstract matrix algebra of the later tuple frame is also checked.  Given
surjective ambient class maps, normalized coordinate-incidence sandwiches
evaluate to literal tuple-coordinate cylinders; Hadamard products lift tensor
entries; equality cylinders isolate constant tuples at positive arity; and
reciprocal class sizes give faithful quotient multiplication.  A generic adapter turns
transport of compatible coherent predicate matrices into literal predicate
transport, and coherent-element plus raw-matrix packages collect those
hypotheses over every coordinate pair.  If one algebraic color equivalence
transports every full-width equality and adjacency cylinder, a
representative-independent argument extracts a graph isomorphism, including
when both graphs are empty; equal cardinality remains explicit.
A legacy conditional physical matrix kernel also lives on a literal subtype of
one `L^r(G)` carrier.  Given a surjective fine endpoint-pair class map, it
proves the ordered colour fusion (including same-colour blocks), exact
fine-class normalization, both coordinate-incidence formulas, and nonempty
repeated product classes.  What is not checked is the construction of that
single common-level selected subtype and surjective fine map by jointly
tagging and fusing the now-checked per-relation covers.  Same-parity padding
is checked: under the explicit degree-five prefix, a physical
carrier at depth `r` embeds as a selected range at depth `r + 2n`, with an
equivalence preserving every class label and its surjectivity.  The physical
value-four padded domain at `L³` has an onto root map and supplies the
parity-changing range equivalence.  Both range sections use classical choice,
so no coherent definability follows from them.  The missing pieces are an
arbitrary finite disjoint tag family, fusion, coherent-term provenance, and
simultaneous transport.  Thus the
kernel verifies (26)--(30) conditionally but does not yet supply the full
binary carrier-product lemma. These stronger unassembled pieces are not
prerequisites of the current partial-coordinate proof.

Several global bookkeeping steps are checked conditionally as well:

```text
components of L(G) ↔ edge-containing components of G                 [checked]
stable paper-3-WL ⇒ equal degree multiset and isolated-component count [checked]
stable paper-3-WL ⇒ multiplicity-correct component matching            [checked]
stable paper-3-WL ⇒ exact triangle/claw component multiplicities       [checked]
stable paper-3-WL ⇒ every nonempty path-component multiplicity         [checked]
binary direct sum of stable pair partitions refines all exact rounds    [checked]
eventual connected δ≥3 input ⇒ common connected δ≥5 finite-family tail [checked]
nonvacuous degree divergence ⇒ eventual connected δ≥3 input            [checked]
all components eventual ⇒ one fixed all-depth component matching       [checked]
surviving trace + growth ⇒ mixed prolific/nonprolific matching          [checked]
high-degree tail + Whitney dichotomy ⇒ root isomorphism descent         [checked]
cited growth + Whitney ⇒ exact LineWLTowerStatement                   [checked]
```

The endpoint equivalences are now unconditional. The actual all-graph
isolate/claw one-step criterion, path extinction, and positive-depth
claw-freeness discharge `LossResolvedTowerDescent`. Thus the top signature
with claw and short-path component counts, or with the root signature, has
exactly the distinguishing power of the full prefix. The older conditional
endpoint reducers remain available but no longer describe the final boundary.

The first arrow records exactly that isolated root vertices disappear, while
the next line recovers their multiplicity already from root stable 3-WL.  The
tail implication does not prove the cited Hartke--Higgins eventual theorem.
The exact growth core is nevertheless isolated without vacuity: a connected
non-path/non-cycle/non-claw root must have some nonempty line iterate of
minimum degree at least three.  This single-witness condition is now proved
equivalent to nonvacuous minimum-degree divergence, using the checked bound
`2^r + 2`; connectedness of that iterate and every later tail step are also
checked.
The partial surviving-component trace now makes the prolific restriction
cancellation-free, and the checked root matching reattaches canonical
nonprolific components with multiplicity.  The reduced exact final assembly
has a new direct variant retaining only eventual growth and the classical
Whitney dichotomy; connected high-degree completeness is supplied internally.

## Current completeness route

The revised proof retains only a partial tuple domain containing one chosen
source enumeration. All coordinates point to one common copy of the root.
This removes the former requirements of full Cartesian coverage, all-distance
fusion, and an arbitrary growing family of tags. The historical fine-cover
modules above remain useful identities, but those open assembly steps are
not requirements of the current paper.

```text
shared exact-distance relation Z_A D_delta Z_B
                  │
actual selected even/odd endpoint geometry
                  │
normalized endpoint row on a full canonical root anchor
                  │
partial tuple product + inherited coordinates
                  │
one binary copy: tuple tag 0, common root tag 1
                  │
finite iteration retaining the chosen source enumeration      [checked]
                  │
physical diagonal equality/adjacency selector                  [checked]
                  │
high-degree graph isomorphism                                [checked]
```

The current modules prove physical partial-product identities, the globally
masked even selector, normalized coordinate inheritance, selected ambient
block multiplication, and joint binary-copy terms. The odd-anchor modules
use actual nonempty intersections and their intrinsic reciprocal weights,
without assuming uniform class sizes. The actual finite composition is closed in
`HighDegreePartialIdentification`: base, endpoint successor, and binary copy
construct the prescribed enumeration, which ordinary frame extraction turns
into an isomorphism. No frame or successor is assumed by the final theorem.

The all-graph endpoint theorem is now unconditional in Lean: the one-step
isolate/claw criterion, exact path extinction, and absence of claw components
at positive depth discharge the former assumed descent property.

For unrestricted completeness, Hartke--Higgins's eventual nonempty
degree-three witness and Whitney's low-degree inverse-line dichotomy remain
external graph-theoretic inputs. The high-degree inverse-line case and the
remaining component-matching assembly logic are checked.

## Depth-hierarchy bookkeeping

The logical tail of the hard-prefix argument is now checked separately:

```text
exact-depth pullback along L                                  [checked]
connected regular degree ≥ 3 is line-closed
  and excludes the triangle/claw exception                    [checked]
                  │
                  ▼
exact-depth descent on that local domain                      [checked]
line-closed equality at levels r and r+1
                  │
                  ▼
equality at every level t ≥ r (plateau lemma)                 [checked]
                  │
finite-depth nonisomorphic survivor + all-depth rigidity
                  ▼
strict cumulative step at every depth                         [checked conditionally]
```

The remaining inputs are not hidden: the compact oriented-history
interpretation, its homomorphism/counting-logic pullback, and the cited cubic
CFI construction must supply a nonisomorphic survivor at each finite depth;
unconditional line-tower rigidity must supply the all-depth premise.

## Trust rule

The target `ILGTower.LineWLTowerStatement` is a proposition definition.
`PartialFrameFinalAssembly.lineWLTowerStatement_of_growth_whitney` proves it
from exactly the two cited classical inputs, with standard foundational axioms
only. An unconditional export would also need those inputs formalized.
Conditional reducers and theorem arguments are never counted
as discharging their own hypotheses.
