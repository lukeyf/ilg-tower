# Tower Theorem Lean verification DAG

Status date: 2026-08-10.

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

## Checked recurrence, pending carrier lift

The endpoint stencil recurrence is checked for every depth:

```text
u' = (1+z)²v - zu       v' = u' - zv

u_{2m} = 1 + z^(2m)
v_{2m} = Σ_{i=0}^{2m} (-z)^i
(1+z)v_{2m} = 1 + z^(2m+1).
```

This is presently a theorem about integer polynomials.  It does **not** yet
assert that the corresponding rows exist as coherent matrices at every line
depth.

The dependent graph/block skeleton beneath that realization is now checked:
the even levels are definitionally `L^(2m)(G)`, their two-step centre maps
compose to a root projection, the nested same-root parabolic is the inflated
root identity, and both direct and one-step inflations obey exact normalized
multiplication.  What remains is to put the endpoint-stencil rows on these
carriers and prove their coherent transport.

One-line forward incidence is also checked independently.  For the unsigned
incidence matrix `B_G`, the entry of `B_Gᵀ M B_G` is exactly the sum of `M`
over the four ordered endpoint pairs.  Predicate matrices therefore count
endpoint paths, and the maximum value four is characterized exactly.  This
construction is natural under an explicit incidence relabeling.  Its stable
algebra transport theorem deliberately assumes both that relabeling and
source coherent membership; a bare basis-algebra bridge still does not
supply the missing rectangular provenance data.

## Remaining central compiler

The next theorem chain must be Lean-checked in this order:

1. realize the even/odd endpoint stencils on shortest-path history carriers
   over the now-checked dependent even-level centre blocks;
2. build same-unordered-endpoint parabolics at every finite graph distance;
3. align carriers from different depths through canonical padding paths;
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
