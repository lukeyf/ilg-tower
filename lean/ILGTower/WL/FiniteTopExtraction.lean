import ILGTower.Theorem.Statement
import ILGTower.WL.TupleCompleteness

/-!
# Finite-top extraction for the Line-WL Tower

The high-closure portion of the tower argument is supposed to compile stable
paper-3-WL data at a sufficiently deep line level into full-width tuple data
for the root graph.  This file isolates the *checked final step* of that
argument.

No general Evdokimov--Ponomarenko extension or strong-isomorphism theorem is
postulated here.  Instead, once the compiler supplies equality of one exact
full-width tuple signature, `TupleCompleteness` extracts a graph isomorphism
directly.  Stable paper-3-WL supplies the otherwise necessary equality of the
two vertex counts, including in the empty-graph case.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower

open ILGProof.Framework
open ILGProof.PairRefinement

universe u v

/-- Paper-3-WL equivalence forces equality of the two graph orders.  This is
the cardinality information needed to interpret arity `|V(G)|` as full width
on both sides of the finite-top extraction. -/
theorem card_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    Fintype.card G.Vertex = Fintype.card H.Vertex := by
  exact card_eq_of_tupleThreeEquivalent
    ((stableGraphTupleRefinementEquivalent_iff_exact G.graph H.graph).1 h)

/-- A paper-facing stable full-width tuple equivalence, together with equal
orders, determines the packaged finite graphs up to isomorphism.  The proof
passes through the checked all-round/exact bridge and then uses direct
full-width tuple extraction. -/
theorem isomorphic_of_fullWidth_stable
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hcard : Fintype.card G.Vertex = Fintype.card H.Vertex)
    (hFull : StableGraphTupleRefinementEquivalent
      (k := Fintype.card G.Vertex) G.graph H.graph) :
    G.Isomorphic H := by
  exact WL.nonempty_graphIso_of_fullWidth_exact_equivalent
    G.graph H.graph hcard
      ((stableGraphTupleRefinementEquivalent_iff_exact
        G.graph H.graph).1 hFull)

/-- Stable paper-3-WL supplies the equal-order side condition for stable
full-width extraction.  Thus a high-closure compiler whose checked output is
paper-facing full-width equivalence can stop at `hFull`. -/
theorem isomorphic_of_threeWL_of_fullWidth_stable
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hThree : ThreeWLEquivalent G H)
    (hFull : StableGraphTupleRefinementEquivalent
      (k := Fintype.card G.Vertex) G.graph H.graph) :
    G.Isomorphic H := by
  exact isomorphic_of_fullWidth_stable G H
    (card_eq_of_threeWLEquivalent hThree) hFull

/-- **Checked finite-top endpoint.**  If paper-3-WL equivalence has been
compiled into equality of one exact full-width tuple signature, the graphs
are isomorphic.  The round `t` is arbitrary; nested exact colors project back
to the atomic full-width signature used by the extraction theorem.

This theorem deliberately takes the full-width equality as an explicit
argument.  Constructing it from the tower's transported quotient data is the
remaining high-closure compiler problem, not an assumption hidden in this
module. -/
theorem isomorphic_of_threeWL_of_fullWidth_signature_eq
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hThree : ThreeWLEquivalent G H) (t : Nat)
    (hTop :
      exactGraphTupleSignature (k := Fintype.card G.Vertex) G.graph t =
        exactGraphTupleSignature (k := Fintype.card G.Vertex) H.graph t) :
    G.Isomorphic H := by
  exact WL.nonempty_graphIso_of_fullWidth_signature_eq
    G.graph H.graph (card_eq_of_threeWLEquivalent hThree) t hTop

/-- Tower-facing form of `isomorphic_of_threeWL_of_fullWidth_signature_eq`.
All-depth equivalence is used only at root depth to establish equality of
orders; the substantive finite-top compiler output remains the explicit
`hTop` premise. -/
theorem isomorphic_of_allDepth_of_fullWidth_signature_eq
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hAll : AllDepthThreeWLEquivalent G H) (t : Nat)
    (hTop :
      exactGraphTupleSignature (k := Fintype.card G.Vertex) G.graph t =
        exactGraphTupleSignature (k := Fintype.card G.Vertex) H.graph t) :
    G.Isomorphic H := by
  apply isomorphic_of_threeWL_of_fullWidth_signature_eq G H
    ((levelThreeWLEquivalent_zero G H).1 (hAll 0)) t
  exact hTop

end ILGTower
