import ILGProof.PairRefinement.FiniteRootEncoding
import Lean.Elab.Tactic.Decide

/-!
# Small roots classified by their degree multiplicities

The exceptional-configuration arguments in backward transfer produce
connected graphs on three or four displayed vertices with completely known
degree multisets.  On these orders the relevant degree multisets uniquely
identify the triangle, claw, paw, and diamond.  The finite claims below are
proved by `decide +kernel`; this constructs ordinary proof terms checked by
Lean's kernel and does not use `native_decide` or a compiler-trust axiom.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false

namespace ILGProof.PairRefinement

/-- Every graph on three vertices with all three degrees equal to two is a
triangle. -/
private theorem triangle_degree_code :
    ∀ s : Finset (UpperEdge 3),
      degreeMultiplicity (graphOfUpperEdgeSet s) 2 = 3 →
      GraphIsoWitness (graphOfUpperEdgeSet s) k3Graph := by
  unfold degreeMultiplicity
  decide +kernel

/-- The degree multiset `(3,1,1,1)` uniquely identifies the claw on four
vertices. -/
private theorem claw_degree_code :
    ∀ s : Finset (UpperEdge 4),
      degreeMultiplicity (graphOfUpperEdgeSet s) 3 = 1 →
      degreeMultiplicity (graphOfUpperEdgeSet s) 1 = 3 →
      GraphIsoWitness (graphOfUpperEdgeSet s) clawGraph := by
  unfold degreeMultiplicity
  decide +kernel

/-- The degree multiset `(3,2,2,1)` uniquely identifies the paw on four
vertices. -/
private theorem paw_degree_code :
    ∀ s : Finset (UpperEdge 4),
      degreeMultiplicity (graphOfUpperEdgeSet s) 3 = 1 →
      degreeMultiplicity (graphOfUpperEdgeSet s) 2 = 2 →
      degreeMultiplicity (graphOfUpperEdgeSet s) 1 = 1 →
      GraphIsoWitness (graphOfUpperEdgeSet s) pawGraph := by
  unfold degreeMultiplicity
  decide +kernel

/-- The degree multiset `(3,3,2,2)` uniquely identifies the diamond on four
vertices. -/
private theorem diamond_degree_code :
    ∀ s : Finset (UpperEdge 4),
      degreeMultiplicity (graphOfUpperEdgeSet s) 3 = 2 →
      degreeMultiplicity (graphOfUpperEdgeSet s) 2 = 2 →
      GraphIsoWitness (graphOfUpperEdgeSet s) diamondGraph := by
  unfold degreeMultiplicity
  decide +kernel

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]

/-- Arbitrary-type lift of the three-vertex triangle classification. -/
theorem iso_k3_of_card_degreeMultiplicity
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hcard : Fintype.card X = 3)
    (hdegree : degreeMultiplicity G 2 = 3) :
    Nonempty (G ≃g k3Graph) := by
  let F := G.overFin hcard
  letI : DecidableRel F.Adj := Classical.decRel _
  let e : G ≃g F := G.overFinIso hcard
  have hdegreeF : degreeMultiplicity F 2 = 3 :=
    (degreeMultiplicity_eq_of_iso G F e 2).symm.trans hdegree
  let s := upperEdgeSet F
  have heq : graphOfUpperEdgeSet s = F :=
    graphOfUpperEdgeSet_upperEdgeSet F
  have hcode : GraphIsoWitness (graphOfUpperEdgeSet s) k3Graph :=
    triangle_degree_code s (by simpa only [heq] using hdegreeF)
  obtain ⟨f⟩ := nonempty_iso_of_graphIsoWitness hcode
  exact ⟨e.trans (by simpa only [heq] using f)⟩

/-- Arbitrary-type lift of the four-vertex claw classification. -/
theorem iso_claw_of_card_degreeMultiplicities
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hcard : Fintype.card X = 4)
    (hdegree3 : degreeMultiplicity G 3 = 1)
    (hdegree1 : degreeMultiplicity G 1 = 3) :
    Nonempty (G ≃g clawGraph) := by
  let F := G.overFin hcard
  letI : DecidableRel F.Adj := Classical.decRel _
  let e : G ≃g F := G.overFinIso hcard
  have h3F : degreeMultiplicity F 3 = 1 :=
    (degreeMultiplicity_eq_of_iso G F e 3).symm.trans hdegree3
  have h1F : degreeMultiplicity F 1 = 3 :=
    (degreeMultiplicity_eq_of_iso G F e 1).symm.trans hdegree1
  let s := upperEdgeSet F
  have heq : graphOfUpperEdgeSet s = F :=
    graphOfUpperEdgeSet_upperEdgeSet F
  have hcode : GraphIsoWitness (graphOfUpperEdgeSet s) clawGraph :=
    claw_degree_code s (by simpa only [heq] using h3F)
      (by simpa only [heq] using h1F)
  obtain ⟨f⟩ := nonempty_iso_of_graphIsoWitness hcode
  exact ⟨e.trans (by simpa only [heq] using f)⟩

/-- Arbitrary-type lift of the four-vertex paw classification. -/
theorem iso_paw_of_card_degreeMultiplicities
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hcard : Fintype.card X = 4)
    (hdegree3 : degreeMultiplicity G 3 = 1)
    (hdegree2 : degreeMultiplicity G 2 = 2)
    (hdegree1 : degreeMultiplicity G 1 = 1) :
    Nonempty (G ≃g pawGraph) := by
  let F := G.overFin hcard
  letI : DecidableRel F.Adj := Classical.decRel _
  let e : G ≃g F := G.overFinIso hcard
  have h3F : degreeMultiplicity F 3 = 1 :=
    (degreeMultiplicity_eq_of_iso G F e 3).symm.trans hdegree3
  have h2F : degreeMultiplicity F 2 = 2 :=
    (degreeMultiplicity_eq_of_iso G F e 2).symm.trans hdegree2
  have h1F : degreeMultiplicity F 1 = 1 :=
    (degreeMultiplicity_eq_of_iso G F e 1).symm.trans hdegree1
  let s := upperEdgeSet F
  have heq : graphOfUpperEdgeSet s = F :=
    graphOfUpperEdgeSet_upperEdgeSet F
  have hcode : GraphIsoWitness (graphOfUpperEdgeSet s) pawGraph :=
    paw_degree_code s (by simpa only [heq] using h3F)
      (by simpa only [heq] using h2F)
      (by simpa only [heq] using h1F)
  obtain ⟨f⟩ := nonempty_iso_of_graphIsoWitness hcode
  exact ⟨e.trans (by simpa only [heq] using f)⟩

/-- Arbitrary-type lift of the four-vertex diamond classification. -/
theorem iso_diamond_of_card_degreeMultiplicities
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hcard : Fintype.card X = 4)
    (hdegree3 : degreeMultiplicity G 3 = 2)
    (hdegree2 : degreeMultiplicity G 2 = 2) :
    Nonempty (G ≃g diamondGraph) := by
  let F := G.overFin hcard
  letI : DecidableRel F.Adj := Classical.decRel _
  let e : G ≃g F := G.overFinIso hcard
  have h3F : degreeMultiplicity F 3 = 2 :=
    (degreeMultiplicity_eq_of_iso G F e 3).symm.trans hdegree3
  have h2F : degreeMultiplicity F 2 = 2 :=
    (degreeMultiplicity_eq_of_iso G F e 2).symm.trans hdegree2
  let s := upperEdgeSet F
  have heq : graphOfUpperEdgeSet s = F :=
    graphOfUpperEdgeSet_upperEdgeSet F
  have hcode : GraphIsoWitness (graphOfUpperEdgeSet s) diamondGraph :=
    diamond_degree_code s (by simpa only [heq] using h3F)
      (by simpa only [heq] using h2F)
  obtain ⟨f⟩ := nonempty_iso_of_graphIsoWitness hcode
  exact ⟨e.trans (by simpa only [heq] using f)⟩

end ILGProof.PairRefinement
