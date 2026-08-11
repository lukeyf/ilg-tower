import ILGProof.PairRefinement.LineGraphInvariants
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite

/-!
# Named exceptional roots in Appendix A.1

The last lemma of Appendix A.1 singles out four connected roots: `K₁`,
`K₂`, the paw, and the diamond.  This file gives them concrete finite models
and records the small numerical facts used in that lemma.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

/-- The one-vertex complete graph. -/
abbrev k1Graph : SimpleGraph (Fin 1) := ⊤

/-- The two-vertex complete graph. -/
abbrev k2Graph : SimpleGraph (Fin 2) := ⊤

/-- A concrete `K₃`, used only in the definition of Whitney-generality. -/
abbrev k3Graph : SimpleGraph (Fin 3) := ⊤

/-- A concrete claw `K₁,₃`, with centre `0`. -/
def clawGraph : SimpleGraph (Fin 4) :=
  SimpleGraph.fromRel fun i j =>
    (i = 0 ∧ j = 1) ∨ (i = 0 ∧ j = 2) ∨ (i = 0 ∧ j = 3)

/-- The paw: a triangle on `0,1,2` and the pendant edge `0-3`. -/
def pawGraph : SimpleGraph (Fin 4) :=
  SimpleGraph.fromRel fun i j =>
    (i = 0 ∧ j = 1) ∨ (i = 0 ∧ j = 2) ∨
    (i = 1 ∧ j = 2) ∨ (i = 0 ∧ j = 3)

/-- The diamond: `K₄` with the edge `2-3` removed. -/
def diamondGraph : SimpleGraph (Fin 4) :=
  SimpleGraph.fromRel fun i j =>
    (i = 0 ∧ j = 1) ∨ (i = 0 ∧ j = 2) ∨
    (i = 0 ∧ j = 3) ∨ (i = 1 ∧ j = 2) ∨
    (i = 1 ∧ j = 3)

instance clawGraphAdjDecidable : DecidableRel clawGraph.Adj := by
  unfold clawGraph
  infer_instance

instance pawGraphAdjDecidable : DecidableRel pawGraph.Adj := by
  unfold pawGraph
  infer_instance

instance diamondGraphAdjDecidable : DecidableRel diamondGraph.Adj := by
  unfold diamondGraph
  infer_instance

/-- The paper's Whitney-general class: connected, and not isomorphic to the
two exceptional roots of Whitney's line-graph theorem. -/
def WhitneyGeneral {X : Type*} (G : SimpleGraph X) : Prop :=
  G.Connected ∧
    ¬Nonempty (G ≃g k3Graph) ∧
    ¬Nonempty (G ≃g clawGraph)

/-- Being one of the four roots dispatched by the directly-resolved-roots
lemma. -/
def IsDirectlyResolvedRoot {X : Type*} (G : SimpleGraph X) : Prop :=
  Nonempty (G ≃g k1Graph) ∨
    Nonempty (G ≃g k2Graph) ∨
    Nonempty (G ≃g pawGraph) ∨
    Nonempty (G ≃g diamondGraph)

theorem pawGraph_connected : pawGraph.Connected := by decide

theorem diamondGraph_connected : diamondGraph.Connected := by decide

theorem card_pawGraph_edgeSet : Fintype.card pawGraph.edgeSet = 4 := by decide

theorem card_diamondGraph_edgeSet :
    Fintype.card diamondGraph.edgeSet = 5 := by decide

theorem pawGraph_lineDegreeMultiplicity_two :
    degreeMultiplicity pawGraph.lineGraph 2 = 2 := by decide

theorem pawGraph_lineDegreeMultiplicity_three :
    degreeMultiplicity pawGraph.lineGraph 3 = 2 := by decide

theorem diamondGraph_lineDegreeMultiplicity_three :
    degreeMultiplicity diamondGraph.lineGraph 3 = 4 := by decide

theorem diamondGraph_lineDegreeMultiplicity_four :
    degreeMultiplicity diamondGraph.lineGraph 4 = 1 := by decide

end ILGProof.PairRefinement
