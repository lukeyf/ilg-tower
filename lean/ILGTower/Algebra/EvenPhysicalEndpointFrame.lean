import ILGTower.Algebra.PhysicalEndpointFrame
import ILGTower.Algebra.CoherentEvenPartialCover
import ILGTower.Algebra.RootTermInflation
import ILGTower.Theorem.HighDegreeOddCompiler

/-! # Constructed physical endpoint frames at even distance -/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section
namespace ILGTower.Algebra.EvenPhysicalEndpointFrame

open ILGTower.Algebra.PhysicalEndpointFrame
open ILGTower.Algebra.PhysicalTypedEndpointCover
open ILGTower.Algebra.CoherentEvenPartialCover
open ILGTower.Algebra.RootTermInflation
open ILGTower.EvenEndpointOrientation
open ILGTower.EvenHistoryWindows
open ILGTower.EvenShortestPathSelector
open ILGTower.NestedCenterBlocks
open ILGTower.ShortestPathCover

universe u
local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _
local instance graphAdjDecidable (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

def terms (m : Nat) (qS : CoherentTerm) : Terms :=
  ⟨endpointOrientationSelectorTerm m qS, endpointRowTerm m qS, rootInflateTerm m⟩

/-- The even endpoint construction discharges every field of the physical
frame, including actual cover and the joint lift of all old expressions. -/
def frame
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hConnected : G.graph.Connected)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hDistance : AtDistance G (2 * m) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (qS : CoherentTerm)
    (hqS : ∀ x y, CoherentTerm.matrixEval G.graph.Adj qS x y =
      if S x y then 1 else 0) :
    Frame G (evenLevel G m) S (terms m qS) := by
  let Witness := fun (h : EvenVertex G m) x y ↦
    S x y ∧ x ∈ evenRootSupport G m h ∧ y ∈ evenRootSupport G m h
  apply of_uniqueWitnesses G (evenLevel G m) S (terms m qS)
    (Classical.choice hConnected.nonempty) (Selected G m S) Witness
    (rootCenter G m) P.rootSurjectiveOfFive
  · intro h hh
    exact hh
  · intro h x y x' y' hxy hxy'
    have hEq := supportedRelationPair_unique G (2 * m) S A B hDistance hTyped hDisjoint
      (evenHistoryEquiv G m h) ⟨(x, y), hxy.1⟩ ⟨(x', y'), hxy'.1⟩ hxy.2 hxy'.2
    exact Prod.mk.inj (congrArg Subtype.val hEq)
  · intro h x y hw
    exact hw.1
  · intro x y hS
    obtain ⟨h, hs, hx, hy⟩ := exists_selected_history G m S A B hConnected
      hDistance hTyped hDisjoint x y hS
    exact ⟨h, hs, hS, hx, hy⟩
  · exact selectorTerm_apply G m P S A B hDistance hTyped hDisjoint qS hqS
  · intro h z x y _hh hw
    exact endpointRowTerm_apply_of_relation G m P S A B hDistance hTyped hDisjoint
      qS hqS h z hw.1 hw.2.1 hw.2.2
  · intro h z hh
    rw [show (terms m qS).row = endpointRowTerm m qS from rfl,
      endpointRowTerm_apply G m P S A B hDistance hTyped hDisjoint qS hqS,
      if_neg hh]
  · intro t h k
    change CoherentTerm.matrixEval (evenGraph G m).Adj (rootInflateTerm m t) h k = _
    rw [rootInflateTerm_matrix G m P.minDegree t]
    rfl

end ILGTower.Algebra.EvenPhysicalEndpointFrame
