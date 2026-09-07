import ILGTower.Algebra.EvenPhysicalEndpointFrame
import ILGTower.Algebra.JointOddPhysicalEndpointFrame

/-! # Constructed common endpoint frames at every finite distance -/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section
namespace ILGTower.Algebra.HighDegreePhysicalEndpointFrame

open ILGTower.Algebra.PhysicalEndpointFrame
open ILGTower.Algebra.JointOddPhysicalEndpointFrame
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks
open ILGTower.ShortestPathCover

universe u v
local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (G : FiniteSimpleGraph) : DecidableEq G.Vertex :=
  Classical.decEq _
local instance graphAdjDecidable (G : FiniteSimpleGraph) : DecidableRel G.graph.Adj :=
  Classical.decRel _

/-- Every shared coherent typed distance relation admits two jointly
constructed physical frames on one common finite even level.  The actual
carriers retain connectedness, degree five, and all-depth equivalence for
subsequent copying and recursion. -/
theorem exists_jointFrames
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (r : Nat)
    (SG : G.Vertex → G.Vertex → Prop) (SH : H.Vertex → H.Vertex → Prop)
    (AG BG : G.Vertex → Prop) (AH BH : H.Vertex → Prop)
    (hDistanceG : AtDistance G r SG) (hDistanceH : AtDistance H r SH)
    (hTypedG : ∀ {x y}, SG x y → AG x ∧ BG y)
    (hTypedH : ∀ {x y}, SH x y → AH x ∧ BH y)
    (hDisjointG : ∀ x, ¬ (AG x ∧ BG x))
    (hDisjointH : ∀ x, ¬ (AH x ∧ BH x))
    (qS : CoherentTerm)
    (hqSG : ∀ x y, CoherentTerm.matrixEval G.graph.Adj qS x y =
      if SG x y then 1 else 0)
    (hqSH : ∀ x y, CoherentTerm.matrixEval H.graph.Adj qS x y =
      if SH x y then 1 else 0) :
    ∃ (m : Nat) (terms : Terms),
      Nonempty (Frame G (evenLevel G m) SG terms) ∧
      Nonempty (Frame H (evenLevel H m) SH terms) ∧
      (evenGraph G m).Connected ∧ (evenGraph H m).Connected ∧
      MinDegreeAtLeast (evenLevel G m) 5 ∧ MinDegreeAtLeast (evenLevel H m) 5 ∧
      AllDepthThreeWLEquivalent (evenLevel G m) (evenLevel H m) := by
  have hParity : r = 2 * (r / 2) ∨ r = 2 * (r / 2) + 1 := by omega
  rcases hParity with heven | hodd
  · have hDG : AtDistance G (2 * (r / 2)) SG := heven ▸ hDistanceG
    have hDH : AtDistance H (2 * (r / 2)) SH := heven ▸ hDistanceH
    exact ⟨r / 2, EvenPhysicalEndpointFrame.terms (r / 2) qS,
      ⟨EvenPhysicalEndpointFrame.frame G (r / 2)
        (evenPrefix_of_minDegree_five G hDegreeG (r / 2)) hConnectedG
        SG AG BG hDG hTypedG hDisjointG qS hqSG⟩,
      ⟨EvenPhysicalEndpointFrame.frame H (r / 2)
        (evenPrefix_of_minDegree_five H hDegreeH (r / 2)) hConnectedH
        SH AH BH hDH hTypedH hDisjointH qS hqSH⟩,
      current_connected G hConnectedG hDegreeG _, current_connected H hConnectedH hDegreeH _,
      current_minDegree G hDegreeG _, current_minDegree H hDegreeH _, current_allDepth G H hAll _⟩
  · have hDG : AtDistance G (2 * (r / 2) + 1) SG := hodd ▸ hDistanceG
    have hDH : AtDistance H (2 * (r / 2) + 1) SH := hodd ▸ hDistanceH
    obtain ⟨terms, hFG, hFH⟩ := JointOddPhysicalEndpointFrame.exists_jointFrames
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll (r / 2)
      SG SH AG BG AH BH hDG hDH hTypedG hTypedH hDisjointG hDisjointH qS hqSG hqSH
    exact ⟨r / 2 + 2, terms, hFG, hFH,
      current_connected G hConnectedG hDegreeG _, current_connected H hConnectedH hDegreeH _,
      current_minDegree G hDegreeG _, current_minDegree H hDegreeH _, current_allDepth G H hAll _⟩

end ILGTower.Algebra.HighDegreePhysicalEndpointFrame
