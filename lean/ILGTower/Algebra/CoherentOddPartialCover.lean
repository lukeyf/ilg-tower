import ILGTower.Algebra.RecoveredOddEndpointOrientationTerm
import ILGTower.Algebra.PhysicalTypedEndpointCover

/-!
# Exact physical domain of an odd typed endpoint selector

The recovered square orientation term is already coherent.  Here its
semantic selector is identified globally with the actual histories that
contain a pair of the chosen fixed-distance typed relation.  This supplies
the input diagonal carried by the odd-to-even partial product construction.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.CoherentOddPartialCover

open ILGTower.Algebra
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.PhysicalTypedEndpointCover
open ILGTower.Algebra.RecoveredOddEndpointOrientationTerm
open ILGTower.EvenEndpointOrientation
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointOrientation
open ILGTower.OddEndpointQuotient
open ILGTower.OddShortestPathSelector
open ILGTower.ShortestPathCover

universe u

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (G : FiniteSimpleGraph.{u}) :
    DecidableEq G.Vertex := Classical.decEq _
local instance graphAdjDecidable (G : FiniteSimpleGraph.{u}) :
    DecidableRel G.graph.Adj := Classical.decRel _

def Selected (G : FiniteSimpleGraph.{u}) (m : Nat)
    (S : G.Vertex → G.Vertex → Prop) (h : OddVertex G m) : Prop :=
  ∃ x y, S x y ∧ x ∈ oddRootSupport G m h ∧ y ∈ oddRootSupport G m h

theorem selectorMatrix_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hDistance : AtDistance G (2 * m + 1) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (qS : CoherentTerm)
    (hqS : ∀ x y, CoherentTerm.matrixEval G.graph.Adj qS x y =
      if S x y then 1 else 0)
    (h k : OddVertex G m) :
    oddEndpointOrientationSelectorMatrix G m P qS h k =
      if h = k ∧ Selected G m S h then 1 else 0 := by
  have hSupport : IsTypedCrossSupport A B (CoherentTerm.matrixEval G.graph.Adj qS) := by
    intro x y hxy
    rw [hqS] at hxy
    by_cases hS : S x y
    · exact hTyped hS
    · simp [hS] at hxy
  have hGramIff : oddEndpointOrientationQuotientGram G m P qS
      (oddEndpointClassOf G m h) (oddEndpointClassOf G m h) = 1 ↔ Selected G m S h := by
    constructor
    · intro hOne
      by_contra hSel
      have hZero : oddEndpointOrientationQuotientGram G m P qS
          (oddEndpointClassOf G m h) (oddEndpointClassOf G m h) = 0 := by
        by_cases hSat : IsOddSaturated G m h
        · obtain ⟨x, hx, y, hy, hDist⟩ :=
            (hasOddGeodesicDiameterPair_iff_isOddSaturated G m h).2 hSat
          have hxx : ¬ S x x := fun hs ↦ hSel ⟨x, x, hs, hx, hx⟩
          have hxy : ¬ S x y := fun hs ↦ hSel ⟨x, y, hs, hx, hy⟩
          have hyx : ¬ S y x := fun hs ↦ hSel ⟨y, x, hs, hy, hx⟩
          have hyy : ¬ S y y := fun hs ↦ hSel ⟨y, y, hs, hy, hy⟩
          rw [oddEndpointOrientationQuotientGram_apply_of_geodesic G m P qS h hx hy hDist]
          simp [hqS, hxx, hxy, hyx, hyy]
        · simp [oddEndpointOrientationQuotientGram, Matrix.mul_apply,
            oddEndpointRootIncidence_apply_of_not_isOddSaturated G m P h hSat]
      rw [hZero] at hOne
      norm_num at hOne
    · rintro ⟨x, y, hS, hx, hy⟩
      rw [oddEndpointOrientationQuotientGram_eq_crossEntry_of_typed
        G m P qS A B hSupport hDisjoint h hx hy (hDistance hS)
        (hTyped hS).1 (hTyped hS).2]
      simp [hqS, hS]
  unfold oddEndpointOrientationSelectorMatrix
  simp [hGramIff]

/-- A recovered shared selector term therefore selects precisely this
physical domain; the semantic domain is not an additional hypothesis. -/
theorem selectorTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hDistance : AtDistance G (2 * m + 1) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (qS qSelector : CoherentTerm)
    (hqS : ∀ x y, CoherentTerm.matrixEval G.graph.Adj qS x y =
      if S x y then 1 else 0)
    (hSelector : CoherentTerm.matrixEval (oddGraph G m).Adj qSelector =
      oddEndpointOrientationSelectorMatrix G m P qS)
    (h k : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj qSelector h k =
      if h = k ∧ Selected G m S h then 1 else 0 := by
  rw [hSelector]
  exact selectorMatrix_apply G m P S A B hDistance hTyped hDisjoint qS hqS h k

theorem exists_selected_history
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hConnected : G.graph.Connected)
    (hDistance : AtDistance G (2 * m + 1) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (x y : G.Vertex) (hS : S x y) :
    ∃ h : OddVertex G m, Selected G m S h ∧
      x ∈ oddRootSupport G m h ∧ y ∈ oddRootSupport G m h := by
  obtain ⟨h, hh⟩ := representedRelationPair_surjective
    G (2 * m + 1) S A B hConnected hDistance hTyped hDisjoint ⟨(x, y), hS⟩
  have hSupport := representedRelationPair_supported G (2 * m + 1) S h
  rw [hh] at hSupport
  let e := oddHistoryEquiv G m
  refine ⟨e.symm h.1, ?_, ?_⟩
  · refine ⟨x, y, hS, ?_, ?_⟩
    · simpa [oddRootSupport, e] using hSupport.1
    · simpa [oddRootSupport, e] using hSupport.2
  · simpa [oddRootSupport, e, IsSupportedRelationPair] using hSupport

end ILGTower.Algebra.CoherentOddPartialCover
