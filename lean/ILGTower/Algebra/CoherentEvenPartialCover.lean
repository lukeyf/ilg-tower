import ILGTower.Algebra.PhysicalPartialTupleCover
import ILGTower.WL.EvenEndpointOrientation

/-!
# Coherent selection of one even-distance physical endpoint cover

The selected histories for one typed root relation are defined by their
actual ancestry.  The existing square endpoint-orientation term is proved
to be exactly the diagonal of this domain, globally, including histories
outside the domain and nonsaturated histories.  Left multiplication by
that diagonal supplies the masked coherent endpoint row used by the partial
tuple construction.  Thus neither selected-domain definability nor the
essential zero rows outside that domain are hypotheses of this module.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.CoherentEvenPartialCover

open scoped BigOperators
open ILGTower.Algebra
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.PhysicalTypedEndpointCover
open ILGTower.EvenEndpointIncidence
open ILGTower.EvenEndpointOrientation
open ILGTower.EvenEndpointQuotient
open ILGTower.EvenHistoryWindows
open ILGTower.EvenShortestPathSelector
open ILGTower.NestedCenterBlocks
open ILGTower.ShortestPathCover

universe u

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (G : FiniteSimpleGraph.{u}) :
    DecidableEq G.Vertex := Classical.decEq _
local instance graphAdjDecidable (G : FiniteSimpleGraph.{u}) :
    DecidableRel G.graph.Adj := Classical.decRel _

/-- Histories containing a pair of the chosen ordered relation. -/
def Selected (G : FiniteSimpleGraph.{u}) (m : Nat)
    (S : G.Vertex → G.Vertex → Prop) (h : EvenVertex G m) : Prop :=
  ∃ x y, S x y ∧ x ∈ evenRootSupport G m h ∧ y ∈ evenRootSupport G m h

/-- The existing orientation term is precisely the physical selected-domain
diagonal, not merely correct on a preselected geodesic carrier. -/
theorem selectorTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hDistance : AtDistance G (2 * m) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (qS : CoherentTerm)
    (hqS : ∀ x y, CoherentTerm.matrixEval G.graph.Adj qS x y =
      if S x y then 1 else 0)
    (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
      (endpointOrientationSelectorTerm m qS) h k =
        if h = k ∧ Selected G m S h then 1 else 0 := by
  have hSupport : IsTypedCrossSupport A B (CoherentTerm.matrixEval G.graph.Adj qS) := by
    intro x y hxy
    rw [hqS] at hxy
    by_cases hS : S x y
    · exact hTyped hS
    · simp [hS] at hxy
  by_cases hSel : Selected G m S h
  · obtain ⟨x, y, hS, hx, hy⟩ := hSel
    rw [endpointOrientationSelectorTerm_apply_of_typed_geodesic
      G m P qS A B hSupport hDisjoint h k hx hy (hDistance hS)
      (hTyped hS).1 (hTyped hS).2]
    have hSel' : Selected G m S h := ⟨x, y, hS, hx, hy⟩
    simp [hqS, hS, hSel']
  · have hGram : endpointOrientationQuotientGram G m P qS
        (endpointClassOf G m P h) (endpointClassOf G m P h) = 0 := by
      by_cases hSat : IsSaturated G m h
      · obtain ⟨x, hx, y, hy, hDist⟩ :=
          (hasGeodesicDiameterPair_iff_isSaturated G m h).2 hSat
        have hxx : ¬ S x x := fun hs ↦ hSel ⟨x, x, hs, hx, hx⟩
        have hxy : ¬ S x y := fun hs ↦ hSel ⟨x, y, hs, hx, hy⟩
        have hyx : ¬ S y x := fun hs ↦ hSel ⟨y, x, hs, hy, hx⟩
        have hyy : ¬ S y y := fun hs ↦ hSel ⟨y, y, hs, hy, hy⟩
        rw [endpointOrientationQuotientGram_apply_of_geodesic G m P qS h hx hy hDist]
        simp [hqS, hxx, hxy, hyx, hyy]
      · simp [endpointOrientationQuotientGram, Matrix.mul_apply,
          endpointRootIncidence_apply_of_not_isSaturated G m P h hSat]
    unfold endpointOrientationSelectorTerm CoherentTerm.valueSelector
    simp only [CoherentTerm.matrixEval]
    rw [endpointOrientationScoreTerm_apply G m P qS h k]
    by_cases hhk : h = k
    · subst k
      simp [hGram, hSel]
    · simp [hhk]

/-- The endpoint row is explicitly zero outside the selected domain. -/
def endpointRowTerm (m : Nat) (qS : CoherentTerm) : CoherentTerm :=
  .mul (endpointOrientationSelectorTerm m qS) (endpointIncidenceTerm m)

theorem endpointRowTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hDistance : AtDistance G (2 * m) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (qS : CoherentTerm)
    (hqS : ∀ x y, CoherentTerm.matrixEval G.graph.Adj qS x y =
      if S x y then 1 else 0)
    (h z : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj (endpointRowTerm m qS) h z =
      if Selected G m S h then endpointIncidenceMatrix G m h z else 0 := by
  unfold endpointRowTerm
  simp only [CoherentTerm.matrixEval, Matrix.mul_apply]
  simp_rw [selectorTerm_apply G m P S A B hDistance hTyped hDisjoint qS hqS]
  by_cases hSel : Selected G m S h <;> simp [hSel, endpointIncidenceMatrix]

/-- Every selected coherent row has exactly its two endpoint-block values. -/
theorem endpointRowTerm_apply_of_relation
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hDistance : AtDistance G (2 * m) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (qS : CoherentTerm)
    (hqS : ∀ x y, CoherentTerm.matrixEval G.graph.Adj qS x y =
      if S x y then 1 else 0)
    (h z : EvenVertex G m) {x y : G.Vertex}
    (hS : S x y) (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h) :
    CoherentTerm.matrixEval (evenGraph G m).Adj (endpointRowTerm m qS) h z =
      (if rootCenter G m z = x then 1 else 0) +
        (if rootCenter G m z = y then 1 else 0) := by
  rw [endpointRowTerm_apply G m P S A B hDistance hTyped hDisjoint qS hqS]
  rw [if_pos (show Selected G m S h from ⟨x, y, hS, hx, hy⟩)]
  exact endpointIncidenceMatrix_apply_of_geodesic G m P h hx hy (hDistance hS) z

/-- A requested relation pair occurs in a selected vertex of the actual
even iterated line graph.  The witness is supplied by a shortest history. -/
theorem exists_selected_history
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hConnected : G.graph.Connected)
    (hDistance : AtDistance G (2 * m) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (x y : G.Vertex) (hS : S x y) :
    ∃ h : EvenVertex G m, Selected G m S h ∧
      x ∈ evenRootSupport G m h ∧ y ∈ evenRootSupport G m h := by
  obtain ⟨h, hh⟩ := representedRelationPair_surjective
    G (2 * m) S A B hConnected hDistance hTyped hDisjoint ⟨(x, y), hS⟩
  have hSupport := representedRelationPair_supported G (2 * m) S h
  rw [hh] at hSupport
  let e := evenHistoryEquiv G m
  refine ⟨e.symm h.1, ?_, ?_⟩
  · refine ⟨x, y, hS, ?_, ?_⟩
    · simpa [evenRootSupport, e] using hSupport.1
    · simpa [evenRootSupport, e] using hSupport.2
  · simpa [evenRootSupport, e, IsSupportedRelationPair] using hSupport

end ILGTower.Algebra.CoherentEvenPartialCover
