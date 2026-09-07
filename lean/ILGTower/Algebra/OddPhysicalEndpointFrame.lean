import ILGTower.Algebra.PhysicalEndpointFrame
import ILGTower.Algebra.CoherentOddPartialCover
import ILGTower.Algebra.OddCanonicalAnchorInflation
import ILGTower.Algebra.RecoveredOddCanonicalRow

/-! # Physical endpoint frames at odd distance on one canonical anchor -/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section
namespace ILGTower.Algebra.OddPhysicalEndpointFrame

open ILGTower.Algebra.PhysicalEndpointFrame
open ILGTower.Algebra.PhysicalTypedEndpointCover
open ILGTower.Algebra.CoherentOddPartialCover
open ILGTower.Algebra.OddAnchorInternalRow
open ILGTower.Algebra.OddCanonicalAnchorInflation
open ILGTower.Algebra.OddCanonicalAnchorRow
open ILGTower.Algebra.OddCanonicalEndpointSemantics
open ILGTower.Algebra.OddCurrentLineTransport
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RecoveredOddCanonicalRow
open ILGTower.EvenEndpointGeodesicSemantics
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.FourStepTagGeometry
open ILGTower.NestedCenterBlocks
open ILGTower.OddHistoryWindows
open ILGTower.OddShortestPathSelector
open ILGTower.ShortestPathCover

universe u
local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _
local instance graphAdjDecidable (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _
local instance lineAdjDecidable {X : Type*} (K : SimpleGraph X) : DecidableRel K.lineGraph.Adj :=
  Classical.decRel _

def terms (m : Nat) (qDomain qRow : CoherentTerm) : Terms :=
  ⟨qDomain, .mul qDomain qRow, anchorInflateTerm m⟩

def SelectedAnchor (G : FiniteSimpleGraph.{u}) (m : Nat)
    (S : G.Vertex → G.Vertex → Prop) (t : EvenVertex G (m + 2)) : Prop :=
  InternalSource (evenGraph G m) t ∧ Selected G m S (sourceHistory G m t)

/-- The already constructed old odd-domain term is the same term on the
current line carrier, through the explicit graph equality. -/
theorem currentLineSelector_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (S : G.Vertex → G.Vertex → Prop) (q : CoherentTerm)
    (hSelector : ∀ h k, CoherentTerm.matrixEval (oddGraph G m).Adj q h k =
      if h = k ∧ Selected G m S h then 1 else 0)
    (h k : (evenGraph G m).edgeSet) :
    CoherentTerm.matrixEval (evenGraph G m).lineGraph.Adj q h k =
      if h = k ∧ Selected G m S ((oddToCurrentLineEquiv G m).symm h) then 1 else 0 := by
  have heq := congrFun (congrFun
    (matrixEval_oddGraph_eq_currentLineMatrixOnOdd G m q)
    ((oddToCurrentLineEquiv G m).symm h)) ((oddToCurrentLineEquiv G m).symm k)
  simp only [currentLineMatrixOnOdd_apply, Equiv.apply_symm_apply] at heq
  apply heq.symm.trans
  rw [hSelector]
  have hEq : (oddToCurrentLineEquiv G m).symm h =
      (oddToCurrentLineEquiv G m).symm k ↔ h = k :=
    (oddToCurrentLineEquiv G m).symm.injective.eq_iff
  exact if_congr (and_congr hEq Iff.rfl) rfl rfl

set_option maxHeartbeats 1600000 in
-- The literal fourth-line carrier shares its finite instances with a
-- symbolic even level, which requires additional elaboration.
/-- All semantic fields are discharged on the literal final even carrier.
The subsequent joint constructor supplies the two coherent expressions. -/
def frame
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hConnected : G.graph.Connected) (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x)
    (S : G.Vertex → G.Vertex → Prop) (A B : G.Vertex → Prop)
    (hDistance : AtDistance G (2 * m + 1) S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (qDomain qRow : CoherentTerm)
    (hDomain : ∀ t z, CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj qDomain t z =
      if t = z ∧ SelectedAnchor G m S t then 1 else 0)
    (hRow : CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj qRow =
      canonicalRow (evenGraph G m) (alternatingMatrix G m)) :
    Frame G (evenLevel G (m + 2)) S (terms m qDomain qRow) := by
  let Witness := fun (t : EvenVertex G (m + 2)) x y ↦
    S x y ∧ x ∈ oddRootSupport G m (sourceHistory G m t) ∧
      y ∈ oddRootSupport G m (sourceHistory G m t)
  have hMasked (t z : EvenVertex G (m + 2)) :
      CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj (.mul qDomain qRow) t z =
        if SelectedAnchor G m S t then
          canonicalRow (evenGraph G m) (alternatingMatrix G m) t z else 0 := by
    simp only [CoherentTerm.matrixEval, Matrix.mul_apply]
    simp_rw [hDomain]
    by_cases ht : SelectedAnchor G m S t
    · simp only [ht, and_true, ite_true, ite_mul, zero_mul, one_mul,
        Finset.sum_ite_eq, Finset.mem_univ]
      exact congrFun (congrFun hRow t) z
    · simp [ht]
  apply of_uniqueWitnesses G (evenLevel G (m + 2)) S (terms m qDomain qRow)
    (Classical.choice hConnected.nonempty) (SelectedAnchor G m S) Witness
    (originalRoot G m) (originalRoot_surjective G m P hDegree)
  · intro t ht
    exact ht.2
  · intro t x y x' y' hxy hxy'
    have hEq := supportedRelationPair_unique G (2 * m + 1) S A B
      hDistance hTyped hDisjoint (oddHistoryEquiv G m (sourceHistory G m t))
      ⟨(x, y), hxy.1⟩ ⟨(x', y'), hxy'.1⟩ hxy.2 hxy'.2
    exact Prod.mk.inj (congrArg Subtype.val hEq)
  · intro t x y hw
    exact hw.1
  · intro x y hS
    obtain ⟨h, hs, hx, hy⟩ := exists_selected_history G m S A B hConnected
      hDistance hTyped hDisjoint x y hS
    obtain ⟨t, ht, hh⟩ := sourceHistory_covers_odd_histories G m hDegree h
    exact ⟨t, ⟨ht, hh.symm ▸ hs⟩, hS, hh.symm ▸ hx, hh.symm ▸ hy⟩
  · exact hDomain
  · intro t z x y ht hw
    rw [show (terms m qDomain qRow).row = .mul qDomain qRow from rfl,
      hMasked, if_pos ht]
    exact canonicalRow_alternating_apply_of_geodesic G m P hDegree t ht.1
      hw.2.1 hw.2.2 (hDistance hw.1) z
  · intro t z ht
    rw [show (terms m qDomain qRow).row = .mul qDomain qRow from rfl,
      hMasked, if_neg ht]
  · exact anchorInflateTerm_apply G m P hDegree

end ILGTower.Algebra.OddPhysicalEndpointFrame
