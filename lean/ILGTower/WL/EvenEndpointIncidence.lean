import ILGTower.WL.EvenEndpointParabolic

/-!
# Saturated even endpoint incidence

The endpoint row has its intended two-endpoint semantics only on saturated
even histories.  This file makes that restriction inside the square coherent
term language: multiply the endpoint term on the left by the checked diagonal
saturation selector.  The resulting matrix is zero on every nonsaturated row
and, on a saturated row, is the pullback along `rootCenter` of the two endpoint
indicators.  At virtual depth zero the two endpoints coincide, so the unique
incident root class has multiplicity two.

The incidence matrix is constant on completed-endpoint classes in its row
coordinate and on same-root classes in its column coordinate.  A reciprocal
root-fibre sum therefore counts each quotient column once; it is exactly two
on a saturated row and zero otherwise.  This is only an unoriented incidence
layer.  No orientation, coverage, or identification of all quotient blocks is
asserted here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenEndpointIncidence

open scoped BigOperators Matrix Sym2

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CoherentTerm
open ILGTower.EvenEndpointGeodesicSemantics
open ILGTower.EvenEndpointParabolic
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.EvenEndpointTerms
open ILGTower.EvenHistoryWindows
open ILGTower.EvenShortestPathSelector
open ILGTower.NestedCenterBlocks

universe u

local instance endpointIncidenceVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance endpointIncidenceAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

local instance endpointIncidencePropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-! ## Square coherent construction -/

/-- The endpoint term with all nonsaturated rows deleted by the checked
diagonal selector. -/
def endpointIncidenceTerm (m : Nat) : CoherentTerm :=
  .mul (evenSaturationSelectorTerm m) (state m).endpoint

/-- Concrete evaluation of the saturated endpoint-incidence term. -/
noncomputable def endpointIncidenceMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  CoherentTerm.matrixEval (evenGraph G m).Adj (endpointIncidenceTerm m)

/-- The coherent term evaluates to the saturation mask followed by the
checked endpoint matrix. -/
theorem endpointIncidenceTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    endpointIncidenceMatrix G m =
      CoherentTerm.matrixEval (evenGraph G m).Adj
          (evenSaturationSelectorTerm m) *
        endpointMatrix G m := by
  unfold endpointIncidenceMatrix endpointIncidenceTerm endpointMatrix
  rfl

/-! ## Exact row semantics -/

/-- The left diagonal mask keeps exactly the saturated endpoint rows. -/
theorem endpointIncidenceMatrix_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h z : EvenVertex G m) :
    endpointIncidenceMatrix G m h z =
      if IsSaturated G m h then endpointMatrix G m h z else 0 := by
  classical
  rw [endpointIncidenceTerm_matrix, Matrix.mul_apply]
  simp only [evenSaturationSelectorTerm_apply G m P]
  by_cases hSat : IsSaturated G m h <;> simp [hSat]

/-- On a saturated history, the incidence row is precisely the two endpoint
root-centre fibres.  The formula intentionally retains multiplicity when the
two endpoints coincide. -/
theorem endpointIncidenceMatrix_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (z : EvenVertex G m) :
    endpointIncidenceMatrix G m h z =
      (if rootCenter G m z = x then 1 else 0) +
        (if rootCenter G m z = y then 1 else 0) := by
  have hSat : IsSaturated G m h :=
    (hasGeodesicDiameterPair_iff_isSaturated G m h).1
      ⟨x, hx, y, hy, hDist⟩
  rw [endpointIncidenceMatrix_apply G m P h z, if_pos hSat]
  exact endpointMatrix_apply_of_geodesic G m P h hx hy hDist z

/-- Every entry in a nonsaturated row is zero. -/
theorem endpointIncidenceMatrix_apply_of_not_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) (hNotSat : ¬ IsSaturated G m h)
    (z : EvenVertex G m) :
    endpointIncidenceMatrix G m h z = 0 := by
  rw [endpointIncidenceMatrix_apply G m P h z, if_neg hNotSat]

/-- At virtual depth zero every row is saturated and its coincident endpoints
give the diagonal entry multiplicity two. -/
@[simp]
theorem endpointIncidenceMatrix_zero_apply
    (G : FiniteSimpleGraph.{u}) (h z : EvenVertex G 0) :
    endpointIncidenceMatrix G 0 h z = if h = z then 2 else 0 := by
  let P : Prefix G 0 5 := ⟨by
    intro i hi
    omega⟩
  rw [endpointIncidenceMatrix_apply G 0 P h z,
    if_pos (isSaturated_zero G h), endpointMatrix_zero_apply]

/-- Matrix form of the depth-zero multiplicity statement. -/
@[simp]
theorem endpointIncidenceMatrix_zero (G : FiniteSimpleGraph.{u}) :
    endpointIncidenceMatrix G 0 =
      (2 : ℝ) • (1 : Matrix (EvenVertex G 0) (EvenVertex G 0) ℝ) := by
  ext h z
  rw [endpointIncidenceMatrix_zero_apply]
  by_cases hhz : h = z <;> simp [hhz]

/-! ## Descent through the row and column equivalences -/

/-- Histories with one common saturated unordered endpoint pair have equal
incidence rows.  Equality in `Sym2` handles the aligned and swapped endpoint
orders without choosing an orientation. -/
theorem endpointIncidenceMatrix_row_eq_of_sameSaturatedEndpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    {h k : EvenVertex G m}
    (hSame : SameSaturatedEndpoints G m h k) (z : EvenVertex G m) :
    endpointIncidenceMatrix G m h z =
      endpointIncidenceMatrix G m k z := by
  obtain ⟨p,
      ⟨x, y, hx, hy, hDist, hp⟩,
      ⟨x', y', hx', hy', hDist', hp'⟩⟩ := hSame
  rw [endpointIncidenceMatrix_apply_of_geodesic
      G m P h hx hy hDist z,
    endpointIncidenceMatrix_apply_of_geodesic
      G m P k hx' hy' hDist' z]
  have hPair : s(x, y) = s(x', y') := hp.symm.trans hp'
  rcases Sym2.eq_iff.mp hPair with hAligned | hSwapped
  · rw [hAligned.1, hAligned.2]
  · rw [hSwapped.1, hSwapped.2]
    ac_rfl

/-- The incidence matrix is constant on every completed endpoint class in
its row coordinate.  Nonsaturated classes are singletons. -/
theorem endpointIncidenceMatrix_row_const
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    {h k : EvenVertex G m}
    (hSame : CompletedSameEndpoints G m h k) (z : EvenVertex G m) :
    endpointIncidenceMatrix G m h z =
      endpointIncidenceMatrix G m k z := by
  cases m with
  | zero =>
      have hEq : h = k := by
        simpa [CompletedSameEndpoints] using hSame
      subst k
      rfl
  | succ m =>
      have hCases :
          SameSaturatedEndpoints G (m + 1) h k ∨
            (h = k ∧ ¬ IsSaturated G (m + 1) h) := by
        simpa [CompletedSameEndpoints] using hSame
      rcases hCases with hEndpoints | ⟨hEq, _hNotSat⟩
      · exact endpointIncidenceMatrix_row_eq_of_sameSaturatedEndpoints
          G (m + 1) P hEndpoints z
      · subst k
        rfl

/-- The incidence matrix is constant on every same-root class in its column
coordinate. -/
theorem endpointIncidenceMatrix_column_const
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) {z w : EvenVertex G m}
    (hSameRoot : SameRoot G m z w) :
    endpointIncidenceMatrix G m h z =
      endpointIncidenceMatrix G m h w := by
  by_cases hSat : IsSaturated G m h
  · obtain ⟨p, x, y, hx, hy, hDist, _hp⟩ :=
      (exists_isEndpointPair_iff_isSaturated G m h).2 hSat
    rw [endpointIncidenceMatrix_apply_of_geodesic
        G m P h hx hy hDist z,
      endpointIncidenceMatrix_apply_of_geodesic
        G m P h hx hy hDist w]
    rw [show rootCenter G m z = rootCenter G m w from hSameRoot]
  · rw [endpointIncidenceMatrix_apply_of_not_isSaturated
        G m P h hSat z,
      endpointIncidenceMatrix_apply_of_not_isSaturated
        G m P h hSat w]

/-! ## Exact quotient-column count -/

/-- A reciprocal-fibre sum counts every root-centre (`SameRoot`) column class
once.  On a saturated row that quotient incidence count is exactly two,
including the doubled coincident endpoint at depth zero. -/
theorem endpointIncidenceMatrix_normalized_rowSum_of_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) (hSat : IsSaturated G m h) :
    (∑ z : EvenVertex G m,
        (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
          endpointIncidenceMatrix G m h z) = 2 := by
  obtain ⟨p, x, y, hx, hy, hDist, _hp⟩ :=
    (exists_isEndpointPair_iff_isSaturated G m h).2 hSat
  have hEntry (z : EvenVertex G m) :
      endpointIncidenceMatrix G m h z =
        endpointIndicator x y (rootCenter G m z) := by
    simpa only [endpointIndicator] using
      endpointIncidenceMatrix_apply_of_geodesic
        G m P h hx hy hDist z
  simp_rw [hEntry]
  calc
    (∑ z : EvenVertex G m,
        (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
          endpointIndicator x y (rootCenter G m z)) =
        ∑ v : G.Vertex, endpointIndicator x y v := by
      exact sum_normalized_pullback (rootCenter G m)
        P.rootSurjectiveOfFive (endpointIndicator x y)
    _ = 2 := by
      simp only [endpointIndicator, Finset.sum_add_distrib]
      norm_num

/-- Globally, the exact quotient-column count is two on saturated rows and
zero on nonsaturated rows. -/
theorem endpointIncidenceMatrix_normalized_rowSum
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) :
    (∑ z : EvenVertex G m,
        (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
          endpointIncidenceMatrix G m h z) =
      if IsSaturated G m h then 2 else 0 := by
  by_cases hSat : IsSaturated G m h
  · rw [if_pos hSat]
    exact endpointIncidenceMatrix_normalized_rowSum_of_isSaturated
      G m P h hSat
  · rw [if_neg hSat]
    simp_rw [endpointIncidenceMatrix_apply_of_not_isSaturated
      G m P h hSat]
    simp

/-! ## Structural bridge transport -/

universe v w

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {S : StablePairPartition V C} {T : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Every fixed endpoint-incidence matrix is transported structurally as an
ordinary square coherent term. -/
theorem BasisAlgebraBridge.map_endpointIncidenceTerm
    (B : BasisAlgebraBridge S T adjV adjY e) (m : Nat) :
    basisLinearEquiv S T e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (endpointIncidenceTerm m)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (endpointIncidenceTerm m) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (endpointIncidenceTerm m)

end ILGTower.EvenEndpointIncidence
