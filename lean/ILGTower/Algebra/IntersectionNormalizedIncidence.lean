import ILGTower.Algebra.CoherentTerm
import ILGTower.Algebra.BlockQuotient
import ILGTower.Graph.OddAnchorGeometry
import ILGTower.Algebra.RecoveredThreeLineTagPadding

/-!
# Intrinsic normalization of intersecting full and partial blocks

Let `E` be the full partition matrix of one class map, and let `H` be the
partition matrix of another class map restricted to a selected domain.
The diagonal of `E * H` counts the intersection of the two classes through
that point.  Its reciprocal cancels every nonempty intersection separately:
`E * (I ∘ (E * H))† * H` is the complete incidence between intersecting
classes.  No formula for the intersection sizes and no regularity assumption
is required.

The graph-specific specialization uses the actual edge-centre and padded
root classes in the third line graph.  Their intersection is nonempty
exactly when the root vertex belongs to the root edge.  This yields the
edge-to-root incidence used by the odd-to-even construction.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.IntersectionNormalizedIncidence

open scoped BigOperators
open ILGProof.PairRefinement.StablePairPartition

universe u v w

local instance intersectionPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

section Generic

variable {X : Type u} {A : Type v} {B : Type w}
variable [Fintype X] [DecidableEq X] [DecidableEq A] [DecidableEq B]

/-- Matrix of the full first partition. -/
def fullParabolic (leftClass : X → A) : Matrix X X ℝ :=
  fun x y ↦ if leftClass x = leftClass y then 1 else 0

/-- Matrix of the second partition, restricted to its actual domain. -/
def partialParabolic (Selected : X → Prop) (rightClass : X → B) :
    Matrix X X ℝ :=
  fun x y ↦ if Selected x ∧ Selected y ∧ rightClass x = rightClass y then 1 else 0

/-- The finite intersection of one full class with one selected partial class. -/
def intersectionSize (leftClass : X → A) (Selected : X → Prop)
    (rightClass : X → B) (a : A) (b : B) : Nat :=
  Fintype.card {x : X // Selected x ∧ leftClass x = a ∧ rightClass x = b}

/-- The reciprocal of the intrinsic intersection-count diagonal. -/
def intersectionNormalizer (leftClass : X → A) (Selected : X → Prop)
    (rightClass : X → B) : Matrix X X ℝ :=
  Matrix.diagonal fun x ↦
    ((fullParabolic leftClass * partialParabolic Selected rightClass) x x)⁻¹

/-- Intrinsically normalized complete class incidence. -/
def normalizedIncidence (leftClass : X → A) (Selected : X → Prop)
    (rightClass : X → B) : Matrix X X ℝ :=
  fullParabolic leftClass * intersectionNormalizer leftClass Selected rightClass *
    partialParabolic Selected rightClass

theorem intersectionSize_eq_sum (leftClass : X → A) (Selected : X → Prop)
    (rightClass : X → B) (a : A) (b : B) :
    (intersectionSize leftClass Selected rightClass a b : ℝ) =
      ∑ x : X, if Selected x ∧ leftClass x = a ∧ rightClass x = b
        then (1 : ℝ) else 0 := by
  rw [Finset.sum_boole]
  exact congrArg (fun n : Nat ↦ (n : ℝ)) (Fintype.card_subtype _)

/-- Intrinsic diagonal entries are the actual class-intersection sizes. -/
theorem full_mul_partial_diag (leftClass : X → A) (Selected : X → Prop)
    (rightClass : X → B) (x : X) :
    (fullParabolic leftClass * partialParabolic Selected rightClass) x x =
      if Selected x then
        (intersectionSize leftClass Selected rightClass (leftClass x) (rightClass x) : ℝ)
      else 0 := by
  rw [Matrix.mul_apply]
  by_cases hx : Selected x
  · rw [if_pos hx, intersectionSize_eq_sum]
    apply Finset.sum_congr rfl
    intro z _hz
    by_cases hs : Selected z <;>
      by_cases hl : leftClass z = leftClass x <;>
      by_cases hr : rightClass z = rightClass x
    all_goals simp [fullParabolic, partialParabolic, hx, hs, hl, hr, eq_comm]
    all_goals aesop
  · rw [if_neg hx]
    apply Finset.sum_eq_zero
    intro z _hz
    simp [partialParabolic, hx]

theorem intersectionSize_ne_zero_iff (leftClass : X → A) (Selected : X → Prop)
    (rightClass : X → B) (a : A) (b : B) :
    intersectionSize leftClass Selected rightClass a b ≠ 0 ↔
      ∃ z, Selected z ∧ leftClass z = a ∧ rightClass z = b := by
  rw [intersectionSize, ← Nat.pos_iff_ne_zero, Fintype.card_pos_iff]
  exact nonempty_subtype

/-- Every nonempty intersection contributes exactly one, regardless of its
size.  Empty intersections and columns outside the partial domain contribute
zero. -/
theorem normalizedIncidence_apply (leftClass : X → A) (Selected : X → Prop)
    (rightClass : X → B) (x y : X) :
    normalizedIncidence leftClass Selected rightClass x y =
      if Selected y ∧
          ∃ z, Selected z ∧ leftClass z = leftClass x ∧ rightClass z = rightClass y
      then 1 else 0 := by
  have hLeft (z : X) :
      (fullParabolic leftClass *
        intersectionNormalizer leftClass Selected rightClass) x z =
      fullParabolic leftClass x z *
        ((fullParabolic leftClass * partialParabolic Selected rightClass) z z)⁻¹ := by
    simp [intersectionNormalizer, Matrix.mul_diagonal]
  unfold normalizedIncidence
  rw [Matrix.mul_apply]
  simp_rw [hLeft]
  by_cases hy : Selected y
  · let count := intersectionSize leftClass Selected rightClass (leftClass x) (rightClass y)
    have hEntry (z : X) :
        fullParabolic leftClass x z *
            ((fullParabolic leftClass * partialParabolic Selected rightClass) z z)⁻¹ *
              partialParabolic Selected rightClass z y =
          if Selected z ∧ leftClass z = leftClass x ∧ rightClass z = rightClass y
          then (count : ℝ)⁻¹ else 0 := by
      rw [full_mul_partial_diag]
      by_cases hz : Selected z <;>
        by_cases hl : leftClass z = leftClass x <;>
        by_cases hr : rightClass z = rightClass y
      all_goals simp [fullParabolic, partialParabolic, hy, hz, hl, hr, eq_comm, count]
      all_goals aesop
    simp_rw [hEntry]
    have hSum :
        (∑ z : X,
          if Selected z ∧ leftClass z = leftClass x ∧ rightClass z = rightClass y
          then (count : ℝ)⁻¹ else 0) = (count : ℝ) * (count : ℝ)⁻¹ := by
      rw [show (count : ℝ) = _ from
        intersectionSize_eq_sum leftClass Selected rightClass (leftClass x) (rightClass y)]
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro z _hz
      split_ifs <;> simp
    rw [hSum]
    have hExists := intersectionSize_ne_zero_iff
      leftClass Selected rightClass (leftClass x) (rightClass y)
    by_cases hc : count = 0
    · have hNo : ¬ ∃ z, Selected z ∧ leftClass z = leftClass x ∧
          rightClass z = rightClass y := by
        intro h
        exact (hExists.mpr h) hc
      simp [hc, hNo]
    · have hYes := hExists.mp hc
      rw [if_pos ⟨hy, hYes⟩]
      exact mul_inv_cancel₀ (Nat.cast_ne_zero.mpr hc)
  · have hZero (z : X) : partialParabolic Selected rightClass z y = 0 := by
      simp [partialParabolic, hy]
    simp [hZero, hy]

end Generic

/-! ## The normalization is one shared coherent expression -/

/-- Reciprocal of the intrinsic intersection-count diagonal. -/
def intersectionNormalizerTerm (qE qH : CoherentTerm) : CoherentTerm :=
  .entrywise (fun a ↦ a⁻¹) (.hadamard .identity (.mul qE qH))

/-- Coherent syntax for complete incidence between intersecting blocks. -/
def normalizedIncidenceTerm (qE qH : CoherentTerm) : CoherentTerm :=
  .mul (.mul qE (intersectionNormalizerTerm qE qH)) qH

theorem intersectionNormalizerTerm_matrix
    {X A B : Type*} [Fintype X] [DecidableEq X]
    [DecidableEq A] [DecidableEq B]
    (adj : X → X → Prop) (leftClass : X → A)
    (Selected : X → Prop) (rightClass : X → B)
    (qE qH : CoherentTerm)
    (hE : CoherentTerm.matrixEval adj qE = fullParabolic leftClass)
    (hH : CoherentTerm.matrixEval adj qH = partialParabolic Selected rightClass) :
    CoherentTerm.matrixEval adj (intersectionNormalizerTerm qE qH) =
      intersectionNormalizer leftClass Selected rightClass := by
  ext x y
  unfold intersectionNormalizerTerm intersectionNormalizer
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply, hE, hH]
  by_cases hxy : x = y
  · subst y
    simp [predicateMatrix]
  · simp [predicateMatrix, hxy]

theorem normalizedIncidenceTerm_matrix
    {X A B : Type*} [Fintype X] [DecidableEq X]
    [DecidableEq A] [DecidableEq B]
    (adj : X → X → Prop) (leftClass : X → A)
    (Selected : X → Prop) (rightClass : X → B)
    (qE qH : CoherentTerm)
    (hE : CoherentTerm.matrixEval adj qE = fullParabolic leftClass)
    (hH : CoherentTerm.matrixEval adj qH = partialParabolic Selected rightClass) :
    CoherentTerm.matrixEval adj (normalizedIncidenceTerm qE qH) =
      normalizedIncidence leftClass Selected rightClass := by
  unfold normalizedIncidenceTerm normalizedIncidence
  simp only [CoherentTerm.matrixEval]
  rw [intersectionNormalizerTerm_matrix adj leftClass Selected rightClass qE qH hE hH,
    hE, hH]

/-! ## Actual edge-centred and padded-root classes in the third line graph -/

open ILGTower.FourStepTagGeometry
open ILGTower.LineTwoCenter
open ILGTower.OddAnchorGeometry
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.Algebra.RecoveredThreeLineTagPadding
open ILGTower.HighDegreeCenter
open ILGTower.HighDegreeCenterQuotient
open ILGTower.CenterQuotientMediator

section Graph

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance intersectionLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _
local instance intersectionLineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj := Classical.decRel _
local instance intersectionLineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _

/-- A total root label whose restriction to the padded domain is canonical. -/
def paddedRoot (eta : LineThreeVertex G) : X := center G eta.1.out.1

theorem paddedRoot_eq_of_paddedAt {eta : LineThreeVertex G} {u : X}
    (h : IsPaddedAt G u eta) : paddedRoot G eta = u :=
  h eta.1.out.1 (Sym2.out_fst_mem eta.1)

theorem isPaddedAt_paddedRoot_iff (eta : LineThreeVertex G) :
    IsPaddedAt G (paddedRoot G eta) eta ↔ IsPadded G eta := by
  constructor
  · exact fun h ↦ ⟨_, h⟩
  · rintro ⟨u, hu⟩
    rw [paddedRoot_eq_of_paddedAt G hu]
    exact hu

theorem samePaddedCenter_iff_labels (eta zeta : LineThreeVertex G) :
    SamePaddedCenter G eta zeta ↔
      IsPadded G eta ∧ IsPadded G zeta ∧ paddedRoot G eta = paddedRoot G zeta := by
  constructor
  · rintro ⟨u, hu, hv⟩
    exact ⟨⟨u, hu⟩, ⟨u, hv⟩,
      (paddedRoot_eq_of_paddedAt G hu).trans (paddedRoot_eq_of_paddedAt G hv).symm⟩
  · rintro ⟨hu, hv, hEq⟩
    refine ⟨paddedRoot G eta, (isPaddedAt_paddedRoot_iff G eta).mpr hu, ?_⟩
    rw [hEq]
    exact (isPaddedAt_paddedRoot_iff G zeta).mpr hv

theorem fullParabolic_edgeCenter_eq :
    fullParabolic (center G.lineGraph) = sameCenterMatrix G.lineGraph := by
  ext eta zeta
  simp [fullParabolic, sameCenterMatrix, predicateMatrix]

theorem partialParabolic_paddedRoot_eq :
    partialParabolic (IsPadded G) (paddedRoot G) = paddedParabolicMatrix G := by
  ext eta zeta
  simp only [partialParabolic, paddedParabolicMatrix, predicateMatrix,
    samePaddedCenter_iff_labels]

/-- Complete incidence from every edge-centred class to each padded vertex
class, with the actual root incidence as its block value. -/
def edgeToPaddedRootIncidence : Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  predicateMatrix fun eta zeta ↦
    IsPadded G zeta ∧ paddedRoot G zeta ∈ (center G.lineGraph eta).1

/-- Concrete odd-anchor overlap normalization.  Only the proved nonempty
intersection criterion is used; no explicit intersection count is assumed. -/
theorem normalizedIncidence_edgeCenter_paddedRoot
    (hDegree : ∀ u, 5 ≤ G.degree u) :
    normalizedIncidence (center G.lineGraph) (IsPadded G) (paddedRoot G) =
      edgeToPaddedRootIncidence G := by
  ext eta zeta
  rw [normalizedIncidence_apply]
  have hIntersection :
      (∃ w, IsPadded G w ∧ center G.lineGraph w = center G.lineGraph eta ∧
        paddedRoot G w = paddedRoot G zeta) ↔
      paddedRoot G zeta ∈ (center G.lineGraph eta).1 := by
    rw [← exists_edgeCenter_padded_iff G hDegree]
    constructor
    · rintro ⟨w, hw, hCenter, hRoot⟩
      refine ⟨w, hCenter, ?_⟩
      rw [← hRoot]
      exact (isPaddedAt_paddedRoot_iff G w).mpr hw
    · rintro ⟨w, hCenter, hw⟩
      exact ⟨w, ⟨_, hw⟩, hCenter, paddedRoot_eq_of_paddedAt G hw⟩
  simp only [hIntersection, edgeToPaddedRootIncidence, predicateMatrix]
  split_ifs <;> rfl

/-! ## Actual shared coherent incidence in the high-degree branch -/

open ILGTower.NestedCenterBlocks

local instance intersectionPackagedVertexDecidableEq (K : FiniteSimpleGraph.{u}) :
    DecidableEq K.Vertex := Classical.decEq _
local instance intersectionPackagedAdjDecidable (K : FiniteSimpleGraph.{u}) :
    DecidableRel K.graph.Adj := Classical.decRel _

set_option maxHeartbeats 800000 in
-- Reconcile the finite-carrier instances of three nested line graphs.
/-- The full edge-indexed partition at the third line level is the existing
two-line centre term rooted at the first line graph. -/
theorem centerParabolicTerm_edgeCenter_matrix
    (G : FiniteSimpleGraph.{u}) (hDegree : MinDegreeAtLeast G 5) :
    CoherentTerm.matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj
      centerParabolicTerm = fullParabolic (center G.graph.lineGraph) := by
  have hLine := HighDegreeTail.minDegree_five_iteratedLineGraph G hDegree 1
  change MinDegreeAtLeast G.lineGraph 5 at hLine
  rw [fullParabolic_edgeCenter_eq]
  exact centerParabolicTerm_matrix_eq_sameCenterMatrix G.graph.lineGraph hLine

set_option maxHeartbeats 800000 in
-- The two recovered third-line evaluations require substantial carrier reduction.
/-- One shared coherent term realizes the actual `S_h`-to-`H_t` root
incidence simultaneously on both third-line carriers. -/
theorem exists_edgeToPaddedRootIncidenceTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∃ q : CoherentTerm,
      CoherentTerm.matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj q =
        edgeToPaddedRootIncidence G.graph ∧
      CoherentTerm.matrixEval H.graph.lineGraph.lineGraph.lineGraph.Adj q =
        edgeToPaddedRootIncidence H.graph := by
  obtain ⟨qH, hqG, hqH⟩ :=
    exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth G H
      hConnectedG hConnectedH hDegreeG hDegreeH hAll
  refine ⟨normalizedIncidenceTerm centerParabolicTerm qH, ?_, ?_⟩
  · calc
      _ = normalizedIncidence (center G.graph.lineGraph)
          (IsPadded G.graph) (paddedRoot G.graph) :=
        normalizedIncidenceTerm_matrix _ _ _ _ centerParabolicTerm qH
          (centerParabolicTerm_edgeCenter_matrix G hDegreeG)
          (hqG.trans (partialParabolic_paddedRoot_eq G.graph).symm)
      _ = edgeToPaddedRootIncidence G.graph :=
        normalizedIncidence_edgeCenter_paddedRoot G.graph hDegreeG
  · calc
      _ = normalizedIncidence (center H.graph.lineGraph)
          (IsPadded H.graph) (paddedRoot H.graph) :=
        normalizedIncidenceTerm_matrix _ _ _ _ centerParabolicTerm qH
          (centerParabolicTerm_edgeCenter_matrix H hDegreeH)
          (hqH.trans (partialParabolic_paddedRoot_eq H.graph).symm)
      _ = edgeToPaddedRootIncidence H.graph :=
        normalizedIncidence_edgeCenter_paddedRoot H.graph hDegreeH

end Graph

end ILGTower.Algebra.IntersectionNormalizedIncidence
