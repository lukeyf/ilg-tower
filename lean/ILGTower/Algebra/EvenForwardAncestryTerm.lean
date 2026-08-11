import ILGTower.Algebra.CenterArmTransfer
import ILGTower.Graph.EvenHistoryWindows
import ILGProof.BackwardTransfer.RootDistanceCompression

/-!
# Coherent terms for even-depth forward ancestry

The genuine forward lift to line depth `r` is the ancestry sandwich

`C_rᵀ M C_r`.

Although `C_r` is rectangular, at an even step its sandwich has a square
realization.  The normalized centre-arm transfer has the exact unsigned
`1, 2, 1` row of a two-line history.  Contracting two such rows through the
reciprocal centre-fibre normalizer therefore gives the genuine two-step
forward lift.  Iterating this construction yields one ordinary coherent
term whose matrix semantics is the actual ancestry sandwich at depth `2m`.

Rectangular ancestry is used only to prove the matrix semantics.  Transport
of the resulting fixed-depth expression is the ordinary structural
`CoherentTerm` transport and requires no incidence relabelling.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.EvenForwardAncestryTerm

open scoped BigOperators Matrix

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CenterArmTransfer
open ILGTower.Algebra.CenterBlockInflation
open ILGTower.Algebra.CenterTermInflation
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.CenterArmGeometry
open ILGTower.EvenHistoryWindows
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks

universe u

local instance evenForwardVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance evenForwardAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

local instance evenForwardRootLineAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.lineGraph.Adj :=
  Classical.decRel _

local instance evenForwardLineTwoAdjDecidable
    (K : FiniteSimpleGraph.{u}) :
    DecidableRel K.graph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-! ## One square two-line compiler -/

/-- Compile one genuine two-line forward lift using only square coherent
operations.  The normalizer inside each arm transfer produces its unsigned
`1,2,1` row; the displayed external normalizer contracts the repeated
centre columns exactly once. -/
def twoStepAncestryLiftTerm (t : CoherentTerm) : CoherentTerm :=
  .mul
    (.mul (centerArmTransferTerm t) centerNormalizerTerm)
    (.transpose (centerArmTransferTerm .identity))

/-- Concrete square matrix represented by one two-line compiler step. -/
noncomputable def twoStepAncestryLiftMatrix
    (K : FiniteSimpleGraph.{u})
    (M : Matrix K.Vertex K.Vertex ℝ) :
    Matrix (LineTwoVertex K.graph) (LineTwoVertex K.graph) ℝ :=
  centerArmTransferMatrix K.graph M * centerNormalizer K.graph *
    (centerArmTransferMatrix K.graph
      (1 : Matrix K.Vertex K.Vertex ℝ)).transpose

/-- The coherent one-step syntax has exactly the advertised square matrix
semantics. -/
theorem twoStepAncestryLiftTerm_matrix
    (K : FiniteSimpleGraph.{u})
    (hdegree : ∀ x : K.Vertex, 5 ≤ K.graph.degree x)
    (t : CoherentTerm) :
    CoherentTerm.matrixEval K.graph.lineGraph.lineGraph.Adj
        (twoStepAncestryLiftTerm t) =
      twoStepAncestryLiftMatrix K
        (CoherentTerm.matrixEval K.graph.Adj t) := by
  classical
  change
    (CoherentTerm.matrixEval K.graph.lineGraph.lineGraph.Adj
          (centerArmTransferTerm t) *
        CoherentTerm.matrixEval K.graph.lineGraph.lineGraph.Adj
          centerNormalizerTerm) *
        (CoherentTerm.matrixEval K.graph.lineGraph.lineGraph.Adj
          (centerArmTransferTerm .identity)).transpose =
      (centerArmTransferMatrix K.graph
          (CoherentTerm.matrixEval K.graph.Adj t) *
        centerNormalizer K.graph) *
        (centerArmTransferMatrix K.graph
          (1 : Matrix K.Vertex K.Vertex ℝ)).transpose
  rw [centerArmTransferTerm_matrix K.graph hdegree t]
  rw [centerNormalizerTerm_matrix K.graph hdegree]
  rw [centerArmTransferTerm_matrix K.graph hdegree .identity]
  rw [CoherentTerm.matrixEval_identity_eq_one]

/-! ## The literal unsigned `1,2,1` ancestry row -/

/-- Multiplicity with which a vertex of `K` occurs in a two-line history.
The three vertices are distinct, but the formula does not need that fact. -/
def twoStepAncestryWeight
    (K : FiniteSimpleGraph.{u})
    (h : LineTwoVertex K.graph) (x : K.Vertex) : ℝ :=
  (if x = sourceOuterEndpoint K.graph h then 1 else 0) +
    (if x = center K.graph h then 2 else 0) +
    (if x = targetOuterEndpoint K.graph h then 1 else 0)

/-- Summing against the unsigned ancestry row gives the familiar
outer--twice-centre--outer combination. -/
theorem sum_twoStepAncestryWeight_mul
    (K : FiniteSimpleGraph.{u})
    (h : LineTwoVertex K.graph) (f : K.Vertex → ℝ) :
    (∑ x : K.Vertex, twoStepAncestryWeight K h x * f x) =
      f (sourceOuterEndpoint K.graph h) +
        2 * f (center K.graph h) +
        f (targetOuterEndpoint K.graph h) := by
  classical
  simp only [twoStepAncestryWeight, add_mul, Finset.sum_add_distrib]
  simp

/-- The identity arm transfer is precisely the unsigned ancestry weight,
pulled back along the centre map in its column. -/
theorem centerArmTransferMatrix_one_apply
    (K : FiniteSimpleGraph.{u})
    (hdegree : ∀ x : K.Vertex, 5 ≤ K.graph.degree x)
    (h z : LineTwoVertex K.graph) :
    centerArmTransferMatrix K.graph
        (1 : Matrix K.Vertex K.Vertex ℝ) h z =
      twoStepAncestryWeight K h (center K.graph z) := by
  classical
  rw [centerArmTransferMatrix_apply K.graph hdegree]
  simp only [Matrix.one_apply]
  unfold twoStepAncestryWeight
  by_cases hs : center K.graph z = sourceOuterEndpoint K.graph h <;>
    by_cases hc : center K.graph z = center K.graph h <;>
    by_cases ht : center K.graph z = targetOuterEndpoint K.graph h <;>
    simp_all [eq_comm]

/-- An arbitrary arm transfer is the left ancestry row applied to `M`, with
the column still pulled back only through the centre map. -/
theorem centerArmTransferMatrix_eq_weighted_sum
    (K : FiniteSimpleGraph.{u})
    (hdegree : ∀ x : K.Vertex, 5 ≤ K.graph.degree x)
    (M : Matrix K.Vertex K.Vertex ℝ)
    (h z : LineTwoVertex K.graph) :
    centerArmTransferMatrix K.graph M h z =
      ∑ x : K.Vertex,
        twoStepAncestryWeight K h x * M x (center K.graph z) := by
  rw [centerArmTransferMatrix_apply K.graph hdegree]
  rw [sum_twoStepAncestryWeight_mul K h
    (fun x ↦ M x (center K.graph z))]

/-- Pointwise semantics of the square two-line lift: it is the bilinear
pairing of the two literal unsigned ancestry rows. -/
theorem twoStepAncestryLiftMatrix_apply
    (K : FiniteSimpleGraph.{u})
    (hdegree : ∀ x : K.Vertex, 5 ≤ K.graph.degree x)
    (M : Matrix K.Vertex K.Vertex ℝ)
    (h k : LineTwoVertex K.graph) :
    twoStepAncestryLiftMatrix K M h k =
      ∑ x : K.Vertex, ∑ y : K.Vertex,
        twoStepAncestryWeight K h x * M x y *
          twoStepAncestryWeight K k y := by
  classical
  have hsurj : Function.Surjective (center K.graph) :=
    center_surjective_of_minDegree_five K.graph hdegree
  have hRightNormalizer (q : LineTwoVertex K.graph) :
      (centerArmTransferMatrix K.graph M * centerNormalizer K.graph) h q =
        centerArmTransferMatrix K.graph M h q *
          (fiberSize (center K.graph) (center K.graph q) : ℝ)⁻¹ := by
    rw [Matrix.mul_apply]
    simp only [centerNormalizer, normalizer_apply]
    rw [Finset.sum_eq_single q]
    · rw [if_pos rfl]
    · intro z _hz hzq
      simp [hzq]
    · simp
  calc
    twoStepAncestryLiftMatrix K M h k =
        ∑ q : LineTwoVertex K.graph,
          (fiberSize (center K.graph) (center K.graph q) : ℝ)⁻¹ *
            ((∑ x : K.Vertex,
                twoStepAncestryWeight K h x *
                  M x (center K.graph q)) *
              twoStepAncestryWeight K k (center K.graph q)) := by
      rw [twoStepAncestryLiftMatrix, Matrix.mul_apply]
      refine Finset.sum_congr rfl ?_
      intro q _hq
      rw [hRightNormalizer, Matrix.transpose_apply,
        centerArmTransferMatrix_eq_weighted_sum K hdegree M h q,
        centerArmTransferMatrix_one_apply K hdegree k q]
      ring
    _ = ∑ y : K.Vertex,
          (∑ x : K.Vertex,
              twoStepAncestryWeight K h x * M x y) *
            twoStepAncestryWeight K k y := by
      simpa only using sum_normalized_pullback (center K.graph) hsurj
        (fun y ↦
          (∑ x : K.Vertex,
              twoStepAncestryWeight K h x * M x y) *
            twoStepAncestryWeight K k y)
    _ = ∑ x : K.Vertex, ∑ y : K.Vertex,
          twoStepAncestryWeight K h x * M x y *
            twoStepAncestryWeight K k y := by
      rw [Finset.sum_comm]
      simp only [Finset.sum_mul]

/-- Rectangular unsigned ancestry matrix for one two-line step. -/
noncomputable def twoStepAncestryMatrix
    (K : FiniteSimpleGraph.{u}) :
    Matrix K.Vertex (LineTwoVertex K.graph) ℝ :=
  fun x h ↦ twoStepAncestryWeight K h x

/-- Matrix form of the pointwise unsigned-row semantics. -/
theorem twoStepAncestryLiftMatrix_eq_sandwich
    (K : FiniteSimpleGraph.{u})
    (hdegree : ∀ x : K.Vertex, 5 ≤ K.graph.degree x)
    (M : Matrix K.Vertex K.Vertex ℝ) :
    twoStepAncestryLiftMatrix K M =
      (twoStepAncestryMatrix K).transpose * M *
        twoStepAncestryMatrix K := by
  ext h k
  rw [twoStepAncestryLiftMatrix_apply K hdegree M h k]
  simp only [Matrix.mul_apply, Matrix.transpose_apply,
    twoStepAncestryMatrix, Finset.sum_mul]
  rw [Finset.sum_comm]

/-! ## Actual even ancestry and its exact two-step recurrence -/

/-- The genuine rectangular ancestry matrix, reindexed from the literal
depth-`2m` carrier to the recursively typed even carrier. -/
noncomputable def evenAncestryMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix G.Vertex (EvenVertex G m) ℝ :=
  fun x h ↦
    ancestryMatrix G (2 * m) x (evenHistoryEquiv G m h)

/-- A displayed one-line successor has ancestry equal to the sum of its two
parent ancestry columns. -/
theorem ancestryMatrix_succ_of_eq_mk
    (G : FiniteSimpleGraph.{u}) (r : Nat) (x : G.Vertex)
    (h : LevelVertex G (r + 1)) (a b : LevelVertex G r)
    (hpair : h.1 = s(a, b)) :
    ancestryMatrix G (r + 1) x h =
      ancestryMatrix G r x a + ancestryMatrix G r x b := by
  classical
  rw [ancestryMatrix_succ_apply]
  change
    (∑ y : LevelVertex G r,
      ancestryMatrix G r x y *
        unsignedIncidenceMatrix (levelGraph G r) y h) = _
  rw [sum_mul_unsignedIncidence (levelGraph G r) h
    (fun y ↦ ancestryMatrix G r x y)]
  rw [hpair, Sym2.toFinset_mk_eq]
  have hab : a ≠ b := by
    intro hab
    apply (levelGraph G r).not_isDiag_of_mem_edgeSet h.2
    rw [hpair, Sym2.mk_isDiag_iff]
    exact hab
  simp [hab]

/-- Exact multiplicity form of the literal two-step window identity. -/
theorem ancestryMatrix_levelWindow
    (G : FiniteSimpleGraph.{u}) (m : Nat) (x : G.Vertex)
    (h : LevelVertex G (2 * m + 2)) :
    ancestryMatrix G (2 * m + 2) x h =
      ancestryMatrix G (2 * m) x (levelWindowSource G m h) +
        2 * ancestryMatrix G (2 * m) x (levelWindowCenter G m h) +
        ancestryMatrix G (2 * m) x (levelWindowTarget G m h) := by
  rw [ancestryMatrix_succ_of_eq_mk G (2 * m + 1) x h
    (levelWindowSourceParent G m h) (levelWindowTargetParent G m h)
    (orientedRootWedge_pair (levelGraph G (2 * m)) h).symm]
  rw [ancestryMatrix_succ_of_eq_mk G (2 * m) x
    (levelWindowSourceParent G m h)
    (levelWindowCenter G m h) (levelWindowSource G m h)
    (oriented_source_edge_eq (levelGraph G (2 * m)) h)]
  rw [ancestryMatrix_succ_of_eq_mk G (2 * m) x
    (levelWindowTargetParent G m h)
    (levelWindowCenter G m h) (levelWindowTarget G m h)
    (oriented_target_edge_eq (levelGraph G (2 * m)) h)]
  ring

/-- The actual even ancestry column obeys the unsigned `1,2,1` recurrence
on the recursive carrier. -/
theorem evenAncestryMatrix_succ_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (x : G.Vertex) (h : EvenVertex G (m + 1)) :
    evenAncestryMatrix G (m + 1) x h =
      evenAncestryMatrix G m x
          (sourceOuterEndpoint (evenGraph G m) h) +
        2 * evenAncestryMatrix G m x (evenCenterStep G m h) +
        evenAncestryMatrix G m x
          (targetOuterEndpoint (evenGraph G m) h) := by
  unfold evenAncestryMatrix
  change
    ancestryMatrix G (2 * m + 2) x (evenHistoryEquiv G (m + 1) h) = _
  rw [ancestryMatrix_levelWindow G m x (evenHistoryEquiv G (m + 1) h)]
  rw [← evenHistoryEquiv_sourceOuterEndpoint,
    ← evenHistoryEquiv_evenCenterStep,
    ← evenHistoryEquiv_targetOuterEndpoint]

/-- The recursive `1,2,1` row is literally the next actual ancestry column. -/
theorem evenAncestryMatrix_succ_eq_weight
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (x : G.Vertex) (h : EvenVertex G (m + 1)) :
    evenAncestryMatrix G (m + 1) x h =
      ∑ q : EvenVertex G m,
        evenAncestryMatrix G m x q *
          twoStepAncestryWeight (evenLevel G m) h q := by
  calc
    evenAncestryMatrix G (m + 1) x h =
        evenAncestryMatrix G m x
            (sourceOuterEndpoint (evenGraph G m) h) +
          2 * evenAncestryMatrix G m x (evenCenterStep G m h) +
          evenAncestryMatrix G m x
            (targetOuterEndpoint (evenGraph G m) h) :=
      evenAncestryMatrix_succ_apply G m x h
    _ = ∑ q : EvenVertex G m,
          twoStepAncestryWeight (evenLevel G m) h q *
            evenAncestryMatrix G m x q := by
      exact (sum_twoStepAncestryWeight_mul (evenLevel G m) h
        (fun q ↦ evenAncestryMatrix G m x q)).symm
    _ = ∑ q : EvenVertex G m,
          evenAncestryMatrix G m x q *
            twoStepAncestryWeight (evenLevel G m) h q := by
      apply Finset.sum_congr rfl
      intro q _hq
      ring

/-! ## Iterated square semantics -/

/-- The genuine even-depth ancestry sandwich, on the recursive even carrier. -/
noncomputable def evenIteratedForwardLift
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  (evenAncestryMatrix G m).transpose * M * evenAncestryMatrix G m

/-- The one-step unsigned ancestry matrix on two consecutive recursive even
carriers. -/
noncomputable def evenStepAncestryMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (EvenVertex G (m + 1)) ℝ :=
  twoStepAncestryMatrix (evenLevel G m)

/-- Matrix form of the exact `1,2,1` ancestry recurrence. -/
theorem evenAncestryMatrix_succ
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    evenAncestryMatrix G (m + 1) =
      evenAncestryMatrix G m * evenStepAncestryMatrix G m := by
  ext x h
  rw [Matrix.mul_apply]
  exact evenAncestryMatrix_succ_eq_weight G m x h

@[simp]
theorem evenAncestryMatrix_zero (G : FiniteSimpleGraph.{u}) :
    evenAncestryMatrix G 0 = (1 : Matrix G.Vertex G.Vertex ℝ) := by
  ext x h
  change
    (if x = evenHistoryEquiv G 0 h then (1 : ℝ) else 0) =
      if x = h then 1 else 0
  rw [evenHistoryEquiv_zero_apply]

/-- The recursive-carrier sandwich is exactly `iteratedForwardLift` reindexed
along `evenHistoryEquiv`. -/
theorem evenIteratedForwardLift_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ)
    (h k : EvenVertex G m) :
    evenIteratedForwardLift G m M h k =
      iteratedForwardLift G (2 * m) M
        (evenHistoryEquiv G m h) (evenHistoryEquiv G m k) := by
  classical
  rw [evenIteratedForwardLift, iteratedForwardLift_apply]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, evenAncestryMatrix,
    Finset.sum_mul]
  rw [Finset.sum_comm]

/-- At depth zero the genuine ancestry sandwich is the original matrix. -/
@[simp]
theorem evenIteratedForwardLift_zero
    (G : FiniteSimpleGraph.{u}) (M : Matrix G.Vertex G.Vertex ℝ) :
    evenIteratedForwardLift G 0 M = M := by
  ext h k
  rw [evenIteratedForwardLift_apply]
  rw [iteratedForwardLift_zero]
  simp only [evenHistoryEquiv_zero_apply]

/-- Advancing one even level is exactly one application of the square
two-step ancestry lift. -/
theorem evenIteratedForwardLift_succ
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 5)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    evenIteratedForwardLift G (m + 1) M =
      twoStepAncestryLiftMatrix (evenLevel G m)
        (evenIteratedForwardLift G m M) := by
  rw [evenIteratedForwardLift, evenAncestryMatrix_succ]
  rw [twoStepAncestryLiftMatrix_eq_sandwich
    (evenLevel G m) hdegree]
  unfold evenStepAncestryMatrix evenIteratedForwardLift
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]
  rfl

/-! ## Iteration of the coherent syntax -/

/-- Compile the genuine forward ancestry sandwich through `m` two-line
steps. -/
def evenAncestryLiftTerm : Nat → CoherentTerm → CoherentTerm
  | 0, t => t
  | m + 1, t =>
      twoStepAncestryLiftTerm (evenAncestryLiftTerm m t)

@[simp]
theorem evenAncestryLiftTerm_zero (t : CoherentTerm) :
    evenAncestryLiftTerm 0 t = t := rfl

@[simp]
theorem evenAncestryLiftTerm_succ (m : Nat) (t : CoherentTerm) :
    evenAncestryLiftTerm (m + 1) t =
      twoStepAncestryLiftTerm (evenAncestryLiftTerm m t) := rfl

set_option maxHeartbeats 800000 in
-- The dependent even-level carrier rewrite needs a larger elaboration budget.
/-- **Exact even-depth forward ancestry semantics.**  Evaluation of the
iterated square compiler is the genuine rectangular ancestry sandwich on
the actual depth-`2m` line carrier, reindexed by `evenHistoryEquiv`. -/
theorem evenAncestryLiftTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (P : Prefix G m 5) (t : CoherentTerm) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenAncestryLiftTerm m t) =
      evenIteratedForwardLift G m
        (CoherentTerm.matrixEval G.graph.Adj t) := by
  induction m with
  | zero =>
      exact (evenIteratedForwardLift_zero G
        (CoherentTerm.matrixEval G.graph.Adj t)).symm
  | succ m ih =>
      have Pprev : Prefix G m 5 := ⟨by
        intro i hi
        exact P.minDegree i (Nat.lt_succ_of_lt hi)⟩
      have hlocal : EvenMinDegreeAtLeast G m 5 :=
        P.minDegree m (Nat.lt_succ_self m)
      change
        CoherentTerm.matrixEval
            (evenGraph G m).lineGraph.lineGraph.Adj
            (twoStepAncestryLiftTerm (evenAncestryLiftTerm m t)) = _
      rw [twoStepAncestryLiftTerm_matrix
        (evenLevel G m) hlocal (evenAncestryLiftTerm m t)]
      rw [ih Pprev]
      exact (evenIteratedForwardLift_succ G m hlocal
        (CoherentTerm.matrixEval G.graph.Adj t)).symm

/-- Pointwise headline in the literal `iteratedForwardLift` spelling. -/
theorem evenAncestryLiftTerm_matrix_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (P : Prefix G m 5) (t : CoherentTerm)
    (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenAncestryLiftTerm m t) h k =
      iteratedForwardLift G (2 * m)
        (CoherentTerm.matrixEval G.graph.Adj t)
        (evenHistoryEquiv G m h) (evenHistoryEquiv G m k) := by
  rw [evenAncestryLiftTerm_matrix G m P t]
  exact evenIteratedForwardLift_apply G m
    (CoherentTerm.matrixEval G.graph.Adj t) h k

/-! ## Structural bridge transport -/

universe v w

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {S : StablePairPartition V C} {T : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Every fixed even-depth ancestry compiler is transported structurally by
an ordinary basis-algebra bridge.  No rectangular incidence or ancestry
relabeling is assumed. -/
theorem BasisAlgebraBridge.map_evenAncestryLiftTerm
    (B : BasisAlgebraBridge S T adjV adjY e)
    (m : Nat) (t : CoherentTerm) :
    basisLinearEquiv S T e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (evenAncestryLiftTerm m t)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (evenAncestryLiftTerm m t) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (evenAncestryLiftTerm m t)

end ILGTower.Algebra.EvenForwardAncestryTerm
