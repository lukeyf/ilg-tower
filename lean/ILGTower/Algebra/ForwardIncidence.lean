import ILGProof.BackwardTransfer.RootDistanceMatrices
import ILGProof.PairRefinement.BridgeOperations
import ILGProof.PairRefinement.LevelSetTransport

/-!
# Forward incidence through one line-graph step

Let `B_G` be the unsigned vertex--edge incidence matrix of a finite simple
graph `G`.  A root matrix `M` has the canonical one-line forward lift

`B_Gᵀ M B_G`.

This file records the exact finite-matrix algebra of that construction.  Its
`(e,f)` entry is the sum of `M(u,v)` over the four ordered pairs consisting
of one endpoint of `e` and one endpoint of `f`.  For a predicate matrix this
is literally the number of endpoint paths satisfying the predicate.

The final section states the honest transport boundary.  Forward incidence
is natural under explicit vertex and edge relabellings which preserve
incidence.  If such a relabelling also respects the stable colours carried by
a `BasisAlgebraBridge`, and the source lift is already known to belong to the
source line coherent algebra, then the target lift is coherent and is its
basis-map image.  A bare basis-algebra bridge has no rectangular-incidence
operation and supplies no vertex or edge relabelling, so no unconditional
provenance or coherent-membership theorem is asserted.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.ForwardIncidence

open scoped BigOperators Matrix
open ILGProof.BackwardTransfer
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance rootLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

/-! ## The lift and its endpoint-pair semantics -/

/-- Lift a root matrix through one line-graph step by unsigned incidence. -/
def forwardIncidenceLift (M : Matrix X X ℝ) :
    Matrix G.edgeSet G.edgeSet ℝ :=
  (unsignedIncidenceMatrix G)ᵀ * M * unsignedIncidenceMatrix G

/-- The four ordered endpoint pairs of two actual root edges.  This is the
existing backward-transfer endpoint-pair finset, exposed under the forward
incidence terminology. -/
abbrev endpointPairs (e f : G.edgeSet) : Finset (X × X) :=
  edgeEndpointPairs G e f

@[simp]
theorem mem_endpointPairs_iff (e f : G.edgeSet) (x y : X) :
    (x, y) ∈ endpointPairs G e f ↔
      x ∈ (e.1 : Sym2 X) ∧ y ∈ (f.1 : Sym2 X) := by
  exact mem_edgeEndpointPairs_iff G e f x y

/-- Each actual simple-graph edge has two distinct endpoints, hence two
edges determine exactly four distinct ordered endpoint pairs. -/
theorem card_endpointPairs (e f : G.edgeSet) :
    (endpointPairs G e f).card = 4 := by
  have he : e.1.toFinset.card = 2 :=
    Sym2.card_toFinset_of_not_isDiag e.1
      (G.not_isDiag_of_mem_edgeSet e.2)
  have hf : f.1.toFinset.card = 2 :=
    Sym2.card_toFinset_of_not_isDiag f.1
      (G.not_isDiag_of_mem_edgeSet f.2)
  simp [endpointPairs, edgeEndpointPairs, Finset.card_product, he, hf]

/-- Direct matrix-entry expansion of `Bᵀ M B`. -/
theorem forwardIncidenceLift_apply (M : Matrix X X ℝ)
    (e f : G.edgeSet) :
    forwardIncidenceLift G M e f =
      ∑ x : X, ∑ y : X,
        unsignedIncidenceMatrix G x e * M x y *
          unsignedIncidenceMatrix G y f := by
  classical
  rw [forwardIncidenceLift, Matrix.mul_apply]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul]
  rw [Finset.sum_comm]

/-- Exact endpoint interpretation: the incidence weights restrict the two
ambient vertex sums to the endpoint product. -/
theorem forwardIncidenceLift_apply_eq_endpointPairSum
    (M : Matrix X X ℝ) (e f : G.edgeSet) :
    forwardIncidenceLift G M e f =
      ∑ p ∈ endpointPairs G e f, M p.1 p.2 := by
  classical
  have sum_unsignedIncidence_mul
      (edge : G.edgeSet) (weight : X → ℝ) :
      (∑ x : X, unsignedIncidenceMatrix G x edge * weight x) =
        ∑ x ∈ edge.1.toFinset, weight x := by
    have hset : edge.1.toFinset =
        Finset.univ.filter (fun x : X ↦ x ∈ edge.1) := by
      ext x
      simp only [Sym2.mem_toFinset, Finset.mem_filter, Finset.mem_univ,
        true_and]
    rw [hset, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro x _
    rw [unsignedIncidenceMatrix_apply]
    by_cases hx : x ∈ edge.1 <;> simp [hx]
  have sum_mul_unsignedIncidence
      (edge : G.edgeSet) (weight : X → ℝ) :
      (∑ x : X, weight x * unsignedIncidenceMatrix G x edge) =
        ∑ x ∈ edge.1.toFinset, weight x := by
    calc
      (∑ x : X, weight x * unsignedIncidenceMatrix G x edge) =
          ∑ x : X, unsignedIncidenceMatrix G x edge * weight x := by
        apply Finset.sum_congr rfl
        intro x _
        ring
      _ = ∑ x ∈ edge.1.toFinset, weight x :=
        sum_unsignedIncidence_mul edge weight
  rw [forwardIncidenceLift, Matrix.mul_assoc, Matrix.mul_apply]
  simp only [Matrix.transpose_apply]
  rw [sum_unsignedIncidence_mul e
    (fun x ↦ (M * unsignedIncidenceMatrix G) x f)]
  calc
    (∑ x ∈ e.1.toFinset,
        (M * unsignedIncidenceMatrix G) x f) =
        ∑ x ∈ e.1.toFinset,
          ∑ y ∈ f.1.toFinset, M x y := by
      apply Finset.sum_congr rfl
      intro x _
      rw [Matrix.mul_apply]
      exact sum_mul_unsignedIncidence f (fun y ↦ M x y)
    _ = ∑ p ∈ endpointPairs G e f, M p.1 p.2 := by
      unfold endpointPairs edgeEndpointPairs
      rw [Finset.sum_product]

/-! ## Predicate paths and the value-four criterion -/

/-- Ordered endpoint pairs satisfying a root relation. -/
def endpointPathFinset (R : X → X → Prop) [DecidableRel R]
    (e f : G.edgeSet) : Finset (X × X) :=
  (endpointPairs G e f).filter fun p ↦ R p.1 p.2

@[simp]
theorem mem_endpointPathFinset_iff
    (R : X → X → Prop) [DecidableRel R]
    (e f : G.edgeSet) (x y : X) :
    (x, y) ∈ endpointPathFinset G R e f ↔
      x ∈ (e.1 : Sym2 X) ∧ y ∈ (f.1 : Sym2 X) ∧ R x y := by
  rw [endpointPathFinset, Finset.mem_filter,
    mem_endpointPairs_iff]
  constructor
  · rintro ⟨⟨hx, hy⟩, hR⟩
    exact ⟨hx, hy, hR⟩
  · rintro ⟨hx, hy, hR⟩
    exact ⟨⟨hx, hy⟩, hR⟩

/-- For a `0`--`1` root relation, forward incidence counts its ordered
endpoint paths exactly. -/
theorem forwardIncidenceLift_predicateMatrix_apply
    (R : X → X → Prop) [DecidableRel R]
    (e f : G.edgeSet) :
    forwardIncidenceLift G (predicateMatrix R) e f =
      ((endpointPathFinset G R e f).card : ℝ) := by
  rw [forwardIncidenceLift_apply_eq_endpointPairSum]
  unfold predicateMatrix
  calc
    (∑ p ∈ endpointPairs G e f,
        @ite ℝ (R p.1 p.2) (Classical.propDecidable _) 1 0) =
        ∑ p ∈ endpointPairs G e f,
          if R p.1 p.2 then (1 : ℝ) else 0 := by
      apply Finset.sum_congr rfl
      intro p _
      by_cases hp : R p.1 p.2 <;> simp [hp]
    _ = ((endpointPathFinset G R e f).card : ℝ) := by
      simpa only [endpointPathFinset] using
        (Finset.sum_boole (R := ℝ) (fun p : X × X ↦ R p.1 p.2)
          (endpointPairs G e f))

/-- Positive support is exactly existence of a relation path from an
endpoint of the first edge to an endpoint of the second. -/
theorem forwardIncidenceLift_predicateMatrix_pos_iff
    (R : X → X → Prop) [DecidableRel R]
    (e f : G.edgeSet) :
    0 < forwardIncidenceLift G (predicateMatrix R) e f ↔
      ∃ x y : X,
        x ∈ (e.1 : Sym2 X) ∧ y ∈ (f.1 : Sym2 X) ∧ R x y := by
  rw [forwardIncidenceLift_predicateMatrix_apply]
  rw [Nat.cast_pos, Finset.card_pos]
  constructor
  · rintro ⟨p, hp⟩
    rcases p with ⟨x, y⟩
    exact ⟨x, y, (mem_endpointPathFinset_iff G R e f x y).mp hp⟩
  · rintro ⟨x, y, hx, hy, hR⟩
    exact ⟨(x, y),
      (mem_endpointPathFinset_iff G R e f x y).mpr ⟨hx, hy, hR⟩⟩

/-- The maximum value four occurs exactly when all four distinct ordered
endpoint pairs satisfy the root relation. -/
theorem forwardIncidenceLift_predicateMatrix_eq_four_iff
    (R : X → X → Prop) [DecidableRel R]
    (e f : G.edgeSet) :
    forwardIncidenceLift G (predicateMatrix R) e f = 4 ↔
      ∀ x ∈ (e.1 : Sym2 X), ∀ y ∈ (f.1 : Sym2 X), R x y := by
  rw [forwardIncidenceLift_predicateMatrix_apply]
  constructor
  · intro h x hxe y hyf
    have hnat : (endpointPathFinset G R e f).card = 4 := by
      exact_mod_cast h
    have hfull : (endpointPathFinset G R e f).card =
        (endpointPairs G e f).card := by
      rw [card_endpointPairs G e f]
      exact hnat
    have hall := (Finset.card_filter_eq_iff.mp hfull) (x, y)
      ((mem_endpointPairs_iff G e f x y).mpr ⟨hxe, hyf⟩)
    exact hall
  · intro hall
    have hfull : (endpointPathFinset G R e f).card =
        (endpointPairs G e f).card := by
      apply Finset.card_filter_eq_iff.mpr
      intro p hp
      exact hall p.1
        ((mem_endpointPairs_iff G e f p.1 p.2).mp hp).1 p.2
        ((mem_endpointPairs_iff G e f p.1 p.2).mp hp).2
    rw [hfull, card_endpointPairs G e f]
    norm_num

/-! ## Algebraic identities -/

@[simp]
theorem forwardIncidenceLift_zero :
    forwardIncidenceLift G (0 : Matrix X X ℝ) = 0 := by
  simp [forwardIncidenceLift]

@[simp]
theorem forwardIncidenceLift_add (M N : Matrix X X ℝ) :
    forwardIncidenceLift G (M + N) =
      forwardIncidenceLift G M + forwardIncidenceLift G N := by
  simp [forwardIncidenceLift, Matrix.mul_add, Matrix.add_mul]

@[simp]
theorem forwardIncidenceLift_smul (a : ℝ) (M : Matrix X X ℝ) :
    forwardIncidenceLift G (a • M) = a • forwardIncidenceLift G M := by
  simp [forwardIncidenceLift, Matrix.mul_smul, Matrix.smul_mul]

@[simp]
theorem forwardIncidenceLift_transpose (M : Matrix X X ℝ) :
    forwardIncidenceLift G M.transpose =
      (forwardIncidenceLift G M).transpose := by
  simp [forwardIncidenceLift, Matrix.transpose_mul, Matrix.mul_assoc]

/-- Lifting the root identity gives the standard line-side incidence Gram
`2I + A_{L(G)}`. -/
theorem forwardIncidenceLift_one :
    forwardIncidenceLift G (1 : Matrix X X ℝ) =
      (2 : ℝ) • (1 : Matrix G.edgeSet G.edgeSet ℝ) +
        G.lineGraph.adjMatrix ℝ := by
  simpa [forwardIncidenceLift] using
    transpose_unsignedIncidenceMatrix_mul G

/-- Multiplying two forward lifts inserts the root-side incidence Gram
`D + A_G` between the two root matrices. -/
theorem forwardIncidenceLift_mul_forwardIncidenceLift
    (M N : Matrix X X ℝ) :
    forwardIncidenceLift G M * forwardIncidenceLift G N =
      forwardIncidenceLift G
        (M * (G.degMatrix ℝ + G.adjMatrix ℝ) * N) := by
  rw [← unsignedIncidenceMatrix_mul_transpose G]
  simp only [forwardIncidenceLift, Matrix.mul_assoc]

/-! ## Naturality under explicit incidence relabelling -/

variable {Y : Type v} [Fintype Y] [DecidableEq Y]
variable (H : SimpleGraph Y) [DecidableRel H.Adj]

local instance targetLineAdjDecidable : DecidableRel H.lineGraph.Adj :=
  Classical.decRel _

/-- Explicit relabelling data for the rectangular incidence matrix.  The
edge equivalence is required to preserve membership under the vertex
equivalence. -/
structure IncidenceRelabeling where
  vertexEquiv : X ≃ Y
  edgeEquiv : G.edgeSet ≃ H.edgeSet
  mem_edgeEquiv_iff : ∀ (x : X) (e : G.edgeSet),
    vertexEquiv x ∈ ((edgeEquiv e).1 : Sym2 Y) ↔
      x ∈ (e.1 : Sym2 X)

namespace IncidenceRelabeling

/-- Reindex a root matrix along the vertex equivalence. -/
def reindexRootMatrix (R : IncidenceRelabeling G H)
    (M : Matrix X X ℝ) : Matrix Y Y ℝ :=
  fun y z ↦ M (R.vertexEquiv.symm y) (R.vertexEquiv.symm z)

@[simp]
theorem reindexRootMatrix_apply (R : IncidenceRelabeling G H)
    (M : Matrix X X ℝ) (x y : X) :
    reindexRootMatrix G H R M (R.vertexEquiv x) (R.vertexEquiv y) = M x y := by
  simp [reindexRootMatrix]

/-- Incidence entries themselves are natural under an incidence
relabelling. -/
theorem unsignedIncidenceMatrix_apply_edgeEquiv
    (R : IncidenceRelabeling G H) (x : X) (e : G.edgeSet) :
    unsignedIncidenceMatrix H (R.vertexEquiv x) (R.edgeEquiv e) =
      unsignedIncidenceMatrix G x e := by
  simp [unsignedIncidenceMatrix_apply, R.mem_edgeEquiv_iff]

/-- **Naturality of forward incidence.**  Relabelling the root matrix and
then lifting agrees entrywise with lifting before the relabelling. -/
theorem forwardIncidenceLift_reindexRootMatrix_apply
    (R : IncidenceRelabeling G H) (M : Matrix X X ℝ)
    (e f : G.edgeSet) :
    forwardIncidenceLift H (reindexRootMatrix G H R M)
        (R.edgeEquiv e) (R.edgeEquiv f) =
      forwardIncidenceLift G M e f := by
  rw [forwardIncidenceLift_apply, forwardIncidenceLift_apply]
  symm
  apply Fintype.sum_equiv R.vertexEquiv
  intro x
  apply Fintype.sum_equiv R.vertexEquiv
  intro y
  simp only [unsignedIncidenceMatrix_apply, reindexRootMatrix,
    Equiv.symm_apply_apply, R.mem_edgeEquiv_iff]

end IncidenceRelabeling

/-! ## Conditional stable-algebra transport -/

variable {C D : Type*} [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition G.edgeSet C}
variable {Q : StablePairPartition H.edgeSet D}
variable {c : C ≃ D}

private theorem mem_coherentAlgebra_of_color_const
    {W K : Type*} [Fintype W] [Fintype K] [DecidableEq K]
    (S : StablePairPartition W K) (M : Matrix W W ℝ)
    (hconst : ∀ {x y x' y' : W},
      S.color x y = S.color x' y' → M x y = M x' y') :
    M ∈ S.coherentAlgebra := by
  rw [← S.coefficientSpace_eq_coherentAlgebra]
  refine ⟨(fun rho ↦ M (S.representative rho).1
    (S.representative rho).2), ?_⟩
  ext x y
  change M (S.representative (S.color x y)).1
      (S.representative (S.color x y)).2 = M x y
  exact hconst (S.color_representative (S.color x y))

/-- If the source forward lift is already coherent and an incidence
relabelling transports stable colours, the relabelled target lift is
coherent.  The source membership is deliberately an explicit premise. -/
theorem reindexedForwardIncidence_mem_coherentAlgebra
    (R : IncidenceRelabeling G H) (M : Matrix X X ℝ)
    (hcolor : ∀ e f : G.edgeSet,
      Q.color (R.edgeEquiv e) (R.edgeEquiv f) = c (P.color e f))
    (hsource : forwardIncidenceLift G M ∈ P.coherentAlgebra) :
    forwardIncidenceLift H
        (IncidenceRelabeling.reindexRootMatrix G H R M) ∈
      Q.coherentAlgebra := by
  apply mem_coherentAlgebra_of_color_const Q
  intro a b a' b' hab
  let e := R.edgeEquiv.symm a
  let f := R.edgeEquiv.symm b
  let e' := R.edgeEquiv.symm a'
  let f' := R.edgeEquiv.symm b'
  have hsourceColor : P.color e f = P.color e' f' := by
    apply c.injective
    calc
      c (P.color e f) = Q.color a b := by
        simpa [e, f] using (hcolor e f).symm
      _ = Q.color a' b' := hab
      _ = c (P.color e' f') := by
        simpa [e', f'] using hcolor e' f'
  calc
    forwardIncidenceLift H
        (IncidenceRelabeling.reindexRootMatrix G H R M) a b =
        forwardIncidenceLift G M e f := by
      simpa [e, f] using
        IncidenceRelabeling.forwardIncidenceLift_reindexRootMatrix_apply
          G H R M e f
    _ = forwardIncidenceLift G M e' f' :=
      P.coherentAlgebra_entry_eq_of_color_eq hsource hsourceColor
    _ = forwardIncidenceLift H
        (IncidenceRelabeling.reindexRootMatrix G H R M) a' b' := by
      simpa [e', f'] using
        (IncidenceRelabeling.forwardIncidenceLift_reindexRootMatrix_apply
          G H R M e' f').symm

/-- The target forward lift, bundled using the conditional membership
theorem above. -/
noncomputable def reindexedForwardIncidenceElement
    (R : IncidenceRelabeling G H) (M : Matrix X X ℝ)
    (hcolor : ∀ e f : G.edgeSet,
      Q.color (R.edgeEquiv e) (R.edgeEquiv f) = c (P.color e f))
    (hsource : forwardIncidenceLift G M ∈ P.coherentAlgebra) :
    Q.coherentAlgebra :=
  ⟨forwardIncidenceLift H
      (IncidenceRelabeling.reindexRootMatrix G H R M),
    reindexedForwardIncidence_mem_coherentAlgebra G H R M hcolor hsource⟩

/-- Conditional structural transport through a line-side
`BasisAlgebraBridge`.  The additional incidence relabelling, stable-colour
compatibility, and source coherent-membership hypotheses are the precise
data absent from a bare bridge. -/
theorem BasisAlgebraBridge.map_forwardIncidenceLift_of_relabeling
    (_B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj c)
    (R : IncidenceRelabeling G H) (M : Matrix X X ℝ)
    (hcolor : ∀ e f : G.edgeSet,
      Q.color (R.edgeEquiv e) (R.edgeEquiv f) = c (P.color e f))
    (hsource : forwardIncidenceLift G M ∈ P.coherentAlgebra) :
    basisLinearEquiv P Q c
        (⟨forwardIncidenceLift G M, hsource⟩ : P.coherentAlgebra) =
      reindexedForwardIncidenceElement G H R M hcolor hsource := by
  apply Subtype.ext
  ext a b
  let e := R.edgeEquiv.symm a
  let f := R.edgeEquiv.symm b
  have hpairColor : Q.color a b = c (P.color e f) := by
    simpa [e, f] using hcolor e f
  have hentry := P.basisLinearEquiv_entry_eq_of_color_eq Q c
    (⟨forwardIncidenceLift G M, hsource⟩ : P.coherentAlgebra)
    hpairColor
  change
    ((basisLinearEquiv P Q c
      (⟨forwardIncidenceLift G M, hsource⟩ : P.coherentAlgebra) :
        Q.coherentAlgebra) : Matrix H.edgeSet H.edgeSet ℝ) a b =
      forwardIncidenceLift H
        (IncidenceRelabeling.reindexRootMatrix G H R M) a b
  exact hentry.trans (by
    simpa [e, f] using
      (IncidenceRelabeling.forwardIncidenceLift_reindexRootMatrix_apply
        G H R M e f).symm)

end ILGTower.Algebra.ForwardIncidence
