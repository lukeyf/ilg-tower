import ILGProof.BackwardTransfer.RootAlgebraProfileEvaluation

/-!
# Hadamard closure of the recovered root algebras

Assuming that every exact distance/profile cell has been constructed and
transported, every recovered-root element is the finite linear combination
of those cells given by its common profile values.  This immediately gives
Hadamard closure on both roots and shows that `Omega` preserves Hadamard
multiplication exactly.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- The finite set of distance/profile cells attained by an ordered pair on
either root.  This simultaneous index set avoids any separate bound on graph
distance. -/
def commonAttainedRootProfileCells :
    Finset (Nat × ConcreteRootProfile G H Ctxt) :=
  (Finset.univ.image fun p : X × X =>
      (G.dist p.1 p.2, leftRootPairProfile G H Ctxt p.1 p.2)) ∪
    (Finset.univ.image fun p : Y × Y =>
      (H.dist p.1 p.2, rightRootPairProfile G H Ctxt p.1 p.2))

theorem left_pair_mem_commonAttainedRootProfileCells (u v : X) :
    (G.dist u v, leftRootPairProfile G H Ctxt u v) ∈
      commonAttainedRootProfileCells G H Ctxt := by
  classical
  exact Finset.mem_union_left _
    (Finset.mem_image.2 ⟨(u, v), Finset.mem_univ _, rfl⟩)

theorem right_pair_mem_commonAttainedRootProfileCells (u v : Y) :
    (H.dist u v, rightRootPairProfile G H Ctxt u v) ∈
      commonAttainedRootProfileCells G H Ctxt := by
  classical
  exact Finset.mem_union_right _
    (Finset.mem_image.2 ⟨(u, v), Finset.mem_univ _, rfl⟩)

/-- The common value of a left algebra element on a complete root profile. -/
def leftCommonProfileValue (Z : LeftRootAlgebra G H Ctxt)
    (lambda : ConcreteRootProfile G H Ctxt) : Real :=
  rootAtomProfileValue G H Ctxt
    (leftRootAtomCoefficients G H Ctxt Z) lambda

/-- The common value attached to a right algebra element, obtained from its
unique `Omega` preimage. -/
def rightCommonProfileValue (W : RightRootAlgebra G H Ctxt)
    (lambda : ConcreteRootProfile G H Ctxt) : Real :=
  leftCommonProfileValue G H Ctxt ((Omega G H Ctxt).symm W) lambda

/-- Finite complete-cell expansion of a left recovered-root element. -/
def leftCompleteCellExpansion
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (Z : LeftRootAlgebra G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  ∑ q ∈ commonAttainedRootProfileCells G H Ctxt,
    leftCommonProfileValue G H Ctxt Z q.2 •
      transportedProfileCellElement G H Ctxt (hAll q.1 q.2)

/-- Finite complete-cell expansion of a right recovered-root element. -/
def rightCompleteCellExpansion
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (W : RightRootAlgebra G H Ctxt) : RightRootAlgebra G H Ctxt :=
  ∑ q ∈ commonAttainedRootProfileCells G H Ctxt,
    rightCommonProfileValue G H Ctxt W q.2 •
      Omega G H Ctxt
        (transportedProfileCellElement G H Ctxt (hAll q.1 q.2))

theorem leftCompleteCellExpansion_eq
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (Z : LeftRootAlgebra G H Ctxt) :
    leftCompleteCellExpansion G H Ctxt hAll Z = Z := by
  classical
  apply Subtype.ext
  rw [show (leftCompleteCellExpansion G H Ctxt hAll Z : Matrix X X Real) =
      ∑ q ∈ commonAttainedRootProfileCells G H Ctxt,
        leftCommonProfileValue G H Ctxt Z q.2 •
          (transportedProfileCellElement G H Ctxt (hAll q.1 q.2) :
            Matrix X X Real) by
    simp [leftCompleteCellExpansion]]
  ext u v
  let q₀ := (G.dist u v, leftRootPairProfile G H Ctxt u v)
  have hmem : q₀ ∈ commonAttainedRootProfileCells G H Ctxt :=
    left_pair_mem_commonAttainedRootProfileCells G H Ctxt u v
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  rw [Finset.sum_eq_single q₀]
  · rw [transportedProfileCellElement_coe]
    simp [leftRootProfileCellMatrix, q₀, leftCommonProfileValue,
      leftRootAlgebra_apply_eq_profileValue]
  · intro q hq hne
    rw [transportedProfileCellElement_coe]
    simp only [leftRootProfileCellMatrix_apply]
    rw [if_neg]
    · simp
    · intro hcell
      exact hne (Prod.ext hcell.1.symm hcell.2.symm)
  · exact fun hnot => (hnot hmem).elim

theorem rightCompleteCellExpansion_eq
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (W : RightRootAlgebra G H Ctxt) :
    rightCompleteCellExpansion G H Ctxt hAll W = W := by
  classical
  apply Subtype.ext
  rw [show (rightCompleteCellExpansion G H Ctxt hAll W : Matrix Y Y Real) =
      ∑ q ∈ commonAttainedRootProfileCells G H Ctxt,
        rightCommonProfileValue G H Ctxt W q.2 •
          (Omega G H Ctxt
            (transportedProfileCellElement G H Ctxt (hAll q.1 q.2)) :
              Matrix Y Y Real) by
    simp [rightCompleteCellExpansion]]
  ext u v
  let q₀ := (H.dist u v, rightRootPairProfile G H Ctxt u v)
  have hmem : q₀ ∈ commonAttainedRootProfileCells G H Ctxt :=
    right_pair_mem_commonAttainedRootProfileCells G H Ctxt u v
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  rw [Finset.sum_eq_single q₀]
  · rw [Omega_transportedProfileCellElement_coe]
    have hpreimage : Omega G H Ctxt ((Omega G H Ctxt).symm W) = W :=
      (Omega G H Ctxt).apply_symm_apply W
    have heval := Omega_apply_eq_profileValue G H Ctxt
      ((Omega G H Ctxt).symm W) u v
    rw [hpreimage] at heval
    simp [rightRootProfileCellMatrix, q₀, rightCommonProfileValue,
      leftCommonProfileValue, heval]
  · intro q hq hne
    rw [Omega_transportedProfileCellElement_coe]
    simp only [rightRootProfileCellMatrix_apply]
    rw [if_neg]
    · simp
    · intro hcell
      exact hne (Prod.ext hcell.1.symm hcell.2.symm)
  · exact fun hnot => (hnot hmem).elim

/-- The bundled entrywise product in the left recovered-root algebra. -/
def leftRootHadamard
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (A B : LeftRootAlgebra G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  ∑ q ∈ commonAttainedRootProfileCells G H Ctxt,
    (leftCommonProfileValue G H Ctxt A q.2 *
      leftCommonProfileValue G H Ctxt B q.2) •
        transportedProfileCellElement G H Ctxt (hAll q.1 q.2)

/-- The bundled entrywise product in the right recovered-root algebra. -/
def rightRootHadamard
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (A B : RightRootAlgebra G H Ctxt) : RightRootAlgebra G H Ctxt :=
  ∑ q ∈ commonAttainedRootProfileCells G H Ctxt,
    (rightCommonProfileValue G H Ctxt A q.2 *
      rightCommonProfileValue G H Ctxt B q.2) •
        Omega G H Ctxt
          (transportedProfileCellElement G H Ctxt (hAll q.1 q.2))

theorem leftRootHadamard_coe
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (A B : LeftRootAlgebra G H Ctxt) :
    (leftRootHadamard G H Ctxt hAll A B : Matrix X X Real) =
      Matrix.hadamard (A : Matrix X X Real) (B : Matrix X X Real) := by
  classical
  rw [show (leftRootHadamard G H Ctxt hAll A B : Matrix X X Real) =
      ∑ q ∈ commonAttainedRootProfileCells G H Ctxt,
        (leftCommonProfileValue G H Ctxt A q.2 *
          leftCommonProfileValue G H Ctxt B q.2) •
            (transportedProfileCellElement G H Ctxt (hAll q.1 q.2) :
              Matrix X X Real) by
    simp [leftRootHadamard]]
  ext u v
  let q₀ := (G.dist u v, leftRootPairProfile G H Ctxt u v)
  have hmem : q₀ ∈ commonAttainedRootProfileCells G H Ctxt :=
    left_pair_mem_commonAttainedRootProfileCells G H Ctxt u v
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  rw [Finset.sum_eq_single q₀]
  · rw [transportedProfileCellElement_coe]
    simp [leftRootProfileCellMatrix, Matrix.hadamard_apply, q₀,
      leftCommonProfileValue, leftRootAlgebra_apply_eq_profileValue]
  · intro q hq hne
    rw [transportedProfileCellElement_coe]
    simp only [leftRootProfileCellMatrix_apply]
    rw [if_neg]
    · simp
    · intro hcell
      exact hne (Prod.ext hcell.1.symm hcell.2.symm)
  · exact fun hnot => (hnot hmem).elim

theorem rightRootHadamard_coe
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (A B : RightRootAlgebra G H Ctxt) :
    (rightRootHadamard G H Ctxt hAll A B : Matrix Y Y Real) =
      Matrix.hadamard (A : Matrix Y Y Real) (B : Matrix Y Y Real) := by
  classical
  rw [show (rightRootHadamard G H Ctxt hAll A B : Matrix Y Y Real) =
      ∑ q ∈ commonAttainedRootProfileCells G H Ctxt,
        (rightCommonProfileValue G H Ctxt A q.2 *
          rightCommonProfileValue G H Ctxt B q.2) •
            (Omega G H Ctxt
              (transportedProfileCellElement G H Ctxt (hAll q.1 q.2)) :
                Matrix Y Y Real) by
    simp [rightRootHadamard]]
  ext u v
  let q₀ := (H.dist u v, rightRootPairProfile G H Ctxt u v)
  have hmem : q₀ ∈ commonAttainedRootProfileCells G H Ctxt :=
    right_pair_mem_commonAttainedRootProfileCells G H Ctxt u v
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  rw [Finset.sum_eq_single q₀]
  · rw [Omega_transportedProfileCellElement_coe]
    have hpreA : Omega G H Ctxt ((Omega G H Ctxt).symm A) = A :=
      (Omega G H Ctxt).apply_symm_apply A
    have hpreB : Omega G H Ctxt ((Omega G H Ctxt).symm B) = B :=
      (Omega G H Ctxt).apply_symm_apply B
    have hA := Omega_apply_eq_profileValue G H Ctxt
      ((Omega G H Ctxt).symm A) u v
    have hB := Omega_apply_eq_profileValue G H Ctxt
      ((Omega G H Ctxt).symm B) u v
    rw [hpreA] at hA
    rw [hpreB] at hB
    simp [rightRootProfileCellMatrix, Matrix.hadamard_apply, q₀,
      rightCommonProfileValue, leftCommonProfileValue, hA, hB]
  · intro q hq hne
    rw [Omega_transportedProfileCellElement_coe]
    simp only [rightRootProfileCellMatrix_apply]
    rw [if_neg]
    · simp
    · intro hcell
      exact hne (Prod.ext hcell.1.symm hcell.2.symm)
  · exact fun hnot => (hnot hmem).elim

/-- Hadamard closure stated directly for bundled left algebra elements. -/
theorem leftRootAlgebra_hadamard_mem
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (A B : LeftRootAlgebra G H Ctxt) :
    Matrix.hadamard (A : Matrix X X Real) (B : Matrix X X Real) ∈
      LeftRootAlgebra G H Ctxt := by
  rw [← leftRootHadamard_coe G H Ctxt hAll A B]
  exact (leftRootHadamard G H Ctxt hAll A B).property

/-- Hadamard closure stated directly for bundled right algebra elements. -/
theorem rightRootAlgebra_hadamard_mem
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (A B : RightRootAlgebra G H Ctxt) :
    Matrix.hadamard (A : Matrix Y Y Real) (B : Matrix Y Y Real) ∈
      RightRootAlgebra G H Ctxt := by
  rw [← rightRootHadamard_coe G H Ctxt hAll A B]
  exact (rightRootHadamard G H Ctxt hAll A B).property

/-- Hadamard closure of the left recovered root space. -/
theorem leftRootSpace_hadamard_mem
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    {A B : Matrix X X Real}
    (hA : A ∈ (leftFrame G H Ctxt).rootSpace)
    (hB : B ∈ (leftFrame G H Ctxt).rootSpace) :
    Matrix.hadamard A B ∈ (leftFrame G H Ctxt).rootSpace := by
  let A' : LeftRootAlgebra G H Ctxt := ⟨A, hA⟩
  let B' : LeftRootAlgebra G H Ctxt := ⟨B, hB⟩
  rw [← leftRootHadamard_coe G H Ctxt hAll A' B']
  exact (leftRootHadamard G H Ctxt hAll A' B').property

/-- Hadamard closure of the right recovered root space. -/
theorem rightRootSpace_hadamard_mem
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    {A B : Matrix Y Y Real}
    (hA : A ∈ (rightFrame G H Ctxt).rootSpace)
    (hB : B ∈ (rightFrame G H Ctxt).rootSpace) :
    Matrix.hadamard A B ∈ (rightFrame G H Ctxt).rootSpace := by
  let A' : RightRootAlgebra G H Ctxt := ⟨A, hA⟩
  let B' : RightRootAlgebra G H Ctxt := ⟨B, hB⟩
  rw [← rightRootHadamard_coe G H Ctxt hAll A' B']
  exact (rightRootHadamard G H Ctxt hAll A' B').property

/-- `Omega` preserves the bundled Hadamard products exactly. -/
theorem Omega_leftRootHadamard
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (A B : LeftRootAlgebra G H Ctxt) :
    Omega G H Ctxt (leftRootHadamard G H Ctxt hAll A B) =
      rightRootHadamard G H Ctxt hAll
        (Omega G H Ctxt A) (Omega G H Ctxt B) := by
  simp [leftRootHadamard, rightRootHadamard, rightCommonProfileValue,
    leftCommonProfileValue]

/-- Matrix-level form of exact Hadamard preservation by `Omega`. -/
theorem Omega_leftRootHadamard_coe
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (A B : LeftRootAlgebra G H Ctxt) :
    (Omega G H Ctxt (leftRootHadamard G H Ctxt hAll A B) :
        Matrix Y Y Real) =
      Matrix.hadamard
        (Omega G H Ctxt A : Matrix Y Y Real)
        (Omega G H Ctxt B : Matrix Y Y Real) := by
  rw [Omega_leftRootHadamard, rightRootHadamard_coe]

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
