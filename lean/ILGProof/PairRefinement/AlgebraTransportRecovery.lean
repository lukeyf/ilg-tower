import ILGProof.PairRefinement.BridgeConverse
import ILGProof.PairRefinement.HadamardBasisTransport
import ILGProof.PairRefinement.RelationSizeSandwich

/-!
# Recovering stable transport data from coherent operations

These lemmas turn the operation laws of an arbitrary linear equivalence of
stable coherent algebras into the representative and relation-size data used
by the exact-refinement converse.
-/

set_option autoImplicit false

noncomputable section

namespace ILGProof.PairRefinement
namespace StablePairPartition

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- Equality of transported coherent predicates can be read on the
representatives of corresponding stable colors. -/
theorem predicateRepresentative_iff_of_basisLinearEquiv_map
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (q : X → X → Prop) (r : Y → Y → Prop)
    (hMap : basisLinearEquiv P Q e (P.coherentPredicate q) =
      Q.coherentPredicate r) (rho : C) :
    q (P.representative rho).1 (P.representative rho).2 ↔
      r (Q.representative (e rho)).1
        (Q.representative (e rho)).2 := by
  classical
  have hCoeff := congrArg
    (fun M : Q.coherentAlgebra => Q.relationMatrixBasis.repr M (e rho)) hMap
  simp only [coherentPredicate, map_sum, map_smul,
    basisLinearEquiv_relationMatrixBasis, Module.Basis.repr_self,
    Finsupp.coe_finsetSum, Finsupp.coe_smul, Finset.sum_apply,
    Pi.smul_apply, smul_eq_mul, Finsupp.single_apply] at hCoeff
  simp only [mul_ite, mul_one, mul_zero] at hCoeff
  have hIndicator :
      (@ite Real
          (q (P.representative rho).1 (P.representative rho).2)
          (Classical.propDecidable _) 1 0) =
        (@ite Real
          (r (Q.representative (e rho)).1
            (Q.representative (e rho)).2)
          (Classical.propDecidable _) 1 0) := by
    simpa using hCoeff
  by_cases hq : q (P.representative rho).1 (P.representative rho).2 <;>
    by_cases hr : r (Q.representative (e rho)).1
      (Q.representative (e rho)).2 <;> simp_all

/-- Multiplication, `J`, and the exact relation-basis image recover the
support size of every stable relation through `J * R * J = |R| * J`.
No trace-preservation hypothesis is needed. -/
theorem relationSize_eq_of_map_mul_allOnes
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (E : P.coherentAlgebra ≃ₗ[Real] Q.coherentAlgebra)
    (e : C ≃ D)
    (hBasis : ∀ rho : C,
      E (P.relationMatrixBasis rho) = Q.relationMatrixBasis (e rho))
    (hMul : ∀ A B : P.coherentAlgebra,
      E (P.coherentMultiplication A B) =
        Q.coherentMultiplication (E A) (E B))
    (hAllOnes : E P.coherentAllOnes = Q.coherentAllOnes)
    (rho : C) :
    Q.relationSize (e rho) = P.relationSize rho := by
  classical
  have hsource :
      P.coherentMultiplication
          (P.coherentMultiplication P.coherentAllOnes
            (P.relationMatrixBasis rho)) P.coherentAllOnes =
        (P.relationSize rho : Real) • P.coherentAllOnes := by
    apply Subtype.ext
    change (P.coherentAllOnes : Matrix X X Real) *
        (P.relationMatrixBasis rho : Matrix X X Real) *
          (P.coherentAllOnes : Matrix X X Real) =
      (((P.relationSize rho : Real) • P.coherentAllOnes :
        P.coherentAlgebra) : Matrix X X Real)
    rw [P.coherentAllOnes_coe, P.relationMatrixBasis_apply_coe,
      Submodule.coe_smul_of_tower, P.coherentAllOnes_coe]
    exact P.allOnes_mul_relationMatrixReal_mul_allOnes rho
  have hproduct :
      E (P.coherentMultiplication
          (P.coherentMultiplication P.coherentAllOnes
            (P.relationMatrixBasis rho)) P.coherentAllOnes) =
        Q.coherentMultiplication
          (Q.coherentMultiplication Q.coherentAllOnes
            (Q.relationMatrixBasis (e rho))) Q.coherentAllOnes := by
    simp only [hMul, hAllOnes, hBasis]
  have hmap :
      Q.coherentMultiplication
          (Q.coherentMultiplication Q.coherentAllOnes
            (Q.relationMatrixBasis (e rho))) Q.coherentAllOnes =
        (P.relationSize rho : Real) • Q.coherentAllOnes := by
    calc
      _ = E (P.coherentMultiplication
          (P.coherentMultiplication P.coherentAllOnes
            (P.relationMatrixBasis rho)) P.coherentAllOnes) := hproduct.symm
      _ = E ((P.relationSize rho : Real) • P.coherentAllOnes) :=
        congrArg E hsource
      _ = (P.relationSize rho : Real) • Q.coherentAllOnes := by
        rw [map_smul, hAllOnes]
  have htarget :
      Q.coherentMultiplication
          (Q.coherentMultiplication Q.coherentAllOnes
            (Q.relationMatrixBasis (e rho))) Q.coherentAllOnes =
        (Q.relationSize (e rho) : Real) • Q.coherentAllOnes := by
    apply Subtype.ext
    change (Q.coherentAllOnes : Matrix Y Y Real) *
        (Q.relationMatrixBasis (e rho) : Matrix Y Y Real) *
          (Q.coherentAllOnes : Matrix Y Y Real) =
      (((Q.relationSize (e rho) : Real) • Q.coherentAllOnes :
        Q.coherentAlgebra) : Matrix Y Y Real)
    rw [Q.coherentAllOnes_coe, Q.relationMatrixBasis_apply_coe,
      Submodule.coe_smul_of_tower, Q.coherentAllOnes_coe]
    exact Q.allOnes_mul_relationMatrixReal_mul_allOnes (e rho)
  have hscalars :
      (Q.relationSize (e rho) : Real) • Q.coherentAllOnes =
        (P.relationSize rho : Real) • Q.coherentAllOnes :=
    htarget.symm.trans hmap
  have hentry := congrArg
    (fun M : Q.coherentAlgebra =>
      (M : Matrix Y Y Real)
        (Q.representative (e rho)).1 (Q.representative (e rho)).2)
    hscalars
  have hreal : (Q.relationSize (e rho) : Real) =
      (P.relationSize rho : Real) := by
    simpa only [Submodule.coe_smul_of_tower, Matrix.smul_apply,
      Q.coherentAllOnes_coe, allOnesMatrix, smul_eq_mul, mul_one] using hentry
  exact_mod_cast hreal

end StablePairPartition
end ILGProof.PairRefinement
