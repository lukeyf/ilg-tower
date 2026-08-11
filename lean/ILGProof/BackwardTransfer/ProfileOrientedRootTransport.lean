import ILGProof.BackwardTransfer.ProfileOrientedRootSpace

/-!
# Canonical transport of profile-oriented root algebras

This file formalizes the well-definedness step in the root-algebra transport
lemma.  A finite
basis of the first line algebra is transported through the line-algebra
equivalence and used to make the projector/normal generating family finite.
The synchronized mixed-Gram, transpose, and trace hypotheses give common
coefficient tables for identity, transpose, and multiplication.  Equality
of atom traces then gives equality of Frobenius Gram matrices, so the common
synthesis kernel is quotiented out by `FiniteSynthesisAlgEquiv`.

The resulting algebra equivalence is independent of a presentation of a
root-space matrix and maps every projector and every normal atom (for an
arbitrary line-algebra entry) by the paper's atomwise prescription.  It preserves
multiplication, transpose, Frobenius products, and matrix trace.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix
open ILGProof.Matrix

universe uV uE uV₁ uE₁ uV₂ uE₂ uP uI uL

variable {Vertex₁ : Type uV₁} {Edge₁ : Type uE₁}
variable {Vertex₂ : Type uV₂} {Edge₂ : Type uE₂}
variable {Profile : Type uP} {IncidenceLabel : Type uI}
variable {LineIndex : Type uL}
variable [Fintype Vertex₁] [Fintype Edge₁]
variable [Fintype Vertex₂] [Fintype Edge₂]
variable [Fintype Profile] [Fintype IncidenceLabel] [Fintype LineIndex]
variable [DecidableEq Vertex₁] [DecidableEq Edge₁]
variable [DecidableEq Vertex₂] [DecidableEq Edge₂]
variable [DecidableEq Profile] [DecidableEq IncidenceLabel]
variable [DecidableEq LineIndex]

/-- The hypotheses needed, beyond mixed-Gram transport, for the trace
argument proving that the atomwise prescription is well defined. -/
structure ProfileOrientedRootTransportHypothesis
    (F₁ : ProfileOrientedRootFrame
      Vertex₁ Edge₁ Profile IncidenceLabel)
    (F₂ : ProfileOrientedRootFrame
      Vertex₂ Edge₂ Profile IncidenceLabel)
    (lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra) : Prop
    extends MixedGramTransportHypothesis F₁ F₂ lineEquiv where
  map_line_transpose : ∀ M : F₁.lineAlgebra,
    lineEquiv
        ⟨Matrix.transpose (M : Matrix Edge₁ Edge₁ Real),
          F₁.line_transpose_mem M⟩ =
      ⟨Matrix.transpose
          (lineEquiv M : Matrix Edge₂ Edge₂ Real),
        F₂.line_transpose_mem (lineEquiv M)⟩
  map_line_trace : ∀ M : F₁.lineAlgebra,
    Matrix.trace (lineEquiv M : Matrix Edge₂ Edge₂ Real) =
      Matrix.trace (M : Matrix Edge₁ Edge₁ Real)
  /-- For the diagonal profile projectors used in Appendix A, this is
  exactly equality of the corresponding profile-fiber cardinalities. -/
  projector_trace : ∀ C : Profile,
    Matrix.trace (F₂.projector C) = Matrix.trace (F₁.projector C)

/-- The finite index type for projector atoms and basis-normal atoms. -/
inductive ProfileRootAtomIndex
    (Profile : Type uP) (IncidenceLabel : Type uI)
    (LineIndex : Type uL) where
  | projector : Profile → ProfileRootAtomIndex Profile IncidenceLabel LineIndex
  | normal : Profile → Profile → IncidenceLabel → IncidenceLabel →
      LineIndex → ProfileRootAtomIndex Profile IncidenceLabel LineIndex
deriving DecidableEq

/-- A concrete finite-code equivalence for the two atom constructors. -/
def profileRootAtomIndexEquiv :
    ProfileRootAtomIndex Profile IncidenceLabel LineIndex ≃
      Profile ⊕
        (Profile × Profile × IncidenceLabel × IncidenceLabel × LineIndex) where
  toFun
    | .projector C => Sum.inl C
    | .normal C D S T k => Sum.inr (C, D, S, T, k)
  invFun
    | Sum.inl C => .projector C
    | Sum.inr (C, D, S, T, k) => .normal C D S T k
  left_inv atom := by cases atom <;> rfl
  right_inv code := by rcases code with C | ⟨C, D, S, T, k⟩ <;> rfl

noncomputable instance profileRootAtomIndexFintype :
    Fintype (ProfileRootAtomIndex Profile IncidenceLabel LineIndex) :=
  Fintype.ofEquiv
    (Profile ⊕
      (Profile × Profile × IncidenceLabel × IncidenceLabel × LineIndex))
    profileRootAtomIndexEquiv.symm

namespace ProfileRootAtomIndex

local notation "AtomIndex" =>
  ProfileRootAtomIndex Profile IncidenceLabel LineIndex

/-- Transport a line basis through the prescribed line-algebra
equivalence. -/
def transportedLineBasis
    {F₁ : ProfileOrientedRootFrame
      Vertex₁ Edge₁ Profile IncidenceLabel}
    {F₂ : ProfileOrientedRootFrame
      Vertex₂ Edge₂ Profile IncidenceLabel}
    (lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra)
    (b₁ : Module.Basis LineIndex Real F₁.lineAlgebra) :
    Module.Basis LineIndex Real F₂.lineAlgebra :=
  b₁.map lineEquiv.toLinearEquiv

@[simp]
theorem transportedLineBasis_apply
    {F₁ : ProfileOrientedRootFrame
      Vertex₁ Edge₁ Profile IncidenceLabel}
    {F₂ : ProfileOrientedRootFrame
      Vertex₂ Edge₂ Profile IncidenceLabel}
    (lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra)
    (b₁ : Module.Basis LineIndex Real F₁.lineAlgebra) (k : LineIndex) :
    transportedLineBasis lineEquiv b₁ k = lineEquiv (b₁ k) :=
  rfl

/-- Evaluate the finite atom index against one frame and one line basis. -/
def evalRootAtom
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    [DecidableEq Vertex] [DecidableEq Edge]
    (F : ProfileOrientedRootFrame
      Vertex Edge Profile IncidenceLabel)
    (b : Module.Basis LineIndex Real F.lineAlgebra) :
    AtomIndex → Matrix Vertex Vertex Real
  | .projector C => F.projectorAtom C
  | .normal C D S T k => F.normalAtom C D S T (b k)

/-- Coefficients selecting one projector atom. -/
def projectorCoefficients (C : Profile) : AtomIndex → Real :=
  Pi.single (.projector C) 1

/-- Coefficients expanding a normal atom through the chosen line basis. -/
def normalCoefficients
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    [DecidableEq Vertex] [DecidableEq Edge]
    {F : ProfileOrientedRootFrame Vertex Edge Profile IncidenceLabel}
    (b : Module.Basis LineIndex Real F.lineAlgebra)
    (C D : Profile) (S T : IncidenceLabel) (M : F.lineAlgebra) :
    AtomIndex → Real :=
  ∑ k : LineIndex,
    (b.repr M k) • Pi.single (.normal C D S T k) 1

/-- The identity coefficients are the sum of all profile projectors. -/
def oneCoefficients : AtomIndex → Real :=
  ∑ C : Profile, projectorCoefficients C

@[simp]
theorem finiteSynthesis_projectorCoefficients
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    [DecidableEq Vertex] [DecidableEq Edge]
    (F : ProfileOrientedRootFrame Vertex Edge Profile IncidenceLabel)
    (b : Module.Basis LineIndex Real F.lineAlgebra)
    (C : Profile) :
    finiteSynthesis (evalRootAtom F b) (projectorCoefficients C) =
      F.projectorAtom C := by
  classical
  simp [projectorCoefficients, evalRootAtom]

/-- A normal atom is linear in its line-algebra entry. -/
theorem normalAtom_sum
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    [DecidableEq Vertex] [DecidableEq Edge]
    (F : ProfileOrientedRootFrame Vertex Edge Profile IncidenceLabel)
    (C D : Profile) (S T : IncidenceLabel)
    (a : LineIndex → Real) (M : LineIndex → F.lineAlgebra) :
    F.normalAtom C D S T (∑ k, a k • M k) =
      ∑ k, a k • F.normalAtom C D S T (M k) := by
  classical
  have hcoe :
      (((∑ k, a k • M k) : F.lineAlgebra) :
          Matrix Edge Edge Real) =
        ∑ k, a k • (M k : Matrix Edge Edge Real) := by
    simp
  unfold ProfileOrientedRootFrame.normalAtom
  rw [hcoe, Matrix.mul_sum, Matrix.sum_mul, Matrix.sum_mul]
  simp only [Matrix.mul_smul, Matrix.smul_mul]

theorem finiteSynthesis_normalCoefficients
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    [DecidableEq Vertex] [DecidableEq Edge]
    (F : ProfileOrientedRootFrame Vertex Edge Profile IncidenceLabel)
    (b : Module.Basis LineIndex Real F.lineAlgebra)
    (C D : Profile) (S T : IncidenceLabel) (M : F.lineAlgebra) :
    finiteSynthesis (evalRootAtom F b)
        (normalCoefficients b C D S T M) =
      F.normalAtom C D S T M := by
  classical
  rw [normalCoefficients, map_sum]
  simp only [map_smul, finiteSynthesis_single, evalRootAtom]
  rw [← normalAtom_sum F C D S T]
  rw [b.sum_repr]

theorem finiteSynthesis_oneCoefficients
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    [DecidableEq Vertex] [DecidableEq Edge]
    (F : ProfileOrientedRootFrame Vertex Edge Profile IncidenceLabel)
    (b : Module.Basis LineIndex Real F.lineAlgebra) :
    finiteSynthesis (evalRootAtom F b) oneCoefficients = 1 := by
  classical
  rw [oneCoefficients, map_sum]
  simp only [finiteSynthesis_projectorCoefficients]
  exact F.projector_sum

/-- The same coefficient vector synthesizes the transported normal atom
against the transported basis. -/
theorem finiteSynthesis_normalCoefficients_transport
    {F₁ : ProfileOrientedRootFrame
      Vertex₁ Edge₁ Profile IncidenceLabel}
    {F₂ : ProfileOrientedRootFrame
      Vertex₂ Edge₂ Profile IncidenceLabel}
    (lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra)
    (b₁ : Module.Basis LineIndex Real F₁.lineAlgebra)
    (C D : Profile) (S T : IncidenceLabel) (M : F₁.lineAlgebra) :
    finiteSynthesis
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
        (normalCoefficients b₁ C D S T M) =
      F₂.normalAtom C D S T (lineEquiv M) := by
  classical
  rw [normalCoefficients, map_sum]
  simp only [map_smul, finiteSynthesis_single, evalRootAtom,
    transportedLineBasis_apply]
  rw [← normalAtom_sum F₂ C D S T]
  have hsum :
      (∑ k : LineIndex, (b₁.repr M k) • lineEquiv (b₁ k)) =
        lineEquiv M := by
    calc
      (∑ k : LineIndex, (b₁.repr M k) • lineEquiv (b₁ k)) =
          ∑ k : LineIndex, lineEquiv ((b₁.repr M k) • b₁ k) := by
        apply Finset.sum_congr rfl
        intro k _
        rw [map_smul]
      _ = lineEquiv (∑ k : LineIndex, (b₁.repr M k) • b₁ k) := by
        rw [map_sum]
      _ = lineEquiv M := by rw [b₁.sum_repr]
  rw [hsum]

/-! ## A finite basis generates the full root space -/

theorem span_evalRootAtom_eq_rootSpace
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    [DecidableEq Vertex] [DecidableEq Edge]
    (F : ProfileOrientedRootFrame Vertex Edge Profile IncidenceLabel)
    (b : Module.Basis LineIndex Real F.lineAlgebra) :
    Submodule.span Real (Set.range (evalRootAtom F b)) = F.rootSpace := by
  apply le_antisymm
  · apply Submodule.span_le.mpr
    rintro Z ⟨i, rfl⟩
    cases i with
    | projector C => exact F.projectorAtom_mem_rootSpace C
    | normal C D S T k => exact F.normalAtom_mem_rootSpace C D S T (b k)
  · apply Submodule.span_le.mpr
    intro Z hZ
    rcases hZ with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
    · exact Submodule.subset_span ⟨.projector C, rfl⟩
    · rw [← Fintype.range_linearCombination Real (evalRootAtom F b)]
      exact ⟨normalCoefficients b C D S T M,
        finiteSynthesis_normalCoefficients F b C D S T M⟩

/-! ## Common coefficient tables -/

variable
  {F₁ : ProfileOrientedRootFrame
    Vertex₁ Edge₁ Profile IncidenceLabel}
  {F₂ : ProfileOrientedRootFrame
    Vertex₂ Edge₂ Profile IncidenceLabel}
variable (lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra)
variable (H : ProfileOrientedRootTransportHypothesis F₁ F₂ lineEquiv)
variable (b₁ : Module.Basis LineIndex Real F₁.lineAlgebra)

/-- Common transpose coefficients, computed in the first line basis. -/
def transposeCoefficientsTable
    (_lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra)
    (_H : ProfileOrientedRootTransportHypothesis F₁ F₂ _lineEquiv)
    (b : Module.Basis LineIndex Real F₁.lineAlgebra) :
    AtomIndex → AtomIndex → Real
  | .projector C => projectorCoefficients C
  | .normal C D S T k =>
      normalCoefficients b D C T S
        ⟨Matrix.transpose (b k : Matrix Edge₁ Edge₁ Real),
          F₁.line_transpose_mem (b k)⟩

/-- Common multiplication coefficients, computed in the first line
algebra.  The normal--normal branch is exactly the normal-atom product
formula. -/
def productCoefficientsTable
    (_lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra)
    (hTransport :
      ProfileOrientedRootTransportHypothesis F₁ F₂ _lineEquiv)
    (b : Module.Basis LineIndex Real F₁.lineAlgebra) :
    AtomIndex → AtomIndex → AtomIndex → Real
  | .projector C, .projector D =>
      if C = D then projectorCoefficients C else 0
  | .projector A, .normal C D S T k =>
      if A = C then normalCoefficients b C D S T (b k) else 0
  | .normal C D S T k, .projector A =>
      if D = A then normalCoefficients b C D S T (b k) else 0
  | .normal C D S T k, .normal A K U V l =>
      if D = A then
        normalCoefficients b C K S V
          (b k * F₁.mixedGramElement hTransport.leftClosure T U D * b l)
      else 0

theorem synthesis_transposeTable_left (i : AtomIndex) :
    finiteSynthesis (evalRootAtom F₁ b₁)
        (transposeCoefficientsTable lineEquiv H b₁ i) =
      Matrix.transpose (evalRootAtom F₁ b₁ i) := by
  cases i with
  | projector C =>
      rw [transposeCoefficientsTable,
        finiteSynthesis_projectorCoefficients]
      exact (F₁.transpose_projectorAtom C).symm
  | normal C D S T k =>
      simp only [evalRootAtom]
      rw [transposeCoefficientsTable,
        finiteSynthesis_normalCoefficients,
        F₁.transpose_normalAtom]

theorem synthesis_transposeTable_right (i : AtomIndex) :
    finiteSynthesis
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
        (transposeCoefficientsTable lineEquiv H b₁ i) =
      Matrix.transpose
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) i) := by
  cases i with
  | projector C =>
      rw [transposeCoefficientsTable]
      exact (finiteSynthesis_projectorCoefficients F₂
        (transportedLineBasis lineEquiv b₁) C).trans
        (F₂.transpose_projectorAtom C).symm
  | normal C D S T k =>
      rw [transposeCoefficientsTable,
        finiteSynthesis_normalCoefficients_transport]
      rw [H.map_line_transpose]
      exact (F₂.transpose_normalAtom C D S T
        (transportedLineBasis lineEquiv b₁ k)).symm

theorem synthesis_productTable_left (i j : AtomIndex) :
    finiteSynthesis (evalRootAtom F₁ b₁)
        (productCoefficientsTable lineEquiv H b₁ i j) =
      evalRootAtom F₁ b₁ i * evalRootAtom F₁ b₁ j := by
  cases i with
  | projector A =>
      cases j with
      | projector D =>
          simp only [productCoefficientsTable, evalRootAtom,
            ProfileOrientedRootFrame.projectorAtom]
          rw [F₁.projector_mul]
          split_ifs
          · exact finiteSynthesis_projectorCoefficients F₁ b₁ A
          · simp
      | normal C D S T k =>
          simp only [productCoefficientsTable, evalRootAtom]
          rw [F₁.projectorAtom_mul_normalAtom]
          split_ifs
          · exact finiteSynthesis_normalCoefficients F₁ b₁ C D S T (b₁ k)
          · simp
  | normal C D S T k =>
      cases j with
      | projector A =>
          simp only [productCoefficientsTable, evalRootAtom]
          rw [F₁.normalAtom_mul_projectorAtom]
          split_ifs
          · exact finiteSynthesis_normalCoefficients F₁ b₁ C D S T (b₁ k)
          · simp
      | normal A K U V l =>
          simp only [productCoefficientsTable, evalRootAtom]
          split_ifs with hDA
          · subst A
            rw [finiteSynthesis_normalCoefficients,
              F₁.normalAtom_mul_normalAtom H.leftClosure]
          · simp only [map_zero]
            exact (F₁.normalAtom_mul_normalAtom_of_ne hDA S T U V
              (b₁ k) (b₁ l)).symm

theorem synthesis_productTable_right (i j : AtomIndex) :
    finiteSynthesis
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
        (productCoefficientsTable lineEquiv H b₁ i j) =
      evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) i *
        evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) j := by
  cases i with
  | projector A =>
      cases j with
      | projector D =>
          simp only [productCoefficientsTable, evalRootAtom,
            ProfileOrientedRootFrame.projectorAtom]
          rw [F₂.projector_mul]
          split_ifs
          · exact finiteSynthesis_projectorCoefficients F₂
              (transportedLineBasis lineEquiv b₁) A
          · simp
      | normal C D S T k =>
          simp only [productCoefficientsTable, evalRootAtom]
          rw [F₂.projectorAtom_mul_normalAtom]
          split_ifs
          · exact finiteSynthesis_normalCoefficients_transport
              lineEquiv b₁ C D S T (b₁ k)
          · simp
  | normal C D S T k =>
      cases j with
      | projector A =>
          simp only [productCoefficientsTable, evalRootAtom]
          rw [F₂.normalAtom_mul_projectorAtom]
          split_ifs
          · exact finiteSynthesis_normalCoefficients_transport
              lineEquiv b₁ C D S T (b₁ k)
          · simp
      | normal A K U V l =>
          simp only [productCoefficientsTable, evalRootAtom]
          split_ifs with hDA
          · subst A
            rw [finiteSynthesis_normalCoefficients_transport,
              F₂.normalAtom_mul_normalAtom H.rightClosure]
            apply congrArg (F₂.normalAtom C K S V)
            rw [map_mul, map_mul, H.map_mixedGram]
            rfl
          · simp only [map_zero]
            exact (F₂.normalAtom_mul_normalAtom_of_ne hDA S T U V
              (transportedLineBasis lineEquiv b₁ k)
              (transportedLineBasis lineEquiv b₁ l)).symm

/-- Both atom families realize the same algebra coefficient tables. -/
theorem algebraLawsLeft : FiniteSynthesisAlgebraLaws
    (evalRootAtom F₁ b₁) oneCoefficients
    (transposeCoefficientsTable lineEquiv H b₁)
    (productCoefficientsTable lineEquiv H b₁) where
  synthesis_one := finiteSynthesis_oneCoefficients F₁ b₁
  synthesis_transpose := synthesis_transposeTable_left lineEquiv H b₁
  synthesis_product := synthesis_productTable_left lineEquiv H b₁

theorem algebraLawsRight : FiniteSynthesisAlgebraLaws
    (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
    oneCoefficients
    (transposeCoefficientsTable lineEquiv H b₁)
    (productCoefficientsTable lineEquiv H b₁) where
  synthesis_one := finiteSynthesis_oneCoefficients F₂
    (transportedLineBasis lineEquiv b₁)
  synthesis_transpose := synthesis_transposeTable_right lineEquiv H b₁
  synthesis_product := synthesis_productTable_right lineEquiv H b₁

/-! ## Atom traces and the common synthesis kernel -/

/-- Trace of a normal atom reduced to one line-side mixed Gram. -/
theorem trace_normalAtom
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    [DecidableEq Vertex] [DecidableEq Edge]
    (F : ProfileOrientedRootFrame Vertex Edge Profile IncidenceLabel)
    (hMixed : F.MixedGramClosureHypothesis)
    (C D : Profile) (S T : IncidenceLabel) (M : F.lineAlgebra) :
    Matrix.trace (F.normalAtom C D S T M) =
      if D = C then
        Matrix.trace
          ((M * F.mixedGramElement hMixed T S C : F.lineAlgebra) :
            Matrix Edge Edge Real)
      else 0 := by
  by_cases hDC : D = C
  · subst D
    rw [if_pos rfl]
    have hprojector : F.projector C * F.projector C = F.projector C := by
      simpa only [if_pos] using F.projector_mul C C
    simp only [ProfileOrientedRootFrame.normalAtom,
      ProfileOrientedRootFrame.mixedGramElement_coe, Subalgebra.coe_mul]
    rw [show
      F.projector C * F.incidence S * (M : Matrix Edge Edge Real) *
          Matrix.transpose (F.incidence T) * F.projector C =
        (F.projector C * F.incidence S) *
          ((M : Matrix Edge Edge Real) *
            Matrix.transpose (F.incidence T) * F.projector C) by
          simp only [Matrix.mul_assoc]]
    rw [Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
    have hcollapse (X : Matrix Vertex Edge Real) :
        F.projector C * (F.projector C * X) = F.projector C * X := by
      rw [← Matrix.mul_assoc, hprojector]
    rw [hcollapse]
  · rw [if_neg hDC]
    have hprojector : F.projector D * F.projector C = 0 := by
      simpa only [if_neg hDC] using F.projector_mul D C
    simp only [ProfileOrientedRootFrame.normalAtom]
    rw [show
      F.projector C * F.incidence S * (M : Matrix Edge Edge Real) *
          Matrix.transpose (F.incidence T) * F.projector D =
        (F.projector C * F.incidence S) *
          ((M : Matrix Edge Edge Real) *
            Matrix.transpose (F.incidence T) * F.projector D) by
          simp only [Matrix.mul_assoc]]
    rw [Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
    have hcollapse (X : Matrix Vertex Edge Real) :
        F.projector D * (F.projector C * X) = 0 := by
      rw [← Matrix.mul_assoc, hprojector, Matrix.zero_mul]
    rw [hcollapse]
    simp

include H in
theorem trace_evalRootAtom_transport (i : AtomIndex) :
    Matrix.trace
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) i) =
      Matrix.trace (evalRootAtom F₁ b₁ i) := by
  cases i with
  | projector C => exact H.projector_trace C
  | normal C D S T k =>
      simp only [evalRootAtom]
      rw [trace_normalAtom F₁ H.leftClosure,
        trace_normalAtom F₂ H.rightClosure]
      by_cases hDC : D = C
      · simp only [if_pos hDC, transportedLineBasis_apply]
        have hmap :
            lineEquiv (b₁ k *
                F₁.mixedGramElement H.leftClosure T S C) =
              lineEquiv (b₁ k) *
                F₂.mixedGramElement H.rightClosure T S C := by
          rw [map_mul, H.map_mixedGram]
        rw [← hmap]
        exact H.map_line_trace
          (b₁ k * F₁.mixedGramElement H.leftClosure T S C)
      · simp only [if_neg hDC]

include H in
private theorem finiteSynthesis_trace_transport (a : AtomIndex → Real) :
    Matrix.trace (finiteSynthesis
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) a) =
      Matrix.trace (finiteSynthesis (evalRootAtom F₁ b₁) a) := by
  classical
  simp only [finiteSynthesis_apply, Matrix.trace_sum, Matrix.trace_smul]
  apply Finset.sum_congr rfl
  intro i _
  rw [trace_evalRootAtom_transport lineEquiv H b₁ i]

include H in
theorem frobenius_evalRootAtom_transport (i j : AtomIndex) :
    frobeniusProduct
        (evalRootAtom F₁ b₁ i) (evalRootAtom F₁ b₁ j) =
      frobeniusProduct
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) i)
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) j) := by
  classical
  let a := transposeCoefficientsTable lineEquiv H b₁ i
  let eⱼ : AtomIndex → Real := Pi.single j 1
  let c := productCoefficients
    (productCoefficientsTable lineEquiv H b₁) a eⱼ
  have hleft : finiteSynthesis (evalRootAtom F₁ b₁) c =
      Matrix.transpose (evalRootAtom F₁ b₁ i) *
        evalRootAtom F₁ b₁ j := by
    calc
      finiteSynthesis (evalRootAtom F₁ b₁) c =
          finiteSynthesis (evalRootAtom F₁ b₁) a *
            finiteSynthesis (evalRootAtom F₁ b₁) eⱼ :=
        (algebraLawsLeft lineEquiv H b₁).synthesis_productCoefficients a eⱼ
      _ = _ := by
        have ha : finiteSynthesis (evalRootAtom F₁ b₁) a =
            Matrix.transpose (evalRootAtom F₁ b₁ i) :=
          synthesis_transposeTable_left lineEquiv H b₁ i
        have he : finiteSynthesis (evalRootAtom F₁ b₁) eⱼ =
            evalRootAtom F₁ b₁ j := by
          simp [eⱼ]
        rw [ha, he]
  have hright : finiteSynthesis
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) c =
      Matrix.transpose
          (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) i) *
        evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) j := by
    calc
      finiteSynthesis
          (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) c =
          finiteSynthesis
              (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) a *
            finiteSynthesis
              (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) eⱼ :=
        (algebraLawsRight lineEquiv H b₁).synthesis_productCoefficients a eⱼ
      _ = _ := by
        have ha : finiteSynthesis
              (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) a =
            Matrix.transpose
              (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) i) :=
          synthesis_transposeTable_right lineEquiv H b₁ i
        have he : finiteSynthesis
              (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) eⱼ =
            evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) j := by
          simp [eⱼ]
        rw [ha, he]
  unfold frobeniusProduct
  rw [← hleft, ← hright]
  exact (finiteSynthesis_trace_transport lineEquiv H b₁ c).symm

/-! ## The canonical algebra equivalence -/

abbrev finiteRootAlgebraLeft := finiteSynthesisSubalgebra
  (evalRootAtom F₁ b₁) oneCoefficients
  (transposeCoefficientsTable lineEquiv H b₁)
  (productCoefficientsTable lineEquiv H b₁)
  (algebraLawsLeft lineEquiv H b₁)

abbrev finiteRootAlgebraRight := finiteSynthesisSubalgebra
  (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) oneCoefficients
  (transposeCoefficientsTable lineEquiv H b₁)
  (productCoefficientsTable lineEquiv H b₁)
  (algebraLawsRight lineEquiv H b₁)

theorem finiteRootAlgebraLeft_eq_rootAlgebra :
    finiteRootAlgebraLeft lineEquiv H b₁ =
      F₁.rootAlgebra H.leftClosure := by
  apply Subalgebra.toSubmodule_injective
  rw [finiteSynthesisSubalgebra_toSubmodule_eq_span]
  change Submodule.span Real (Set.range (evalRootAtom F₁ b₁)) =
    F₁.rootSpace
  exact span_evalRootAtom_eq_rootSpace F₁ b₁

theorem finiteRootAlgebraRight_eq_rootAlgebra :
    finiteRootAlgebraRight lineEquiv H b₁ =
      F₂.rootAlgebra H.rightClosure := by
  apply Subalgebra.toSubmodule_injective
  rw [finiteSynthesisSubalgebra_toSubmodule_eq_span]
  change Submodule.span Real
      (Set.range (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))) =
    F₂.rootSpace
  exact span_evalRootAtom_eq_rootSpace F₂
    (transportedLineBasis lineEquiv b₁)

/-- The common-kernel algebra equivalence before identifying the two
finite synthesis ranges with the full root algebras. -/
abbrev finiteRootAlgebraEquiv :
    finiteRootAlgebraLeft lineEquiv H b₁ ≃ₐ[Real]
      finiteRootAlgebraRight lineEquiv H b₁ :=
  finiteSynthesisAlgEquiv
    (evalRootAtom F₁ b₁)
    (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
    oneCoefficients
    (transposeCoefficientsTable lineEquiv H b₁)
    (productCoefficientsTable lineEquiv H b₁)
    (algebraLawsLeft lineEquiv H b₁)
    (algebraLawsRight lineEquiv H b₁)
    (frobenius_evalRootAtom_transport lineEquiv H b₁)

/-- Reinterpret a full left root-algebra element in the equal finite
synthesis subalgebra. -/
abbrev toFiniteRootAlgebraLeft :
    F₁.rootAlgebra H.leftClosure ≃ₐ[Real]
      finiteRootAlgebraLeft lineEquiv H b₁ :=
  Subalgebra.equivOfEq _ _
    (finiteRootAlgebraLeft_eq_rootAlgebra lineEquiv H b₁).symm

/-- Reinterpret a finite synthesized right element in the equal full root
algebra. -/
abbrev fromFiniteRootAlgebraRight :
    finiteRootAlgebraRight lineEquiv H b₁ ≃ₐ[Real]
      F₂.rootAlgebra H.rightClosure :=
  Subalgebra.equivOfEq _ _
    (finiteRootAlgebraRight_eq_rootAlgebra lineEquiv H b₁)

private theorem finiteSynthesis_mem_rootAlgebra_left
    (a : AtomIndex → Real) :
    finiteSynthesis (evalRootAtom F₁ b₁) a ∈
      F₁.rootAlgebra H.leftClosure := by
  rw [← finiteRootAlgebraLeft_eq_rootAlgebra lineEquiv H b₁]
  exact ⟨a, rfl⟩

private theorem finiteSynthesis_mem_rootAlgebra_right
    (a : AtomIndex → Real) :
    finiteSynthesis
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) a ∈
      F₂.rootAlgebra H.rightClosure := by
  rw [← finiteRootAlgebraRight_eq_rootAlgebra lineEquiv H b₁]
  exact ⟨a, rfl⟩

/-- The canonical, presentation-independent root algebra transport
the recovered root-algebra equivalence `Ω`. -/
def rootAlgebraEquiv :
    F₁.rootAlgebra H.leftClosure ≃ₐ[Real]
      F₂.rootAlgebra H.rightClosure :=
  (toFiniteRootAlgebraLeft lineEquiv H b₁).trans
    ((finiteRootAlgebraEquiv lineEquiv H b₁).trans
      (fromFiniteRootAlgebraRight lineEquiv H b₁))

/-- The defining property of `Ω`: the same finite coefficient vector is
synthesized on the transported atom family.  This is presentation
independent because the common Frobenius Gram matrix proves that the two
synthesis maps have exactly the same kernel. -/
theorem rootAlgebraEquiv_finiteSynthesis (a : AtomIndex → Real) :
    rootAlgebraEquiv lineEquiv H b₁
        ⟨finiteSynthesis (evalRootAtom F₁ b₁) a,
          finiteSynthesis_mem_rootAlgebra_left lineEquiv H b₁ a⟩ =
      ⟨finiteSynthesis
          (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) a,
        finiteSynthesis_mem_rootAlgebra_right lineEquiv H b₁ a⟩ := by
  let source : F₁.rootAlgebra H.leftClosure :=
    ⟨finiteSynthesis (evalRootAtom F₁ b₁) a,
      finiteSynthesis_mem_rootAlgebra_left lineEquiv H b₁ a⟩
  let target : F₂.rootAlgebra H.rightClosure :=
    ⟨finiteSynthesis
        (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁)) a,
      finiteSynthesis_mem_rootAlgebra_right lineEquiv H b₁ a⟩
  have hsource :
      toFiniteRootAlgebraLeft lineEquiv H b₁ source =
        synthesizedAlgebraElement
          (evalRootAtom F₁ b₁) oneCoefficients
          (transposeCoefficientsTable lineEquiv H b₁)
          (productCoefficientsTable lineEquiv H b₁)
          (algebraLawsLeft lineEquiv H b₁) a := by
    apply Subtype.ext
    rfl
  have htarget :
      fromFiniteRootAlgebraRight lineEquiv H b₁
          (synthesizedAlgebraElement
            (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
            oneCoefficients
            (transposeCoefficientsTable lineEquiv H b₁)
            (productCoefficientsTable lineEquiv H b₁)
            (algebraLawsRight lineEquiv H b₁) a) =
        target := by
    apply Subtype.ext
    rfl
  change fromFiniteRootAlgebraRight lineEquiv H b₁
      (finiteRootAlgebraEquiv lineEquiv H b₁
        (toFiniteRootAlgebraLeft lineEquiv H b₁ source)) = target
  rw [hsource, ← htarget]
  exact congrArg (fromFiniteRootAlgebraRight lineEquiv H b₁)
    (finiteSynthesisAlgEquiv_synthesizedAlgebraElement
      (evalRootAtom F₁ b₁)
      (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
      oneCoefficients
      (transposeCoefficientsTable lineEquiv H b₁)
      (productCoefficientsTable lineEquiv H b₁)
      (algebraLawsLeft lineEquiv H b₁)
      (algebraLawsRight lineEquiv H b₁)
      (frobenius_evalRootAtom_transport lineEquiv H b₁) a)

theorem rootAlgebraEquiv_map_one :
    rootAlgebraEquiv lineEquiv H b₁ 1 = 1 :=
  map_one (rootAlgebraEquiv lineEquiv H b₁)

theorem rootAlgebraEquiv_map_mul
    (A B : F₁.rootAlgebra H.leftClosure) :
    rootAlgebraEquiv lineEquiv H b₁ (A * B) =
      rootAlgebraEquiv lineEquiv H b₁ A *
        rootAlgebraEquiv lineEquiv H b₁ B :=
  map_mul (rootAlgebraEquiv lineEquiv H b₁) A B

/-- The exact atomwise transport prescription on the finite generating
family. -/
theorem rootAlgebraEquiv_atom
    (i : AtomIndex)
    (hmem₁ : evalRootAtom F₁ b₁ i ∈ F₁.rootAlgebra H.leftClosure)
    (hmem₂ : evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) i ∈
      F₂.rootAlgebra H.rightClosure) :
    rootAlgebraEquiv lineEquiv H b₁ ⟨evalRootAtom F₁ b₁ i, hmem₁⟩ =
      ⟨evalRootAtom F₂ (transportedLineBasis lineEquiv b₁) i,
        hmem₂⟩ := by
  classical
  simpa only [finiteSynthesis_single] using
    rootAlgebraEquiv_finiteSynthesis lineEquiv H b₁ (Pi.single i 1)

/-- `Ω` maps every profile projector to its matching profile projector. -/
theorem rootAlgebraEquiv_projectorAtom (C : Profile) :
    rootAlgebraEquiv lineEquiv H b₁
        ⟨F₁.projectorAtom C, F₁.projectorAtom_mem_rootSpace C⟩ =
      ⟨F₂.projectorAtom C, F₂.projectorAtom_mem_rootSpace C⟩ := by
  simpa only [evalRootAtom] using
    rootAlgebraEquiv_atom lineEquiv H b₁ (.projector C)
      (F₁.projectorAtom_mem_rootSpace C)
      (F₂.projectorAtom_mem_rootSpace C)

/-- The full normal-atom transport clause, for an arbitrary line-algebra
element rather than only a member of the chosen finite basis. -/
theorem rootAlgebraEquiv_normalAtom
    (C D : Profile) (S T : IncidenceLabel) (M : F₁.lineAlgebra) :
    rootAlgebraEquiv lineEquiv H b₁
        ⟨F₁.normalAtom C D S T M,
          F₁.normalAtom_mem_rootSpace C D S T M⟩ =
      ⟨F₂.normalAtom C D S T (lineEquiv M),
        F₂.normalAtom_mem_rootSpace C D S T (lineEquiv M)⟩ := by
  simpa only [finiteSynthesis_normalCoefficients,
      finiteSynthesis_normalCoefficients_transport] using
    rootAlgebraEquiv_finiteSynthesis lineEquiv H b₁
      (normalCoefficients b₁ C D S T M)

theorem rootAlgebraEquiv_map_transpose
    (A : F₁.rootAlgebra H.leftClosure) :
    rootAlgebraEquiv lineEquiv H b₁
        ⟨Matrix.transpose (A : Matrix Vertex₁ Vertex₁ Real),
          F₁.transpose_mem_rootAlgebra H.leftClosure A.property⟩ =
      ⟨Matrix.transpose
          (rootAlgebraEquiv lineEquiv H b₁ A :
            Matrix Vertex₂ Vertex₂ Real),
        F₂.transpose_mem_rootAlgebra H.rightClosure
          (rootAlgebraEquiv lineEquiv H b₁ A).property⟩ := by
  let A₀ : finiteRootAlgebraLeft lineEquiv H b₁ :=
    toFiniteRootAlgebraLeft lineEquiv H b₁ A
  have hsource :
      toFiniteRootAlgebraLeft lineEquiv H b₁
          ⟨Matrix.transpose (A : Matrix Vertex₁ Vertex₁ Real),
            F₁.transpose_mem_rootAlgebra H.leftClosure A.property⟩ =
        transposeAlgebraElement
          (evalRootAtom F₁ b₁) oneCoefficients
          (transposeCoefficientsTable lineEquiv H b₁)
          (productCoefficientsTable lineEquiv H b₁)
          (algebraLawsLeft lineEquiv H b₁) A₀ := by
    apply Subtype.ext
    rfl
  apply Subtype.ext
  change
    ((finiteRootAlgebraEquiv lineEquiv H b₁
        (toFiniteRootAlgebraLeft lineEquiv H b₁
          ⟨Matrix.transpose (A : Matrix Vertex₁ Vertex₁ Real),
            F₁.transpose_mem_rootAlgebra H.leftClosure A.property⟩) :
        finiteRootAlgebraRight lineEquiv H b₁) :
      Matrix Vertex₂ Vertex₂ Real) =
      Matrix.transpose
        ((finiteRootAlgebraEquiv lineEquiv H b₁ A₀ :
          finiteRootAlgebraRight lineEquiv H b₁) :
          Matrix Vertex₂ Vertex₂ Real)
  rw [hsource]
  exact congrArg Subtype.val
    (finiteSynthesisAlgEquiv_transposeAlgebraElement
      (evalRootAtom F₁ b₁)
      (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
      oneCoefficients
      (transposeCoefficientsTable lineEquiv H b₁)
      (productCoefficientsTable lineEquiv H b₁)
      (algebraLawsLeft lineEquiv H b₁)
      (algebraLawsRight lineEquiv H b₁)
      (frobenius_evalRootAtom_transport lineEquiv H b₁) A₀)

theorem rootAlgebraEquiv_frobeniusProduct
    (A B : F₁.rootAlgebra H.leftClosure) :
    frobeniusProduct
        (rootAlgebraEquiv lineEquiv H b₁ A :
          Matrix Vertex₂ Vertex₂ Real)
        (rootAlgebraEquiv lineEquiv H b₁ B :
          Matrix Vertex₂ Vertex₂ Real) =
      frobeniusProduct
        (A : Matrix Vertex₁ Vertex₁ Real)
        (B : Matrix Vertex₁ Vertex₁ Real) := by
  let A₀ : finiteRootAlgebraLeft lineEquiv H b₁ :=
    toFiniteRootAlgebraLeft lineEquiv H b₁ A
  let B₀ : finiteRootAlgebraLeft lineEquiv H b₁ :=
    toFiniteRootAlgebraLeft lineEquiv H b₁ B
  change frobeniusProduct
      ((finiteRootAlgebraEquiv lineEquiv H b₁ A₀ :
        finiteRootAlgebraRight lineEquiv H b₁) :
        Matrix Vertex₂ Vertex₂ Real)
      ((finiteRootAlgebraEquiv lineEquiv H b₁ B₀ :
        finiteRootAlgebraRight lineEquiv H b₁) :
        Matrix Vertex₂ Vertex₂ Real) =
    frobeniusProduct
      (A₀ : Matrix Vertex₁ Vertex₁ Real)
      (B₀ : Matrix Vertex₁ Vertex₁ Real)
  exact finiteSynthesisAlgEquiv_frobeniusProduct
      (evalRootAtom F₁ b₁)
      (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
      oneCoefficients
      (transposeCoefficientsTable lineEquiv H b₁)
      (productCoefficientsTable lineEquiv H b₁)
      (algebraLawsLeft lineEquiv H b₁)
      (algebraLawsRight lineEquiv H b₁)
      (frobenius_evalRootAtom_transport lineEquiv H b₁) A₀ B₀

theorem rootAlgebraEquiv_trace
    (A : F₁.rootAlgebra H.leftClosure) :
    Matrix.trace
        (rootAlgebraEquiv lineEquiv H b₁ A :
          Matrix Vertex₂ Vertex₂ Real) =
      Matrix.trace (A : Matrix Vertex₁ Vertex₁ Real) := by
  let A₀ : finiteRootAlgebraLeft lineEquiv H b₁ :=
    toFiniteRootAlgebraLeft lineEquiv H b₁ A
  change Matrix.trace
      ((finiteRootAlgebraEquiv lineEquiv H b₁ A₀ :
        finiteRootAlgebraRight lineEquiv H b₁) :
        Matrix Vertex₂ Vertex₂ Real) =
    Matrix.trace (A₀ : Matrix Vertex₁ Vertex₁ Real)
  exact finiteSynthesisAlgEquiv_trace
      (evalRootAtom F₁ b₁)
      (evalRootAtom F₂ (transportedLineBasis lineEquiv b₁))
      oneCoefficients
      (transposeCoefficientsTable lineEquiv H b₁)
      (productCoefficientsTable lineEquiv H b₁)
      (algebraLawsLeft lineEquiv H b₁)
      (algebraLawsRight lineEquiv H b₁)
      (frobenius_evalRootAtom_transport lineEquiv H b₁) A₀

end ProfileRootAtomIndex

end ILGProof.BackwardTransfer
