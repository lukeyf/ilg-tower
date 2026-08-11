import ILGProof.BackwardTransfer.RecoveredConcreteRootTransport

/-!
# Transport of root-to-line compressions

This file supplies the root-to-line compression compatibility clause of the
root-algebra transport lemma.
For a profile-oriented root frame, compression between two incidence matrices
is a linear map from the recovered root algebra back to the line algebra.
When two frames satisfy the root-transport hypotheses, this compression
commutes with both the line-algebra equivalence and the recovered root-algebra
equivalence.  The final theorem specializes the generic statement to the
concrete `lineEquiv` and `Omega` used in the backward-transfer proof.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped Matrix

universe uV₁ uE₁ uV₂ uE₂ uP uI uL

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

namespace ProfileOrientedRootFrame

/-- Compression between two incidence matrices, bundled as a linear map from
the recovered root algebra to the line algebra. -/
def compressionLinearMap
    (F : ProfileOrientedRootFrame
      Vertex₁ Edge₁ Profile IncidenceLabel)
    (hMixed : F.MixedGramClosureHypothesis)
    (U V : IncidenceLabel) :
    F.rootAlgebra hMixed →ₗ[Real] F.lineAlgebra where
  toFun Z :=
    ⟨Matrix.transpose (F.incidence U) *
        (Z : Matrix Vertex₁ Vertex₁ Real) * F.incidence V,
      F.compress_rootAlgebra_mem_lineAlgebra hMixed U V Z.property⟩
  map_add' A B := by
    apply Subtype.ext
    simp only [Subalgebra.coe_add, Matrix.mul_add, Matrix.add_mul]
  map_smul' r A := by
    apply Subtype.ext
    simp only [SetLike.val_smul, Matrix.mul_smul, Matrix.smul_mul,
      RingHom.id_apply]

@[simp]
theorem compressionLinearMap_coe
    (F : ProfileOrientedRootFrame
      Vertex₁ Edge₁ Profile IncidenceLabel)
    (hMixed : F.MixedGramClosureHypothesis)
    (U V : IncidenceLabel) (Z : F.rootAlgebra hMixed) :
    (F.compressionLinearMap hMixed U V Z : Matrix Edge₁ Edge₁ Real) =
      Matrix.transpose (F.incidence U) *
        (Z : Matrix Vertex₁ Vertex₁ Real) * F.incidence V :=
  rfl

end ProfileOrientedRootFrame

namespace ProfileRootAtomIndex

variable
    {F₁ : ProfileOrientedRootFrame
      Vertex₁ Edge₁ Profile IncidenceLabel}
    {F₂ : ProfileOrientedRootFrame
      Vertex₂ Edge₂ Profile IncidenceLabel}
    (lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra)
    (H : ProfileOrientedRootTransportHypothesis F₁ F₂ lineEquiv)
    (b₁ : Module.Basis LineIndex Real F₁.lineAlgebra)

/-- Root-to-line compression commutes with the synchronized line- and
root-algebra equivalences. -/
theorem compressionLinearMap_transport (U V : IncidenceLabel) :
    lineEquiv.toLinearMap.comp
        (F₁.compressionLinearMap H.leftClosure U V) =
      (F₂.compressionLinearMap H.rightClosure U V).comp
        (rootAlgebraEquiv lineEquiv H b₁).toLinearMap := by
  apply LinearMap.ext
  intro Z
  refine Submodule.span_induction
    (p := fun A hA =>
      (lineEquiv.toLinearMap.comp
          (F₁.compressionLinearMap H.leftClosure U V))
          ⟨A, hA⟩ =
        ((F₂.compressionLinearMap H.rightClosure U V).comp
          (rootAlgebraEquiv lineEquiv H b₁).toLinearMap)
          ⟨A, hA⟩)
    ?_ ?_ ?_ ?_ Z.property
  · intro A hA
    rcases hA with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
    · have hmem : F₁.projectorAtom C ∈
          F₁.rootAlgebra H.leftClosure := by
        change F₁.projectorAtom C ∈ F₁.rootSpace
        exact F₁.projectorAtom_mem_rootSpace C
      have hinput :
          (⟨F₁.projectorAtom C, hmem⟩ :
            F₁.rootAlgebra H.leftClosure) =
          ⟨F₁.projectorAtom C,
            F₁.projectorAtom_mem_rootSpace C⟩ := by
        apply Subtype.ext
        rfl
      simp only [LinearMap.comp_apply, AlgEquiv.toLinearMap_apply]
      rw [hinput, rootAlgebraEquiv_projectorAtom]
      simpa [ProfileOrientedRootFrame.compressionLinearMap,
        ProfileOrientedRootFrame.mixedGramElement,
        ProfileOrientedRootFrame.projectorAtom] using
        H.map_mixedGram U V C
    · have hmem : F₁.normalAtom C D S T M ∈
          F₁.rootAlgebra H.leftClosure := by
        change F₁.normalAtom C D S T M ∈ F₁.rootSpace
        exact F₁.normalAtom_mem_rootSpace C D S T M
      have hinput :
          (⟨F₁.normalAtom C D S T M, hmem⟩ :
            F₁.rootAlgebra H.leftClosure) =
          ⟨F₁.normalAtom C D S T M,
            F₁.normalAtom_mem_rootSpace C D S T M⟩ := by
        apply Subtype.ext
        rfl
      simp only [LinearMap.comp_apply, AlgEquiv.toLinearMap_apply]
      rw [hinput]
      have hrightMem : F₂.normalAtom C D S T (lineEquiv M) ∈
          F₂.rootAlgebra H.rightClosure := by
        change F₂.normalAtom C D S T (lineEquiv M) ∈ F₂.rootSpace
        exact F₂.normalAtom_mem_rootSpace C D S T (lineEquiv M)
      let rightNormal : F₂.rootAlgebra H.rightClosure :=
        ⟨F₂.normalAtom C D S T (lineEquiv M), hrightMem⟩
      have htransport :
          rootAlgebraEquiv lineEquiv H b₁
              (⟨F₁.normalAtom C D S T M, hmem⟩ :
                F₁.rootAlgebra H.leftClosure) = rightNormal := by
        simpa [rightNormal] using
          rootAlgebraEquiv_normalAtom lineEquiv H b₁ C D S T M
      rw [htransport]
      have hleftCompress :
          F₁.compressionLinearMap H.leftClosure U V
              (⟨F₁.normalAtom C D S T M, hmem⟩ :
                F₁.rootAlgebra H.leftClosure) =
            F₁.mixedGramElement H.leftClosure U S C * M *
              F₁.mixedGramElement H.leftClosure T V D := by
        apply Subtype.ext
        exact F₁.compress_normalAtom_identity U V S T C D M
      have hrightCompress :
          F₂.compressionLinearMap H.rightClosure U V rightNormal =
            F₂.mixedGramElement H.rightClosure U S C * lineEquiv M *
              F₂.mixedGramElement H.rightClosure T V D := by
        apply Subtype.ext
        exact F₂.compress_normalAtom_identity U V S T C D (lineEquiv M)
      rw [hleftCompress, hrightCompress, map_mul, map_mul,
        H.map_mixedGram U S C, H.map_mixedGram T V D]
  · have hzero :
        (⟨0, Submodule.zero_mem F₁.rootSpace⟩ :
          F₁.rootAlgebra H.leftClosure) = 0 := by
        apply Subtype.ext
        rfl
    rw [hzero, map_zero, map_zero]
  · intro A B hA hB ihA ihB
    have hadd :
        (⟨A + B, Submodule.add_mem F₁.rootSpace hA hB⟩ :
          F₁.rootAlgebra H.leftClosure) =
        (⟨A, hA⟩ : F₁.rootAlgebra H.leftClosure) + ⟨B, hB⟩ := by
      apply Subtype.ext
      rfl
    rw [hadd, map_add, map_add, ihA, ihB]
  · intro r A hA ihA
    have hsmul :
        (⟨r • A, Submodule.smul_mem F₁.rootSpace r hA⟩ :
          F₁.rootAlgebra H.leftClosure) =
        r • (⟨A, hA⟩ : F₁.rootAlgebra H.leftClosure) := by
      apply Subtype.ext
      rfl
    rw [hsmul, map_smul, map_smul, ihA]

end ProfileRootAtomIndex

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- The concrete left root-to-line compression. -/
def leftCompression
    (U V : (incidenceSystem G H Ctxt).Choice)
    (Z : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure) :
    (leftFrame G H Ctxt).lineAlgebra :=
  (leftFrame G H Ctxt).compressionLinearMap
    (transportHypothesis G H Ctxt).leftClosure U V Z

/-- The concrete right root-to-line compression. -/
def rightCompression
    (U V : (incidenceSystem G H Ctxt).Choice)
    (Z : (rightFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).rightClosure) :
    (rightFrame G H Ctxt).lineAlgebra :=
  (rightFrame G H Ctxt).compressionLinearMap
    (transportHypothesis G H Ctxt).rightClosure U V Z

@[simp]
theorem leftCompression_coe
    (U V : (incidenceSystem G H Ctxt).Choice)
    (Z : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure) :
    (leftCompression G H Ctxt U V Z :
      Matrix G.edgeSet G.edgeSet Real) =
      Matrix.transpose ((leftFrame G H Ctxt).incidence U) *
        (Z : Matrix X X Real) * (leftFrame G H Ctxt).incidence V :=
  rfl

@[simp]
theorem rightCompression_coe
    (U V : (incidenceSystem G H Ctxt).Choice)
    (Z : (rightFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).rightClosure) :
    (rightCompression G H Ctxt U V Z :
      Matrix H.edgeSet H.edgeSet Real) =
      Matrix.transpose ((rightFrame G H Ctxt).incidence U) *
        (Z : Matrix Y Y Real) * (rightFrame G H Ctxt).incidence V :=
  rfl

/-- Concrete compression compatibility: `lineEquiv` carries the left compression
of a root-algebra element to the matching right compression of its `Omega`
image. -/
theorem lineEquiv_leftCompression
    (U V : (incidenceSystem G H Ctxt).Choice)
    (Z : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure) :
    lineEquiv G H Ctxt (leftCompression G H Ctxt U V Z) =
      rightCompression G H Ctxt U V (Omega G H Ctxt Z) := by
  have hmaps := congrArg (fun f => f Z)
    (ProfileRootAtomIndex.compressionLinearMap_transport
      (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
        (lineBasis G H Ctxt) U V)
  exact hmaps

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
