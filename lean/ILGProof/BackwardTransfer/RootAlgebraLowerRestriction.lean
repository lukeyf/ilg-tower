import ILGProof.BackwardTransfer.RootAlgebraProfileEvaluation

/-!
# Removing known lower-distance layers from a transported root element

Assume that every complete root-profile cell below a distance threshold `d`
has already been constructed and transported.  For an arbitrary element `Z`
of the recovered left root algebra, its chosen finite atom synthesis supplies
a scalar value on each complete profile.  Weighting the known profile cells by
these common values reconstructs the restriction of `Z` to every distance
strictly below `d`, on both roots.  Subtracting those layers therefore leaves
`Z` unchanged at distances at least `d` and zero below `d`; the same statement
holds for its `Omega` image.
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

/-- The value of `Z` on a complete profile, computed from the fixed canonical
atom synthesis chosen for `Z`. -/
def rootAlgebraProfileValue
    (Z : LeftRootAlgebra G H Ctxt)
    (lambda : ConcreteRootProfile G H Ctxt) : Real :=
  rootAtomProfileValue G H Ctxt
    (leftRootAtomCoefficients G H Ctxt Z) lambda

/-- The restriction of a left root-algebra element to one exact distance. -/
def leftRootAlgebraDistanceLayerMatrix
    (Z : LeftRootAlgebra G H Ctxt) (s : Nat) : Matrix X X Real :=
  fun x y => if G.dist x y = s then (Z : Matrix X X Real) x y else 0

/-- The matching exact-distance restriction of the transported right element. -/
def rightRootAlgebraDistanceLayerMatrix
    (Z : LeftRootAlgebra G H Ctxt) (s : Nat) : Matrix Y Y Real :=
  fun x y =>
    if H.dist x y = s then
      (Omega G H Ctxt Z : Matrix Y Y Real) x y
    else 0

/-- Profile-value weighting of the common complete-cell partition reconstructs
the exact-distance restriction of an arbitrary left root-algebra element. -/
theorem sum_profileValue_leftRootProfileCells_common
    (Z : LeftRootAlgebra G H Ctxt) (s : Nat) :
    (∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) •
          leftRootProfileCellMatrix G H Ctxt s lambda) =
      leftRootAlgebraDistanceLayerMatrix G H Ctxt Z s := by
  classical
  ext x y
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  by_cases hs : G.dist x y = s
  · let lambda₀ := leftRootPairProfile G H Ctxt x y
    have hleft : lambda₀ ∈
        leftRootProfileValuesAtDistance G H Ctxt s :=
      (mem_leftRootProfileValuesAtDistance_iff G H Ctxt s lambda₀).2
        ⟨x, y, hs, rfl⟩
    have hmem : lambda₀ ∈
        commonRootProfileValuesAtDistance G H Ctxt s :=
      Finset.mem_union_left _ hleft
    rw [Finset.sum_eq_single lambda₀]
    · rw [leftRootProfileCellMatrix_apply, if_pos ⟨hs, rfl⟩, mul_one]
      rw [leftRootAlgebraDistanceLayerMatrix, if_pos hs]
      exact (leftRootAlgebra_apply_eq_profileValue G H Ctxt Z x y).symm
    · intro lambda _ hne
      rw [leftRootProfileCellMatrix_apply, if_neg, mul_zero]
      intro hcell
      exact hne hcell.2.symm
    · intro hnot
      exact (hnot hmem).elim
  · rw [Finset.sum_eq_zero]
    · simp [leftRootAlgebraDistanceLayerMatrix, hs]
    · intro lambda _
      simp [leftRootProfileCellMatrix, hs]

/-- The same profile values reconstruct the exact-distance restriction of
`Omega Z` on the right root. -/
theorem sum_profileValue_rightRootProfileCells_common
    (Z : LeftRootAlgebra G H Ctxt) (s : Nat) :
    (∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) •
          rightRootProfileCellMatrix G H Ctxt s lambda) =
      rightRootAlgebraDistanceLayerMatrix G H Ctxt Z s := by
  classical
  ext x y
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  by_cases hs : H.dist x y = s
  · let lambda₀ := rightRootPairProfile G H Ctxt x y
    have hright : lambda₀ ∈
        rightRootProfileValuesAtDistance G H Ctxt s :=
      (mem_rightRootProfileValuesAtDistance_iff G H Ctxt s lambda₀).2
        ⟨x, y, hs, rfl⟩
    have hmem : lambda₀ ∈
        commonRootProfileValuesAtDistance G H Ctxt s :=
      Finset.mem_union_right _ hright
    rw [Finset.sum_eq_single lambda₀]
    · rw [rightRootProfileCellMatrix_apply, if_pos ⟨hs, rfl⟩, mul_one]
      rw [rightRootAlgebraDistanceLayerMatrix, if_pos hs]
      exact (Omega_apply_eq_profileValue G H Ctxt Z x y).symm
    · intro lambda _ hne
      rw [rightRootProfileCellMatrix_apply, if_neg, mul_zero]
      intro hcell
      exact hne hcell.2.symm
    · intro hnot
      exact (hnot hmem).elim
  · rw [Finset.sum_eq_zero]
    · simp [rightRootAlgebraDistanceLayerMatrix, hs]
    · intro lambda _
      simp [rightRootProfileCellMatrix, hs]

/-- The bundled exact-distance restriction of `Z`, supplied by transported
complete cells when `s < d`; it is defined as zero outside that range. -/
def transportedRootAlgebraDistanceLayerElementBelow
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (s : Nat) : LeftRootAlgebra G H Ctxt :=
  if hs : s < d then
    ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
      (rootAlgebraProfileValue G H Ctxt Z lambda) •
        transportedProfileCellElement G H Ctxt (hbelow s hs lambda)
  else 0

theorem transportedRootAlgebraDistanceLayerElementBelow_coe
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    {s : Nat} (hs : s < d) :
    (transportedRootAlgebraDistanceLayerElementBelow
        G H Ctxt Z d hbelow s : Matrix X X Real) =
      leftRootAlgebraDistanceLayerMatrix G H Ctxt Z s := by
  rw [transportedRootAlgebraDistanceLayerElementBelow, dif_pos hs]
  calc
    (↑(∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) •
          transportedProfileCellElement G H Ctxt (hbelow s hs lambda)) :
        Matrix X X Real) =
      ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) •
          (transportedProfileCellElement G H Ctxt
            (hbelow s hs lambda) : Matrix X X Real) := by simp
    _ = ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) •
          leftRootProfileCellMatrix G H Ctxt s lambda := by
      apply Finset.sum_congr rfl
      intro lambda _
      rw [transportedProfileCellElement_coe]
    _ = leftRootAlgebraDistanceLayerMatrix G H Ctxt Z s :=
      sum_profileValue_leftRootProfileCells_common G H Ctxt Z s

theorem Omega_transportedRootAlgebraDistanceLayerElementBelow_coe
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    {s : Nat} (hs : s < d) :
    (Omega G H Ctxt
        (transportedRootAlgebraDistanceLayerElementBelow
          G H Ctxt Z d hbelow s) : Matrix Y Y Real) =
      rightRootAlgebraDistanceLayerMatrix G H Ctxt Z s := by
  rw [transportedRootAlgebraDistanceLayerElementBelow, dif_pos hs]
  rw [show Omega G H Ctxt
      (∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) •
          transportedProfileCellElement G H Ctxt (hbelow s hs lambda)) =
      ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) • Omega G H Ctxt
          (transportedProfileCellElement G H Ctxt
            (hbelow s hs lambda)) by simp]
  calc
    (↑(∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) • Omega G H Ctxt
          (transportedProfileCellElement G H Ctxt
            (hbelow s hs lambda))) : Matrix Y Y Real) =
      ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) •
          (Omega G H Ctxt
            (transportedProfileCellElement G H Ctxt
              (hbelow s hs lambda)) : Matrix Y Y Real) := by simp
    _ = ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (rootAlgebraProfileValue G H Ctxt Z lambda) •
          rightRootProfileCellMatrix G H Ctxt s lambda := by
      apply Finset.sum_congr rfl
      intro lambda _
      rw [Omega_transportedProfileCellElement_coe]
    _ = rightRootAlgebraDistanceLayerMatrix G H Ctxt Z s :=
      sum_profileValue_rightRootProfileCells_common G H Ctxt Z s

/-- The sum of all exact-distance restrictions of `Z` below `d`. -/
def transportedRootAlgebraLowerElement
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    LeftRootAlgebra G H Ctxt :=
  ∑ s ∈ Finset.range d,
    transportedRootAlgebraDistanceLayerElementBelow
      G H Ctxt Z d hbelow s

theorem transportedRootAlgebraLowerElement_coe
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    (transportedRootAlgebraLowerElement G H Ctxt Z d hbelow :
        Matrix X X Real) =
      ∑ s ∈ Finset.range d,
        leftRootAlgebraDistanceLayerMatrix G H Ctxt Z s := by
  calc
    (transportedRootAlgebraLowerElement G H Ctxt Z d hbelow :
        Matrix X X Real) =
      ∑ s ∈ Finset.range d,
        (transportedRootAlgebraDistanceLayerElementBelow
          G H Ctxt Z d hbelow s : Matrix X X Real) := by
      simp [transportedRootAlgebraLowerElement]
    _ = ∑ s ∈ Finset.range d,
        leftRootAlgebraDistanceLayerMatrix G H Ctxt Z s := by
      apply Finset.sum_congr rfl
      intro s hs
      rw [transportedRootAlgebraDistanceLayerElementBelow_coe
        G H Ctxt Z d hbelow (Finset.mem_range.mp hs)]

theorem Omega_transportedRootAlgebraLowerElement_coe
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    (Omega G H Ctxt
        (transportedRootAlgebraLowerElement G H Ctxt Z d hbelow) :
      Matrix Y Y Real) =
      ∑ s ∈ Finset.range d,
        rightRootAlgebraDistanceLayerMatrix G H Ctxt Z s := by
  rw [show Omega G H Ctxt
      (transportedRootAlgebraLowerElement G H Ctxt Z d hbelow) =
      ∑ s ∈ Finset.range d,
        Omega G H Ctxt
          (transportedRootAlgebraDistanceLayerElementBelow
            G H Ctxt Z d hbelow s) by
    simp [transportedRootAlgebraLowerElement]]
  calc
    (↑(∑ s ∈ Finset.range d,
        Omega G H Ctxt
          (transportedRootAlgebraDistanceLayerElementBelow
            G H Ctxt Z d hbelow s)) : Matrix Y Y Real) =
      ∑ s ∈ Finset.range d,
        (Omega G H Ctxt
          (transportedRootAlgebraDistanceLayerElementBelow
            G H Ctxt Z d hbelow s) : Matrix Y Y Real) := by simp
    _ = ∑ s ∈ Finset.range d,
        rightRootAlgebraDistanceLayerMatrix G H Ctxt Z s := by
      apply Finset.sum_congr rfl
      intro s hs
      rw [Omega_transportedRootAlgebraDistanceLayerElementBelow_coe
        G H Ctxt Z d hbelow (Finset.mem_range.mp hs)]

/-- Below `d`, the sum of exact left layers equals `Z`; outside that range it
is zero. -/
theorem sum_leftRootAlgebraDistanceLayerMatrix_apply
    (Z : LeftRootAlgebra G H Ctxt) (d : Nat) (x y : X) :
    (∑ s ∈ Finset.range d,
        leftRootAlgebraDistanceLayerMatrix G H Ctxt Z s) x y =
      if G.dist x y < d then (Z : Matrix X X Real) x y else 0 := by
  simp only [Matrix.sum_apply]
  by_cases hdist : G.dist x y < d
  · rw [Finset.sum_eq_single (G.dist x y)]
    · rw [leftRootAlgebraDistanceLayerMatrix, if_pos rfl, if_pos hdist]
    · intro s _ hne
      rw [leftRootAlgebraDistanceLayerMatrix, if_neg]
      exact Ne.symm hne
    · intro hnot
      exact (hnot (Finset.mem_range.mpr hdist)).elim
  · rw [Finset.sum_eq_zero]
    · rw [if_neg hdist]
    · intro s hs
      rw [leftRootAlgebraDistanceLayerMatrix, if_neg]
      intro heq
      apply hdist
      rw [heq]
      exact Finset.mem_range.mp hs

/-- Right analogue of the lower-layer sum formula. -/
theorem sum_rightRootAlgebraDistanceLayerMatrix_apply
    (Z : LeftRootAlgebra G H Ctxt) (d : Nat) (x y : Y) :
    (∑ s ∈ Finset.range d,
        rightRootAlgebraDistanceLayerMatrix G H Ctxt Z s) x y =
      if H.dist x y < d then
        (Omega G H Ctxt Z : Matrix Y Y Real) x y
      else 0 := by
  simp only [Matrix.sum_apply]
  by_cases hdist : H.dist x y < d
  · rw [Finset.sum_eq_single (H.dist x y)]
    · rw [rightRootAlgebraDistanceLayerMatrix, if_pos rfl, if_pos hdist]
    · intro s _ hne
      rw [rightRootAlgebraDistanceLayerMatrix, if_neg]
      exact Ne.symm hne
    · intro hnot
      exact (hnot (Finset.mem_range.mpr hdist)).elim
  · rw [Finset.sum_eq_zero]
    · rw [if_neg hdist]
    · intro s hs
      rw [rightRootAlgebraDistanceLayerMatrix, if_neg]
      intro heq
      apply hdist
      rw [heq]
      exact Finset.mem_range.mp hs

/-- Remove from `Z` every entry at a distance strictly below `d`. -/
def transportedRootAlgebraResidualElement
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    LeftRootAlgebra G H Ctxt :=
  Z - transportedRootAlgebraLowerElement G H Ctxt Z d hbelow

/-- Exact left semantics of the lower-distance residual. -/
theorem transportedRootAlgebraResidualElement_apply
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (x y : X) :
    (transportedRootAlgebraResidualElement G H Ctxt Z d hbelow :
        Matrix X X Real) x y =
      if d ≤ G.dist x y then (Z : Matrix X X Real) x y else 0 := by
  rw [show (transportedRootAlgebraResidualElement
      G H Ctxt Z d hbelow : Matrix X X Real) x y =
      (Z : Matrix X X Real) x y -
        (transportedRootAlgebraLowerElement
          G H Ctxt Z d hbelow : Matrix X X Real) x y by rfl]
  rw [transportedRootAlgebraLowerElement_coe,
    sum_leftRootAlgebraDistanceLayerMatrix_apply]
  by_cases hdist : G.dist x y < d
  · rw [if_pos hdist, if_neg (by omega)]
    ring
  · rw [if_neg hdist, if_pos (by omega)]
    ring

/-- Exact right semantics of the transported lower-distance residual. -/
theorem Omega_transportedRootAlgebraResidualElement_apply
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (x y : Y) :
    (Omega G H Ctxt
        (transportedRootAlgebraResidualElement G H Ctxt Z d hbelow) :
      Matrix Y Y Real) x y =
      if d ≤ H.dist x y then
        (Omega G H Ctxt Z : Matrix Y Y Real) x y
      else 0 := by
  rw [show Omega G H Ctxt
      (transportedRootAlgebraResidualElement G H Ctxt Z d hbelow) =
      Omega G H Ctxt Z -
        Omega G H Ctxt
          (transportedRootAlgebraLowerElement G H Ctxt Z d hbelow) by
    simp [transportedRootAlgebraResidualElement]]
  rw [show ((Omega G H Ctxt Z -
      Omega G H Ctxt
        (transportedRootAlgebraLowerElement G H Ctxt Z d hbelow) :
      RightRootAlgebra G H Ctxt) : Matrix Y Y Real) x y =
      (Omega G H Ctxt Z : Matrix Y Y Real) x y -
        (Omega G H Ctxt
          (transportedRootAlgebraLowerElement
            G H Ctxt Z d hbelow) : Matrix Y Y Real) x y by rfl]
  rw [Omega_transportedRootAlgebraLowerElement_coe,
    sum_rightRootAlgebraDistanceLayerMatrix_apply]
  by_cases hdist : H.dist x y < d
  · rw [if_pos hdist, if_neg (by omega)]
    ring
  · rw [if_neg hdist, if_pos (by omega)]
    ring

/-- Below the threshold the left residual vanishes. -/
theorem transportedRootAlgebraResidualElement_apply_of_dist_lt
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (x y : X) (hxy : G.dist x y < d) :
    (transportedRootAlgebraResidualElement G H Ctxt Z d hbelow :
        Matrix X X Real) x y = 0 := by
  rw [transportedRootAlgebraResidualElement_apply, if_neg]
  omega

/-- At or above the threshold the left residual agrees with `Z`. -/
theorem transportedRootAlgebraResidualElement_apply_of_le_dist
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (x y : X) (hxy : d ≤ G.dist x y) :
    (transportedRootAlgebraResidualElement G H Ctxt Z d hbelow :
        Matrix X X Real) x y = (Z : Matrix X X Real) x y := by
  rw [transportedRootAlgebraResidualElement_apply, if_pos hxy]

/-- Below the threshold the right residual vanishes. -/
theorem Omega_transportedRootAlgebraResidualElement_apply_of_dist_lt
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (x y : Y) (hxy : H.dist x y < d) :
    (Omega G H Ctxt
        (transportedRootAlgebraResidualElement G H Ctxt Z d hbelow) :
      Matrix Y Y Real) x y = 0 := by
  rw [Omega_transportedRootAlgebraResidualElement_apply, if_neg]
  omega

/-- At or above the threshold the right residual agrees with `Omega Z`. -/
theorem Omega_transportedRootAlgebraResidualElement_apply_of_le_dist
    (Z : LeftRootAlgebra G H Ctxt)
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (x y : Y) (hxy : d ≤ H.dist x y) :
    (Omega G H Ctxt
        (transportedRootAlgebraResidualElement G H Ctxt Z d hbelow) :
      Matrix Y Y Real) x y =
        (Omega G H Ctxt Z : Matrix Y Y Real) x y := by
  rw [Omega_transportedRootAlgebraResidualElement_apply, if_pos hxy]

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
