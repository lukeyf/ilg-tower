import ILGProof.BackwardTransfer.RootProfileCellTransport
import ILGProof.BackwardTransfer.RootCarrierSelector

/-!
# Transported root-distance elements from previously constructed cells

This file packages the exact and at-least distance elements available at one
stage of the profile-cell induction.  Every construction uses only ordinary
root-algebra addition and subtraction.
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

/-- The exact-distance element at `s` supplied by a below-`d` hypothesis;
outside the known range it is defined to be zero. -/
def transportedExactDistanceElementBelow
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (s : Nat) : LeftRootAlgebra G H Ctxt :=
  if hs : s < d then
    transportedExactDistanceElement G H Ctxt s (hbelow s hs)
  else 0

theorem transportedExactDistanceElementBelow_eq
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    {s : Nat} (hs : s < d) :
    transportedExactDistanceElementBelow G H Ctxt d hbelow s =
      transportedExactDistanceElement G H Ctxt s (hbelow s hs) := by
  simp only [transportedExactDistanceElementBelow, dif_pos hs]

theorem transportedExactDistanceElementBelow_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    {s : Nat} (hs : s < d) :
    (transportedExactDistanceElementBelow G H Ctxt d hbelow s :
        Matrix X X Real) = rootDistanceMatrix G s := by
  rw [transportedExactDistanceElementBelow_eq G H Ctxt d hbelow hs]
  exact transportedExactDistanceElement_coe G H Ctxt s (hbelow s hs)

theorem Omega_transportedExactDistanceElementBelow_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    {s : Nat} (hs : s < d) :
    (Omega G H Ctxt
        (transportedExactDistanceElementBelow G H Ctxt d hbelow s) :
      Matrix Y Y Real) = rootDistanceMatrix H s := by
  rw [transportedExactDistanceElementBelow_eq G H Ctxt d hbelow hs]
  exact Omega_transportedExactDistanceElement_coe
    G H Ctxt s (hbelow s hs)

/-- Sum of all exact distance layers strictly below `d`. -/
def transportedLowerDistanceSumElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    LeftRootAlgebra G H Ctxt :=
  ∑ s ∈ Finset.range d,
    transportedExactDistanceElementBelow G H Ctxt d hbelow s

theorem transportedLowerDistanceSumElement_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    (transportedLowerDistanceSumElement G H Ctxt d hbelow :
        Matrix X X Real) =
      ∑ s ∈ Finset.range d, rootDistanceMatrix G s := by
  calc
    (transportedLowerDistanceSumElement G H Ctxt d hbelow :
        Matrix X X Real) =
        ∑ s ∈ Finset.range d,
          (transportedExactDistanceElementBelow G H Ctxt d hbelow s :
            Matrix X X Real) := by
      simp [transportedLowerDistanceSumElement]
    _ = ∑ s ∈ Finset.range d, rootDistanceMatrix G s := by
      apply Finset.sum_congr rfl
      intro s hs
      rw [transportedExactDistanceElementBelow_coe G H Ctxt d hbelow
        (Finset.mem_range.mp hs)]

theorem Omega_transportedLowerDistanceSumElement_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    (Omega G H Ctxt
        (transportedLowerDistanceSumElement G H Ctxt d hbelow) :
      Matrix Y Y Real) =
      ∑ s ∈ Finset.range d, rootDistanceMatrix H s := by
  rw [show Omega G H Ctxt
      (transportedLowerDistanceSumElement G H Ctxt d hbelow) =
      ∑ s ∈ Finset.range d,
        Omega G H Ctxt
          (transportedExactDistanceElementBelow G H Ctxt d hbelow s) by
    simp [transportedLowerDistanceSumElement]]
  calc
    ((↑(∑ s ∈ Finset.range d,
        Omega G H Ctxt
          (transportedExactDistanceElementBelow G H Ctxt d hbelow s)) :
          Matrix Y Y Real)) =
        ∑ s ∈ Finset.range d,
          (Omega G H Ctxt
            (transportedExactDistanceElementBelow G H Ctxt d hbelow s) :
              Matrix Y Y Real) := by simp
    _ = ∑ s ∈ Finset.range d, rootDistanceMatrix H s := by
      apply Finset.sum_congr rfl
      intro s hs
      rw [Omega_transportedExactDistanceElementBelow_coe G H Ctxt d hbelow
        (Finset.mem_range.mp hs)]

/-- The at-least-`d` distance element obtained by subtracting all known lower
layers from the root all-ones matrix. -/
def transportedAtLeastDistanceElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    LeftRootAlgebra G H Ctxt :=
  leftAllOnes G H Ctxt -
    transportedLowerDistanceSumElement G H Ctxt d hbelow

theorem transportedAtLeastDistanceElement_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    (transportedAtLeastDistanceElement G H Ctxt d hbelow :
        Matrix X X Real) = rootDistanceAtLeastMatrix G d := by
  rw [show (transportedAtLeastDistanceElement G H Ctxt d hbelow :
      Matrix X X Real) =
      (leftAllOnes G H Ctxt : Matrix X X Real) -
        (transportedLowerDistanceSumElement G H Ctxt d hbelow :
          Matrix X X Real) by rfl]
  rw [leftAllOnes_coe, transportedLowerDistanceSumElement_coe]
  exact (rootDistanceAtLeastMatrix_eq_allOnes_sub_lower G d).symm

theorem Omega_transportedAtLeastDistanceElement_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    (Omega G H Ctxt
        (transportedAtLeastDistanceElement G H Ctxt d hbelow) :
      Matrix Y Y Real) = rootDistanceAtLeastMatrix H d := by
  rw [show Omega G H Ctxt
      (transportedAtLeastDistanceElement G H Ctxt d hbelow) =
      rightAllOnes G H Ctxt -
        Omega G H Ctxt
          (transportedLowerDistanceSumElement G H Ctxt d hbelow) by
    simp [transportedAtLeastDistanceElement, Omega_leftAllOnes]]
  rw [show ((rightAllOnes G H Ctxt -
      Omega G H Ctxt
        (transportedLowerDistanceSumElement G H Ctxt d hbelow) :
      RightRootAlgebra G H Ctxt) : Matrix Y Y Real) =
      (rightAllOnes G H Ctxt : Matrix Y Y Real) -
        (Omega G H Ctxt
          (transportedLowerDistanceSumElement G H Ctxt d hbelow) :
            Matrix Y Y Real) by rfl]
  rw [rightAllOnes_coe, Omega_transportedLowerDistanceSumElement_coe]
  exact (rootDistanceAtLeastMatrix_eq_allOnes_sub_lower H d).symm

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
