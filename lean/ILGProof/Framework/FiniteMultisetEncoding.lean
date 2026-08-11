import Mathlib.Algebra.BigOperators.Group.Multiset.Basic
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Real.Basic

/-!
# Exact finite-dimensional summed multiset encodings

The neural-simulation argument in the paper needs an injective sum encoding
on each finite replacement-token domain.  This file gives a direct
construction: embed a token as its real one-hot vector and sum those vectors.
The result is the complete multiplicity vector, hence determines the multiset
exactly.  No approximation or neural-network realization theorem is used.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

namespace ILGProof.Framework

universe u

variable {Token : Type u} [DecidableEq Token]

/-- The real one-hot vector of a token. -/
def realOneHot (token : Token) : Token -> Real :=
  fun coordinate => if token = coordinate then 1 else 0

/-- Sum the one-hot vectors of every occurrence in a multiset. -/
def summedRealOneHot (tokens : Multiset Token) : Token -> Real :=
  (tokens.map realOneHot).sum

/-- A coordinate of the summed one-hot vector is exactly the multiplicity of
that token. -/
@[simp]
theorem summedRealOneHot_apply (tokens : Multiset Token) (coordinate : Token) :
    summedRealOneHot tokens coordinate = tokens.count coordinate := by
  induction tokens using Multiset.induction_on with
  | empty => simp [summedRealOneHot]
  | @cons token tokens ih =>
      simp only [summedRealOneHot, Multiset.map_cons, Multiset.sum_cons,
        Pi.add_apply]
      rw [show (Multiset.map realOneHot tokens).sum coordinate =
          summedRealOneHot tokens coordinate from rfl, ih]
      by_cases h : token = coordinate
      · simp [realOneHot, h, add_comm]
      · have hc : coordinate ≠ token := Ne.symm h
        simp [realOneHot, h, hc]

/-- Summed one-hot encoding is injective on all finite multisets. -/
theorem summedRealOneHot_injective :
    Function.Injective (summedRealOneHot : Multiset Token -> Token -> Real) := by
  intro left right h
  apply Multiset.ext.mpr
  intro coordinate
  have hcoordinate := congrFun h coordinate
  simpa only [summedRealOneHot_apply, Nat.cast_inj] using hcoordinate

/-- On a finite token type, exact multiset aggregation is therefore an
injective sum into a finite-dimensional real vector space. -/
theorem exists_injective_finiteDimensional_sum_encoding [Fintype Token] :
    exists encode : Token -> (Token -> Real),
      Function.Injective fun tokens : Multiset Token =>
        (tokens.map encode).sum := by
  exact ⟨realOneHot, summedRealOneHot_injective⟩

end ILGProof.Framework
