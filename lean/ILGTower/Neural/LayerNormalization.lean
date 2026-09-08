import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Decoder identities for anchored layer normalization

These are algebraic identities for the normalization map `(x - mean) / scale`.
The mean and positive standard-deviation factor of LayerNorm are parameters;
the nonzero-scale hypothesis is explicit. The first identity gives a linear
decoder when the code family has a common scale, and the second gives the
ratio decoder with zero and one anchors. The final theorem checks exact
decoding of finitely many one-hot codes by a linear combination.

This module does not formalize variance computations, finite ReLU
interpolation, network simulation, or a whole GNN expressivity theorem.
Those steps are stated and proved in the paper's normalization appendix.
-/

set_option autoImplicit false

namespace ILGTower.Neural.LayerNormalization

open scoped BigOperators

/-- Normalization with its common mean and scale written explicitly. -/
noncomputable def normalizeScalar (mean scale value : ℝ) : ℝ := (value - mean) / scale

/-- A zero anchor gives a linear decoder when the scale is fixed. -/
theorem decode_zero_anchor (mean scale value : ℝ) (hscale : scale ≠ 0) :
    scale * (normalizeScalar mean scale value - normalizeScalar mean scale 0) =
      value := by
  unfold normalizeScalar
  field_simp
  ring

/-- Zero and one anchors recover a coordinate even when normalization scales
vary between code vectors. No approximation to division is used. -/
theorem decode_zero_one_anchors (mean scale value : ℝ) (hscale : scale ≠ 0) :
    (normalizeScalar mean scale value - normalizeScalar mean scale 0) /
      (normalizeScalar mean scale 1 - normalizeScalar mean scale 0) = value := by
  unfold normalizeScalar
  field_simp
  ring

/-- If a fixed-scale anchored code decodes to a one-hot vector, a linear
combination recovers any associated state value exactly. -/
theorem decode_finite_code
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (selected : ι) (values coordinates : ι → ℝ) (anchor scale : ℝ)
    (hcode : ∀ i, scale * (coordinates i - anchor) = if i = selected then 1 else 0) :
    ∑ i, values i * (scale * (coordinates i - anchor)) = values selected := by
  simp_rw [hcode]
  simp

end ILGTower.Neural.LayerNormalization
