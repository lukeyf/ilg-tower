import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Prod

/-!
# Exact finite quotient execution of pair message passing

This file verifies the algebraic execution step after pair classes, their
parent routing, and their intersection counts have been validated. Summing
one message per intermediate vertex equals summing one message per pair of
classes, weighted by the number of intermediate vertices in that fiber.
An arbitrary update therefore commutes with lifting class states to dense
pair states. Graph readout commutes with the same weighted regrouping.

The result applies to any additive commutative message monoid and arbitrary
message/update functions, so it holds for all choices of neural weights.
It does not validate a class builder, establish a WL expressivity lower
bound, or make a floating-point error or computational complexity claim.
-/

set_option autoImplicit false

namespace ILGTower.Neural.FiniteQuotient

open scoped BigOperators

universe u v w x y z

/-- The number of input indices routed to one class. -/
def fiberMultiplicity {I : Type u} {C : Type v}
    [Fintype I] [DecidableEq C] (route : I → C) (c : C) : Nat :=
  (Finset.univ.filter fun i => route i = c).card

/-- Regroup a finite sum into class fibers, retaining every multiplicity. -/
theorem sum_eq_weighted_fibers {I : Type u} {C : Type v} {M : Type w}
    [Fintype I] [Fintype C] [DecidableEq C] [AddCommMonoid M]
    (route : I → C) (value : C → M) :
    (∑ i, value (route i)) =
      ∑ c, fiberMultiplicity route c • value c := by
  simpa only [fiberMultiplicity, Finset.sum_const] using
    (Finset.sum_fiberwise' Finset.univ route value).symm

/-- Dense pair message passing, summing over every intermediate vertex. -/
def denseStep {V : Type u} {S : Type v} {M : Type w} {T : Type x}
    [Fintype V] [AddCommMonoid M]
    (message : S → S → M) (update : S → M → T)
    (state : V → V → S) (u v : V) : T :=
  update (state u v) (∑ t, message (state u t) (state t v))

/-- A compressed step may refine its class partition: `parent` routes each
new class to its old class, and `counts` records old-class message fibers. -/
def quotientStep {C : Type u} {D : Type v} {S : Type w}
    {M : Type x} {T : Type y}
    [Fintype C] [AddCommMonoid M]
    (parent : D → C) (counts : D → C × C → Nat)
    (message : S → S → M) (update : S → M → T)
    (state : C → S) (d : D) : T :=
  update (state (parent d))
    (∑ ab, counts d ab • message (state ab.1) (state ab.2))

/-- Validated routing and intersection counts suffice for exact agreement
of dense execution and quotient execution, for arbitrary neural functions. -/
theorem denseStep_eq_quotientStep
    {V : Type u} {C : Type v} {D : Type w} {S : Type x}
    {M : Type y} {T : Type z}
    [Fintype V] [Fintype C] [DecidableEq C] [AddCommMonoid M]
    (oldColor : V → V → C) (newColor : V → V → D)
    (parent : D → C) (counts : D → C × C → Nat)
    (hparent : ∀ u v, parent (newColor u v) = oldColor u v)
    (hcounts : ∀ u v ab, counts (newColor u v) ab =
      fiberMultiplicity (fun t => (oldColor u t, oldColor t v)) ab)
    (message : S → S → M) (update : S → M → T)
    (state : C → S) (u v : V) :
    denseStep message update (fun a b => state (oldColor a b)) u v =
      quotientStep parent counts message update state (newColor u v) := by
  unfold denseStep quotientStep
  rw [hparent]
  congr 1
  calc
    (∑ t, message (state (oldColor u t)) (state (oldColor t v))) =
        ∑ ab, fiberMultiplicity
          (fun t => (oldColor u t, oldColor t v)) ab •
            message (state ab.1) (state ab.2) :=
      sum_eq_weighted_fibers
        (fun t => (oldColor u t, oldColor t v))
        (fun ab => message (state ab.1) (state ab.2))
    _ = _ := Finset.sum_congr rfl fun ab _ => by rw [hcounts]

/-- A readout of dense pair states equals a readout of class states weighted
by class size. `readout` may be any function into an additive monoid. -/
theorem pairReadout_eq_weightedReadout
    {V : Type u} {C : Type v} {S : Type w} {M : Type x}
    [Fintype V] [Fintype C] [DecidableEq C] [AddCommMonoid M]
    (color : V → V → C) (state : C → S) (readout : S → M) :
    (∑ uv : V × V, readout (state (color uv.1 uv.2))) =
      ∑ c, fiberMultiplicity (fun uv : V × V => color uv.1 uv.2) c •
        readout (state c) :=
  sum_eq_weighted_fibers (fun uv : V × V => color uv.1 uv.2)
    (fun c => readout (state c))

end ILGTower.Neural.FiniteQuotient
