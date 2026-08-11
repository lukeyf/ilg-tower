import ILGProof.Framework.DirectILG

/-!
# Stable and all-round graph signatures

The paper writes `G \equiv_{k-WL} H` when the stable graph-level signatures
agree.  The collision-free Lean presentation uses nested exact colors: a
round-`t + 1` color literally contains its round-`t` predecessor.  Thus the
convenient internal formulation is equality of the exact graph signatures at
every round.

This file makes that representation choice explicit.  It defines stable
equivalence as eventual equality of the shared exact signatures and proves
that it is equivalent to the all-round predicate
`ExactGraphTupleRefinementEquivalent`.  The reverse implication is not a
convention or an unproved stabilization claim: mapping every successor color
to its predecessor recovers the preceding graph signature, so equality at all
sufficiently late rounds implies equality at every earlier round as well.
-/

set_option autoImplicit false

namespace ILGProof.Framework

universe u v

/-- The predecessor component of a nested exact tuple color. -/
def forgetNewestExactTupleColor
    {k : Nat} {C : Type u} (t : Nat)
    (color : IteratedExactTupleColor k C (Nat.succ t)) :
    IteratedExactTupleColor k C t := by
  change IteratedExactTupleColor k C t ×
    (Fin k → Multiset (IteratedExactTupleColor k C t)) at color
  exact color.1

/-- Forgetting the newest layer of an iterated exact graph-tuple color
recovers the preceding color. -/
@[simp]
theorem forgetNewestExactTupleColor_exactGraphTupleColor
    {k : Nat} {X : Type u} [Fintype X]
    (G : SimpleGraph X) (t : Nat) (tuple : Tuple k X) :
    forgetNewestExactTupleColor t
        (exactGraphTupleColor (k := k) G (Nat.succ t) tuple) =
      exactGraphTupleColor (k := k) G t tuple := by
  rfl

/-- Forget the newest exact-refinement layer in a graph-level tuple
signature. -/
theorem exactGraphTupleSignature_succ_map_forgetNewest
    {k : Nat} {X : Type u} [Fintype X]
    (G : SimpleGraph X) (t : Nat) :
    (exactGraphTupleSignature (k := k) G (Nat.succ t)).map
        (forgetNewestExactTupleColor t) =
      exactGraphTupleSignature (k := k) G t := by
  unfold exactGraphTupleSignature tupleColorSignature
  rw [Multiset.map_map]
  simp

/-- Equality of exact graph signatures one round later implies equality one
round earlier. -/
theorem exactGraphTupleSignature_eq_of_succ_eq
    {k : Nat} {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) (t : Nat)
    (h : exactGraphTupleSignature (k := k) G (Nat.succ t) =
      exactGraphTupleSignature (k := k) H (Nat.succ t)) :
    exactGraphTupleSignature (k := k) G t =
      exactGraphTupleSignature (k := k) H t := by
  have h' := congrArg (Multiset.map (forgetNewestExactTupleColor t)) h
  simpa only [exactGraphTupleSignature_succ_map_forgetNewest] using h'

/-- Equality at round `t + d` can be projected back to round `t`. -/
theorem exactGraphTupleSignature_eq_of_add_eq
    {k : Nat} {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) (t d : Nat)
    (h : exactGraphTupleSignature (k := k) G (t + d) =
      exactGraphTupleSignature (k := k) H (t + d)) :
    exactGraphTupleSignature (k := k) G t =
      exactGraphTupleSignature (k := k) H t := by
  induction d with
  | zero => simpa using h
  | succ d ih =>
      apply ih
      apply exactGraphTupleSignature_eq_of_succ_eq G H (t + d)
      simpa only [Nat.add_succ] using h

/-- Paper-facing stable `k`-WL graph equivalence in the shared,
collision-free exact encoding: from some round onward, the two graph-level
signatures agree at every round. -/
def StableGraphTupleRefinementEquivalent
    {k : Nat} {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) : Prop :=
  exists T, forall d,
    exactGraphTupleSignature (k := k) G (d + T) =
      exactGraphTupleSignature (k := k) H (d + T)

/-- The paper's stable-signature formulation is exactly the all-round exact
formulation used by the internal tuple-refinement theorems. -/
theorem stableGraphTupleRefinementEquivalent_iff_exact
    {k : Nat} {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) :
    StableGraphTupleRefinementEquivalent (k := k) G H ↔
      ExactGraphTupleRefinementEquivalent (k := k) G H := by
  constructor
  · rintro ⟨T, hT⟩ t
    apply exactGraphTupleSignature_eq_of_add_eq G H t T
    exact hT t
  · intro h
    exact ⟨0, h⟩

end ILGProof.Framework
