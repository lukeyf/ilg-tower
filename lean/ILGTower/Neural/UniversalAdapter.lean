import Mathlib.Logic.Function.Basic

/-!
# Architecture-family consequences of endpoint sufficiency

These theorems check the logical transfer from an encoder family's
indistinguishability relation to its ILG augmentations. Graphs, line iteration,
stable signatures, and the cumulative invariant are parameters. The graph
theoretic endpoint theorem and connected backward alternatives are explicit
assumptions, not new axioms or a re-formalization of the graph-theoretic proof.

In particular, this module does not assert that any fixed trained encoder
realizes stable WL, or formalize Python/CUDA execution. Parameter sharing in
the root-and-top augmentation does not change the family-level guarantee.
-/

set_option autoImplicit false

namespace ILGTower.Neural.UniversalAdapter

universe u v w x

/-- Indistinguishability across all parameters in an encoder family. -/
def Indistinguishable {G : Type u} {Θ : Type v} {E : Type w}
    (encoder : Θ → G → E) (g h : G) : Prop :=
  ∀ θ, encoder θ g = encoder θ h

/-- One shared encoder, evaluated on the root and final carrier. -/
def rootTop {G : Type u} {Θ : Type v} {E : Type w}
    (encoder : Θ → G → E) (line : G → G) (θ : Θ) (g : G) : E × E :=
  (encoder θ g, encoder θ (line g))

/-- A final-carrier embedding with exact root order. -/
def orderTop {G : Type u} {Θ : Type v} {E : Type w}
    (encoder : Θ → G → E) (line : G → G) (order : G → Nat)
    (θ : Θ) (g : G) : E × Nat :=
  (encoder θ (line g), order g)

/-- The general root-and-top augmentation inherits endpoint sufficiency,
even when its parameters are shared between the two branches. -/
theorem rootTop_iff
    {G : Type u} {Θ : Type v} {E : Type w} {S : Type x}
    (encoder : Θ → G → E) (line : G → G) (signature : G → S)
    (cumulative : G → G → Prop)
    (hencoder : ∀ g h, Indistinguishable encoder g h ↔ signature g = signature h)
    (hendpoint : ∀ g h, cumulative g h ↔
      signature g = signature h ∧ signature (line g) = signature (line h))
    (g h : G) :
    Indistinguishable (rootTop encoder line) g h ↔ cumulative g h := by
  constructor
  · intro heq
    apply (hendpoint g h).mpr
    constructor
    · apply (hencoder g h).mp
      intro θ
      exact congrArg Prod.fst (heq θ)
    · apply (hencoder (line g) (line h)).mp
      intro θ
      exact congrArg Prod.snd (heq θ)
  · intro hp θ
    obtain ⟨hroot, htop⟩ := (hendpoint g h).mp hp
    exact Prod.ext ((hencoder g h).mpr hroot θ)
      ((hencoder (line g) (line h)).mpr htop θ)

/-- Logical connected-graph corollary of backward transfer: root order rules
out the remaining unequal-signature cases. In its graph interpretation,
`hbackward` follows by treating vanished paths and the Whitney pair; `horder`
is graph-order invariance of stable WL. These are explicit hypotheses. -/
theorem connectedOrder_iff
    {G : Type u} {S : Type v}
    (line : G → G) (order : G → Nat) (signature : G → S)
    (cumulative : G → G → Prop)
    (hendpoint : ∀ g h, cumulative g h ↔
      signature g = signature h ∧ signature (line g) = signature (line h))
    (horder : ∀ g h, signature g = signature h → order g = order h)
    (hbackward : ∀ g h, signature (line g) = signature (line h) →
      signature g = signature h ∨ order g ≠ order h)
    (g h : G) :
    (order g = order h ∧ signature (line g) = signature (line h)) ↔
      cumulative g h := by
  constructor
  · rintro ⟨hn, ht⟩
    apply (hendpoint g h).mpr
    refine ⟨?_, ht⟩
    rcases hbackward g h ht with hr | hn'
    · exact hr
    · exact False.elim (hn' hn)
  · intro hp
    obtain ⟨hr, ht⟩ := (hendpoint g h).mp hp
    exact ⟨horder g h hr, ht⟩

/-- The order-and-top encoder inherits the connected order criterion. The
parameter family is nonempty so constant metadata remains observable. -/
theorem orderTop_iff
    {G : Type u} {Θ : Type v} {E : Type w} {S : Type x} [Nonempty Θ]
    (encoder : Θ → G → E) (line : G → G) (order : G → Nat)
    (signature : G → S) (cumulative : G → G → Prop)
    (hencoder : ∀ g h, Indistinguishable encoder g h ↔ signature g = signature h)
    (hconnected : ∀ g h,
      (order g = order h ∧ signature (line g) = signature (line h)) ↔ cumulative g h)
    (g h : G) :
    Indistinguishable (orderTop encoder line order) g h ↔ cumulative g h := by
  constructor
  · intro heq
    apply (hconnected g h).mp
    constructor
    · obtain ⟨θ⟩ := (inferInstance : Nonempty Θ)
      exact congrArg Prod.snd (heq θ)
    · apply (hencoder (line g) (line h)).mp
      intro θ
      exact congrArg Prod.fst (heq θ)
  · intro hp θ
    obtain ⟨hn, ht⟩ := (hconnected g h).mpr hp
    exact Prod.ext ((hencoder (line g) (line h)).mpr ht θ) hn

/-- The top-only variant on any domain where the graph-theoretic endpoint
criterion needs no root correction. Domain restrictions are in `hendpoint`. -/
theorem topOnly_iff
    {G : Type u} {Θ : Type v} {E : Type w} {S : Type x}
    (encoder : Θ → G → E) (line : G → G) (signature : G → S)
    (cumulative : G → G → Prop)
    (hencoder : ∀ g h, Indistinguishable encoder g h ↔ signature g = signature h)
    (hendpoint : ∀ g h, signature (line g) = signature (line h) ↔ cumulative g h)
    (g h : G) :
    Indistinguishable (fun θ x => encoder θ (line x)) g h ↔ cumulative g h :=
  (hencoder (line g) (line h)).trans (hendpoint g h)

end ILGTower.Neural.UniversalAdapter
