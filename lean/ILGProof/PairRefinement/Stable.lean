import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Basic

/-!
# Abstract stable pair partitions

This file isolates exactly the consequence of a stable joint pair-refinement
round that is needed for the intersection-number calculation in Appendix A.1.
It deliberately does not treat `HASH` as a machine hash.  A later refinement
layer will construct this structure from exact finite color partitions.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

variable {X C : Type*} [Fintype X] [DecidableEq C]

/-- The multiplicity of the ordered replacement token `(alpha, beta)` at `(x,y)`.

The component order follows the paper's joint update: `alpha` is the color of
`(z,y)`, while `beta` is the color of `(x,z)`.
-/
def tokenMultiplicity (color : X -> X -> C) (alpha beta : C) (x y : X) : Nat :=
  (Finset.univ.filter fun z => color z y = alpha ∧ color x z = beta).card

/-- The number of intermediate points `z` in relation `rho` from `x` and
relation `sigma` to `y`.
-/
def intersectionCount (color : X -> X -> C) (rho sigma : C) (x y : X) : Nat :=
  (Finset.univ.filter fun z => color x z = rho ∧ color z y = sigma).card

/-- The intersection count uses the replacement token in reversed component
order, exactly as described after equation (A.1) in the paper.
-/
theorem intersectionCount_eq_tokenMultiplicity
    (color : X -> X -> C) (rho sigma : C) (x y : X) :
    intersectionCount color rho sigma x y =
      tokenMultiplicity color sigma rho x y := by
  simp only [intersectionCount, tokenMultiplicity]
  congr 1
  ext z
  simp [and_comm]

/-- A finite pair coloring after stabilization, stated through the exact
property used in Appendix A.1: equal pair colors have equal multiplicities of
every ordered replacement token.  `color_surjective` ensures that `C` contains
only realized colors.
-/
structure StablePairPartition (X C : Type*) [Fintype X] [DecidableEq C] where
  color : X -> X -> C
  color_surjective : Function.Surjective (fun p : X × X => color p.1 p.2)
  token_stable :
    forall {x y x' y' : X}, color x y = color x' y' ->
      forall alpha beta : C,
        tokenMultiplicity color alpha beta x y =
          tokenMultiplicity color alpha beta x' y'

namespace StablePairPartition

variable (P : StablePairPartition X C)

/-- Equal stable pair colors have equal intersection counts.
-/
theorem intersectionCount_eq_of_color_eq
    {x y x' y' : X} (h : P.color x y = P.color x' y')
    (rho sigma : C) :
    intersectionCount P.color rho sigma x y =
      intersectionCount P.color rho sigma x' y' := by
  rw [intersectionCount_eq_tokenMultiplicity,
    intersectionCount_eq_tokenMultiplicity]
  exact P.token_stable h sigma rho

/-- A chosen representative of a realized stable color.  The subsequent
theorems prove that no result depends on this choice.
-/
noncomputable def representative (tau : C) : X × X :=
  Classical.choose (P.color_surjective tau)

theorem color_representative (tau : C) :
    P.color (P.representative tau).1 (P.representative tau).2 = tau :=
  Classical.choose_spec (P.color_surjective tau)

/-- The intersection number `p_{rho,sigma}^tau`, defined using a representative
of the stable color `tau`.
-/
noncomputable def intersectionNumber (rho sigma tau : C) : Nat :=
  intersectionCount P.color rho sigma
    (P.representative tau).1 (P.representative tau).2

/-- The chosen-representative definition agrees with the count at every pair
of color `tau`; this is the formal representative-independence statement.
-/
theorem intersectionNumber_eq_count
    (rho sigma tau : C) {x y : X} (hxy : P.color x y = tau) :
    P.intersectionNumber rho sigma tau =
      intersectionCount P.color rho sigma x y := by
  apply P.intersectionCount_eq_of_color_eq
  simpa [hxy] using P.color_representative tau

/-- The form most convenient for matrix multiplication: evaluate the
intersection number at the color of the current pair.
-/
theorem count_eq_intersectionNumber_color
    (rho sigma : C) (x y : X) :
    intersectionCount P.color rho sigma x y =
      P.intersectionNumber rho sigma (P.color x y) := by
  symm
  exact P.intersectionNumber_eq_count rho sigma (P.color x y) rfl

end StablePairPartition
end ILGProof.PairRefinement
