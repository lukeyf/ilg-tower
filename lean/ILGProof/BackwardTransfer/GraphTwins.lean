import Mathlib.Combinatorics.SimpleGraph.Maps

/-!
# Swapping twin vertices

Two vertices with the same adjacency to every vertex outside the pair can be
interchanged by a graph automorphism.  This elementary construction is used
in the profile-recovery argument, where adjacent true twins interchange the
two endpoint wings of their common edge.
-/

set_option autoImplicit false

namespace ILGProof.BackwardTransfer

universe u

variable {X : Type u} [DecidableEq X]

/-- The permutation exchanging `u` and `v` is a graph automorphism whenever
`u` and `v` have identical adjacency to every vertex outside the pair.

No hypothesis about whether `u` and `v` are adjacent is needed: the edge
between them, if present, is carried to itself by symmetry. -/
noncomputable def twinSwapIso
    (G : SimpleGraph X) {u v : X}
    (htwin : ∀ z, z ≠ u → z ≠ v → (G.Adj u z ↔ G.Adj v z)) :
    G ≃g G where
  __ := Equiv.swap u v
  map_rel_iff' := by
    intro x y
    by_cases hxu : x = u
    · subst x
      rw [Equiv.swap_apply_left]
      by_cases hyu : y = u
      · subst y
        simp
      · by_cases hyv : y = v
        · subst y
          rw [Equiv.swap_apply_right]
          exact G.adj_comm v u
        · rw [Equiv.swap_apply_of_ne_of_ne hyu hyv]
          exact (htwin y hyu hyv).symm
    · by_cases hxv : x = v
      · subst x
        rw [Equiv.swap_apply_right]
        by_cases hyu : y = u
        · subst y
          rw [Equiv.swap_apply_left]
          exact G.adj_comm u v
        · by_cases hyv : y = v
          · subst y
            simp
          · rw [Equiv.swap_apply_of_ne_of_ne hyu hyv]
            exact htwin y hyu hyv
      · rw [Equiv.swap_apply_of_ne_of_ne hxu hxv]
        by_cases hyu : y = u
        · subst y
          rw [Equiv.swap_apply_left]
          simpa only [G.adj_comm x v, G.adj_comm x u] using
            (htwin x hxu hxv).symm
        · by_cases hyv : y = v
          · subst y
            rw [Equiv.swap_apply_right]
            simpa only [G.adj_comm x u, G.adj_comm x v] using
              htwin x hxu hxv
          · rw [Equiv.swap_apply_of_ne_of_ne hyu hyv]

@[simp]
theorem twinSwapIso_apply_left
    (G : SimpleGraph X) {u v : X}
    (htwin : ∀ z, z ≠ u → z ≠ v → (G.Adj u z ↔ G.Adj v z)) :
    twinSwapIso G htwin u = v :=
  Equiv.swap_apply_left u v

@[simp]
theorem twinSwapIso_apply_right
    (G : SimpleGraph X) {u v : X}
    (htwin : ∀ z, z ≠ u → z ≠ v → (G.Adj u z ↔ G.Adj v z)) :
    twinSwapIso G htwin v = u :=
  Equiv.swap_apply_right u v

theorem twinSwapIso_apply_of_ne
    (G : SimpleGraph X) {u v z : X}
    (htwin : ∀ w, w ≠ u → w ≠ v → (G.Adj u w ↔ G.Adj v w))
    (hzu : z ≠ u) (hzv : z ≠ v) :
    twinSwapIso G htwin z = z :=
  Equiv.swap_apply_of_ne_of_ne hzu hzv

end ILGProof.BackwardTransfer
