import ILGProof.BackwardTransfer.GraphConnectivityTools
import ILGProof.BackwardTransfer.GraphTwins
import ILGProof.BackwardTransfer.ProfileAutomorphism

/-!
# Exhausting a displayed `K₄`

The exceptional `κ = 2` branch of the central star-profile argument
displays four vertices with all six edges and degree three at every vertex.
This file packages the elementary finite-graph conclusion that the displayed
vertices exhaust a connected root.  It also records the true-twin property
needed to interchange two displayed vertices by a root automorphism.

No stable coloring or coherent-algebra argument occurs here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

namespace ILGProof.BackwardTransfer

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- Four vertices spanning all six edges and having no further neighbors. -/
structure ExhaustedK4Configuration (a b c d : X) : Prop where
  ab : G.Adj a b
  ac : G.Adj a c
  ad : G.Adj a d
  bc : G.Adj b c
  bd : G.Adj b d
  cd : G.Adj c d
  degree_a : G.degree a = 3
  degree_b : G.degree b = 3
  degree_c : G.degree c = 3
  degree_d : G.degree d = 3

namespace ExhaustedK4Configuration

variable {G} {a b c d : X}

/-- The four displayed vertices. -/
def displayedVertices (_C : ExhaustedK4Configuration G a b c d) :
    Finset X :=
  {a, b, c, d}

@[simp]
theorem displayedVertices_card
    (C : ExhaustedK4Configuration G a b c d) :
    C.displayedVertices.card = 4 := by
  simp [displayedVertices, C.ab.ne, C.ac.ne, C.ad.ne,
    C.bc.ne, C.bd.ne, C.cd.ne]

/-- The three displayed companions are exactly the neighbors of `a`. -/
theorem neighborFinset_a
    (C : ExhaustedK4Configuration G a b c d) :
    G.neighborFinset a = {b, c, d} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G a
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with hx | hx | hx
    · subst x
      exact (SimpleGraph.mem_neighborFinset G a b).2 C.ab
    · subst x
      exact (SimpleGraph.mem_neighborFinset G a c).2 C.ac
    · subst x
      exact (SimpleGraph.mem_neighborFinset G a d).2 C.ad
  · simp [C.degree_a, C.bc.ne, C.bd.ne, C.cd.ne]

/-- The three displayed companions are exactly the neighbors of `b`. -/
theorem neighborFinset_b
    (C : ExhaustedK4Configuration G a b c d) :
    G.neighborFinset b = {a, c, d} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G b
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with hx | hx | hx
    · subst x
      exact (SimpleGraph.mem_neighborFinset G b a).2 C.ab.symm
    · subst x
      exact (SimpleGraph.mem_neighborFinset G b c).2 C.bc
    · subst x
      exact (SimpleGraph.mem_neighborFinset G b d).2 C.bd
  · simp [C.degree_b, C.ac.ne, C.ad.ne, C.cd.ne]

/-- The three displayed companions are exactly the neighbors of `c`. -/
theorem neighborFinset_c
    (C : ExhaustedK4Configuration G a b c d) :
    G.neighborFinset c = {a, b, d} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G c
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with hx | hx | hx
    · subst x
      exact (SimpleGraph.mem_neighborFinset G c a).2 C.ac.symm
    · subst x
      exact (SimpleGraph.mem_neighborFinset G c b).2 C.bc.symm
    · subst x
      exact (SimpleGraph.mem_neighborFinset G c d).2 C.cd
  · simp [C.degree_c, C.ab.ne, C.ad.ne, C.bd.ne]

/-- The three displayed companions are exactly the neighbors of `d`. -/
theorem neighborFinset_d
    (C : ExhaustedK4Configuration G a b c d) :
    G.neighborFinset d = {a, b, c} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G d
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with hx | hx | hx
    · subst x
      exact (SimpleGraph.mem_neighborFinset G d a).2 C.ad.symm
    · subst x
      exact (SimpleGraph.mem_neighborFinset G d b).2 C.bd.symm
    · subst x
      exact (SimpleGraph.mem_neighborFinset G d c).2 C.cd.symm
  · simp [C.degree_d, C.ab.ne, C.ac.ne, C.bc.ne]

/-- Connectedness makes the displayed `K₄` the entire root. -/
theorem displayedVertices_eq_univ
    (C : ExhaustedK4Configuration G a b c d)
    (hconnected : G.Connected) :
    C.displayedVertices = Finset.univ := by
  apply connected_finset_eq_univ_of_adj_closed hconnected
  · exact ⟨a, by simp [displayedVertices]⟩
  · intro x y hx hxy
    simp only [displayedVertices, Finset.mem_insert,
      Finset.mem_singleton] at hx ⊢
    rcases hx with hx | hx | hx | hx
    · subst x
      have hy := (SimpleGraph.mem_neighborFinset G a y).2 hxy
      rw [C.neighborFinset_a] at hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with rfl | rfl | rfl
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl rfl))
      · exact Or.inr (Or.inr (Or.inr rfl))
    · subst x
      have hy := (SimpleGraph.mem_neighborFinset G b y).2 hxy
      rw [C.neighborFinset_b] at hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with rfl | rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr (Or.inr (Or.inl rfl))
      · exact Or.inr (Or.inr (Or.inr rfl))
    · subst x
      have hy := (SimpleGraph.mem_neighborFinset G c y).2 hxy
      rw [C.neighborFinset_c] at hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with rfl | rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inr rfl))
    · subst x
      have hy := (SimpleGraph.mem_neighborFinset G d y).2 hxy
      rw [C.neighborFinset_d] at hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with rfl | rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl rfl))

/-- In the exhausted `K₄`, `a` and `b` have identical adjacency outside
their pair.  This is the exact input required by `twinSwapIso`. -/
theorem a_b_are_twins
    (C : ExhaustedK4Configuration G a b c d)
    (hconnected : G.Connected) :
    ∀ z, z ≠ a → z ≠ b → (G.Adj a z ↔ G.Adj b z) := by
  intro z hza hzb
  have hz : z ∈ C.displayedVertices := by
    rw [C.displayedVertices_eq_univ hconnected]
    simp
  simp only [displayedVertices, Finset.mem_insert,
    Finset.mem_singleton] at hz
  rcases hz with rfl | rfl | rfl | rfl
  · exact (hza rfl).elim
  · exact (hzb rfl).elim
  · exact ⟨fun _ => C.bc, fun _ => C.ac⟩
  · exact ⟨fun _ => C.bd, fun _ => C.ad⟩

/-- The canonical automorphism interchanging `a` and `b` in the exhausted
`K₄`. -/
noncomputable def swapAB
    (C : ExhaustedK4Configuration G a b c d)
    (hconnected : G.Connected) :
    G ≃g G :=
  twinSwapIso G (C.a_b_are_twins hconnected)

@[simp]
theorem swapAB_apply_a
    (C : ExhaustedK4Configuration G a b c d)
    (hconnected : G.Connected) :
    C.swapAB hconnected a = b := by
  simp [swapAB]

@[simp]
theorem swapAB_apply_b
    (C : ExhaustedK4Configuration G a b c d)
    (hconnected : G.Connected) :
    C.swapAB hconnected b = a := by
  simp [swapAB]

/-- In the canonical left line partition, the exhausted-`K₄` swap makes
`a` and `b` carry the same root star profile. -/
theorem starProfile_linePartitionG_a_eq_b
    {Y : Type*} [Fintype Y] [DecidableEq Y]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (C : ExhaustedK4Configuration G a b c d)
    (hconnected : G.Connected) :
    starProfile G (LinePartitionG G H) a =
      starProfile G (LinePartitionG G H) b := by
  funext alpha
  have h := starProfile_linePartitionG_automorphism G H
    (C.swapAB hconnected) a alpha
  simpa only [C.swapAB_apply_a hconnected] using h.symm

end ExhaustedK4Configuration

end ILGProof.BackwardTransfer
