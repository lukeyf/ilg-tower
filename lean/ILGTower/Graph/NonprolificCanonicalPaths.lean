import ILGTower.Graph.NonprolificRigidity

/-!
# Canonical path certificates

This module connects the paper's canonical path family to the structural
`PathDegreePattern` certificate used by the nonprolific rigidity theorem.
The order-two case is included: its two endpoints are adjacent, while every
larger path has the usual two distinct internal neighbours.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.NonprolificClassification

open ILGProof.PairRefinement

/-- The path endpoint/interior degree certificate is invariant under graph
isomorphism.  This adapter is what lets a classification theorem stated "up
to isomorphism" feed the structural rigidity theorem. -/
theorem pathDegreePattern_of_iso
    {X : Type*} {Y : Type*} [Finite X] [Finite Y]
    {G : SimpleGraph X} {H : SimpleGraph Y}
    (e : G ≃g H) {a b : X} (h : PathDegreePattern G a b) :
    PathDegreePattern H (e a) (e b) := by
  have hNcard : ∀ x,
      (H.neighborSet (e x)).ncard = (G.neighborSet x).ncard := by
    intro x
    exact (Set.ncard_congr' (e.mapNeighborSet x)).symm
  refine ⟨fun hab ↦ h.1 (e.injective hab),
    (hNcard a).trans h.2.1,
    (hNcard b).trans h.2.2.1, ?_⟩
  intro y hya hyb
  obtain ⟨x, rfl⟩ := e.surjective y
  apply (hNcard x).trans
  apply h.2.2.2 x
  · intro hxa
    exact hya (congrArg e hxa)
  · intro hxb
    exact hyb (congrArg e hxb)

/-- Two-regularity is invariant under graph isomorphism. -/
theorem twoRegular_of_iso
    {X : Type*} {Y : Type*} [Finite X] [Finite Y]
    {G : SimpleGraph X} {H : SimpleGraph Y}
    (e : G ≃g H) (h : TwoRegular G) : TwoRegular H := by
  intro y
  obtain ⟨x, rfl⟩ := e.surjective y
  exact (Set.ncard_congr' (e.mapNeighborSet x)).symm.trans (h x)

/-- The canonical path graph on at least two vertices has the endpoint/interior
degree pattern used by the unified nonprolific certificate. -/
theorem pathGraph_pathDegreePattern {n : ℕ} (hn : 2 ≤ n) :
    PathDegreePattern (SimpleGraph.pathGraph n)
      ⟨0, by omega⟩ ⟨n - 1, by omega⟩ := by
  classical
  let a : Fin n := ⟨0, by omega⟩
  let b : Fin n := ⟨n - 1, by omega⟩
  have hab : a ≠ b := by
    intro h
    have := congrArg Fin.val h
    dsimp [a, b] at this
    omega
  have hNeighborA :
      (SimpleGraph.pathGraph n).neighborSet a =
        {⟨1, by omega⟩} := by
    ext x
    simp only [SimpleGraph.mem_neighborSet, SimpleGraph.pathGraph_adj,
      Set.mem_singleton_iff]
    constructor
    · intro h
      apply Fin.ext
      rcases h with h | h <;> dsimp [a] at h ⊢ <;> omega
    · intro h
      left
      have := congrArg Fin.val h
      dsimp [a] at this ⊢
      omega
  have hNeighborB :
      (SimpleGraph.pathGraph n).neighborSet b =
        {⟨n - 2, by omega⟩} := by
    ext x
    simp only [SimpleGraph.mem_neighborSet, SimpleGraph.pathGraph_adj,
      Set.mem_singleton_iff]
    constructor
    · intro h
      apply Fin.ext
      rcases h with h | h <;> dsimp [b] at h ⊢ <;> omega
    · intro h
      right
      have := congrArg Fin.val h
      dsimp [b] at this ⊢
      omega
  refine ⟨hab, ?_, ?_, ?_⟩
  · rw [hNeighborA, Set.ncard_singleton]
  · rw [hNeighborB, Set.ncard_singleton]
  · intro x hxa hxb
    have hxPos : 0 < x.val := by
      have hxNeZero : x.val ≠ 0 := by
        intro hx
        apply hxa
        apply Fin.ext
        dsimp [a]
        omega
      omega
    have hxSuccLt : x.val + 1 < n := by
      have hxLt := x.isLt
      have hxNeLast : x.val ≠ n - 1 := by
        intro hx
        apply hxb
        apply Fin.ext
        dsimp [b]
        omega
      omega
    let p : Fin n := ⟨x.val - 1, by omega⟩
    let s : Fin n := ⟨x.val + 1, hxSuccLt⟩
    have hps : p ≠ s := by
      intro h
      have := congrArg Fin.val h
      dsimp [p, s] at this
      omega
    have hNeighborX :
        (SimpleGraph.pathGraph n).neighborSet x = {p, s} := by
      ext y
      simp only [SimpleGraph.mem_neighborSet, SimpleGraph.pathGraph_adj,
        Set.mem_insert_iff, Set.mem_singleton_iff]
      constructor
      · intro h
        rcases h with h | h
        · right
          apply Fin.ext
          dsimp [s]
          omega
        · left
          apply Fin.ext
          dsimp [p]
          omega
      · intro h
        rcases h with h | h
        · right
          have := congrArg Fin.val h
          dsimp [p] at this
          omega
        · left
          have := congrArg Fin.val h
          dsimp [s] at this
          omega
    rw [hNeighborX, Set.ncard_pair hps]

/-- The canonical path family is included in `CertifiedNonprolific` for every
order at least two. -/
theorem pathGraph_certifiedNonprolific {n : ℕ} (hn : 2 ≤ n) :
    CertifiedNonprolific (SimpleGraph.pathGraph n) := by
  exact Or.inr <| Or.inr <| Or.inl
    ⟨⟨0, by omega⟩, ⟨n - 1, by omega⟩,
      pathGraph_pathDegreePattern hn⟩

/-- Every nonempty canonical path, including its one-vertex base case, is in
the certified nonprolific family. -/
theorem pathGraph_certifiedNonprolific_of_pos {n : ℕ} (hn : 0 < n) :
    CertifiedNonprolific (SimpleGraph.pathGraph n) := by
  cases n with
  | zero => omega
  | succ n =>
      cases n with
      | zero =>
          left
          have hGraph :
              SimpleGraph.pathGraph 1 = k1Graph :=
            Subsingleton.elim _ _
          rw [hGraph]
          exact ⟨.refl⟩
      | succ n =>
          exact pathGraph_certifiedNonprolific (by omega)

/-- Any graph classified up to isomorphism as a canonical path of order at
least two receives the structural certificate expected by the rigidity
theorem. -/
theorem certifiedNonprolific_of_isomorphic_pathGraph
    {X : Type*} [Finite X] (G : SimpleGraph X) {n : ℕ} (hn : 2 ≤ n)
    (hIso : Nonempty (G ≃g SimpleGraph.pathGraph n)) :
    CertifiedNonprolific G := by
  obtain ⟨e⟩ := hIso
  exact Or.inr <| Or.inr <| Or.inl
    ⟨e.symm ⟨0, by omega⟩, e.symm ⟨n - 1, by omega⟩,
      pathDegreePattern_of_iso e.symm (pathGraph_pathDegreePattern hn)⟩

/-- Up-to-isomorphism version covering every nonempty canonical path. -/
theorem certifiedNonprolific_of_isomorphic_nonempty_pathGraph
    {X : Type*} [Finite X] (G : SimpleGraph X) {n : ℕ} (hn : 0 < n)
    (hIso : Nonempty (G ≃g SimpleGraph.pathGraph n)) :
    CertifiedNonprolific G := by
  cases n with
  | zero => omega
  | succ n =>
      cases n with
      | zero =>
          obtain ⟨e⟩ := hIso
          left
          have hGraph :
              SimpleGraph.pathGraph 1 = k1Graph :=
            Subsingleton.elim _ _
          rw [hGraph] at e
          exact ⟨e⟩
      | succ n =>
          exact certifiedNonprolific_of_isomorphic_pathGraph G
            (by omega) hIso

/-- Every canonical simple cycle (orders at least three) is two-regular. -/
theorem cycleGraph_twoRegular {n : ℕ} (hn : 3 ≤ n) :
    TwoRegular (SimpleGraph.cycleGraph n) := by
  intro x
  rw [← Set.fintypeCard_eq_ncard,
    SimpleGraph.card_neighborSet_eq_degree]
  exact cycleGraph_degree_eq_two_of_three_le hn x

/-- Any graph classified up to isomorphism as a canonical simple cycle has
the structural two-regular certificate. -/
theorem certifiedNonprolific_of_isomorphic_cycleGraph
    {X : Type*} [Finite X] (G : SimpleGraph X) {n : ℕ} (hn : 3 ≤ n)
    (hIso : Nonempty (G ≃g SimpleGraph.cycleGraph n)) :
    CertifiedNonprolific G := by
  obtain ⟨e⟩ := hIso
  exact Or.inr <| Or.inr <| Or.inr <| Or.inl
    (twoRegular_of_iso e.symm (cycleGraph_twoRegular hn))

/-- The usual up-to-isomorphism definition of the connected nonprolific
families: a nonempty path, a simple cycle, or the claw. -/
def IsCanonicalNonprolific {X : Type*} [Finite X]
    (G : SimpleGraph X) : Prop :=
  (∃ n, 0 < n ∧ Nonempty (G ≃g SimpleGraph.pathGraph n)) ∨
    (∃ n, 3 ≤ n ∧ Nonempty (G ≃g SimpleGraph.cycleGraph n)) ∨
      Nonempty (G ≃g clawGraph)

/-- The canonical path/cycle/claw classification supplies exactly the
structural certificate consumed by the checked nonprolific rigidity proof. -/
theorem certifiedNonprolific_of_canonical
    {X : Type*} [Finite X] (G : SimpleGraph X)
    (h : IsCanonicalNonprolific G) : CertifiedNonprolific G := by
  rcases h with ⟨n, hn, hIso⟩ | ⟨n, hn, hIso⟩ | hClaw
  · exact certifiedNonprolific_of_isomorphic_nonempty_pathGraph G hn hIso
  · exact certifiedNonprolific_of_isomorphic_cycleGraph G hn hIso
  · exact Or.inr <| Or.inr <| Or.inr <| Or.inr hClaw

end ILGTower.NonprolificClassification
