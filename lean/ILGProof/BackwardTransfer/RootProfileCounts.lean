import ILGProof.BackwardTransfer.RootProfiles

/-!
# Counting identities for root profiles

This file proves the two elementary counting laws used repeatedly in the
profile-recovery argument.  Star-profile coordinates partition the incident
edges of a root vertex, and the two endpoint dart profiles of an edge
partition every adjacent stable-relation row.  Both statements are additive
equalities in `Nat`.
-/

set_option autoImplicit false

namespace ILGProof.BackwardTransfer

open scoped BigOperators

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

variable {X C : Type*}
variable [Fintype X] [DecidableEq X] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-- Actual root edges incident with `u`, viewed as Mathlib incidence-set
elements.  This local equivalence lets the star count reuse the standard
degree theorem without depending on the later matrix-incidence layer. -/
private def profileIncidentEdgeEquiv (u : X) :
    {edge : G.edgeSet // u ∈ (edge.1 : Sym2 X)} ≃ G.incidenceSet u where
  toFun edge := ⟨edge.1.1, edge.1.2, edge.2⟩
  invFun edge := ⟨⟨edge.1, edge.2.1⟩, edge.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- The star-profile coordinates of a vertex sum to its root degree. -/
theorem sum_starProfile_eq_degree
    [Fintype C]
    (hEq : EqualityCompatible P) (u : X) :
    ∑ alpha : FiberColor P, starProfile G P u alpha = G.degree u := by
  classical
  let incident : Finset G.edgeSet :=
    Finset.univ.filter fun edge : G.edgeSet => u ∈ edge.1
  let fiberOf : G.edgeSet → FiberColor P :=
    fun edge => P.diagonalFiberColor hEq edge
  have hpartition := Finset.card_eq_sum_card_fiberwise
    (s := incident) (t := (Finset.univ : Finset (FiberColor P)))
    (f := fiberOf) (by simp)
  have hcoordinate (alpha : FiberColor P) :
      (incident.filter fun edge => fiberOf edge = alpha).card =
        starProfile G P u alpha := by
    apply congrArg Finset.card
    ext edge
    simp only [incident, fiberOf, Finset.mem_filter,
      Finset.mem_univ, true_and, mem_edgeFiber_iff]
    constructor
    · rintro ⟨hu, hfiber⟩
      exact ⟨congrArg Subtype.val hfiber, hu⟩
    · rintro ⟨hcolor, hu⟩
      refine ⟨hu, ?_⟩
      apply Subtype.ext
      exact hcolor
  have hincident : incident.card = G.degree u := by
    calc
      incident.card = Fintype.card
          {edge : G.edgeSet // u ∈ (edge.1 : Sym2 X)} := by
        exact (Fintype.card_subtype
          (fun edge : G.edgeSet => u ∈ (edge.1 : Sym2 X))).symm
      _ = Fintype.card (G.incidenceSet u) :=
        Fintype.card_congr (profileIncidentEdgeEquiv G u)
      _ = G.degree u := G.card_incidenceSet_eq_degree u
  calc
    ∑ alpha : FiberColor P, starProfile G P u alpha =
        ∑ alpha : FiberColor P,
          (incident.filter fun edge => fiberOf edge = alpha).card := by
      apply Finset.sum_congr rfl
      intro alpha _
      exact (hcoordinate alpha).symm
    _ = incident.card := hpartition.symm
    _ = G.degree u := hincident

omit [DecidableEq X] in
/-- If a stable relation is an adjacent line-graph relation, every successor
of the root edge `uv` meets exactly one of `u` and `v`.  It meets at least one
because the two line vertices are adjacent, and cannot meet both because a
simple edge containing both `u` and `v` would be `uv` itself, while line-graph
adjacency requires distinct vertices. -/
theorem relationSuccessor_meets_exactlyOne_endpoint
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    {u v : X} (huv : G.Adj u v) (rho : C)
    (hrho : IsAdjacentLineColor G P rho)
    (other : G.edgeSet)
    (hcolor : P.color ⟨s(u, v), huv⟩ other = rho) :
    (u ∈ other.1 ∧ v ∉ other.1) ∨
      (v ∈ other.1 ∧ u ∉ other.1) := by
  let edge : G.edgeSet := ⟨s(u, v), huv⟩
  have hline : G.lineGraph.Adj edge other := by
    apply (hAdj.iff_of_color_eq ?_).mpr hrho
    exact hcolor.trans (P.color_representative rho).symm
  obtain ⟨hne, shared, hsharedEdge, hsharedOther⟩ :=
    SimpleGraph.lineGraph_adj_iff_exists.mp hline
  have hshared : shared = u ∨ shared = v := by
    simpa only [edge, Sym2.mem_iff] using hsharedEdge
  have hnotBoth : ¬(u ∈ other.1 ∧ v ∈ other.1) := by
    rintro ⟨hu, hv⟩
    have hother : other.1 = s(u, v) :=
      (Sym2.mem_and_mem_iff huv.ne).mp ⟨hu, hv⟩
    apply hne
    apply Subtype.ext
    exact hother.symm
  rcases hshared with rfl | rfl
  · exact Or.inl ⟨hsharedOther, fun hv => hnotBoth ⟨hsharedOther, hv⟩⟩
  · exact Or.inr ⟨hsharedOther, fun hu => hnotBoth ⟨hu, hsharedOther⟩⟩

/-- **Endpoint-wing partition, equation (A.9), coordinatewise.**

For an adjacent stable relation `rho` leaving the diagonal fiber of the root
edge `uv`, the `rho`-row is the disjoint union of its `u`-wing and `v`-wing.
Thus the two dart-profile coordinates add to the common out-valency of
`rho`. -/
theorem dartProfile_add_eq_outValency
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    {u v : X} (huv : G.Adj u v) (rho : C)
    (hsource : P.sourceFiberColor hEq rho =
      P.diagonalFiberColor hEq ⟨s(u, v), huv⟩)
    (hrho : IsAdjacentLineColor G P rho) :
    dartProfile G P u ⟨s(u, v), huv⟩ rho +
        dartProfile G P v ⟨s(u, v), huv⟩ rho =
      P.outValency rho := by
  classical
  let edge : G.edgeSet := ⟨s(u, v), huv⟩
  let uWing : Finset G.edgeSet :=
    Finset.univ.filter fun other : G.edgeSet =>
      other ≠ edge ∧ u ∈ other.1 ∧ P.color edge other = rho
  let vWing : Finset G.edgeSet :=
    Finset.univ.filter fun other : G.edgeSet =>
      other ≠ edge ∧ v ∈ other.1 ∧ P.color edge other = rho
  let successors : Finset G.edgeSet :=
    Finset.univ.filter fun other : G.edgeSet => P.color edge other = rho
  have hunion : uWing ∪ vWing = successors := by
    ext other
    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ,
      true_and, uWing, vWing, successors]
    constructor
    · rintro (⟨_, _, hcolor⟩ | ⟨_, _, hcolor⟩) <;> exact hcolor
    · intro hcolor
      rcases relationSuccessor_meets_exactlyOne_endpoint G P hAdj huv rho
          hrho other hcolor with hu | hv
      · exact Or.inl ⟨by
          intro hother
          subst other
          apply hu.2
          exact Sym2.mem_iff.mpr (Or.inr rfl), hu.1, hcolor⟩
      · exact Or.inr ⟨by
          intro hother
          subst other
          apply hv.2
          exact Sym2.mem_iff.mpr (Or.inl rfl), hv.1, hcolor⟩
  have hdisjoint : Disjoint uWing vWing := by
    rw [Finset.disjoint_left]
    intro other huWing hvWing
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, uWing] at huWing
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, vWing] at hvWing
    have hother : other.1 = s(u, v) :=
      (Sym2.mem_and_mem_iff huv.ne).mp ⟨huWing.2.1, hvWing.2.1⟩
    exact huWing.1 (Subtype.ext hother)
  have hx : P.color edge edge = P.sourceColor rho := by
    have h := congrArg Subtype.val hsource
    exact h.symm
  calc
    dartProfile G P u ⟨s(u, v), huv⟩ rho +
          dartProfile G P v ⟨s(u, v), huv⟩ rho =
        uWing.card + vWing.card := by rfl
    _ = (uWing ∪ vWing).card :=
      (Finset.card_union_of_disjoint hdisjoint).symm
    _ = successors.card := congrArg Finset.card hunion
    _ = P.outValency rho :=
      (P.outValency_eq_card hSwap rho edge hx).symm

end ILGProof.BackwardTransfer
