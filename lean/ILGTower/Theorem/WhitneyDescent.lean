import ILGTower.Graph.HighDegreeTail
import ILGTower.Theorem.ConditionalReduction
import ILGTower.Theorem.HighDegreeLineRoot

/-!
# Exception-free Whitney descent from a high-degree tail

Whitney's connected line-root theorem has one exceptional unordered pair:
the triangle and the claw have isomorphic line graphs.  In the tower proof,
that exception cannot occur below a tail of minimum degree at least five,
because every later line graph of either exceptional root is a triangle.

This module formalizes that logical step.  The classical Whitney dichotomy is
kept as an explicit theorem argument (it is not currently in mathlib), while
all iteration, persistence of the exceptional pair, and the final degree
contradiction are checked here.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower
namespace WhitneyDescent

open ILGProof.PairRefinement
open NestedCenterBlocks
open FiniteSimpleGraph

universe u v

/-- The packaged concrete triangle used in the Whitney exception. -/
def triangle : FiniteSimpleGraph :=
  { Vertex := Fin 3
    graph := k3Graph
    vertexFintype := inferInstance }

/-- The packaged concrete claw used in the Whitney exception. -/
def claw : FiniteSimpleGraph :=
  { Vertex := Fin 4
    graph := clawGraph
    vertexFintype := inferInstance }

/-- The triangle is fixed, up to isomorphism, by one line transformation. -/
theorem triangle_lineGraph_isomorphic_triangle :
    triangle.lineGraph.Isomorphic triangle := by
  change Nonempty (k3Graph.lineGraph ≃g k3Graph)
  exact LineGeometry.k3_lineGraph_isomorphic_k3

/-- The line graph of the claw is a triangle. -/
theorem claw_lineGraph_isomorphic_triangle :
    claw.lineGraph.Isomorphic triangle := by
  change Nonempty (clawGraph.lineGraph ≃g k3Graph)
  exact LineGeometry.claw_lineGraph_isomorphic_k3

/-- Every iterated line graph of the triangle is again a triangle up to
isomorphism. -/
theorem triangle_iteratedLineGraph_isomorphic (r : Nat) :
    (triangle.iteratedLineGraph r).Isomorphic triangle := by
  induction r with
  | zero => exact isomorphic_refl triangle
  | succ r ih =>
      rw [iteratedLineGraph_succ]
      exact ih.lineGraph.trans triangle_lineGraph_isomorphic_triangle

/-- Every positive iterated line graph of the claw is a triangle up to
isomorphism. -/
theorem claw_iteratedLineGraph_succ_isomorphic (r : Nat) :
    (claw.iteratedLineGraph (r + 1)).Isomorphic triangle := by
  induction r with
  | zero => simpa using claw_lineGraph_isomorphic_triangle
  | succ r ih =>
      rw [iteratedLineGraph_succ]
      exact ih.lineGraph.trans triangle_lineGraph_isomorphic_triangle

/-- The unique unordered nonisomorphic pair in Whitney's connected
line-root theorem. -/
def IsWhitneyExceptional (G : FiniteSimpleGraph.{u})
    (H : FiniteSimpleGraph.{v}) : Prop :=
  (G.Isomorphic triangle ∧ H.Isomorphic claw) ∨
    (G.Isomorphic claw ∧ H.Isomorphic triangle)

/-- A graph isomorphic to a triangle remains so at every line depth. -/
theorem iteratedLineGraph_isomorphic_triangle_of_isomorphic_triangle
    {G : FiniteSimpleGraph.{u}} (hG : G.Isomorphic triangle) (r : Nat) :
    (G.iteratedLineGraph r).Isomorphic triangle :=
  (hG.iteratedLineGraph r).trans
    (triangle_iteratedLineGraph_isomorphic r)

/-- A graph isomorphic to a claw has a triangle at every positive line
depth. -/
theorem iteratedLineGraph_succ_isomorphic_triangle_of_isomorphic_claw
    {G : FiniteSimpleGraph.{u}} (hG : G.Isomorphic claw) (r : Nat) :
    (G.iteratedLineGraph (r + 1)).Isomorphic triangle :=
  (hG.iteratedLineGraph (r + 1)).trans
    (claw_iteratedLineGraph_succ_isomorphic r)

/-- If an exceptional Whitney pair occurs at level `r < R`, the left tower
at level `R` is a triangle. -/
theorem tail_isomorphic_triangle_of_whitneyExceptional
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    {r R : Nat} (hrR : r < R)
    (hExceptional : IsWhitneyExceptional
      (G.iteratedLineGraph r) (H.iteratedLineGraph r)) :
    (G.iteratedLineGraph R).Isomorphic triangle := by
  let d := R - r
  have hrle : r ≤ R := Nat.le_of_lt hrR
  have hrd : r + d = R := Nat.add_sub_of_le hrle
  rcases hExceptional with hExceptional | hExceptional
  · have hTail :=
      iteratedLineGraph_isomorphic_triangle_of_isomorphic_triangle
        hExceptional.1 d
    rw [← hrd, iteratedLineGraph_add]
    exact hTail
  · have hdpos : 0 < d := Nat.sub_pos_of_lt hrR
    obtain ⟨q, hq⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hdpos)
    have hTail :=
      iteratedLineGraph_succ_isomorphic_triangle_of_isomorphic_claw
        hExceptional.1 q
    rw [← hrd, iteratedLineGraph_add, hq]
    exact hTail

/-- A graph isomorphic to the triangle cannot have pointwise minimum degree
at least five. -/
theorem not_minDegree_five_of_isomorphic_triangle
    (G : FiniteSimpleGraph.{u}) (hIso : G.Isomorphic triangle) :
    ¬ MinDegreeAtLeast G 5 := by
  classical
  intro hDegree
  rcases hIso with ⟨e⟩
  let z : triangle.Vertex := (0 : Fin 3)
  have hFive : 5 ≤ G.graph.degree (e.symm z) := hDegree (e.symm z)
  have hDegreeEq :
      triangle.graph.degree (e (e.symm z)) =
        G.graph.degree (e.symm z) :=
    e.degree_eq (e.symm z)
  rw [e.apply_symm_apply] at hDegreeEq
  have hTriangleDegree : triangle.graph.degree z = 2 := by
    have hz : triangle.graph.IsUniversal z := by
      change (⊤ : SimpleGraph (Fin 3)).IsUniversal (0 : Fin 3)
      exact SimpleGraph.IsUniversal.top
    have hd := (triangle.graph.degree_eq_card_sub_one z).2 hz
    have hcard : Fintype.card triangle.Vertex = 3 := by
      change Fintype.card (Fin 3) = 3
      simp
    calc
      triangle.graph.degree z = Fintype.card triangle.Vertex - 1 := hd
      _ = 2 := by rw [hcard]
  omega

/-- **High-tail Whitney descent.**  Suppose every inverse-line step satisfies
the classical Whitney dichotomy: the roots are isomorphic, or they are the
triangle--claw pair.  An isomorphism at level `R`, together with minimum
degree at least five there, descends all the way to the roots.

Only the left tail degree bound is needed to exclude the symmetric
exception. -/
theorem isomorphic_of_highDegree_tail_of_whitney_dichotomy
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat)
    (hTail : (G.iteratedLineGraph R).Isomorphic
      (H.iteratedLineGraph R))
    (hDegreeG : MinDegreeAtLeast (G.iteratedLineGraph R) 5)
    (hWhitney : ∀ r, r < R →
      (G.iteratedLineGraph (r + 1)).Isomorphic
          (H.iteratedLineGraph (r + 1)) →
        (G.iteratedLineGraph r).Isomorphic
            (H.iteratedLineGraph r) ∨
          IsWhitneyExceptional (G.iteratedLineGraph r)
            (H.iteratedLineGraph r)) :
    G.Isomorphic H := by
  apply isomorphic_of_tail_of_levelwise_descent G H R hTail
  intro r hr hLine
  rcases hWhitney r hr hLine with hIso | hExceptional
  · exact hIso
  · exact False.elim <|
      not_minDegree_five_of_isomorphic_triangle
        (G.iteratedLineGraph R)
        (tail_isomorphic_triangle_of_whitneyExceptional
          G H hr hExceptional) hDegreeG

/-- Descent through a high-degree segment is unconditional.  If level `s`
has minimum degree five on both sides, an isomorphism at any later common
depth first descends to level `s` by the intrinsic centre-quotient theorem.
The classical Whitney dichotomy is needed only for the finite prefix strictly
below `s`. -/
theorem isomorphic_of_later_tail_of_highDegree_stage_of_prefix_whitney
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (s d : Nat)
    (hTail : (G.iteratedLineGraph (s + d)).Isomorphic
      (H.iteratedLineGraph (s + d)))
    (hDegreeG : MinDegreeAtLeast (G.iteratedLineGraph s) 5)
    (hDegreeH : MinDegreeAtLeast (H.iteratedLineGraph s) 5)
    (hWhitney : ∀ r, r < s →
      (G.iteratedLineGraph (r + 1)).Isomorphic
          (H.iteratedLineGraph (r + 1)) →
        (G.iteratedLineGraph r).Isomorphic
            (H.iteratedLineGraph r) ∨
          IsWhitneyExceptional (G.iteratedLineGraph r)
            (H.iteratedLineGraph r)) :
    G.Isomorphic H := by
  have hStageTail :
      ((G.iteratedLineGraph s).iteratedLineGraph d).Isomorphic
        ((H.iteratedLineGraph s).iteratedLineGraph d) := by
    simpa only [iteratedLineGraph_add] using hTail
  have hStageIso :
      (G.iteratedLineGraph s).Isomorphic (H.iteratedLineGraph s) :=
    ILGTower.HighDegreeLineRoot.FiniteSimpleGraph.isomorphic_of_iteratedLineGraph_isomorphic
        (G.iteratedLineGraph s) (H.iteratedLineGraph s)
        hDegreeG hDegreeH d hStageTail
  exact isomorphic_of_highDegree_tail_of_whitney_dichotomy
    G H s hStageIso hDegreeG hWhitney

/-- All-depth refinement equivalence plus an explicit complete high-degree
tail theorem and the Whitney dichotomy imply root isomorphism.  Compared with
`isomorphic_of_allDepth_of_tail_completeness`, no independent levelwise
descent premise remains: the high-degree tail rules out Whitney's sole
exception. -/
theorem isomorphic_of_allDepth_of_highDegree_tail_completeness
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat)
    (hAll : AllDepthThreeWLEquivalent G H)
    (hDegreeG : MinDegreeAtLeast (G.iteratedLineGraph R) 5)
    (hTailComplete :
      AllDepthThreeWLEquivalent (G.iteratedLineGraph R)
          (H.iteratedLineGraph R) →
        (G.iteratedLineGraph R).Isomorphic
          (H.iteratedLineGraph R))
    (hWhitney : ∀ r, r < R →
      (G.iteratedLineGraph (r + 1)).Isomorphic
          (H.iteratedLineGraph (r + 1)) →
        (G.iteratedLineGraph r).Isomorphic
            (H.iteratedLineGraph r) ∨
          IsWhitneyExceptional (G.iteratedLineGraph r)
            (H.iteratedLineGraph r)) :
    G.Isomorphic H := by
  apply isomorphic_of_highDegree_tail_of_whitney_dichotomy
    G H R (hTailComplete (hAll.shift R)) hDegreeG hWhitney

/-- If both original roots have minimum degree five, complete recognition at
one later tail level implies root isomorphism with no Whitney premise. -/
theorem isomorphic_of_allDepth_of_highDegree_root_completeness
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat)
    (hAll : AllDepthThreeWLEquivalent G H)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hTailComplete :
      AllDepthThreeWLEquivalent (G.iteratedLineGraph R)
          (H.iteratedLineGraph R) →
        (G.iteratedLineGraph R).Isomorphic
          (H.iteratedLineGraph R)) :
    G.Isomorphic H := by
  apply ILGTower.HighDegreeLineRoot.FiniteSimpleGraph.isomorphic_of_iteratedLineGraph_isomorphic
    G H hDegreeG hDegreeH R
  exact hTailComplete (hAll.shift R)

end WhitneyDescent
end ILGTower
