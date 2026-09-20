import ILGTower.Theorem.ConnectedOrderCriterion
import ILGTower.Theorem.HardPrefixes

/-!
# The exact-depth hierarchy on connected nonpath graphs

Nonpath connected roots have nonempty connected iterates. Every positive
line level is claw-free, so the proved one-step backward-transfer theorem
has no exception there. The original root step also holds when both roots
are not claws. Strict witnesses are supplied by the checked hard-prefix
and identification arguments on regular graphs.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.ConnectedDepthHierarchy

open ILGProof.PairRefinement ILGProof.BackwardTransfer
open ConnectedOrderCriterion RegularDepthHierarchy Counting

universe u v

local instance (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex := Classical.decEq _
local instance (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj := Classical.decRel _
local instance (n : Nat) : DecidableRel (SimpleGraph.pathGraph n).Adj := Classical.decRel _

/-- The connected domain on which no iterate disappears. -/
def ConnectedNonpath (G : FiniteSimpleGraph.{u}) : Prop :=
  G.graph.Connected ∧ ∀ n, ¬ Nonempty (G.graph ≃g SimpleGraph.pathGraph n)

theorem iterated_nonempty (G : FiniteSimpleGraph.{u}) (hG : ConnectedNonpath G)
    (r : Nat) : Nonempty (G.iteratedLineGraph r).Vertex := by
  by_contra h
  obtain ⟨n, _hn, hPath⟩ := isomorphic_path_of_empty_iterate G hG.1 r
    (not_nonempty_iff.mp h)
  exact hG.2 n hPath

theorem iterated_connected (G : FiniteSimpleGraph.{u}) (hG : ConnectedNonpath G)
    (r : Nat) : (G.iteratedLineGraph r).graph.Connected :=
  ProlificGrowthReduction.iteratedLineGraph_connected_of_connected_of_nonempty
    G hG.1 r (iterated_nonempty G hG r)

/-- Positive-depth 3-WL equivalence always descends on connected nonpaths. -/
theorem level_equivalent_of_succ
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : ConnectedNonpath G) (hH : ConnectedNonpath H)
    (r : Nat) (hr : 1 ≤ r)
    (hSucc : LevelThreeWLEquivalent (r + 1) G H) :
    LevelThreeWLEquivalent r G H := by
  cases r with
  | zero => omega
  | succ r =>
      have hBack := connected_backward
        (G.iteratedLineGraph (r + 1)) (H.iteratedLineGraph (r + 1))
        (iterated_connected G hG _) (iterated_connected H hH _) hSucc
      rcases hBack with h | h | h
      · exact h
      · exact False.elim (line_not_isomorphic_claw (H.iteratedLineGraph r) h.2)
      · exact False.elim (line_not_isomorphic_claw (G.iteratedLineGraph r) h.1)

/-- At the root, excluding claws removes the only possible reconstruction loss. -/
theorem root_equivalent_of_line_of_not_claw
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : G.graph.Connected) (hH : H.graph.Connected)
    (hGC : ¬ Nonempty (G.graph ≃g clawGraph))
    (hHC : ¬ Nonempty (H.graph ≃g clawGraph))
    (hLine : LevelThreeWLEquivalent 1 G H) : ThreeWLEquivalent G H := by
  rcases connected_backward G H hG hH hLine with h | h | h
  · exact h
  · exact False.elim (hHC h.2)
  · exact False.elim (hGC h.1)

/-- The first vertex of a nonempty path has degree at most one. -/
theorem path_endpoint_degree_le_one (n : Nat) (hn : 0 < n) :
    (SimpleGraph.pathGraph n).degree ⟨0, hn⟩ ≤ 1 := by
  classical
  change ((SimpleGraph.pathGraph n).neighborFinset ⟨0, hn⟩).card ≤ 1
  apply Finset.card_le_one.mpr
  intro x hx y hy
  have hax := SimpleGraph.pathGraph_adj.mp ((SimpleGraph.mem_neighborFinset _ _ _).mp hx)
  have hay := SimpleGraph.pathGraph_adj.mp ((SimpleGraph.mem_neighborFinset _ _ _).mp hy)
  apply Fin.ext
  simp only at hax hay
  omega

/-- The regular witnesses used for strictness are connected nonpaths. -/
theorem connectedNonpath_of_regular
    (G : FiniteSimpleGraph.{u}) (hG : ConnectedRegularAtLeastThree G) :
    ConnectedNonpath G := by
  refine ⟨hG.1, ?_⟩
  intro n hPath
  obtain ⟨e⟩ := hPath
  obtain ⟨x⟩ := hG.1.nonempty
  have hn : 0 < n := Nat.zero_lt_of_lt (e x).isLt
  let z : Fin n := ⟨0, hn⟩
  have hDeg := e.degree_eq (e.symm z)
  rw [e.apply_symm_apply] at hDeg
  have hLower := minDegreeAtLeast_three hG (e.symm z)
  have hUpper := path_endpoint_degree_le_one n hn
  change (SimpleGraph.pathGraph n).degree z ≤ 1 at hUpper
  omega

/-- Each consecutive exact-depth relation is strictly finer, witnessed even
by connected regular graphs. The only premises are published graph and logic results. -/
theorem strict_hierarchy
    (hOtto : OttoInterpretationTransfer) (hWL : ThreeWLCharacterization)
    (hCFI : LinearCubicCFILowerBound)
    (hWhitney : ∀ X Y : FiniteSimpleGraph.{0},
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y) :
    ∀ r, ∃ G H : FiniteSimpleGraph.{0},
      ConnectedNonpath G ∧ ConnectedNonpath H ∧
      LevelThreeWLEquivalent r G H ∧ ¬ LevelThreeWLEquivalent (r + 1) G H := by
  intro r
  obtain ⟨G, H, hG, hH, hPrefix, hNext⟩ :=
    HardPrefixes.strict_hierarchy hOtto hWL hCFI hWhitney r
  refine ⟨G, H, connectedNonpath_of_regular G hG, connectedNonpath_of_regular H hH,
    hPrefix r (Nat.le_refl r), ?_⟩
  intro hTop
  apply hNext
  intro s hs
  exact DepthHierarchyBookkeeping.lower_of_descendingOn
    descendingOn_connectedRegularAtLeastThree hs hG hH hTop

end ILGTower.ConnectedDepthHierarchy
