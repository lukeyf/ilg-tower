import ILGTower.Graph.LineGeometry
import ILGTower.Theorem.DepthHierarchyBookkeeping

/-!
# Strict depth bookkeeping on the connected regular domain

The hierarchy argument in the paper is run on connected regular finite
graphs of degree at least three.  This file specializes the abstract
bookkeeping in `DepthHierarchyBookkeeping` to that literal domain.

The graph-theoretic work needed for the specialization is checked here:

* a connected `d`-regular graph with `3 ≤ d` has an edge;
* its packaged line graph is connected and `(2 * d - 2)`-regular;
* every graph in the domain is Whitney-general, since neither the triangle
  nor the claw can be regular of degree at least three;
* therefore the checked one-step paper-3-WL backward-transfer theorem gives
  exact-depth descent at every level of the line tower.

The final theorem consequently exposes only the two genuinely substantive
paper inputs: all-depth rigidity on this domain and finite-depth survivors
inside this domain.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower
namespace RegularDepthHierarchy

open ILGProof.PairRefinement
open scoped Sym2

universe u v

local instance packagedVertexDecidableEq
    (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

/-- The paper's local hierarchy domain: connected finite graphs that are
regular of some degree at least three. -/
def ConnectedRegularAtLeastThree (G : FiniteSimpleGraph.{u}) : Prop :=
  G.graph.Connected ∧
    ∃ d : Nat, 3 ≤ d ∧ G.graph.IsRegularOfDegree d

/-- Membership in the regular domain supplies a pointwise degree-three
lower bound. -/
theorem minDegreeAtLeast_three
    {G : FiniteSimpleGraph.{u}}
    (hG : ConnectedRegularAtLeastThree G) :
    FiniteSimpleGraph.MinimumDegreeAtLeast 3 G := by
  rcases hG.2 with ⟨d, hd, hRegular⟩
  intro x
  rw [hRegular x]
  exact hd

/-- A member of the regular domain has at least one edge. -/
theorem edgeSet_nonempty
    {G : FiniteSimpleGraph.{u}}
    (hG : ConnectedRegularAtLeastThree G) :
    G.graph.edgeSet.Nonempty := by
  rcases hG with ⟨hConnected, d, hd, hRegular⟩
  obtain ⟨x⟩ := hConnected.nonempty
  have hx : 0 < G.graph.degree x := by
    rw [hRegular x]
    omega
  obtain ⟨y, hxy⟩ := (G.graph.degree_pos_iff_exists_adj x).mp hx
  exact ⟨s(x, y), hxy⟩

/-- The numerical degree is independent of the finite enumeration chosen
for the same neighbor subtype. -/
private theorem degree_eq_of_neighborFintypes
    {Z : Type u} (F : SimpleGraph Z) (z : Z)
    (i j : Fintype (F.neighborSet z)) :
    @SimpleGraph.degree Z F z i = @SimpleGraph.degree Z F z j := by
  calc
    @SimpleGraph.degree Z F z i = @Fintype.card (F.neighborSet z) i :=
      (@SimpleGraph.card_neighborSet_eq_degree Z F z i).symm
    _ = @Fintype.card (F.neighborSet z) j :=
      @Fintype.card_congr _ _ i j (Equiv.refl _)
    _ = @SimpleGraph.degree Z F z j :=
      @SimpleGraph.card_neighborSet_eq_degree Z F z j

/-- Exact regularity recurrence for the packaged line graph. -/
theorem lineGraph_isRegularOfDegree
    (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hRegular : G.graph.IsRegularOfDegree d) :
    G.lineGraph.graph.IsRegularOfDegree (2 * d - 2) := by
  intro e
  rcases e with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ x y =>
      change G.graph.Adj x y at hedge
      let edgeVertex : G.graph.edgeSet := ⟨s(x, y), hedge⟩
      let sourceNeighborFintype :
          Fintype (G.graph.lineGraph.neighborSet edgeVertex) := by
        letI : DecidableRel G.graph.lineGraph.Adj :=
          ILGProof.PairRefinement.lineGraphAdjDecidable G.graph
        infer_instance
      have hRawFormula :
          @SimpleGraph.degree G.graph.edgeSet G.graph.lineGraph edgeVertex
              sourceNeighborFintype =
            G.graph.degree x + G.graph.degree y - 2 := by
        simpa only [edgeVertex, sourceNeighborFintype] using
          (LineGeometry.lineGraph_degree_mk G.graph hedge)
      have hFormula :
          G.lineGraph.graph.degree ⟨s(x, y), hedge⟩ =
            G.graph.degree x + G.graph.degree y - 2 := by
        calc
          G.lineGraph.graph.degree ⟨s(x, y), hedge⟩ =
              @SimpleGraph.degree G.graph.edgeSet G.graph.lineGraph edgeVertex
                sourceNeighborFintype := by
            apply degree_eq_of_neighborFintypes
          _ = G.graph.degree x + G.graph.degree y - 2 := hRawFormula
      rw [hFormula, hRegular x, hRegular y]
      omega

/-- Connected regular graphs of degree at least three are closed under the
packaged line-graph operation.  The new regular degree is `2 * d - 2`. -/
theorem lineGraph_closed
    (G : FiniteSimpleGraph.{u})
    (hG : ConnectedRegularAtLeastThree G) :
    ConnectedRegularAtLeastThree G.lineGraph := by
  rcases hG with ⟨hConnected, d, hd, hRegular⟩
  have hEdge : G.graph.edgeSet.Nonempty := by
    apply edgeSet_nonempty
    exact ⟨hConnected, d, hd, hRegular⟩
  refine ⟨LineGeometry.FiniteSimpleGraph.lineGraph_connected
      G hConnected hEdge, 2 * d - 2, ?_, ?_⟩
  · omega
  · exact lineGraph_isRegularOfDegree G d hRegular

/-- Every iterated line graph of a graph in the regular domain remains in
that domain. -/
theorem iteratedLineGraph_closed
    (G : FiniteSimpleGraph.{u})
    (hG : ConnectedRegularAtLeastThree G) :
    ∀ r, ConnectedRegularAtLeastThree (G.iteratedLineGraph r) := by
  intro r
  induction r with
  | zero => simpa using hG
  | succ r ih =>
      simpa only [FiniteSimpleGraph.iteratedLineGraph_succ] using
        lineGraph_closed (G.iteratedLineGraph r) ih

/-- Regular degree at least three rules out both exceptional roots in the
checked one-step backward-transfer theorem. -/
theorem whitneyGeneral
    {G : FiniteSimpleGraph.{u}}
    (hG : ConnectedRegularAtLeastThree G) :
    WhitneyGeneral G.graph := by
  rcases hG with ⟨hConnected, d, hd, hRegular⟩
  refine ⟨hConnected, ?_, ?_⟩
  · rintro ⟨e⟩
    let z : Fin 3 := 0
    have hDegreeEq :
        k3Graph.degree (e (e.symm z)) =
          G.graph.degree (e.symm z) :=
      e.degree_eq (e.symm z)
    rw [e.apply_symm_apply, hRegular (e.symm z)] at hDegreeEq
    have hTriangleDegree : k3Graph.degree z = 2 := by
      decide +kernel
    omega
  · letI : DecidableRel clawGraph.Adj := clawGraphAdjDecidable
    rintro ⟨e⟩
    let z : Fin 4 := 1
    have hDegreeEq :
        clawGraph.degree (e (e.symm z)) =
          G.graph.degree (e.symm z) :=
      e.degree_eq (e.symm z)
    rw [e.apply_symm_apply, hRegular (e.symm z)] at hDegreeEq
    have hClawLeafDegree : clawGraph.degree z = 1 := by
      decide +kernel
    omega

/-- On the connected regular degree-three domain, exact-depth paper-3-WL
equivalence descends by one level.  This is a direct application of the
checked backward-transfer theorem; domain closure supplies Whitney-generality
at the requested tower level. -/
theorem levelThreeWLEquivalent_of_succ
    (r : Nat) (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : ConnectedRegularAtLeastThree G)
    (hH : ConnectedRegularAtLeastThree H)
    (hSucc : LevelThreeWLEquivalent (r + 1) G H) :
    LevelThreeWLEquivalent r G H := by
  exact levelThreeWLEquivalent_of_succ_of_whitneyGeneral
    G H r
    (whitneyGeneral (iteratedLineGraph_closed G hG r))
    (whitneyGeneral (iteratedLineGraph_closed H hH r))
    hSucc

/-- The exact-depth relations are descending on the paper's connected
regular local domain. -/
theorem descendingOn_connectedRegularAtLeastThree :
    DepthHierarchyBookkeeping.DescendingOn
      ConnectedRegularAtLeastThree
      (fun r G H ↦ LevelThreeWLEquivalent r G H) := by
  intro r G H hG hH hSucc
  exact levelThreeWLEquivalent_of_succ r G H hG hH hSucc

/-- **Strict cumulative hierarchy on the paper's local domain.**  Closure
and exact-depth descent are discharged internally.  The only remaining
premises are all-depth rigidity and the finite-depth survivor construction,
both restricted to connected regular graphs of degree at least three. -/
theorem cumulativeThreeWLEquivalent_strict
    (hRigid : ∀ (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{u}),
      ConnectedRegularAtLeastThree G →
      ConnectedRegularAtLeastThree H →
      AllDepthThreeWLEquivalent G H → G.Isomorphic H)
    (hSurvivor : ∀ r, ∃ (G : FiniteSimpleGraph.{u})
        (H : FiniteSimpleGraph.{u}),
      ConnectedRegularAtLeastThree G ∧
      ConnectedRegularAtLeastThree H ∧
      ¬ G.Isomorphic H ∧ LevelThreeWLEquivalent r G H) :
    ∀ r, ∃ (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{u}),
      ConnectedRegularAtLeastThree G ∧
      ConnectedRegularAtLeastThree H ∧
      CumulativeThreeWLEquivalent r G H ∧
        ¬ CumulativeThreeWLEquivalent (r + 1) G H := by
  exact DepthHierarchyBookkeeping.cumulativeThreeWLEquivalent_strict_on_lineClosed
    ConnectedRegularAtLeastThree lineGraph_closed
    levelThreeWLEquivalent_of_succ hRigid hSurvivor

end RegularDepthHierarchy
end ILGTower
