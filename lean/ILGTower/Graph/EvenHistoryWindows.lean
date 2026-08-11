import ILGTower.Graph.NestedCenterBlocks
import ILGTower.Graph.ShortestPathHistory
import ILGTower.Graph.CenterArmGeometry

/-!
# Even histories as two-step root-support windows

The endpoint recurrence is formulated on the recursively typed even carriers

`G, L²(G), L⁴(G), ...`,

whereas ancestry support is formulated on the literal depth carrier
`L^r(G)`.  This file supplies the missing graph-semantic adapter.  It gives
an explicit equivalence between the two carriers, transports root support to
the even family, and proves the exact two-parent and three-history window
identities across one even transition.

The three histories in a successor window are its source outer history, its
centre history, and its target outer history.  The two odd-depth parents have
supports `centre ∪ source` and `centre ∪ target`, respectively, so the
successor has support `source ∪ centre ∪ target`.  These are finset
equalities, not merely inclusions or cardinality bounds.

Finset support deliberately forgets ancestry multiplicity.  The identities
below therefore do not yet identify saturated source--centre--target supports
with three consecutive shortest-path windows, nor establish the `1, 2, 1`
coefficient and cancellation semantics of the endpoint stencil.  That
stronger geodesic-window alignment is a separate next step.

This module is entirely graph semantic.  It makes no coherent-algebra,
provenance, or Weisfeiler--Leman claim.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenHistoryWindows

open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.CenterArmGeometry
open ILGTower.LineHistorySupport
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks

universe u

local instance evenWindowVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance evenWindowAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Carrier-cast equivalences -/

private noncomputable def vertexCastEquiv
    {K H : FiniteSimpleGraph.{u}} (e : K = H) : K.Vertex ≃ H.Vertex :=
  Equiv.cast (congrArg FiniteSimpleGraph.Vertex e)

private noncomputable def lineTwoVertexCastEquiv
    {K H : FiniteSimpleGraph.{u}} (e : K = H) :
    K.lineGraph.lineGraph.Vertex ≃ H.lineGraph.lineGraph.Vertex :=
  Equiv.cast (congrArg FiniteSimpleGraph.Vertex
    (congrArg (fun J : FiniteSimpleGraph.{u} ↦
      J.lineGraph.lineGraph) e))

/-- Explicit carrier equivalence from the recursive even family to the
literal iterated-line carrier. -/
noncomputable def evenHistoryEquiv
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    EvenVertex G m ≃ LevelVertex G (2 * m) :=
  vertexCastEquiv (evenLevel_eq_iteratedLineGraph G m)

@[simp]
theorem evenHistoryEquiv_zero_apply
    (G : FiniteSimpleGraph.{u}) (x : EvenVertex G 0) :
    evenHistoryEquiv G 0 x = x := rfl

@[simp]
theorem evenHistoryEquiv_zero_symm_apply
    (G : FiniteSimpleGraph.{u}) (x : LevelVertex G 0) :
    (evenHistoryEquiv G 0).symm x = x := rfl

/-- At a successor, the even carrier cast is the two-line lift of the
preceding carrier cast. -/
private theorem evenHistoryEquiv_succ_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    evenHistoryEquiv G (m + 1) h =
      lineTwoVertexCastEquiv (evenLevel_eq_iteratedLineGraph G m) h := by
  unfold evenHistoryEquiv vertexCastEquiv lineTwoVertexCastEquiv
  apply congrArg (fun e ↦ Equiv.cast e h)
  apply Subsingleton.elim

/-! ## Literal windows at depths `2m`, `2m+1`, and `2m+2` -/

/-- Centre history of a literal depth-`2m+2` window. -/
noncomputable def levelWindowCenter
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) : LevelVertex G (2 * m) :=
  center (levelGraph G (2 * m)) h

/-- Source outer history of a literal depth-`2m+2` window. -/
noncomputable def levelWindowSource
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) : LevelVertex G (2 * m) :=
  sourceOuterEndpoint (levelGraph G (2 * m)) h

/-- Target outer history of a literal depth-`2m+2` window. -/
noncomputable def levelWindowTarget
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) : LevelVertex G (2 * m) :=
  targetOuterEndpoint (levelGraph G (2 * m)) h

/-- Canonically oriented source parent at the intervening odd depth. -/
noncomputable def levelWindowSourceParent
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) : LevelVertex G (2 * m + 1) :=
  (orientedRootWedge (levelGraph G (2 * m)) h).source

/-- Canonically oriented target parent at the intervening odd depth. -/
noncomputable def levelWindowTargetParent
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) : LevelVertex G (2 * m + 1) :=
  (orientedRootWedge (levelGraph G (2 * m)) h).target

/-- The source odd parent has exactly the union of the centre and source
outer supports. -/
theorem rootSupport_levelWindowSourceParent
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) :
    rootSupport G (2 * m + 1) (levelWindowSourceParent G m h) =
      rootSupport G (2 * m) (levelWindowCenter G m h) ∪
        rootSupport G (2 * m) (levelWindowSource G m h) := by
  apply rootSupport_succ_of_eq_mk
  exact oriented_source_edge_eq (levelGraph G (2 * m)) h

/-- The target odd parent has exactly the union of the centre and target
outer supports. -/
theorem rootSupport_levelWindowTargetParent
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) :
    rootSupport G (2 * m + 1) (levelWindowTargetParent G m h) =
      rootSupport G (2 * m) (levelWindowCenter G m h) ∪
        rootSupport G (2 * m) (levelWindowTarget G m h) := by
  apply rootSupport_succ_of_eq_mk
  exact oriented_target_edge_eq (levelGraph G (2 * m)) h

/-- A depth-`2m+2` window is exactly the union of its two odd parents. -/
theorem rootSupport_levelWindow_parents
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) :
    rootSupport G (2 * m + 2) h =
      rootSupport G (2 * m + 1) (levelWindowSourceParent G m h) ∪
        rootSupport G (2 * m + 1) (levelWindowTargetParent G m h) := by
  apply rootSupport_succ_of_eq_mk
  exact (orientedRootWedge_pair (levelGraph G (2 * m)) h).symm

/-- **Sharp literal window identity.**  A two-step successor contains
exactly the three even-depth histories source--centre--target. -/
theorem rootSupport_levelWindow
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : LevelVertex G (2 * m + 2)) :
    rootSupport G (2 * m + 2) h =
      rootSupport G (2 * m) (levelWindowSource G m h) ∪
        rootSupport G (2 * m) (levelWindowCenter G m h) ∪
          rootSupport G (2 * m) (levelWindowTarget G m h) := by
  rw [rootSupport_levelWindow_parents,
    rootSupport_levelWindowSourceParent,
    rootSupport_levelWindowTargetParent]
  ext x
  simp only [Finset.mem_union]
  tauto

/-! ## Compatibility with the recursive even carrier -/

private theorem cast_center
    {K H : FiniteSimpleGraph.{u}} (e : K = H)
    (h : K.lineGraph.lineGraph.Vertex) :
    vertexCastEquiv e (center K.graph h) =
      center H.graph
        (lineTwoVertexCastEquiv e h) := by
  cases e
  rfl

private theorem cast_sourceOuterEndpoint
    {K H : FiniteSimpleGraph.{u}} (e : K = H)
    (h : K.lineGraph.lineGraph.Vertex) :
    vertexCastEquiv e (sourceOuterEndpoint K.graph h) =
      sourceOuterEndpoint H.graph
        (lineTwoVertexCastEquiv e h) := by
  cases e
  rfl

private theorem cast_targetOuterEndpoint
    {K H : FiniteSimpleGraph.{u}} (e : K = H)
    (h : K.lineGraph.lineGraph.Vertex) :
    vertexCastEquiv e (targetOuterEndpoint K.graph h) =
      targetOuterEndpoint H.graph
        (lineTwoVertexCastEquiv e h) := by
  cases e
  rfl

/-- The carrier adapter sends the recursive two-step centre to the literal
window centre. -/
@[simp]
theorem evenHistoryEquiv_evenCenterStep
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    evenHistoryEquiv G m (evenCenterStep G m h) =
      levelWindowCenter G m (evenHistoryEquiv G (m + 1) h) := by
  rw [evenHistoryEquiv_succ_apply]
  unfold evenHistoryEquiv levelWindowCenter evenCenterStep twoStepCenter
  exact cast_center (evenLevel_eq_iteratedLineGraph G m) h

/-- The carrier adapter sends the recursive source outer history to the
literal source outer history. -/
@[simp]
theorem evenHistoryEquiv_sourceOuterEndpoint
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    evenHistoryEquiv G m
        (sourceOuterEndpoint (evenGraph G m) h) =
      levelWindowSource G m (evenHistoryEquiv G (m + 1) h) := by
  rw [evenHistoryEquiv_succ_apply]
  unfold evenHistoryEquiv levelWindowSource
  exact cast_sourceOuterEndpoint (evenLevel_eq_iteratedLineGraph G m) h

/-- The carrier adapter sends the recursive target outer history to the
literal target outer history. -/
@[simp]
theorem evenHistoryEquiv_targetOuterEndpoint
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    evenHistoryEquiv G m
        (targetOuterEndpoint (evenGraph G m) h) =
      levelWindowTarget G m (evenHistoryEquiv G (m + 1) h) := by
  rw [evenHistoryEquiv_succ_apply]
  unfold evenHistoryEquiv levelWindowTarget
  exact cast_targetOuterEndpoint (evenLevel_eq_iteratedLineGraph G m) h

/-! ## Root support transported to even levels -/

/-- Positive root ancestry support of an even-level history, transported
through the explicit carrier equivalence. -/
noncomputable def evenRootSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) : Finset G.Vertex :=
  rootSupport G (2 * m) (evenHistoryEquiv G m h)

/-- Every transported even history has nonempty root support. -/
theorem evenRootSupport_nonempty
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) :
    (evenRootSupport G m h).Nonempty := by
  exact rootSupport_nonempty G (2 * m) (evenHistoryEquiv G m h)

/-- A level-`m` even history uses at most `2m+1` distinct root vertices. -/
theorem card_evenRootSupport_le_succ
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) :
    (evenRootSupport G m h).card ≤ 2 * m + 1 := by
  exact card_rootSupport_le_succ G (2 * m) (evenHistoryEquiv G m h)

/-- Any two root vertices in one even history are at root distance at most
its literal line depth `2m`. -/
theorem dist_le_evenDepth_of_mem_evenRootSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h) :
    G.graph.dist x y ≤ 2 * m := by
  exact dist_le_depth_of_mem_rootSupport G (2 * m)
    (evenHistoryEquiv G m h) hx hy

/-- If an even history contains a pair saturating the `2m` distance bound,
its transported support is exactly the vertex set of a shortest root path. -/
theorem exists_shortestPath_support_eq_evenRootSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m) :
    ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length = 2 * m ∧
        p.support.toFinset = evenRootSupport G m h := by
  exact exists_shortestPath_support_eq_rootSupport G (2 * m)
    (evenHistoryEquiv G m h) hx hy hDist

/-- Source parent of a recursive even successor, on the literal odd-depth
carrier. -/
noncomputable def evenSourceParent
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) : LevelVertex G (2 * m + 1) :=
  levelWindowSourceParent G m (evenHistoryEquiv G (m + 1) h)

/-- Target parent of a recursive even successor, on the literal odd-depth
carrier. -/
noncomputable def evenTargetParent
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) : LevelVertex G (2 * m + 1) :=
  levelWindowTargetParent G m (evenHistoryEquiv G (m + 1) h)

/-- The transported source-parent support is centre union source. -/
theorem rootSupport_evenSourceParent
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    rootSupport G (2 * m + 1) (evenSourceParent G m h) =
      evenRootSupport G m (evenCenterStep G m h) ∪
        evenRootSupport G m
          (sourceOuterEndpoint (evenGraph G m) h) := by
  unfold evenSourceParent evenRootSupport
  rw [rootSupport_levelWindowSourceParent,
    ← evenHistoryEquiv_evenCenterStep,
    ← evenHistoryEquiv_sourceOuterEndpoint]

/-- The transported target-parent support is centre union target. -/
theorem rootSupport_evenTargetParent
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    rootSupport G (2 * m + 1) (evenTargetParent G m h) =
      evenRootSupport G m (evenCenterStep G m h) ∪
        evenRootSupport G m
          (targetOuterEndpoint (evenGraph G m) h) := by
  unfold evenTargetParent evenRootSupport
  rw [rootSupport_levelWindowTargetParent,
    ← evenHistoryEquiv_evenCenterStep,
    ← evenHistoryEquiv_targetOuterEndpoint]

/-- A recursive even successor support is exactly the union of its two
transported odd parents. -/
theorem evenRootSupport_succ_parents
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    evenRootSupport G (m + 1) h =
      rootSupport G (2 * m + 1) (evenSourceParent G m h) ∪
          rootSupport G (2 * m + 1) (evenTargetParent G m h) := by
  unfold evenRootSupport evenSourceParent evenTargetParent
  change rootSupport G (2 * m + 2) (evenHistoryEquiv G (m + 1) h) = _
  exact rootSupport_levelWindow_parents G m (evenHistoryEquiv G (m + 1) h)

/-- **Sharp transported even-window identity.**  The root support of an
even successor is precisely source support union centre support union target
support. -/
theorem evenRootSupport_succ_window
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    evenRootSupport G (m + 1) h =
      evenRootSupport G m
          (sourceOuterEndpoint (evenGraph G m) h) ∪
        evenRootSupport G m (evenCenterStep G m h) ∪
          evenRootSupport G m
            (targetOuterEndpoint (evenGraph G m) h) := by
  unfold evenRootSupport
  change rootSupport G (2 * m + 2) (evenHistoryEquiv G (m + 1) h) = _
  rw [rootSupport_levelWindow,
    ← evenHistoryEquiv_sourceOuterEndpoint,
    ← evenHistoryEquiv_evenCenterStep,
    ← evenHistoryEquiv_targetOuterEndpoint]

end ILGTower.EvenHistoryWindows
