import ILGProof.BackwardTransfer.ResidualContext
import ILGTower.Graph.LineGeometry
import ILGTower.Graph.NestedCenterBlocks

/-!
# Residual graph conditions at even tower levels

This module supplies the graph-theoretic part of a residual context at a
current even line-graph level.  A connected graph of minimum degree at least
four is neither a Whitney exception nor one of the four directly resolved
roots.  Along the tower, a degree-five prefix rooted at `G.lineGraph` controls
the odd level immediately before each positive even level.  Connectedness and
edge nonemptiness are propagated explicitly, so none of these degree bounds
is used vacuously on an empty carrier.

At level zero no root minimum-degree assertion is available or needed: the
existing root residual context supplies the Whitney and directly-resolved
conditions verbatim.  This file deliberately does not construct a current
`ResidualContext`, because current line-graph refinement equivalence is an
independent input.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenLevelResidualConditions

open scoped Sym2

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement
open ILGTower.NestedCenterBlocks

universe u v w

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## High degree excludes every named small root -/

/-- A graph whose degrees are all at least four cannot be isomorphic to a
graph having a specified vertex of degree below four. -/
private theorem not_iso_of_minDegree_four
    {Z : Type u} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (hDegree : ∀ z, 4 ≤ K.degree z)
    {W : Type v} [Fintype W] [DecidableEq W]
    (F : SimpleGraph W) [DecidableRel F.Adj]
    (w : W) (hw : F.degree w < 4) :
    ¬ Nonempty (K ≃g F) := by
  rintro ⟨e⟩
  have hFour : 4 ≤ F.degree w := by
    calc
      4 ≤ K.degree (e.symm w) := hDegree (e.symm w)
      _ = F.degree (e (e.symm w)) := (e.degree_eq (e.symm w)).symm
      _ = F.degree w := by rw [e.apply_symm_apply]
  omega

/-- Connectedness and minimum degree at least four imply the two exclusions
in the paper's Whitney-general condition. -/
theorem whitneyGeneral_of_connected_minDegree_four
    {Z : Type u} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (hConnected : K.Connected)
    (hDegree : ∀ z, 4 ≤ K.degree z) :
    WhitneyGeneral K := by
  refine ⟨hConnected, ?_, ?_⟩
  · exact not_iso_of_minDegree_four K hDegree k3Graph 0 (by decide)
  · exact not_iso_of_minDegree_four K hDegree clawGraph 1 (by decide)

/-- Minimum degree at least four excludes all four directly resolved roots. -/
theorem not_isDirectlyResolvedRoot_of_minDegree_four
    {Z : Type u} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (hDegree : ∀ z, 4 ≤ K.degree z) :
    ¬ IsDirectlyResolvedRoot K := by
  rintro (hK1 | hK2 | hPaw | hDiamond)
  · exact (not_iso_of_minDegree_four K hDegree k1Graph 0 (by decide)) hK1
  · exact (not_iso_of_minDegree_four K hDegree k2Graph 0 (by decide)) hK2
  · exact (not_iso_of_minDegree_four K hDegree pawGraph 3 (by decide)) hPaw
  · exact
      (not_iso_of_minDegree_four K hDegree diamondGraph 2 (by decide)) hDiamond

/-! ## Propagation through the even tower -/

/-- Even levels of a line-graph root are the line graphs of the corresponding
even levels of the original root. -/
private theorem evenLevel_lineGraph_eq
    (G : FiniteSimpleGraph.{u}) : ∀ m,
    evenLevel G.lineGraph m = (evenLevel G m).lineGraph := by
  intro m
  induction m with
  | zero => rfl
  | succ m ih =>
      simpa only [evenLevel_succ] using
        congrArg (fun K : FiniteSimpleGraph.{u} ↦ K.lineGraph.lineGraph) ih

/-- Convert a nonempty edge subtype into nonemptiness of the underlying edge
set, as expected by the line-graph connectedness theorem. -/
private theorem edgeSet_nonempty
    (K : FiniteSimpleGraph.{u})
    (hEdge : Nonempty K.graph.edgeSet) :
    K.graph.edgeSet.Nonempty := by
  obtain ⟨e⟩ := hEdge
  exact ⟨e.1, e.2⟩

/-- The numerical degree is independent of the chosen finite enumeration of
the same neighbor subtype.  This small bridge is needed because packaged
graphs use a uniform classical adjacency decision, whereas the raw line-graph
API installs its explicit line-adjacency decision procedure. -/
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

/-- A nonempty finite graph of minimum degree at least one has an edge. -/
private theorem nonempty_edgeSet_of_minDegree_one
    (K : FiniteSimpleGraph.{u})
    (hVertex : Nonempty K.Vertex)
    (hDegree : MinDegreeAtLeast K 1) :
    Nonempty K.graph.edgeSet := by
  obtain ⟨x⟩ := hVertex
  have hx : 0 < K.graph.degree x :=
    lt_of_lt_of_le Nat.zero_lt_one (hDegree x)
  obtain ⟨y, hxy⟩ := (K.graph.degree_pos_iff_exists_adj x).mp hx
  exact ⟨⟨s(x, y), hxy⟩⟩

/-- A degree-five bound on a graph gives degree at least four on its line
graph.  The stronger pointwise bound delivered by the proof is eight. -/
private theorem lineGraph_minDegree_four_of_five
    (K : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast K 5) :
    MinDegreeAtLeast K.lineGraph 4 := by
  intro e
  rcases e with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ x y =>
      change K.graph.Adj x y at hedge
      let edgeVertex : K.graph.edgeSet := ⟨s(x, y), hedge⟩
      let sourceNeighborFintype :
          Fintype (K.graph.lineGraph.neighborSet edgeVertex) := by
        letI : DecidableRel K.graph.lineGraph.Adj :=
          ILGProof.PairRefinement.lineGraphAdjDecidable K.graph
        infer_instance
      have hRawFormula :
          @SimpleGraph.degree K.graph.edgeSet K.graph.lineGraph edgeVertex
              sourceNeighborFintype =
            K.graph.degree x + K.graph.degree y - 2 := by
        simpa only [edgeVertex, sourceNeighborFintype] using
          (ILGTower.LineGeometry.lineGraph_degree_mk K.graph hedge)
      have hFormula :
          K.lineGraph.graph.degree ⟨s(x, y), hedge⟩ =
            K.graph.degree x + K.graph.degree y - 2 := by
        calc
          K.lineGraph.graph.degree ⟨s(x, y), hedge⟩ =
              @SimpleGraph.degree K.graph.edgeSet K.graph.lineGraph edgeVertex
                sourceNeighborFintype := by
            apply degree_eq_of_neighborFintypes
          _ = K.graph.degree x + K.graph.degree y - 2 := hRawFormula
      rw [hFormula]
      have hx := hDegree x
      have hy := hDegree y
      omega

/-- Connectedness, edge nonemptiness, and positive-level degree four propagate
to the `m`th even level from a degree-five prefix on the odd levels.

The disjunction in the last component is intentional: at `m = 0` there is no
degree hypothesis on the root. -/
theorem evenGraph_propagation_of_linePrefix
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (hConnected : G.graph.Connected)
    (hEdge : Nonempty G.graph.edgeSet)
    (Pline : Prefix G.lineGraph m 5) :
    (evenGraph G m).Connected ∧
      Nonempty (evenGraph G m).edgeSet ∧
      (m = 0 ∨ MinDegreeAtLeast (evenLevel G m) 4) := by
  induction m with
  | zero =>
      exact ⟨hConnected, hEdge, Or.inl rfl⟩
  | succ m ih =>
      have Pprevious : Prefix G.lineGraph m 5 := {
        minDegree := fun i hi ↦
          Pline.minDegree i (Nat.lt_trans hi (Nat.lt_succ_self m)) }
      obtain ⟨hEvenConnected, hEvenEdge, _hEvenDegree⟩ := ih Pprevious
      have hOddDegree :
          MinDegreeAtLeast (evenLevel G m).lineGraph 5 := by
        rw [← evenLevel_lineGraph_eq G m]
        exact Pline.levelDegree (Nat.lt_succ_self m)
      have hOddConnected :
          ((evenLevel G m).lineGraph).graph.Connected :=
        ILGTower.LineGeometry.FiniteSimpleGraph.lineGraph_connected
          (evenLevel G m) hEvenConnected
          (edgeSet_nonempty (evenLevel G m) hEvenEdge)
      have hOddVertex : Nonempty ((evenLevel G m).lineGraph).Vertex :=
        hEvenEdge
      have hOddEdge :
          Nonempty ((evenLevel G m).lineGraph).graph.edgeSet :=
        nonempty_edgeSet_of_minDegree_one (evenLevel G m).lineGraph hOddVertex
          (fun x ↦ le_trans (by omega) (hOddDegree x))
      have hCurrentConnected :
          ((evenLevel G m).lineGraph.lineGraph).graph.Connected :=
        ILGTower.LineGeometry.FiniteSimpleGraph.lineGraph_connected
          (evenLevel G m).lineGraph hOddConnected
          (edgeSet_nonempty (evenLevel G m).lineGraph hOddEdge)
      have hCurrentDegree :
          MinDegreeAtLeast (evenLevel G m).lineGraph.lineGraph 4 :=
        lineGraph_minDegree_four_of_five (evenLevel G m).lineGraph hOddDegree
      have hCurrentVertex :
          Nonempty ((evenLevel G m).lineGraph.lineGraph).Vertex :=
        hOddEdge
      have hCurrentEdge :
          Nonempty ((evenLevel G m).lineGraph.lineGraph).graph.edgeSet :=
        nonempty_edgeSet_of_minDegree_one
          (evenLevel G m).lineGraph.lineGraph hCurrentVertex
          (fun x ↦ le_trans (by omega) (hCurrentDegree x))
      exact ⟨hCurrentConnected, hCurrentEdge, Or.inr hCurrentDegree⟩

/-! ## The graph-theoretic current residual premises -/

/-- A root residual context and degree-five odd prefixes supply all four
graph-theoretic premises for a residual context on the current even levels.
Current line-graph refinement equivalence remains a separate obligation.

At level zero this returns the root context fields directly.  At every
positive level it uses the propagated connectedness and degree-four bound. -/
theorem evenGraph_residualConditions_of_rootContext_linePrefixes
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (RootCtxt : ResidualContext G.graph H.graph)
    (m : ℕ)
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5) :
    WhitneyGeneral (evenGraph G m) ∧
      WhitneyGeneral (evenGraph H m) ∧
      ¬ (IsDirectlyResolvedRoot (evenGraph G m) ∨
        IsDirectlyResolvedRoot (evenGraph H m)) := by
  cases m with
  | zero =>
      exact ⟨RootCtxt.whitneyG, RootCtxt.whitneyH, fun h ↦
        h.elim RootCtxt.notDirectG RootCtxt.notDirectH⟩
  | succ m =>
      obtain ⟨hConnectedG, _hEdgeG, hDegreeG⟩ :=
        evenGraph_propagation_of_linePrefix G (m + 1)
          RootCtxt.connectedG RootCtxt.edgeSet_nonempty_G PlineG
      obtain ⟨hConnectedH, _hEdgeH, hDegreeH⟩ :=
        evenGraph_propagation_of_linePrefix H (m + 1)
          RootCtxt.connectedH RootCtxt.edgeSet_nonempty_H PlineH
      rcases hDegreeG with hzeroG | hDegreeG
      · omega
      rcases hDegreeH with hzeroH | hDegreeH
      · omega
      have hWhitneyG :=
        whitneyGeneral_of_connected_minDegree_four
          (evenGraph G (m + 1)) hConnectedG hDegreeG
      have hWhitneyH :=
        whitneyGeneral_of_connected_minDegree_four
          (evenGraph H (m + 1)) hConnectedH hDegreeH
      have hNotDirectG :=
        not_isDirectlyResolvedRoot_of_minDegree_four
          (evenGraph G (m + 1)) hDegreeG
      have hNotDirectH :=
        not_isDirectlyResolvedRoot_of_minDegree_four
          (evenGraph H (m + 1)) hDegreeH
      exact ⟨hWhitneyG, hWhitneyH, fun h ↦
        h.elim hNotDirectG hNotDirectH⟩

end ILGTower.EvenLevelResidualConditions
