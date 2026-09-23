import ILGProof.BackwardTransfer.ConnectedCompletion
import ILGProof.PairRefinement.ComponentwiseReassembly
import ILGTower.WL.ExceptionalComponentMultiplicity
import ILGTower.WL.PathComponentMultiplicity
import ILGTower.WL.SurvivingComponentTrace

/-!
# Backward transfer with the exact information lost by a line graph

The connected backward-transfer theorem of Yang (2026) has only the
triangle/claw ambiguity.
For disconnected graphs, components without an edge disappear as well.
This module assembles connected transfer using exact finite component
multiplicities; it does not assume a graph-specific descent principle.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.AllGraphBackwardTransfer

open ILGProof.BackwardTransfer ILGProof.PairRefinement ILGProof.Framework
open ComponentParabolicMatching LineComponentCorrespondence
open ExceptionalComponentMultiplicity PathComponentMultiplicity

universe u v w

local instance (G : FiniteSimpleGraph.{w}) : DecidableEq G.Vertex := Classical.decEq _
local instance (G : FiniteSimpleGraph.{w}) : DecidableRel G.graph.Adj := Classical.decRel _
local instance (G : FiniteSimpleGraph.{w}) : Fintype G.graph.ConnectedComponent :=
  Fintype.ofFinite _
local instance {A : Type w} [Finite A] (p : A → Prop) : Fintype {a // p a} :=
  Fintype.ofFinite _

/-- Reassemble a matching of all component signatures, including repeated
components, using the disjoint-sum congruence of Yang (2026). -/
theorem threeWLEquivalent_of_component_matching
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (e : G.graph.ConnectedComponent ≃ H.graph.ConnectedComponent)
    (h : ∀ K, ThreeWLEquivalent (componentGraph G K) (componentGraph H (e K))) :
    ThreeWLEquivalent G H := by
  apply (stableGraphTupleRefinementEquivalent_iff_exact G.graph H.graph).2
  apply tupleThreeEquivalent_of_pairRefinementEquivalent
  apply ComponentwiseReassembly.exactGraphPairRefinementEquivalent_of_component_toSimpleGraphs
    G.graph H.graph e
  intro K
  exact IsolatedVertexInvariant.exactPairEquivalent_of_threeWLEquivalent (h K)

/-- Finite sets of equal size and with equally large distinguished subsets
admit an equivalence preserving the distinguished predicate. -/
private theorem exists_predicate_equiv
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    (p : A → Prop) (q : B → Prop)
    (hCard : Fintype.card A = Fintype.card B)
    (hSub : Fintype.card {a // p a} = Fintype.card {b // q b}) :
    ∃ e : A ≃ B, ∀ a, p a ↔ q (e a) := by
  classical
  let ep : {a // p a} ≃ {b // q b} := Fintype.equivOfCardEq hSub
  let en : {a // ¬p a} ≃ {b // ¬q b} := Fintype.equivOfCardEq (by
    simp only [Fintype.card_subtype_compl, hCard, hSub])
  let e := (Equiv.sumCompl p).symm.trans
    ((Equiv.sumCongr ep en).trans (Equiv.sumCompl q))
  refine ⟨e, ?_⟩
  intro a
  by_cases ha : p a
  · have he : e a = (ep ⟨a, ha⟩).1 := by
      simp [e, Equiv.sumCompl_symm_apply_of_pos ha]
    rw [he]
    exact iff_of_true ha (ep ⟨a, ha⟩).2
  · have he : e a = (en ⟨a, ha⟩).1 := by
      simp [e, Equiv.sumCompl_symm_apply_of_neg ha]
    rw [he]
    exact iff_of_false ha (en ⟨a, ha⟩).2

/-- A component that vanishes in one line step is exactly a one-vertex path. -/
theorem not_hasEdge_iff_pathOne
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent) :
    ¬RootComponentHasEdge G.graph K ↔
      Nonempty (K.toSimpleGraph ≃g SimpleGraph.pathGraph 1) := by
  classical
  have hPath : SimpleGraph.pathGraph 1 = k1Graph := Subsingleton.elim _ _
  rw [hPath]
  constructor
  · intro hNo
    apply connected_iso_k1_of_card_edgeSet_eq_zero K.toSimpleGraph
      (componentGraph_connected G K)
    apply Fintype.card_eq_zero_iff.mpr
    refine ⟨fun e ↦ hNo ?_⟩
    exact FixedComponentTowerMatching.rootComponentHasEdge_of_componentGraph_edgeSet_nonempty
      G K ⟨e.1, e.2⟩
  · rintro ⟨e⟩ hEdge
    obtain ⟨f, hf⟩ :=
      SurvivingComponentTrace.componentGraph_edgeSet_nonempty_of_rootComponentHasEdge G K hEdge
    let target := e.mapEdgeSet ⟨f, hf⟩
    have hEmpty : Fintype.card k1Graph.edgeSet = 0 := by decide
    exact (Fintype.card_eq_zero_iff.mp hEmpty).false target

private theorem hasEdge_of_claw
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (h : Nonempty (K.toSimpleGraph ≃g clawGraph)) :
    RootComponentHasEdge G.graph K := by
  classical
  obtain ⟨e⟩ := h
  have hPos : 0 < Fintype.card K.toSimpleGraph.edgeSet := by
    rw [Fintype.card_congr e.mapEdgeSet]
    decide
  obtain ⟨f⟩ := Fintype.card_pos_iff.mp hPos
  exact FixedComponentTowerMatching.rootComponentHasEdge_of_componentGraph_edgeSet_nonempty
    G K ⟨f.1, f.2⟩

/-- Restricting claw components to the surviving carrier does not change
their multiplicity. -/
private def edgefulClawEquiv (G : FiniteSimpleGraph.{u}) :
    {K : EdgefulRootComponent G.graph // Nonempty (K.1.toSimpleGraph ≃g clawGraph)} ≃
      ClawComponent G where
  toFun K := ⟨K.1.1, K.2⟩
  invFun K := ⟨⟨K.1, hasEdge_of_claw G K.1 K.2⟩, K.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

private def Exceptional (G : FiniteSimpleGraph.{u})
    (K : EdgefulRootComponent G.graph) : Prop :=
  Nonempty (K.1.toSimpleGraph ≃g k3Graph) ∨
    Nonempty (K.1.toSimpleGraph ≃g clawGraph)

private theorem exceptional_iff_of_lineThreeWL
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (K : EdgefulRootComponent G.graph) (L : EdgefulRootComponent H.graph)
    (h : LevelThreeWLEquivalent 1 (componentGraph G K.1) (componentGraph H L.1)) :
    Exceptional G K ↔ Exceptional H L := by
  classical
  have hPair := IsolatedVertexInvariant.exactPairEquivalent_of_threeWLEquivalent h
  constructor
  · exact whitneyExceptional_of_connected_of_linePairEquivalent
      K.1.toSimpleGraph L.1.toSimpleGraph (componentGraph_connected H L.1) hPair
  · exact whitneyExceptional_of_connected_of_linePairEquivalent
      L.1.toSimpleGraph K.1.toSimpleGraph (componentGraph_connected G K.1)
      (exactGraphPairRefinementEquivalent_symm hPair)

private def exceptionalClawEquiv (G : FiniteSimpleGraph.{u}) :
    {K : {K : EdgefulRootComponent G.graph // Exceptional G K} //
      Nonempty (K.1.1.toSimpleGraph ≃g clawGraph)} ≃ ClawComponent G :=
  ({ toFun := fun K ↦ ⟨K.1.1, K.2⟩
     invFun := fun K ↦ ⟨⟨K.1, Or.inr K.2⟩, K.2⟩
     left_inv := fun _ ↦ rfl
     right_inv := fun _ ↦ rfl } :
    {K : {K : EdgefulRootComponent G.graph // Exceptional G K} //
      Nonempty (K.1.1.toSimpleGraph ≃g clawGraph)} ≃
      {K : EdgefulRootComponent G.graph // Nonempty (K.1.toSimpleGraph ≃g clawGraph)}).trans
        (edgefulClawEquiv G)

/-- Equality of line signatures matches all surviving root components.  The
only possibly wrong matches are triangle/claw pairs; the claw multiplicity
lets us rematch that finite exceptional block without disturbing the rest. -/
theorem exists_edgeful_component_matching
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hLine : ThreeWLEquivalent G.lineGraph H.lineGraph)
    (hClaw : clawComponentMultiplicity G = clawComponentMultiplicity H) :
    ∃ e : EdgefulRootComponent G.graph ≃ EdgefulRootComponent H.graph,
      ∀ K, ThreeWLEquivalent (componentGraph G K.1) (componentGraph H (e K).1) := by
  classical
  obtain ⟨m, hm⟩ := hasPerfectMatching_edgefulRootComponents_levelOne G H hLine
  have hExc : ∀ K, Exceptional G K ↔ Exceptional H (m K) :=
    fun K ↦ exceptional_iff_of_lineThreeWL G H K (m K) (hm K)
  let oldExc := m.subtypeEquiv hExc
  have hExcCard := Fintype.card_congr oldExc
  have hClawCard :
      Fintype.card {K : {K : EdgefulRootComponent G.graph // Exceptional G K} //
        Nonempty (K.1.1.toSimpleGraph ≃g clawGraph)} =
      Fintype.card {L : {L : EdgefulRootComponent H.graph // Exceptional H L} //
        Nonempty (L.1.1.toSimpleGraph ≃g clawGraph)} := by
    calc
      _ = clawComponentMultiplicity G := Fintype.card_congr (exceptionalClawEquiv G)
      _ = clawComponentMultiplicity H := hClaw
      _ = _ := (Fintype.card_congr (exceptionalClawEquiv H)).symm
  obtain ⟨eExc, heExc⟩ := exists_predicate_equiv
    (fun K : {K : EdgefulRootComponent G.graph // Exceptional G K} ↦
      Nonempty (K.1.1.toSimpleGraph ≃g clawGraph))
    (fun L : {L : EdgefulRootComponent H.graph // Exceptional H L} ↦
      Nonempty (L.1.1.toSimpleGraph ≃g clawGraph)) hExcCard hClawCard
  let eOrd : {K : EdgefulRootComponent G.graph // ¬Exceptional G K} ≃
      {L : EdgefulRootComponent H.graph // ¬Exceptional H L} :=
    m.subtypeEquiv (fun K ↦ not_congr (hExc K))
  let e := (Equiv.sumCompl (Exceptional G)).symm.trans
    ((Equiv.sumCongr eExc eOrd).trans (Equiv.sumCompl (Exceptional H)))
  refine ⟨e, ?_⟩
  intro K
  by_cases hK : Exceptional G K
  · have he : e K = (eExc ⟨K, hK⟩).1 := by
      simp [e, Equiv.sumCompl_symm_apply_of_pos hK]
    rw [he]
    by_cases hKC : Nonempty (K.1.toSimpleGraph ≃g clawGraph)
    · have hLC := (heExc ⟨K, hK⟩).mp hKC
      exact ThreeWLEquivalent.of_iso (hKC.some.trans hLC.some.symm)
    · have hKT : Nonempty (K.1.toSimpleGraph ≃g k3Graph) := hK.resolve_right hKC
      have hLC : ¬Nonempty ((eExc ⟨K, hK⟩).1.1.toSimpleGraph ≃g clawGraph) :=
        fun h ↦ hKC ((heExc ⟨K, hK⟩).mpr h)
      have hLT : Nonempty ((eExc ⟨K, hK⟩).1.1.toSimpleGraph ≃g k3Graph) :=
        (eExc ⟨K, hK⟩).2.resolve_right hLC
      exact ThreeWLEquivalent.of_iso (hKT.some.trans hLT.some.symm)
  · have he : e K = m K := by
      simp [e, eOrd, Equiv.sumCompl_symm_apply_of_neg hK]
    rw [he]
    have hL : ¬Exceptional H (m K) := fun h ↦ hK ((hExc K).mpr h)
    apply threeWLEquivalent_of_lineGraph_of_whitneyGeneral
      (componentGraph G K.1) (componentGraph H (m K).1)
    · exact ⟨componentGraph_connected G K.1,
        fun h ↦ hK (Or.inl h), fun h ↦ hK (Or.inr h)⟩
    · exact ⟨componentGraph_connected H (m K).1,
        fun h ↦ hL (Or.inl h), fun h ↦ hL (Or.inr h)⟩
    · exact hm K

private def noEdgeEquivPathOne (G : FiniteSimpleGraph.{u}) :
    {K : G.graph.ConnectedComponent // ¬RootComponentHasEdge G.graph K} ≃
      PathComponent G 1 :=
  (Equiv.refl G.graph.ConnectedComponent).subtypeEquiv (not_hasEdge_iff_pathOne G)

/-- **All-graph one-step backward transfer.**  A line signature plus the
exact numbers of isolated and claw components determines the root
paper-3-WL signature.  The one-vertex path count is the isolate count. -/
theorem threeWLEquivalent_of_line_and_loss_counts
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hLine : ThreeWLEquivalent G.lineGraph H.lineGraph)
    (hIsolated : pathComponentMultiplicity G 1 = pathComponentMultiplicity H 1)
    (hClaw : clawComponentMultiplicity G = clawComponentMultiplicity H) :
    ThreeWLEquivalent G H := by
  classical
  obtain ⟨eEdge, heEdge⟩ := exists_edgeful_component_matching G H hLine hClaw
  let eIso : {K : G.graph.ConnectedComponent // ¬RootComponentHasEdge G.graph K} ≃
      {K : H.graph.ConnectedComponent // ¬RootComponentHasEdge H.graph K} :=
    Fintype.equivOfCardEq (by
      calc
        _ = pathComponentMultiplicity G 1 := Fintype.card_congr (noEdgeEquivPathOne G)
        _ = pathComponentMultiplicity H 1 := hIsolated
        _ = _ := (Fintype.card_congr (noEdgeEquivPathOne H)).symm)
  let e := (Equiv.sumCompl (RootComponentHasEdge G.graph)).symm.trans
    ((Equiv.sumCongr eEdge eIso).trans (Equiv.sumCompl (RootComponentHasEdge H.graph)))
  apply threeWLEquivalent_of_component_matching G H e
  intro K
  by_cases hK : RootComponentHasEdge G.graph K
  · have he : e K = (eEdge ⟨K, hK⟩).1 := by
      simp [e, Equiv.sumCompl_symm_apply_of_pos hK]
    rw [he]
    exact heEdge ⟨K, hK⟩
  · have he : e K = (eIso ⟨K, hK⟩).1 := by
      simp [e, Equiv.sumCompl_symm_apply_of_neg hK]
    rw [he]
    have hLeft := (not_hasEdge_iff_pathOne G K).mp hK
    have hRight := (not_hasEdge_iff_pathOne H (eIso ⟨K, hK⟩).1).mp (eIso ⟨K, hK⟩).2
    exact ThreeWLEquivalent.of_iso (hLeft.some.trans hRight.some.symm)

/-- Conditional on equal line signatures, the two lost multiplicities are
both necessary and sufficient. -/
theorem threeWLEquivalent_iff_loss_counts_of_line
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hLine : ThreeWLEquivalent G.lineGraph H.lineGraph) :
    ThreeWLEquivalent G H ↔
      pathComponentMultiplicity G 1 = pathComponentMultiplicity H 1 ∧
        clawComponentMultiplicity G = clawComponentMultiplicity H := by
  constructor
  · intro h
    exact ⟨pathComponentMultiplicity_eq_of_threeWLEquivalent h 1 (by omega),
      clawComponentMultiplicity_eq_of_threeWLEquivalent h⟩
  · rintro ⟨hI, hC⟩
    exact threeWLEquivalent_of_line_and_loss_counts G H hLine hI hC

end ILGTower.AllGraphBackwardTransfer
