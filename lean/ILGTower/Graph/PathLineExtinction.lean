import ILGTower.Theorem.AllGraphBackwardTransfer

/-!
# Canonical path loss under line transformation

The explicit path/line-path isomorphism and its converse identify exactly
which component disappears at each depth.  The converse uses the checked
connected backward-transfer theorem of Yang (2026) and path rigidity, rather than assuming a
general inverse-line-graph theorem.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.PathLineExtinction

open ILGProof.PairRefinement ILGProof.BackwardTransfer
open NonprolificClassification ComponentParabolicMatching
open LineComponentCorrespondence PathComponentMultiplicity

universe u v w

local instance (G : FiniteSimpleGraph.{w}) : DecidableEq G.Vertex := Classical.decEq _
local instance (G : FiniteSimpleGraph.{w}) : DecidableRel G.graph.Adj := Classical.decRel _
local instance (n : Nat) : DecidableRel (SimpleGraph.pathGraph n).Adj :=
  fun i j ↦ decidable_of_iff (i.val + 1 = j.val ∨ j.val + 1 = i.val)
    SimpleGraph.pathGraph_adj.symm

/-- The canonical finite path as a packaged graph. -/
def path (n : Nat) : FiniteSimpleGraph where
  Vertex := Fin n
  graph := SimpleGraph.pathGraph n
  vertexFintype := inferInstance

private def pathEdge (n : Nat) (i : Fin n) : (SimpleGraph.pathGraph (n + 1)).edgeSet :=
  ⟨s(i.castSucc, i.succ), SimpleGraph.pathGraph_adj.mpr (Or.inl rfl)⟩

private theorem pathEdge_injective (n : Nat) : Function.Injective (pathEdge n) := by
  intro i j h
  have he := congrArg Subtype.val h
  change s(i.castSucc, i.succ) = s(j.castSucc, j.succ) at he
  rcases Sym2.eq_iff.mp he with h | h
  · exact Fin.ext (congrArg (fun x : Fin (n + 1) ↦ x.val) h.1)
  · have h1 := congrArg Fin.val h.1
    have h2 := congrArg Fin.val h.2
    simp only [Fin.val_castSucc, Fin.val_succ] at h1 h2
    omega

private theorem pathEdge_surjective (n : Nat) : Function.Surjective (pathEdge n) := by
  intro e
  let a := e.1.out.1
  let b := e.1.out.2
  have hab : s(a, b) = e.1 := e.1.out_eq
  have ha : (SimpleGraph.pathGraph (n + 1)).Adj a b := by
    change s(a, b) ∈ (SimpleGraph.pathGraph (n + 1)).edgeSet
    rw [hab]
    exact e.2
  rcases SimpleGraph.pathGraph_adj.mp ha with ha | ha
  · let i : Fin n := ⟨a.val, by have := b.isLt; omega⟩
    refine ⟨i, Subtype.ext ?_⟩
    change s(i.castSucc, i.succ) = e.1
    rw [← hab]
    apply Sym2.eq_iff.mpr
    exact Or.inl ⟨Fin.ext rfl, Fin.ext ha⟩
  · let i : Fin n := ⟨b.val, by have := a.isLt; omega⟩
    refine ⟨i, Subtype.ext ?_⟩
    change s(i.castSucc, i.succ) = e.1
    rw [← hab]
    apply Sym2.eq_iff.mpr
    exact Or.inr ⟨Fin.ext rfl, Fin.ext ha⟩

/-- A line step sends the path on `n+1` vertices to the path on `n` vertices,
including the disappearing one-vertex path. -/
def pathLineIso (n : Nat) :
    SimpleGraph.pathGraph n ≃g (SimpleGraph.pathGraph (n + 1)).lineGraph where
  toEquiv := Equiv.ofBijective (pathEdge n) ⟨pathEdge_injective n, pathEdge_surjective n⟩
  map_rel_iff' := by
    intro i j
    change (SimpleGraph.pathGraph (n + 1)).lineGraph.Adj (pathEdge n i) (pathEdge n j) ↔ _
    rw [SimpleGraph.lineGraph_adj_iff_exists, SimpleGraph.pathGraph_adj]
    constructor
    · rintro ⟨hne, z, hzi, hzj⟩
      have hij : i ≠ j := fun h ↦ hne (congrArg (pathEdge n) h)
      change z ∈ s(i.castSucc, i.succ) at hzi
      change z ∈ s(j.castSucc, j.succ) at hzj
      simp only [Sym2.mem_iff] at hzi hzj
      have hval : i.val ≠ j.val := fun h ↦ hij (Fin.ext h)
      rcases hzi with hi | hi <;> rcases hzj with hj | hj
      all_goals
        have hv := congrArg Fin.val (hi.symm.trans hj)
        simp only [Fin.val_castSucc, Fin.val_succ] at hv
        omega
    · intro h
      have hij : i ≠ j := by
        intro he
        have := congrArg Fin.val he
        omega
      refine ⟨fun he ↦ hij (pathEdge_injective n he), ?_⟩
      rcases h with h | h
      · refine ⟨i.succ, ?_, ?_⟩
        · exact Sym2.mem_mk_right _ _
        · change i.succ ∈ s(j.castSucc, j.succ)
          have he : i.succ = j.castSucc := Fin.ext h
          rw [he]
          exact Sym2.mem_mk_left _ _
      · refine ⟨j.succ, ?_, ?_⟩
        · change j.succ ∈ s(i.castSucc, i.succ)
          have he : j.succ = i.castSucc := Fin.ext h
          rw [he]
          exact Sym2.mem_mk_left _ _
        · exact Sym2.mem_mk_right _ _

theorem pathGraph_not_isomorphic_triangle (n : Nat) :
    ¬Nonempty (SimpleGraph.pathGraph n ≃g k3Graph) := by
  classical
  rintro ⟨e⟩
  have hCard : n = 3 := by simpa using Fintype.card_congr e.toEquiv
  subst n
  have hDeg := e.degree_eq (0 : Fin 3)
  have hLeft : ∀ x : Fin 3, k3Graph.degree x = 2 := by decide
  have hRight : (SimpleGraph.pathGraph 3).degree (0 : Fin 3) = 1 := by decide
  rw [hLeft, hRight] at hDeg
  omega

theorem pathGraph_not_isomorphic_claw (n : Nat) :
    ¬Nonempty (SimpleGraph.pathGraph n ≃g clawGraph) := by
  classical
  rintro ⟨e⟩
  have hCard : n = 4 := by simpa using Fintype.card_congr e.toEquiv
  subst n
  have hDeg := e.degree_eq (e.symm (0 : Fin 4))
  rw [e.apply_symm_apply] at hDeg
  have hCenter : clawGraph.degree (0 : Fin 4) = 3 := by decide
  have hBound : ∀ x : Fin 4, (SimpleGraph.pathGraph 4).degree x ≤ 2 := by decide
  rw [hCenter] at hDeg
  have := hBound (e.symm (0 : Fin 4))
  omega

/-- The only connected root of a nonempty path line graph is the next
longer path.  Path rigidity closes the ordinary-WL conclusion supplied by
the connected backward-transfer theorem of Yang (2026). -/
theorem isomorphic_path_succ_of_lineGraph
    (G : FiniteSimpleGraph.{u}) (n : Nat) (hn : 0 < n)
    (hConnected : G.graph.Connected)
    (hLine : Nonempty (G.lineGraph.graph ≃g SimpleGraph.pathGraph n)) :
    Nonempty (G.graph ≃g SimpleGraph.pathGraph (n + 1)) := by
  classical
  let P := path (n + 1)
  have hPConnected : P.graph.Connected := SimpleGraph.pathGraph_connected n
  have hThreeLine : ThreeWLEquivalent G.lineGraph P.lineGraph :=
    ThreeWLEquivalent.of_iso (hLine.some.trans (pathLineIso n))
  have hPair := IsolatedVertexInvariant.exactPairEquivalent_of_threeWLEquivalent hThreeLine
  have hGGeneral : WhitneyGeneral G.graph := by
    refine ⟨hConnected, ?_, ?_⟩
    all_goals
      intro hExceptional
      have hExP := whitneyExceptional_of_connected_of_linePairEquivalent
        G.graph P.graph hPConnected hPair (by
          first | exact Or.inl hExceptional | exact Or.inr hExceptional)
      exact hExP.elim (pathGraph_not_isomorphic_triangle (n + 1))
        (pathGraph_not_isomorphic_claw (n + 1))
  have hPGeneral : WhitneyGeneral P.graph :=
    ⟨hPConnected, pathGraph_not_isomorphic_triangle (n + 1),
      pathGraph_not_isomorphic_claw (n + 1)⟩
  have hThree := threeWLEquivalent_of_lineGraph_of_whitneyGeneral
    G P hGGeneral hPGeneral hThreeLine
  exact isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific_either
    hThree hConnected hPConnected
    (Or.inr (pathGraph_certifiedNonprolific_of_pos (by omega)))

private theorem hasEdge_of_path_succ
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (n : Nat) (hn : 0 < n)
    (hPath : Nonempty (K.toSimpleGraph ≃g SimpleGraph.pathGraph (n + 1))) :
    RootComponentHasEdge G.graph K := by
  classical
  by_contra hNo
  have hOne := (AllGraphBackwardTransfer.not_hasEdge_iff_pathOne G K).mp hNo
  let e := hPath.some.symm.trans hOne.some
  have hCard : n + 1 = 1 := by simpa using Fintype.card_congr e.toEquiv
  omega

/-- Nonempty path components at one line level correspond bijectively,
including multiplicity, to the next-longer path components of its root. -/
def pathComponentLineEquiv
    (G : FiniteSimpleGraph.{u}) (n : Nat) (hn : 0 < n) :
    PathComponent G.lineGraph n ≃ PathComponent G (n + 1) := by
  classical
  let e := lineComponentEquivEdgefulRootComponent G.graph
  have hPredicate : ∀ D : G.lineGraph.graph.ConnectedComponent,
      Nonempty (D.toSimpleGraph ≃g SimpleGraph.pathGraph n) ↔
        Nonempty ((e D).1.toSimpleGraph ≃g SimpleGraph.pathGraph (n + 1)) := by
    intro D
    let K := e D
    have hCorr : correspondingLineComponent G K.1 K.2 = D := by
      change e.symm (e D) = D
      exact e.symm_apply_apply D
    have hNatural : K.1.toSimpleGraph.lineGraph ≃g D.toSimpleGraph := by
      change (componentGraph G K.1).lineGraph.graph ≃g (componentGraph G.lineGraph D).graph
      rw [← hCorr]
      exact componentLineCorrespondingIso G K.1 K.2
    constructor
    · intro hPath
      exact isomorphic_path_succ_of_lineGraph (componentGraph G K.1) n hn
        (componentGraph_connected G K.1) ⟨hNatural.trans hPath.some⟩
    · intro hPath
      exact ⟨hNatural.symm.trans (hPath.some.lineGraph.trans (pathLineIso n).symm)⟩
  let restricted : PathComponent G.lineGraph n ≃
      {K : EdgefulRootComponent G.graph //
        Nonempty (K.1.toSimpleGraph ≃g SimpleGraph.pathGraph (n + 1))} :=
    e.subtypeEquiv hPredicate
  let drop : {K : EdgefulRootComponent G.graph //
      Nonempty (K.1.toSimpleGraph ≃g SimpleGraph.pathGraph (n + 1))} ≃
        PathComponent G (n + 1) :=
    { toFun := fun K ↦ ⟨K.1.1, K.2⟩
      invFun := fun K ↦ ⟨⟨K.1, hasEdge_of_path_succ G K.1 n hn K.2⟩, K.2⟩
      left_inv := fun _ ↦ rfl
      right_inv := fun _ ↦ rfl }
  exact restricted.trans drop

theorem pathComponentMultiplicity_lineGraph
    (G : FiniteSimpleGraph.{u}) (n : Nat) (hn : 0 < n) :
    pathComponentMultiplicity G.lineGraph n = pathComponentMultiplicity G (n + 1) :=
  Fintype.card_congr (pathComponentLineEquiv G n hn)

/-- Exact path-extinction law at every depth. -/
theorem pathComponentMultiplicity_iteratedLineGraph
    (G : FiniteSimpleGraph.{u}) (r n : Nat) (hn : 0 < n) :
    pathComponentMultiplicity (G.iteratedLineGraph r) n =
      pathComponentMultiplicity G (n + r) := by
  induction r generalizing n with
  | zero => simp
  | succ r ih =>
      rw [FiniteSimpleGraph.iteratedLineGraph_succ,
        pathComponentMultiplicity_lineGraph _ n hn, ih (n + 1) (by omega)]
      congr 1
      omega

/-- Isolates at depth `r` are precisely root paths on `r+1` vertices. -/
theorem isolateMultiplicity_at_depth
    (G : FiniteSimpleGraph.{u}) (r : Nat) :
    pathComponentMultiplicity (G.iteratedLineGraph r) 1 =
      pathComponentMultiplicity G (r + 1) := by
  simpa only [Nat.add_comm] using pathComponentMultiplicity_iteratedLineGraph G r 1 (by omega)

end ILGTower.PathLineExtinction
