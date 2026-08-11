import ILGProof.BackwardTransfer.EdgeStarSum
import ILGProof.BackwardTransfer.GraphTwins
import ILGProof.BackwardTransfer.ProfileAutomorphism
import ILGProof.BackwardTransfer.WedgeRelations
import ILGProof.PairRefinement.AutomorphismInvariance
import ILGProof.PairRefinement.StableLocalData

/-!
# Recovery of endpoint star profiles from an open line-graph relation

This file formalizes the open-wedge part of Appendix A.2.  The central
stable-relation datum is the vector whose `delta` coordinate counts common
line-graph neighbors in the diagonal edge fiber `delta`.  It is the entry of
`A D_delta A`, hence is constant on a stable relation and is transported by a
basis-algebra bridge.  For an open root wedge the vector satisfies the exact
identity (A.6).
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

variable {X C : Type*}
variable [Fintype X] [DecidableEq X] [Fintype C] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-- Common line-graph neighbors of `(edge, other)` belonging to diagonal
edge fiber `delta`. -/
def pairFiberCommonNeighborCount
    (hEq : EqualityCompatible P) (delta : FiberColor P)
    (edge other : G.edgeSet) : Nat :=
  (Finset.univ.filter fun middle : G.edgeSet =>
    G.lineGraph.Adj edge middle ∧
      G.lineGraph.Adj middle other ∧
      P.diagonalFiberColor hEq middle = delta).card

/-- The coherent element `A D_delta A`, where `A` is line-graph adjacency
and `D_delta` is the diagonal projector of edge fiber `delta`. -/
def fiberCommonNeighborElement (delta : FiberColor P) : P.coherentAlgebra :=
  P.coherentMultiplication
    (P.coherentMultiplication
      (P.coherentPredicate G.lineGraph.Adj)
      (P.relationMatrixBasis delta.1))
    (P.coherentPredicate G.lineGraph.Adj)

/-- The entry of `A D_delta A` is exactly the corresponding fiberwise
common-neighbor count. -/
theorem fiberCommonNeighborElement_apply
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (delta : FiberColor P) (edge other : G.edgeSet) :
    ((fiberCommonNeighborElement G P delta : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      (pairFiberCommonNeighborCount G P hEq delta edge other : Real) := by
  classical
  change
    ((((P.coherentPredicate G.lineGraph.Adj : P.coherentAlgebra) :
          Matrix G.edgeSet G.edgeSet Real) *
        ((P.relationMatrixBasis delta.1 : P.coherentAlgebra) :
          Matrix G.edgeSet G.edgeSet Real)) *
      ((P.coherentPredicate G.lineGraph.Adj : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real)) edge other = _
  rw [P.coherentPredicate_coe G.lineGraph.Adj hAdj,
    P.relationMatrixBasis_apply_coe]
  rw [Matrix.mul_apply]
  unfold pairFiberCommonNeighborCount
  trans
      ∑ middle : G.edgeSet,
        if G.lineGraph.Adj edge middle ∧
            G.lineGraph.Adj middle other ∧
            P.diagonalFiberColor hEq middle = delta then
          (1 : Real)
        else 0
  · apply Finset.sum_congr rfl
    intro middle _
    rw [Matrix.mul_apply]
    rw [Finset.sum_mul]
    trans
        ∑ z : G.edgeSet,
          if z = middle ∧ P.diagonalFiberColor hEq middle = delta ∧
              G.lineGraph.Adj edge middle ∧
              G.lineGraph.Adj middle other then
            (1 : Real)
          else 0
    · apply Finset.sum_congr rfl
      intro z _
      by_cases hadj₁ : G.lineGraph.Adj edge z
      · by_cases hcolor : P.color z middle = delta.1
        · have hdiag : z = middle := by
            apply (hEq.iff_of_color_eq
              (hcolor.trans (P.color_representative delta.1).symm)).mpr
            exact delta.2
          subst z
          have hdelta : P.diagonalFiberColor hEq middle = delta := by
            apply Subtype.ext
            exact hcolor
          by_cases hadj₂ : G.lineGraph.Adj middle other <;>
            simp [predicateMatrix, relationMatrixReal_apply, hcolor,
              hadj₁, hadj₂, hdelta]
        · have hnot : ¬(z = middle ∧
              P.diagonalFiberColor hEq middle = delta ∧
              G.lineGraph.Adj edge middle ∧
              G.lineGraph.Adj middle other) := by
            rintro ⟨rfl, hdelta, _, _⟩
            apply hcolor
            simpa only [diagonalFiberColor_val, vertexColor] using
              congrArg Subtype.val hdelta
          simp [predicateMatrix, relationMatrixReal_apply, hcolor, hnot]
      · have hnot : ¬(z = middle ∧
            P.diagonalFiberColor hEq middle = delta ∧
            G.lineGraph.Adj edge middle ∧
            G.lineGraph.Adj middle other) := by
          rintro ⟨rfl, _, hadj, _⟩
          exact hadj₁ hadj
        simp [predicateMatrix, hadj₁, hnot]
    · rw [Finset.sum_eq_single middle]
      · by_cases hadj₁ : G.lineGraph.Adj edge middle <;>
          by_cases hadj₂ : G.lineGraph.Adj middle other <;>
          by_cases hdelta : P.diagonalFiberColor hEq middle = delta <;>
          simp [hadj₁, hadj₂, hdelta]
      · intro z _ hzne
        simp [hzne]
      · simp
  · exact Finset.sum_boole (R := Real)
      (fun middle : G.edgeSet =>
        G.lineGraph.Adj edge middle ∧
          G.lineGraph.Adj middle other ∧
          P.diagonalFiberColor hEq middle = delta)
      Finset.univ

/-- The fiberwise common-neighbor vector attached to a stable relation.
This is the paper's `h^*_gamma`. -/
def relationFiberCommonNeighborVector
    (hEq : EqualityCompatible P)
    (_hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (gamma : C) : FiberColor P → Nat :=
  fun delta => pairFiberCommonNeighborCount G P hEq delta
    (P.representative gamma).1 (P.representative gamma).2

/-- Fiberwise common-neighbor counts are constant on each stable relation. -/
theorem pairFiberCommonNeighborCount_eq_relationVector
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    {edge other : G.edgeSet} (gamma : C)
    (hcolor : P.color edge other = gamma) (delta : FiberColor P) :
    pairFiberCommonNeighborCount G P hEq delta edge other =
      relationFiberCommonNeighborVector G P hEq hAdj gamma delta := by
  have hentry := P.coherentAlgebra_entry_eq_of_color_eq
    (fiberCommonNeighborElement G P delta).property
    (hcolor.trans (P.color_representative gamma).symm)
  rw [fiberCommonNeighborElement_apply G P hEq hAdj,
    fiberCommonNeighborElement_apply G P hEq hAdj] at hentry
  exact_mod_cast hentry

/-- **Open-wedge star recovery, equation (A.6), coordinatewise.**

For an open wedge with legs in diagonal edge fibers `alpha` and `beta`, the
`delta` coordinate of the center's star profile consists of the two named
legs (when they lie in `delta`) and all other center edges.  By
`RootWedge.isOpen_commonNeighbor_iff`, the latter are exactly the common
line-graph neighbors counted by `h^*`. -/
theorem starProfile_openWedge
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w : RootWedge G) (hOpen : w.IsOpen)
    (alpha beta delta : FiberColor P)
    (hsource : P.diagonalFiberColor hEq w.source = alpha)
    (htarget : P.diagonalFiberColor hEq w.target = beta) :
    starProfile G P w.center delta =
      (if alpha = delta then 1 else 0) +
        (if beta = delta then 1 else 0) +
        relationFiberCommonNeighborVector G P hEq hAdj
          (P.color w.source w.target) delta := by
  classical
  let incidentDelta : Finset G.edgeSet :=
    (edgeFiber G P delta).filter fun edge => w.center ∈ edge.1
  let withoutSource : Finset G.edgeSet := incidentDelta.erase w.source
  let rest : Finset G.edgeSet := withoutSource.erase w.target
  let commonDelta : Finset G.edgeSet :=
    Finset.univ.filter fun middle : G.edgeSet =>
      G.lineGraph.Adj w.source middle ∧
        G.lineGraph.Adj middle w.target ∧
        P.diagonalFiberColor hEq middle = delta
  have hsourceMem : w.source ∈ incidentDelta ↔ alpha = delta := by
    simp only [incidentDelta, Finset.mem_filter]
    rw [mem_edgeFiber_iff_diagonalFiberColor G P hEq]
    simp [hsource, w.center_mem_source]
  have htargetMem : w.target ∈ incidentDelta ↔ beta = delta := by
    simp only [incidentDelta, Finset.mem_filter]
    rw [mem_edgeFiber_iff_diagonalFiberColor G P hEq]
    simp [htarget, w.center_mem_target]
  have hsourceCard :
      incidentDelta.card =
        (if alpha = delta then 1 else 0) + withoutSource.card := by
    by_cases h : alpha = delta
    · rw [if_pos h]
      have hmem := hsourceMem.mpr h
      have hcard := Finset.card_erase_add_one hmem
      calc
        incidentDelta.card = withoutSource.card + 1 := by
          simpa only [withoutSource] using hcard.symm
        _ = 1 + withoutSource.card := Nat.add_comm _ _
    · rw [if_neg h, Nat.zero_add]
      have hnot := fun hmem => h (hsourceMem.mp hmem)
      simp only [withoutSource, Finset.erase_eq_of_notMem hnot]
  have htargetWithout : w.target ∈ withoutSource ↔ beta = delta := by
    change w.target ∈ incidentDelta.erase w.source ↔ beta = delta
    rw [Finset.mem_erase]
    constructor
    · exact fun h => htargetMem.mp h.2
    · exact fun h => ⟨w.adjacent.ne.symm, htargetMem.mpr h⟩
  have htargetCard :
      withoutSource.card =
        (if beta = delta then 1 else 0) + rest.card := by
    by_cases h : beta = delta
    · rw [if_pos h]
      have hmem := htargetWithout.mpr h
      have hcard := Finset.card_erase_add_one hmem
      calc
        withoutSource.card = rest.card + 1 := by
          simpa only [rest] using hcard.symm
        _ = 1 + rest.card := Nat.add_comm _ _
    · rw [if_neg h, Nat.zero_add]
      have hnot := fun hmem => h (htargetWithout.mp hmem)
      simp only [rest, Finset.erase_eq_of_notMem hnot]
  have hrest : rest = commonDelta := by
    ext middle
    constructor
    · intro hmiddle
      have hEraseTarget := Finset.mem_erase.mp hmiddle
      have hEraseSource := Finset.mem_erase.mp hEraseTarget.2
      have hIncident := Finset.mem_filter.mp hEraseSource.2
      have hdiag :=
        (mem_edgeFiber_iff_diagonalFiberColor G P hEq delta middle).mp
          hIncident.1
      have hcommon :=
        (RootWedge.isOpen_commonNeighbor_iff (G := G) w hOpen middle).mpr
        ⟨hIncident.2, hEraseSource.1, hEraseTarget.1⟩
      exact Finset.mem_filter.mpr
        ⟨Finset.mem_univ _, hcommon.1, hcommon.2, hdiag⟩
    · intro hmiddle
      have hFilter := Finset.mem_filter.mp hmiddle
      have hcommon :
          G.lineGraph.Adj w.source middle ∧
            G.lineGraph.Adj middle w.target :=
        ⟨hFilter.2.1, hFilter.2.2.1⟩
      have hcenter :=
        (RootWedge.isOpen_commonNeighbor_iff (G := G) w hOpen middle).mp
          hcommon
      have hfiber :=
        (mem_edgeFiber_iff_diagonalFiberColor G P hEq delta middle).mpr
          hFilter.2.2.2
      apply Finset.mem_erase.mpr
      refine ⟨hcenter.2.2, ?_⟩
      apply Finset.mem_erase.mpr
      exact ⟨hcenter.2.1,
        Finset.mem_filter.mpr ⟨hfiber, hcenter.1⟩⟩
  have hcommonCount :
      commonDelta.card =
        relationFiberCommonNeighborVector G P hEq hAdj
          (P.color w.source w.target) delta := by
    change pairFiberCommonNeighborCount G P hEq delta
        w.source w.target = _
    exact pairFiberCommonNeighborCount_eq_relationVector G P hEq hAdj
      (P.color w.source w.target) rfl delta
  change incidentDelta.card = _
  rw [hsourceCard, htargetCard, hrest, hcommonCount, Nat.add_assoc]

/-- The unordered pair of root star profiles at the endpoints of a root
edge.  This is the object recovered for every diagonal line-graph fiber. -/
def endpointStarProfiles (edge : G.edgeSet) : Sym2 (StarProfile G P) :=
  edge.1.map (starProfile G P)

/-- The source edge of a root wedge has the endpoint-profile presentation
given by its center and source outer endpoint. -/
theorem endpointStarProfiles_wedgeSource (w : RootWedge G) :
    endpointStarProfiles G P w.source =
      s(starProfile G P w.center, starProfile G P w.sourceOuter) := by
  unfold endpointStarProfiles
  rw [w.source_eq, Sym2.map_mk]

/-- Equation (A.5) in the intrinsic center/outer coordinates of a wedge. -/
theorem RootWedge.starProfile_center_add_sourceOuter_eq_edgeStarSum
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (w : RootWedge G) (alpha delta : FiberColor P)
    (hsource : P.diagonalFiberColor hEq w.source = alpha) :
    starProfile G P w.center delta +
        starProfile G P w.sourceOuter delta =
      edgeStarSum G P hEq alpha delta := by
  have hcenterOuter : G.Adj w.center w.sourceOuter := by
    rw [← G.mem_edgeSet]
    rw [← w.source_eq]
    exact w.source.2
  let edge : G.edgeSet :=
    ⟨s(w.center, w.sourceOuter), hcenterOuter⟩
  have hedge : edge = w.source := by
    apply Subtype.ext
    exact w.source_eq.symm
  have hdiag : P.diagonalFiberColor hEq edge = alpha := by
    rw [hedge]
    exact hsource
  exact starProfile_add_eq_edgeStarSum G P hEq hAdj hSwap
    hcenterOuter alpha delta hdiag

/-- Two open wedges carrying the same stable relation have the same star
profile at their centers.  This is the direct use of (A.6). -/
theorem openWedge_centerStarProfile_eq_of_color_eq
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    {gamma : C} (w₁ w₂ : RootWedge G)
    (hOpen₁ : w₁.IsOpen) (hOpen₂ : w₂.IsOpen)
    (hcolor₁ : P.color w₁.source w₁.target = gamma)
    (hcolor₂ : P.color w₂.source w₂.target = gamma) :
    starProfile G P w₁.center = starProfile G P w₂.center := by
  let alpha := P.sourceFiberColor hEq gamma
  let beta := P.targetFiberColor hEq gamma
  have hsource₁ : P.diagonalFiberColor hEq w₁.source = alpha := by
    have h := P.sourceFiberColor_color hEq w₁.source w₁.target
    rw [hcolor₁] at h
    exact h.symm
  have hsource₂ : P.diagonalFiberColor hEq w₂.source = alpha := by
    have h := P.sourceFiberColor_color hEq w₂.source w₂.target
    rw [hcolor₂] at h
    exact h.symm
  have htarget₁ : P.diagonalFiberColor hEq w₁.target = beta := by
    have h := P.targetFiberColor_color hEq w₁.source w₁.target
    rw [hcolor₁] at h
    exact h.symm
  have htarget₂ : P.diagonalFiberColor hEq w₂.target = beta := by
    have h := P.targetFiberColor_color hEq w₂.source w₂.target
    rw [hcolor₂] at h
    exact h.symm
  funext delta
  rw [starProfile_openWedge G P hEq hAdj w₁ hOpen₁
      alpha beta delta hsource₁ htarget₁,
    starProfile_openWedge G P hEq hAdj w₂ hOpen₂
      alpha beta delta hsource₂ htarget₂,
    hcolor₁, hcolor₂]

/-- Two open wedges carrying the same stable relation have the same
unordered star-profile pair on their source edges.  The center profiles are
recovered by (A.6), and ordinary `Nat` cancellation in (A.5) recovers the
other endpoint without introducing truncated subtraction. -/
theorem endpointStarProfiles_wedgeSource_eq_of_open_color_eq
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    {gamma : C} (w₁ w₂ : RootWedge G)
    (hOpen₁ : w₁.IsOpen) (hOpen₂ : w₂.IsOpen)
    (hcolor₁ : P.color w₁.source w₁.target = gamma)
    (hcolor₂ : P.color w₂.source w₂.target = gamma) :
    endpointStarProfiles G P w₁.source =
      endpointStarProfiles G P w₂.source := by
  let alpha := P.sourceFiberColor hEq gamma
  have hsource₁ : P.diagonalFiberColor hEq w₁.source = alpha := by
    have h := P.sourceFiberColor_color hEq w₁.source w₁.target
    rw [hcolor₁] at h
    exact h.symm
  have hsource₂ : P.diagonalFiberColor hEq w₂.source = alpha := by
    have h := P.sourceFiberColor_color hEq w₂.source w₂.target
    rw [hcolor₂] at h
    exact h.symm
  have hcenter := openWedge_centerStarProfile_eq_of_color_eq G P
    hEq hAdj w₁ w₂ hOpen₁ hOpen₂ hcolor₁ hcolor₂
  have houter : starProfile G P w₁.sourceOuter =
      starProfile G P w₂.sourceOuter := by
    funext delta
    have hsum₁ :=
      RootWedge.starProfile_center_add_sourceOuter_eq_edgeStarSum
        G P hEq hAdj hSwap w₁ alpha delta hsource₁
    have hsum₂ :=
      RootWedge.starProfile_center_add_sourceOuter_eq_edgeStarSum
        G P hEq hAdj hSwap w₂ alpha delta hsource₂
    have hsums :
        starProfile G P w₁.center delta +
            starProfile G P w₁.sourceOuter delta =
          starProfile G P w₂.center delta +
            starProfile G P w₂.sourceOuter delta :=
      hsum₁.trans hsum₂.symm
    rw [congrFun hcenter delta] at hsums
    exact Nat.add_left_cancel hsums
  rw [endpointStarProfiles_wedgeSource G P w₁,
    endpointStarProfiles_wedgeSource G P w₂, hcenter, houter]

/-- **Open-relation endpoint-profile recovery.**

If diagonal edge fiber `alpha` has an open outgoing stable relation, then
every two edges in that fiber carry the same unordered pair of endpoint star
profiles.  Positivity of the relation's out-valency supplies an open
successor at each source edge; the preceding theorem then applies. -/
theorem endpointStarProfiles_eq_of_openOutgoingRelation
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (alpha : FiberColor P) (gamma : C)
    (hOpen : IsOpenOutgoingRelation G P hEq hAdj alpha gamma)
    (edge₁ edge₂ : G.edgeSet)
    (hedge₁ : P.diagonalFiberColor hEq edge₁ = alpha)
    (hedge₂ : P.diagonalFiberColor hEq edge₂ = alpha) :
    endpointStarProfiles G P edge₁ = endpointStarProfiles G P edge₂ := by
  have sourceColor_eq (edge : G.edgeSet)
      (hedge : P.diagonalFiberColor hEq edge = alpha) :
      P.color edge edge = P.sourceColor gamma := by
    have hedgeVal := congrArg Subtype.val hedge
    have hsourceVal := congrArg Subtype.val hOpen.sourceFiber
    exact hedgeVal.trans hsourceVal.symm
  have successor (edge : G.edgeSet)
      (hedge : P.diagonalFiberColor hEq edge = alpha) :
      ∃ other : G.edgeSet, P.color edge other = gamma := by
    have hcard : 0 <
        (Finset.univ.filter fun other : G.edgeSet =>
          P.color edge other = gamma).card := by
      rw [← P.outValency_eq_card hSwap gamma edge
        (sourceColor_eq edge hedge)]
      exact P.outValency_pos hSwap gamma
    obtain ⟨other, hother⟩ := Finset.card_pos.mp hcard
    exact ⟨other, (Finset.mem_filter.mp hother).2⟩
  obtain ⟨other₁, hcolor₁⟩ := successor edge₁ hedge₁
  obtain ⟨other₂, hcolor₂⟩ := successor edge₂ hedge₂
  let w₁ := coloredRootWedge G P hAdj gamma hOpen.adjacent
    edge₁ other₁ hcolor₁
  let w₂ := coloredRootWedge G P hAdj gamma hOpen.adjacent
    edge₂ other₂ hcolor₂
  change endpointStarProfiles G P w₁.source =
    endpointStarProfiles G P w₂.source
  exact endpointStarProfiles_wedgeSource_eq_of_open_color_eq G P
    hEq hAdj hSwap w₁ w₂ (hOpen.isOpen edge₁ other₁ hcolor₁)
      (hOpen.isOpen edge₂ other₂ hcolor₂) hcolor₁ hcolor₂

/-- The direct geometric condition needed in the no-open-relation branch:
every wedge whose source edge lies in `alpha` is closed.  This name keeps
the logical prerequisite explicit; a preceding wedge-type visibility lemma
may establish it from the absence of an open outgoing stable relation. -/
def AllWedgesFromFiberClosed
    (hEq : EqualityCompatible P) (alpha : FiberColor P) : Prop :=
  ∀ w : RootWedge G,
    P.diagonalFiberColor hEq w.source = alpha → w.IsClosed

/-- Under wedge-type visibility, absence of an open outgoing relation
implies the concrete condition needed by the true-twin argument: all wedge
extensions of every `alpha`-edge are closed. -/
theorem allWedgesFromFiberClosed_of_no_openOutgoingRelation
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hWedgeType : WedgeOpennessCompatible G P)
    (alpha : FiberColor P)
    (hNoOpen : ¬∃ gamma : C,
      IsOpenOutgoingRelation G P hEq hAdj alpha gamma) :
    AllWedgesFromFiberClosed G P hEq alpha := by
  intro w hwfiber
  by_contra hnotClosed
  let gamma := P.color w.source w.target
  have hGammaAdj : IsAdjacentLineColor G P gamma := by
    unfold IsAdjacentLineColor
    apply (hAdj.iff_of_color_eq ?_).mp w.adjacent
    exact (P.color_representative gamma).symm
  have hsource : P.sourceFiberColor hEq gamma = alpha := by
    exact (P.sourceFiberColor_color hEq w.source w.target).trans hwfiber
  apply hNoOpen
  refine ⟨gamma, hsource, hGammaAdj, ?_⟩
  intro edge other hcolor
  let w' := coloredRootWedge G P hAdj gamma hGammaAdj edge other hcolor
  apply (hWedgeType w w' ?_).mp
  · exact hnotClosed
  · change P.color w.source w.target = P.color edge other
    exact hcolor.symm

/-- Conversely, if every wedge leaving `alpha` is closed, no open stable
relation can leave `alpha`. -/
theorem no_openOutgoingRelation_of_allWedgesFromFiberClosed
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (alpha : FiberColor P)
    (hClosed : AllWedgesFromFiberClosed G P hEq alpha) :
    ¬∃ gamma : C, IsOpenOutgoingRelation G P hEq hAdj alpha gamma := by
  rintro ⟨gamma, hOpen⟩
  let edge := (P.representative gamma).1
  let other := (P.representative gamma).2
  have hcolor : P.color edge other = gamma := P.color_representative gamma
  let w := coloredRootWedge G P hAdj gamma hOpen.adjacent
    edge other hcolor
  have hwfiber : P.diagonalFiberColor hEq w.source = alpha := by
    have hsourceColor := P.sourceFiberColor_color hEq edge other
    rw [hcolor] at hsourceColor
    exact hsourceColor.symm.trans hOpen.sourceFiber
  exact hOpen.isOpen edge other hcolor (hClosed w hwfiber)

/-- With wedge-type visibility made explicit, the paper's no-open-relation
condition is exactly the all-wedges-closed condition used below. -/
theorem no_openOutgoingRelation_iff_allWedgesFromFiberClosed
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hWedgeType : WedgeOpennessCompatible G P)
    (alpha : FiberColor P) :
    (¬∃ gamma : C, IsOpenOutgoingRelation G P hEq hAdj alpha gamma) ↔
      AllWedgesFromFiberClosed G P hEq alpha := by
  constructor
  · exact allWedgesFromFiberClosed_of_no_openOutgoingRelation G P hEq
      hAdj hWedgeType alpha
  · exact no_openOutgoingRelation_of_allWedgesFromFiberClosed G P hEq
      hAdj alpha

/-- If every wedge from an edge fiber is closed, the endpoints of each edge
in that fiber are adjacent twins: they have identical adjacency to every
vertex outside the endpoint pair. -/
theorem endpoints_areTwins_of_allWedgesFromFiberClosed
    (hEq : EqualityCompatible P) (alpha : FiberColor P)
    (hClosed : AllWedgesFromFiberClosed G P hEq alpha)
    {u v : X} (huv : G.Adj u v)
    (hedge : P.diagonalFiberColor hEq ⟨s(u, v), huv⟩ = alpha) :
    ∀ z : X, z ≠ u → z ≠ v → (G.Adj u z ↔ G.Adj v z) := by
  intro z hzu hzv
  constructor
  · intro huz
    let w := RootWedge.ofAdjacentEdges huv huz hzv.symm
    have hwsource : w.source = (⟨s(u, v), huv⟩ : G.edgeSet) := rfl
    have hwfiber : P.diagonalFiberColor hEq w.source = alpha := by
      rw [hwsource]
      exact hedge
    have hwclosed := hClosed w hwfiber
    change G.Adj w.sourceOuter w.targetOuter at hwclosed
    simpa only [w, RootWedge.ofAdjacentEdges_sourceOuter,
      RootWedge.ofAdjacentEdges_targetOuter] using hwclosed
  · intro hvz
    let w := RootWedge.ofAdjacentEdges huv.symm hvz hzu.symm
    have hwsource : w.source = (⟨s(u, v), huv⟩ : G.edgeSet) := by
      apply Subtype.ext
      change s(v, u) = s(u, v)
      exact Sym2.eq_swap
    have hwfiber : P.diagonalFiberColor hEq w.source = alpha := by
      rw [hwsource]
      exact hedge
    have hwclosed := hClosed w hwfiber
    change G.Adj w.sourceOuter w.targetOuter at hwclosed
    simpa only [w, RootWedge.ofAdjacentEdges_sourceOuter,
      RootWedge.ofAdjacentEdges_targetOuter] using hwclosed

section CanonicalNoOpen

variable {Y : Type*}
variable [Fintype Y] [DecidableEq Y]
variable (H : SimpleGraph Y) [DecidableRel H.Adj]

/-- In the canonical left line partition, the twin swap proves that the two
endpoints of an edge in an all-closed fiber have equal star profiles.  The
stable-color invariance is supplied by `ProfileAutomorphism`, not assumed. -/
theorem starProfile_linePartitionG_endpoints_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionG G H))
    (hClosed : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    {u v : X} (huv : G.Adj u v)
    (hedge : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP
      ⟨s(u, v), huv⟩ = alpha) :
    starProfile G (LinePartitionG G H) u =
      starProfile G (LinePartitionG G H) v := by
  let B := lineBasisBridge G H hLine
  have htwin := endpoints_areTwins_of_allWedgesFromFiberClosed
    G (LinePartitionG G H) B.equalityCompatibleP alpha hClosed huv hedge
  funext delta
  have hinvariant := starProfile_linePartitionG_automorphism G H
    (twinSwapIso G htwin) u delta
  simpa only [twinSwapIso_apply_left] using hinvariant.symm

/-- The no-open/all-closed branch recovers one fixed unordered endpoint
profile pair on the whole diagonal edge fiber.  Equal endpoint profiles are
first proved by the twin automorphism; (A.5) then cancels the doubled profile
between any two edges of the fiber. -/
theorem endpointStarProfiles_linePartitionG_mk_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionG G H))
    (hClosed : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    {u v x y : X} (huv : G.Adj u v) (hxy : G.Adj x y)
    (hedgeUV : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP
      ⟨s(u, v), huv⟩ = alpha)
    (hedgeXY : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP
      ⟨s(x, y), hxy⟩ = alpha) :
    endpointStarProfiles G (LinePartitionG G H) ⟨s(u, v), huv⟩ =
      endpointStarProfiles G (LinePartitionG G H) ⟨s(x, y), hxy⟩ := by
  let B := lineBasisBridge G H hLine
  have huvProfiles :=
    starProfile_linePartitionG_endpoints_eq_of_allWedgesClosed
      G H hLine alpha hClosed huv hedgeUV
  have hxyProfiles :=
    starProfile_linePartitionG_endpoints_eq_of_allWedgesClosed
      G H hLine alpha hClosed hxy hedgeXY
  have huxProfiles : starProfile G (LinePartitionG G H) u =
      starProfile G (LinePartitionG G H) x := by
    funext delta
    have hsumUV := starProfile_add_eq_edgeStarSum G
      (LinePartitionG G H) B.equalityCompatibleP B.adjacencyCompatibleP
        B.swapCompatibleP huv alpha delta hedgeUV
    have hsumXY := starProfile_add_eq_edgeStarSum G
      (LinePartitionG G H) B.equalityCompatibleP B.adjacencyCompatibleP
        B.swapCompatibleP hxy alpha delta hedgeXY
    rw [← congrFun huvProfiles delta] at hsumUV
    rw [← congrFun hxyProfiles delta] at hsumXY
    have hsums := hsumUV.trans hsumXY.symm
    omega
  change
    s(starProfile G (LinePartitionG G H) u,
      starProfile G (LinePartitionG G H) v) =
    s(starProfile G (LinePartitionG G H) x,
      starProfile G (LinePartitionG G H) y)
  rw [← huvProfiles, ← hxyProfiles, huxProfiles]

/-- Arbitrary-edge form of the preceding no-open/all-closed recovery
theorem. -/
theorem endpointStarProfiles_linePartitionG_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionG G H))
    (hClosed : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    (edge₁ edge₂ : G.edgeSet)
    (hedge₁ : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edge₁ = alpha)
    (hedge₂ : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edge₂ = alpha) :
    endpointStarProfiles G (LinePartitionG G H) edge₁ =
      endpointStarProfiles G (LinePartitionG G H) edge₂ := by
  rcases edge₁ with ⟨value₁, hvalue₁⟩
  rcases edge₂ with ⟨value₂, hvalue₂⟩
  induction value₁ using Sym2.inductionOn with
  | _ u v =>
      induction value₂ using Sym2.inductionOn with
      | _ x y =>
          have huv : G.Adj u v := G.mem_edgeSet.mp hvalue₁
          have hxy : G.Adj x y := G.mem_edgeSet.mp hvalue₂
          exact endpointStarProfiles_linePartitionG_mk_eq_of_allWedgesClosed
            G H hLine alpha hClosed huv hxy hedge₁ hedge₂

/-- Right-root counterpart of
`starProfile_linePartitionG_endpoints_eq_of_allWedgesClosed`. -/
theorem starProfile_linePartitionH_endpoints_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionH G H))
    (hClosed : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ alpha)
    {u v : Y} (huv : H.Adj u v)
    (hedge : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ
      ⟨s(u, v), huv⟩ = alpha) :
    starProfile H (LinePartitionH G H) u =
      starProfile H (LinePartitionH G H) v := by
  let B := lineBasisBridge G H hLine
  have htwin := endpoints_areTwins_of_allWedgesFromFiberClosed
    H (LinePartitionH G H) B.equalityCompatibleQ alpha hClosed huv hedge
  funext delta
  have hinvariant := starProfile_linePartitionH_automorphism G H
    (twinSwapIso H htwin) u delta
  simpa only [twinSwapIso_apply_left] using hinvariant.symm

/-- In the right canonical line partition, an all-closed diagonal fiber
fixes one unordered endpoint star-profile pair. -/
theorem endpointStarProfiles_linePartitionH_mk_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionH G H))
    (hClosed : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ alpha)
    {u v x y : Y} (huv : H.Adj u v) (hxy : H.Adj x y)
    (hedgeUV : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ
      ⟨s(u, v), huv⟩ = alpha)
    (hedgeXY : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ
      ⟨s(x, y), hxy⟩ = alpha) :
    endpointStarProfiles H (LinePartitionH G H) ⟨s(u, v), huv⟩ =
      endpointStarProfiles H (LinePartitionH G H) ⟨s(x, y), hxy⟩ := by
  let B := lineBasisBridge G H hLine
  have huvProfiles :=
    starProfile_linePartitionH_endpoints_eq_of_allWedgesClosed
      G H hLine alpha hClosed huv hedgeUV
  have hxyProfiles :=
    starProfile_linePartitionH_endpoints_eq_of_allWedgesClosed
      G H hLine alpha hClosed hxy hedgeXY
  have huxProfiles : starProfile H (LinePartitionH G H) u =
      starProfile H (LinePartitionH G H) x := by
    funext delta
    have hsumUV := starProfile_add_eq_edgeStarSum H
      (LinePartitionH G H) B.equalityCompatibleQ B.adjacencyCompatibleQ
        B.swapCompatibleQ huv alpha delta hedgeUV
    have hsumXY := starProfile_add_eq_edgeStarSum H
      (LinePartitionH G H) B.equalityCompatibleQ B.adjacencyCompatibleQ
        B.swapCompatibleQ hxy alpha delta hedgeXY
    rw [← congrFun huvProfiles delta] at hsumUV
    rw [← congrFun hxyProfiles delta] at hsumXY
    have hsums := hsumUV.trans hsumXY.symm
    omega
  change
    s(starProfile H (LinePartitionH G H) u,
      starProfile H (LinePartitionH G H) v) =
    s(starProfile H (LinePartitionH G H) x,
      starProfile H (LinePartitionH G H) y)
  rw [← huvProfiles, ← hxyProfiles, huxProfiles]

/-- Arbitrary-edge right-root form of all-closed endpoint-profile recovery. -/
theorem endpointStarProfiles_linePartitionH_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionH G H))
    (hClosed : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ alpha)
    (edge₁ edge₂ : H.edgeSet)
    (hedge₁ : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edge₁ = alpha)
    (hedge₂ : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edge₂ = alpha) :
    endpointStarProfiles H (LinePartitionH G H) edge₁ =
      endpointStarProfiles H (LinePartitionH G H) edge₂ := by
  rcases edge₁ with ⟨value₁, hvalue₁⟩
  rcases edge₂ with ⟨value₂, hvalue₂⟩
  induction value₁ using Sym2.inductionOn with
  | _ u v =>
      induction value₂ using Sym2.inductionOn with
      | _ x y =>
          have huv : H.Adj u v := H.mem_edgeSet.mp hvalue₁
          have hxy : H.Adj x y := H.mem_edgeSet.mp hvalue₂
          exact endpointStarProfiles_linePartitionH_mk_eq_of_allWedgesClosed
            G H hLine alpha hClosed huv hxy hedge₁ hedge₂

end CanonicalNoOpen

section Transport

variable {Y D : Type*}
variable [Fintype Y] [DecidableEq Y] [Fintype D] [DecidableEq D]
variable (H : SimpleGraph Y) [DecidableRel H.Adj]
variable (Q : StablePairPartition H.edgeSet D)
variable {e : C ≃ D}

/-- A basis-algebra bridge transports every coordinate of `h^*_gamma`. -/
theorem relationFiberCommonNeighborVector_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (gamma : C) (delta : FiberColor P) :
    relationFiberCommonNeighborVector H Q B.equalityCompatibleQ
        B.adjacencyCompatibleQ (e gamma) (B.fiberColorEquiv delta) =
      relationFiberCommonNeighborVector G P B.equalityCompatibleP
        B.adjacencyCompatibleP gamma delta := by
  let AP : P.coherentAlgebra := P.coherentPredicate G.lineGraph.Adj
  let AQ : Q.coherentAlgebra := Q.coherentPredicate H.lineGraph.Adj
  let DP : P.coherentAlgebra := P.relationMatrixBasis delta.1
  let DQ : Q.coherentAlgebra :=
    Q.relationMatrixBasis (B.fiberColorEquiv delta).1
  let MP : P.coherentAlgebra :=
    P.coherentMultiplication (P.coherentMultiplication AP DP) AP
  let MQ : Q.coherentAlgebra :=
    Q.coherentMultiplication (Q.coherentMultiplication AQ DQ) AQ
  have hA : basisLinearEquiv P Q e AP = AQ := by
    simpa [AP, AQ] using B.map_adjacency
  have hD : basisLinearEquiv P Q e DP = DQ := by
    simp [DP, DQ, B.fiberColorEquiv_val]
  have hM : basisLinearEquiv P Q e MP = MQ := by
    calc
      basisLinearEquiv P Q e MP =
          Q.coherentMultiplication
            (basisLinearEquiv P Q e
              (P.coherentMultiplication AP DP))
            (basisLinearEquiv P Q e AP) :=
        B.map_mul (P.coherentMultiplication AP DP) AP
      _ = Q.coherentMultiplication
            (Q.coherentMultiplication
              (basisLinearEquiv P Q e AP)
              (basisLinearEquiv P Q e DP))
            (basisLinearEquiv P Q e AP) := by
        rw [B.map_mul AP DP]
      _ = MQ := by rw [hA, hD]
  have hvalue := P.basisLinearEquiv_representative_value Q e MP gamma
  rw [hM] at hvalue
  change
    ((fiberCommonNeighborElement H Q (B.fiberColorEquiv delta) :
        Q.coherentAlgebra) : Matrix H.edgeSet H.edgeSet Real)
          (Q.representative (e gamma)).1
          (Q.representative (e gamma)).2 =
      ((fiberCommonNeighborElement G P delta : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real)
          (P.representative gamma).1
          (P.representative gamma).2 at hvalue
  rw [fiberCommonNeighborElement_apply H Q B.equalityCompatibleQ
      B.adjacencyCompatibleQ,
    fiberCommonNeighborElement_apply G P B.equalityCompatibleP
      B.adjacencyCompatibleP] at hvalue
  exact_mod_cast hvalue

end Transport

end ILGProof.BackwardTransfer
