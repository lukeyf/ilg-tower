import ILGProof.BackwardTransfer.CentralStarProfileInterface
import ILGProof.BackwardTransfer.RootProfileCounts
import ILGProof.PairRefinement.LevelSetTransport

/-!
# Dart-profile recovery: the open-relation layer

This file formalizes equations (A.9)--(A.10) of the backward-transfer
appendix.  Equation (A.9) is `dartProfile_add_eq_outValency`; here we add
the exact relation-product count used in (A.10), its coherent-algebra
transport, and the resulting recovery of a source dart on every open wedge.

The paper's product `R_rho A` counts common line-neighbours only for an
*adjacent* relation color `rho`, which is precisely the coordinate domain
of a dart profile in the definition preceding (A.1).  The statements below keep that premise
explicit.  The raw product count itself is defined for every stable color.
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

universe u v

variable {X : Type u} {Y : Type v} {C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C] [DecidableEq D]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable (P : StablePairPartition G.edgeSet C)
variable (Q : StablePairPartition H.edgeSet D)

/-! ## The exact `R_rho A` count -/

/-- The `(edge,other)` entry of `R_rho A`: choose a line vertex `middle`
in relation `rho` from `edge`, then require `middle` to be adjacent to
`other`.  When `rho` is an adjacent line color, these are exactly the common
line-neighbours of `edge` and `other` lying in the `rho`-wing of `edge`. -/
def relationThenLineNeighborCount
    (rho : C) (edge other : G.edgeSet) : Nat :=
  (Finset.univ.filter fun middle : G.edgeSet =>
    P.color edge middle = rho ∧ G.lineGraph.Adj middle other).card

/-- The coherent element `R_rho A` used in (A.10). -/
def relationThenLineNeighborElement (rho : C) : P.coherentAlgebra :=
  P.coherentMultiplication
    (P.relationMatrixBasis rho)
    (P.coherentPredicate G.lineGraph.Adj)

/-- Every entry of `R_rho A` is the corresponding natural relation-then-
adjacency count. -/
theorem relationThenLineNeighborElement_apply
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (rho : C) (edge other : G.edgeSet) :
    ((relationThenLineNeighborElement G P rho : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      (relationThenLineNeighborCount G P rho edge other : Real) := by
  classical
  change
    (((P.relationMatrixBasis rho : P.coherentAlgebra) :
          Matrix G.edgeSet G.edgeSet Real) *
      ((P.coherentPredicate G.lineGraph.Adj : P.coherentAlgebra) :
          Matrix G.edgeSet G.edgeSet Real)) edge other = _
  rw [Matrix.mul_apply, P.coherentPredicate_coe G.lineGraph.Adj hAdj]
  simp only [P.relationMatrixBasis_apply_coe]
  unfold relationThenLineNeighborCount
  trans
      ∑ middle : G.edgeSet,
        if P.color edge middle = rho ∧
            G.lineGraph.Adj middle other then (1 : Real) else 0
  · apply Finset.sum_congr rfl
    intro middle _
    by_cases hcolor : P.color edge middle = rho <;>
      by_cases hadj : G.lineGraph.Adj middle other <;>
      simp [relationMatrixReal_apply, predicateMatrix, hcolor, hadj]
  · exact Finset.sum_boole (R := Real)
      (fun middle : G.edgeSet =>
        P.color edge middle = rho ∧ G.lineGraph.Adj middle other)
      Finset.univ

/-- For an adjacent stable color, the relation condition itself supplies
the missing adjacency to `edge`; hence `R_rho A` really counts common
line-neighbours. -/
theorem relationThenLineNeighborCount_eq_commonWing
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (rho : C) (hrho : IsAdjacentLineColor G P rho)
    (edge other : G.edgeSet) :
    relationThenLineNeighborCount G P rho edge other =
      (Finset.univ.filter fun middle : G.edgeSet =>
        G.lineGraph.Adj edge middle ∧
          G.lineGraph.Adj middle other ∧
          P.color edge middle = rho).card := by
  apply congrArg Finset.card
  ext middle
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hcolor, hmiddle⟩
    refine ⟨?_, hmiddle, hcolor⟩
    apply (hAdj.iff_of_color_eq
      (hcolor.trans (P.color_representative rho).symm)).mpr
    exact hrho
  · rintro ⟨_, hmiddle, hcolor⟩
    exact ⟨hcolor, hmiddle⟩

/-- The relation-product vector selected by a stable pair color `gamma`.
This is the paper's `h^d_gamma`, extended harmlessly to every stable color
coordinate; (A.10) uses it only on adjacent coordinates. -/
def dartRelationNeighborVector
    (_hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (gamma : C) : C → Nat :=
  fun rho => relationThenLineNeighborCount G P rho
    (P.representative gamma).1 (P.representative gamma).2

/-- The `R_rho A` count is constant on every stable relation `gamma`. -/
theorem relationThenLineNeighborCount_eq_dartRelationNeighborVector
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    {edge other : G.edgeSet} (gamma rho : C)
    (hcolor : P.color edge other = gamma) :
    relationThenLineNeighborCount G P rho edge other =
      dartRelationNeighborVector G P hAdj gamma rho := by
  have hentry := P.coherentAlgebra_entry_eq_of_color_eq
    (relationThenLineNeighborElement G P rho).property
    (hcolor.trans (P.color_representative gamma).symm)
  rw [relationThenLineNeighborElement_apply G P hAdj,
    relationThenLineNeighborElement_apply G P hAdj] at hentry
  exact_mod_cast hentry

/-! ## Equation (A.10) -/

/-- A dart coordinate belonging to a nonadjacent stable color is zero. -/
theorem dartProfile_eq_zero_of_not_adjacentLineColor
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (u : X) (edge : G.edgeSet) (huEdge : u ∈ edge.1) (rho : C)
    (hrho : ¬IsAdjacentLineColor G P rho) :
    dartProfile G P u edge rho = 0 := by
  classical
  apply Finset.card_eq_zero.mpr
  apply Finset.eq_empty_of_forall_notMem
  intro other hother
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hother
  rcases hother with ⟨hne, hu, hcolor⟩
  apply hrho
  apply (hAdj.iff_of_color_eq
    (hcolor.trans (P.color_representative rho).symm)).mp
  exact SimpleGraph.lineGraph_adj_iff_exists.mpr
    ⟨hne.symm, ⟨u, huEdge, hu⟩⟩

/-- **Open-wedge dart recovery, equation (A.10), coordinatewise.**

For an adjacent relation coordinate `rho`, the source dart at the center is
the target leg itself (when its color is `rho`) plus the remaining common
line-neighbours recorded by `R_rho A`. -/
theorem dartProfile_openWedge
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w : RootWedge G) (hOpen : w.IsOpen)
    (rho : C) (hrho : IsAdjacentLineColor G P rho) :
    dartProfile G P w.center w.source rho =
      (if P.color w.source w.target = rho then 1 else 0) +
        dartRelationNeighborVector G P hAdj
          (P.color w.source w.target) rho := by
  classical
  let wing : Finset G.edgeSet :=
    Finset.univ.filter fun middle : G.edgeSet =>
      middle ≠ w.source ∧ w.center ∈ middle.1 ∧
        P.color w.source middle = rho
  let rest : Finset G.edgeSet := wing.erase w.target
  let productSupport : Finset G.edgeSet :=
    Finset.univ.filter fun middle : G.edgeSet =>
      P.color w.source middle = rho ∧
        G.lineGraph.Adj middle w.target
  have htargetMem : w.target ∈ wing ↔
      P.color w.source w.target = rho := by
    simp only [wing, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · exact fun h => h.2.2
    · intro hcolor
      exact ⟨w.adjacent.ne.symm, w.center_mem_target, hcolor⟩
  have hsplit : wing.card =
      (if P.color w.source w.target = rho then 1 else 0) + rest.card := by
    by_cases hcolor : P.color w.source w.target = rho
    · rw [if_pos hcolor]
      have hmem := htargetMem.mpr hcolor
      have hcard := Finset.card_erase_add_one hmem
      calc
        wing.card = rest.card + 1 := by
          simpa only [rest] using hcard.symm
        _ = 1 + rest.card := Nat.add_comm _ _
    · rw [if_neg hcolor, Nat.zero_add]
      have hnot : w.target ∉ wing := fun hmem =>
        hcolor (htargetMem.mp hmem)
      simp only [rest, Finset.erase_eq_of_notMem hnot]
  have hrest : rest = productSupport := by
    ext middle
    constructor
    · intro hmiddle
      have herase := Finset.mem_erase.mp hmiddle
      have hwing : middle ≠ w.source ∧ w.center ∈ middle.1 ∧
          P.color w.source middle = rho := by
        simpa only [wing, Finset.mem_filter, Finset.mem_univ, true_and]
          using herase.2
      have hcommon :=
        (RootWedge.isOpen_commonNeighbor_iff (G := G) w hOpen middle).mpr
          ⟨hwing.2.1, hwing.1, herase.1⟩
      exact Finset.mem_filter.mpr
        ⟨Finset.mem_univ _, hwing.2.2, hcommon.2⟩
    · intro hmiddle
      have hfilter : P.color w.source middle = rho ∧
          G.lineGraph.Adj middle w.target := by
        simpa only [productSupport, Finset.mem_filter, Finset.mem_univ,
          true_and] using hmiddle
      have hedgeMiddle : G.lineGraph.Adj w.source middle := by
        apply (hAdj.iff_of_color_eq
          (hfilter.1.trans (P.color_representative rho).symm)).mpr
        exact hrho
      have hcenter :=
        (RootWedge.isOpen_commonNeighbor_iff (G := G) w hOpen middle).mp
          ⟨hedgeMiddle, hfilter.2⟩
      exact Finset.mem_erase.mpr
        ⟨hcenter.2.2, Finset.mem_filter.mpr
          ⟨Finset.mem_univ _, hcenter.2.1, hcenter.1, hfilter.1⟩⟩
  have hcount : productSupport.card =
      dartRelationNeighborVector G P hAdj
        (P.color w.source w.target) rho := by
    change relationThenLineNeighborCount G P rho w.source w.target = _
    exact relationThenLineNeighborCount_eq_dartRelationNeighborVector
      G P hAdj (P.color w.source w.target) rho rfl
  change wing.card = _
  rw [hsplit, hrest, hcount]

/-- Two open representatives of the same stable relation have the same
source dart profile. -/
theorem openWedge_sourceDartProfile_eq_of_color_eq
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w₁ w₂ : RootWedge G) (hOpen₁ : w₁.IsOpen)
    (hOpen₂ : w₂.IsOpen)
    (hcolor : P.color w₁.source w₁.target =
      P.color w₂.source w₂.target) :
    dartProfile G P w₁.center w₁.source =
      dartProfile G P w₂.center w₂.source := by
  funext rho
  by_cases hrho : IsAdjacentLineColor G P rho
  · rw [dartProfile_openWedge G P hAdj w₁ hOpen₁ rho hrho,
      dartProfile_openWedge G P hAdj w₂ hOpen₂ rho hrho, hcolor]
  · rw [dartProfile_eq_zero_of_not_adjacentLineColor G P hAdj
        w₁.center w₁.source w₁.center_mem_source rho hrho,
      dartProfile_eq_zero_of_not_adjacentLineColor G P hAdj
        w₂.center w₂.source w₂.center_mem_source rho hrho]

/-! ## Recovering the unordered endpoint-dart pair in an open fiber -/

/-- The unordered pair of dart profiles at the endpoints of a root edge. -/
def endpointDartProfiles (edge : G.edgeSet) : Sym2 (DartProfile (C := C)) :=
  edge.1.map fun u => dartProfile G P u edge

/-- The endpoint-dart pair on the right root with relation coordinates
pulled back along a stable-color equivalence. -/
def transportedEndpointDartProfiles
    (e : C ≃ D) (edge : H.edgeSet) : Sym2 (DartProfile (C := C)) :=
  edge.1.map fun u rho => dartProfile H Q u edge (e rho)

/-- The source edge of a wedge presents its endpoint dart profiles as the
central dart and the source-outer dart. -/
theorem endpointDartProfiles_wedgeSource (w : RootWedge G) :
    endpointDartProfiles G P w.source =
      s(dartProfile G P w.center w.source,
        dartProfile G P w.sourceOuter w.source) := by
  unfold endpointDartProfiles
  rw [w.source_eq, Sym2.map_mk]

/-- Wedge presentation of a transported endpoint-dart pair. -/
theorem transportedEndpointDartProfiles_wedgeSource
    (e : C ≃ D) (w : RootWedge H) :
    transportedEndpointDartProfiles H Q e w.source =
      s((fun rho => dartProfile H Q w.center w.source (e rho)),
        (fun rho => dartProfile H Q w.sourceOuter w.source (e rho))) := by
  unfold transportedEndpointDartProfiles
  rw [w.source_eq, Sym2.map_mk]

/-- A relation whose source fiber differs from the diagonal fiber of an
edge has zero dart count at either endpoint of that edge. -/
theorem dartProfile_eq_zero_of_sourceFiberColor_ne
    (hEq : EqualityCompatible P) (u : X) (edge : G.edgeSet) (rho : C)
    (hsource : P.sourceFiberColor hEq rho ≠
      P.diagonalFiberColor hEq edge) :
    dartProfile G P u edge rho = 0 := by
  classical
  apply Finset.card_eq_zero.mpr
  apply Finset.eq_empty_of_forall_notMem
  intro other hother
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hother
  rcases hother with ⟨_, _, hcolor⟩
  apply hsource
  have h := P.sourceFiberColor_color hEq edge other
  simpa only [hcolor] using h

/-- Wedge-coordinate form of (A.9) on the source edge. -/
theorem RootWedge.centerDart_add_sourceOuterDart_eq_outValency
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (w : RootWedge G) (rho : C)
    (hsource : P.sourceFiberColor hEq rho =
      P.diagonalFiberColor hEq w.source)
    (hrho : IsAdjacentLineColor G P rho) :
    dartProfile G P w.center w.source rho +
        dartProfile G P w.sourceOuter w.source rho =
      P.outValency rho := by
  let edge : G.edgeSet :=
    ⟨s(w.center, w.sourceOuter), w.center_adj_sourceOuter⟩
  have hedge : edge = w.source := by
    apply Subtype.ext
    exact w.source_eq.symm
  have hsource' : P.sourceFiberColor hEq rho =
      P.diagonalFiberColor hEq edge := by
    rw [hedge]
    exact hsource
  simpa only [edge, hedge] using
    dartProfile_add_eq_outValency G P hEq hAdj hSwap
      w.center_adj_sourceOuter rho hsource' hrho

/-- Two open representatives of one stable relation have the same unordered
pair of endpoint dart profiles.  A.10 fixes the central dart and A.9 then
fixes the opposite endpoint dart by cancellation. -/
theorem endpointDartProfiles_wedgeSource_eq_of_open_color_eq
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (w₁ w₂ : RootWedge G) (hOpen₁ : w₁.IsOpen)
    (hOpen₂ : w₂.IsOpen)
    (hcolor : P.color w₁.source w₁.target =
      P.color w₂.source w₂.target) :
    endpointDartProfiles G P w₁.source =
      endpointDartProfiles G P w₂.source := by
  have hdiag : P.diagonalFiberColor hEq w₁.source =
      P.diagonalFiberColor hEq w₂.source := by
    have h₁ := P.sourceFiberColor_color hEq w₁.source w₁.target
    have h₂ := P.sourceFiberColor_color hEq w₂.source w₂.target
    rw [hcolor] at h₁
    exact h₁.symm.trans h₂
  have hcenter := openWedge_sourceDartProfile_eq_of_color_eq G P hAdj
    w₁ w₂ hOpen₁ hOpen₂ hcolor
  have houter : dartProfile G P w₁.sourceOuter w₁.source =
      dartProfile G P w₂.sourceOuter w₂.source := by
    funext rho
    by_cases hrho : IsAdjacentLineColor G P rho
    · by_cases hsource : P.sourceFiberColor hEq rho =
          P.diagonalFiberColor hEq w₁.source
      · have hsource₂ : P.sourceFiberColor hEq rho =
            P.diagonalFiberColor hEq w₂.source := hsource.trans hdiag
        have hsum₁ := RootWedge.centerDart_add_sourceOuterDart_eq_outValency
          G P hEq hAdj hSwap w₁ rho hsource hrho
        have hsum₂ := RootWedge.centerDart_add_sourceOuterDart_eq_outValency
          G P hEq hAdj hSwap w₂ rho hsource₂ hrho
        rw [congrFun hcenter rho] at hsum₁
        omega
      · have hsource₂ : P.sourceFiberColor hEq rho ≠
            P.diagonalFiberColor hEq w₂.source := fun h =>
          hsource (h.trans hdiag.symm)
        rw [dartProfile_eq_zero_of_sourceFiberColor_ne G P hEq
            w₁.sourceOuter w₁.source rho hsource,
          dartProfile_eq_zero_of_sourceFiberColor_ne G P hEq
            w₂.sourceOuter w₂.source rho hsource₂]
    · rw [dartProfile_eq_zero_of_not_adjacentLineColor G P hAdj
          w₁.sourceOuter w₁.source w₁.sourceOuter_mem_source rho hrho,
        dartProfile_eq_zero_of_not_adjacentLineColor G P hAdj
          w₂.sourceOuter w₂.source w₂.sourceOuter_mem_source rho hrho]
  rw [endpointDartProfiles_wedgeSource G P w₁,
    endpointDartProfiles_wedgeSource G P w₂, hcenter, houter]

/-- If a diagonal edge fiber has an open outgoing relation, that relation
recovers one fixed unordered endpoint-dart pair on the entire fiber. -/
theorem endpointDartProfiles_eq_of_openOutgoingRelation
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (alpha : FiberColor P) (gamma : C)
    (hOpen : IsOpenOutgoingRelation G P hEq hAdj alpha gamma)
    (edge₁ edge₂ : G.edgeSet)
    (hedge₁ : P.diagonalFiberColor hEq edge₁ = alpha)
    (hedge₂ : P.diagonalFiberColor hEq edge₂ = alpha) :
    endpointDartProfiles G P edge₁ = endpointDartProfiles G P edge₂ := by
  have sourceColor_eq (edge : G.edgeSet)
      (hedge : P.diagonalFiberColor hEq edge = alpha) :
      P.color edge edge = P.sourceColor gamma := by
    have hedgeVal := congrArg Subtype.val hedge
    have hsourceVal := congrArg Subtype.val hOpen.sourceFiber
    exact hedgeVal.trans hsourceVal.symm
  have successor (edge : G.edgeSet)
      (hedge : P.diagonalFiberColor hEq edge = alpha) :
      ∃ other : G.edgeSet, P.color edge other = gamma := by
    have hcard : 0 < (Finset.univ.filter fun other : G.edgeSet =>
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
  change endpointDartProfiles G P w₁.source =
    endpointDartProfiles G P w₂.source
  exact endpointDartProfiles_wedgeSource_eq_of_open_color_eq G P
    hEq hAdj hSwap w₁ w₂ (hOpen.isOpen edge₁ other₁ hcolor₁)
      (hOpen.isOpen edge₂ other₂ hcolor₂) (hcolor₁.trans hcolor₂.symm)

end ILGProof.BackwardTransfer

namespace ILGProof.PairRefinement.StablePairPartition.BasisAlgebraBridge

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v} {C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C] [DecidableEq D]
variable {G : SimpleGraph X} {H : SimpleGraph Y}
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable {P : StablePairPartition G.edgeSet C}
variable {Q : StablePairPartition H.edgeSet D}
variable {e : C ≃ D}

/-- A basis-algebra bridge transports `R_rho A`. -/
theorem map_relationThenLineNeighborElement
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (rho : C) :
    basisLinearEquiv P Q e (relationThenLineNeighborElement G P rho) =
      relationThenLineNeighborElement H Q (e rho) := by
  unfold relationThenLineNeighborElement
  rw [B.map_mul, basisLinearEquiv_relationMatrixBasis, B.map_adjacency]

/-- Corresponding stable pair entries of `R_rho A` agree. -/
theorem relationThenLineNeighborElement_entry_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (rho : C) {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    ((relationThenLineNeighborElement H Q (e rho) : Q.coherentAlgebra) :
        Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((relationThenLineNeighborElement G P rho : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := P.basisLinearEquiv_entry_eq_of_color_eq Q e
    (relationThenLineNeighborElement G P rho) hcolor
  rw [B.map_relationThenLineNeighborElement rho] at hentry
  exact hentry

/-- Natural-number transport of every `R_rho A` count. -/
theorem relationThenLineNeighborCount_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (rho : C) {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    relationThenLineNeighborCount H Q (e rho) edge' other' =
      relationThenLineNeighborCount G P rho edge other := by
  have hentry := B.relationThenLineNeighborElement_entry_transport rho hcolor
  rw [relationThenLineNeighborElement_apply H Q B.adjacencyCompatibleQ,
    relationThenLineNeighborElement_apply G P B.adjacencyCompatibleP]
    at hentry
  exact_mod_cast hentry

/-- Every coordinate of `h^d_gamma` transports under the bridge. -/
theorem dartRelationNeighborVector_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (gamma rho : C) :
    dartRelationNeighborVector H Q B.adjacencyCompatibleQ
        (e gamma) (e rho) =
      dartRelationNeighborVector G P B.adjacencyCompatibleP gamma rho := by
  unfold dartRelationNeighborVector
  exact B.relationThenLineNeighborCount_transport rho
    (Q.color_representative (e gamma) |>.trans
      (congrArg e (P.color_representative gamma)).symm)

/-- Bridge-generic transport of the source dart on corresponding open
wedges. -/
theorem openWedge_sourceDartProfile_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (wG : RootWedge G) (wH : RootWedge H)
    (hOpenG : wG.IsOpen) (hOpenH : wH.IsOpen)
    (hcolor : Q.color wH.source wH.target =
      e (P.color wG.source wG.target)) :
    dartProfile G P wG.center wG.source =
      fun rho => dartProfile H Q wH.center wH.source (e rho) := by
  funext rho
  by_cases hrho : IsAdjacentLineColor G P rho
  · have hrhoH : IsAdjacentLineColor H Q (e rho) :=
      (B.adjacencyRepresentative_iff rho).mp hrho
    rw [dartProfile_openWedge G P B.adjacencyCompatibleP
        wG hOpenG rho hrho,
      dartProfile_openWedge H Q B.adjacencyCompatibleQ
        wH hOpenH (e rho) hrhoH,
      hcolor, B.dartRelationNeighborVector_transport
        (P.color wG.source wG.target) rho]
    simp only [Equiv.apply_eq_iff_eq]
  · have hrhoH : ¬IsAdjacentLineColor H Q (e rho) := fun h =>
      hrho ((B.adjacencyRepresentative_iff rho).mpr h)
    rw [dartProfile_eq_zero_of_not_adjacentLineColor G P
        B.adjacencyCompatibleP wG.center wG.source wG.center_mem_source
          rho hrho,
      dartProfile_eq_zero_of_not_adjacentLineColor H Q
        B.adjacencyCompatibleQ wH.center wH.source wH.center_mem_source
          (e rho) hrhoH]

end ILGProof.PairRefinement.StablePairPartition.BasisAlgebraBridge

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

section GenericCross

variable {X : Type u} {Y : Type v} {C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C] [DecidableEq D]
variable {G : SimpleGraph X} {H : SimpleGraph Y}
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable {P : StablePairPartition G.edgeSet C}
variable {Q : StablePairPartition H.edgeSet D}
variable {e : C ≃ D}

/-- For corresponding open wedges, A.10 transports the central dart and
A.9 transports the opposite dart, hence the entire unordered endpoint
dart pair of the source edge. -/
theorem endpointDartProfiles_wedgeSource_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (wG : RootWedge G) (wH : RootWedge H)
    (hOpenG : wG.IsOpen) (hOpenH : wH.IsOpen)
    (hcolor : Q.color wH.source wH.target =
      e (P.color wG.source wG.target)) :
    endpointDartProfiles G P wG.source =
      transportedEndpointDartProfiles H Q e wH.source := by
  have hdiag : B.fiberColorEquiv
        (P.diagonalFiberColor B.equalityCompatibleP wG.source) =
      Q.diagonalFiberColor B.equalityCompatibleQ wH.source := by
    have hG := P.sourceFiberColor_color B.equalityCompatibleP
      wG.source wG.target
    have hH := Q.sourceFiberColor_color B.equalityCompatibleQ
      wH.source wH.target
    calc
      B.fiberColorEquiv
          (P.diagonalFiberColor B.equalityCompatibleP wG.source) =
          B.fiberColorEquiv
            (P.sourceFiberColor B.equalityCompatibleP
              (P.color wG.source wG.target)) := congrArg _ hG.symm
      _ = Q.sourceFiberColor B.equalityCompatibleQ
          (e (P.color wG.source wG.target)) :=
        B.fiberColorEquiv_source (P.color wG.source wG.target)
      _ = Q.sourceFiberColor B.equalityCompatibleQ
          (Q.color wH.source wH.target) := by rw [hcolor]
      _ = Q.diagonalFiberColor B.equalityCompatibleQ wH.source := hH
  have hcenter := B.openWedge_sourceDartProfile_transport
    wG wH hOpenG hOpenH hcolor
  have houter : dartProfile G P wG.sourceOuter wG.source =
      fun rho => dartProfile H Q wH.sourceOuter wH.source (e rho) := by
    funext rho
    by_cases hrho : IsAdjacentLineColor G P rho
    · have hrhoH : IsAdjacentLineColor H Q (e rho) :=
        (B.adjacencyRepresentative_iff rho).mp hrho
      by_cases hsource : P.sourceFiberColor B.equalityCompatibleP rho =
          P.diagonalFiberColor B.equalityCompatibleP wG.source
      · have hsourceH : Q.sourceFiberColor B.equalityCompatibleQ (e rho) =
            Q.diagonalFiberColor B.equalityCompatibleQ wH.source := by
          calc
            Q.sourceFiberColor B.equalityCompatibleQ (e rho) =
                B.fiberColorEquiv
                  (P.sourceFiberColor B.equalityCompatibleP rho) :=
              (B.fiberColorEquiv_source rho).symm
            _ = B.fiberColorEquiv
                (P.diagonalFiberColor B.equalityCompatibleP wG.source) :=
              congrArg _ hsource
            _ = Q.diagonalFiberColor B.equalityCompatibleQ wH.source := hdiag
        have hsumG :=
          RootWedge.centerDart_add_sourceOuterDart_eq_outValency G P
            B.equalityCompatibleP B.adjacencyCompatibleP B.swapCompatibleP
              wG rho hsource hrho
        have hsumH :=
          RootWedge.centerDart_add_sourceOuterDart_eq_outValency H Q
            B.equalityCompatibleQ B.adjacencyCompatibleQ B.swapCompatibleQ
              wH (e rho) hsourceH hrhoH
        have hout := B.map_outValency rho
        rw [congrFun hcenter rho] at hsumG
        omega
      · have hsourceH : Q.sourceFiberColor B.equalityCompatibleQ (e rho) ≠
            Q.diagonalFiberColor B.equalityCompatibleQ wH.source := by
          intro hs
          apply hsource
          apply B.fiberColorEquiv.injective
          calc
            B.fiberColorEquiv
                (P.sourceFiberColor B.equalityCompatibleP rho) =
                Q.sourceFiberColor B.equalityCompatibleQ (e rho) :=
              B.fiberColorEquiv_source rho
            _ = Q.diagonalFiberColor B.equalityCompatibleQ wH.source := hs
            _ = B.fiberColorEquiv
                (P.diagonalFiberColor B.equalityCompatibleP wG.source) :=
              hdiag.symm
        rw [dartProfile_eq_zero_of_sourceFiberColor_ne G P
            B.equalityCompatibleP wG.sourceOuter wG.source rho hsource,
          dartProfile_eq_zero_of_sourceFiberColor_ne H Q
            B.equalityCompatibleQ wH.sourceOuter wH.source (e rho) hsourceH]
    · have hrhoH : ¬IsAdjacentLineColor H Q (e rho) := fun h =>
        hrho ((B.adjacencyRepresentative_iff rho).mpr h)
      rw [dartProfile_eq_zero_of_not_adjacentLineColor G P
          B.adjacencyCompatibleP wG.sourceOuter wG.source
            wG.sourceOuter_mem_source rho hrho,
        dartProfile_eq_zero_of_not_adjacentLineColor H Q
          B.adjacencyCompatibleQ wH.sourceOuter wH.source
            wH.sourceOuter_mem_source (e rho) hrhoH]
  rw [endpointDartProfiles_wedgeSource G P wG,
    transportedEndpointDartProfiles_wedgeSource H Q e wH,
    hcenter, houter]

end GenericCross

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-! ## Canonical cross-root consequences -/

/-- Corresponding open wedges have equal source dart profiles after pulling
the right-hand relation coordinates back along the canonical color
equivalence. -/
theorem openWedge_sourceDartProfile_transport
    (Ctxt : ResidualContext G H)
    (wG : RootWedge G) (wH : RootWedge H)
    (hOpenG : wG.IsOpen) (hOpenH : wH.IsOpen)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target)) :
    dartProfile G (LinePartitionG G H) wG.center wG.source =
      normalizedDartProfileH G H Ctxt.lineEquivalent wH.center wH.source := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  funext rho
  unfold normalizedDartProfileH
  by_cases hrho : IsAdjacentLineColor G PG rho
  · have hrhoH : IsAdjacentLineColor H PH
        (lineColorEquiv G H Ctxt.lineEquivalent rho) :=
      (B.adjacencyRepresentative_iff rho).mp hrho
    rw [dartProfile_openWedge G PG B.adjacencyCompatibleP
        wG hOpenG rho hrho,
      dartProfile_openWedge H PH B.adjacencyCompatibleQ
        wH hOpenH (lineColorEquiv G H Ctxt.lineEquivalent rho) hrhoH]
    rw [hcolor, B.dartRelationNeighborVector_transport
      ((LinePartitionG G H).color wG.source wG.target) rho]
    simp only [Equiv.apply_eq_iff_eq]
    rfl
  · have hrhoH : ¬IsAdjacentLineColor H PH
        (lineColorEquiv G H Ctxt.lineEquivalent rho) := fun h =>
      hrho ((B.adjacencyRepresentative_iff rho).mpr h)
    rw [dartProfile_eq_zero_of_not_adjacentLineColor G PG
        B.adjacencyCompatibleP wG.center wG.source wG.center_mem_source
          rho hrho,
      dartProfile_eq_zero_of_not_adjacentLineColor H PH
        B.adjacencyCompatibleQ wH.center wH.source wH.center_mem_source
          (lineColorEquiv G H Ctxt.lineEquivalent rho) hrhoH]

/-- The reusable open-relation portion of dart recovery.  It records both
same-root constancy and cross-root transport without assuming the hard
closed equal-profile case handled by the closed-relation dart-recovery
pipeline. -/
structure OpenDartProfileBridgeData (Ctxt : ResidualContext G H) : Prop where
  left_open_const : ∀ (w₁ w₂ : RootWedge G),
    w₁.IsOpen → w₂.IsOpen →
    (LinePartitionG G H).color w₁.source w₁.target =
      (LinePartitionG G H).color w₂.source w₂.target →
    dartProfile G (LinePartitionG G H) w₁.center w₁.source =
      dartProfile G (LinePartitionG G H) w₂.center w₂.source
  right_open_const : ∀ (w₁ w₂ : RootWedge H),
    w₁.IsOpen → w₂.IsOpen →
    (LinePartitionH G H).color w₁.source w₁.target =
      (LinePartitionH G H).color w₂.source w₂.target →
    dartProfile H (LinePartitionH G H) w₁.center w₁.source =
      dartProfile H (LinePartitionH G H) w₂.center w₂.source
  transport_open : ∀ (wG : RootWedge G) (wH : RootWedge H),
    wG.IsOpen → wH.IsOpen →
    (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target) →
    dartProfile G (LinePartitionG G H) wG.center wG.source =
      normalizedDartProfileH G H Ctxt.lineEquivalent wH.center wH.source
  left_open_endpoint_const : ∀ (w₁ w₂ : RootWedge G),
    w₁.IsOpen → w₂.IsOpen →
    (LinePartitionG G H).color w₁.source w₁.target =
      (LinePartitionG G H).color w₂.source w₂.target →
    endpointDartProfiles G (LinePartitionG G H) w₁.source =
      endpointDartProfiles G (LinePartitionG G H) w₂.source
  right_open_endpoint_const : ∀ (w₁ w₂ : RootWedge H),
    w₁.IsOpen → w₂.IsOpen →
    (LinePartitionH G H).color w₁.source w₁.target =
      (LinePartitionH G H).color w₂.source w₂.target →
    endpointDartProfiles H (LinePartitionH G H) w₁.source =
      endpointDartProfiles H (LinePartitionH G H) w₂.source
  transport_open_endpoints : ∀ (wG : RootWedge G) (wH : RootWedge H),
    wG.IsOpen → wH.IsOpen →
    (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target) →
    endpointDartProfiles G (LinePartitionG G H) wG.source =
      transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent) wH.source

/-- Equations (A.9)--(A.10) supply the complete open-relation bridge. -/
theorem ResidualContext.openDartProfileBridgeData
    (Ctxt : ResidualContext G H) : OpenDartProfileBridgeData G H Ctxt := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  exact
    { left_open_const := fun w₁ w₂ h₁ h₂ hc =>
        openWedge_sourceDartProfile_eq_of_color_eq G
          (LinePartitionG G H) B.adjacencyCompatibleP w₁ w₂ h₁ h₂ hc
      right_open_const := fun w₁ w₂ h₁ h₂ hc =>
        openWedge_sourceDartProfile_eq_of_color_eq H
          (LinePartitionH G H) B.adjacencyCompatibleQ w₁ w₂ h₁ h₂ hc
      transport_open := fun wG wH hG hH hc =>
        openWedge_sourceDartProfile_transport G H Ctxt wG wH hG hH hc
      left_open_endpoint_const := fun w₁ w₂ h₁ h₂ hc =>
        endpointDartProfiles_wedgeSource_eq_of_open_color_eq G
          (LinePartitionG G H) B.equalityCompatibleP B.adjacencyCompatibleP
            B.swapCompatibleP w₁ w₂ h₁ h₂ hc
      right_open_endpoint_const := fun w₁ w₂ h₁ h₂ hc =>
        endpointDartProfiles_wedgeSource_eq_of_open_color_eq H
          (LinePartitionH G H) B.equalityCompatibleQ B.adjacencyCompatibleQ
            B.swapCompatibleQ w₁ w₂ h₁ h₂ hc
      transport_open_endpoints := fun wG wH hG hH hc =>
        endpointDartProfiles_wedgeSource_transport B wG wH hG hH hc }

/-- Downstream dart recovery needs both the already-proved open branch and
the central star-profile selector.  The latter is kept as the exact,
transparent premise supplied by `CentralStarProfileInterface`; no closed
equal-dart conclusion is smuggled into this package. -/
structure DartRecoveryInputData (Ctxt : ResidualContext G H) : Prop where
  openData : OpenDartProfileBridgeData G H Ctxt
  centralStars : CentralStarProfileBridgeData G H Ctxt

/-- Package the unconditional open branch together with an explicitly
provided central-star bridge. -/
theorem ResidualContext.dartRecoveryInputData
    (Ctxt : ResidualContext G H)
    (centralStars : CentralStarProfileBridgeData G H Ctxt) :
    DartRecoveryInputData G H Ctxt :=
  ⟨Ctxt.openDartProfileBridgeData G H, centralStars⟩

end ILGProof.BackwardTransfer
