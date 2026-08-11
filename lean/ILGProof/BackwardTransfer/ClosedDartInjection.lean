import ILGProof.BackwardTransfer.ClosedDartPositiveCoordinates

/-!
# The closing-edge injection

For a hypothetical closed source-dart mismatch, every `rho`- or
`sigma`-neighbor in the `x` wing closes to a `rho`-neighbor in the opposite
`y` wing.  The closing operation is injective.  Its cardinal inequality is
incompatible with (A.12) and completes the local coherent-carrier
contradiction.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace CrossClosedSourceDartMismatch

variable {G H} {wG : RootWedge G} {wH : RootWedge H}
variable {Ctxt : ResidualContext G H}

/-- The source-endpoint wing in one stable relation. -/
def sourceWing
    (_M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (label : LineColorG G H) : Finset G.edgeSet :=
  Finset.univ.filter fun other : G.edgeSet =>
    other ≠ wG.source ∧ wG.center ∈ other.1 ∧
      (LinePartitionG G H).color wG.source other = label

/-- The disjoint union of the two exceptional source wings. -/
def closingDomain
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    Finset G.edgeSet :=
  M.sourceWing M.rho ∪ M.sourceWing M.sigma

/-- The `rho` wing at the opposite endpoint of the source edge. -/
def outerRhoWing
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    Finset G.edgeSet :=
  Finset.univ.filter fun other : G.edgeSet =>
    other ≠ wG.source ∧ wG.sourceOuter ∈ other.1 ∧
      (LinePartitionG G H).color wG.source other = M.rho

theorem sourceWing_card
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (label : LineColorG G H) :
    (M.sourceWing label).card = M.x label := rfl

theorem outerRhoWing_card
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.outerRhoWing.card = M.y M.rho := by
  change dartProfile G (LinePartitionG G H) wG.sourceOuter
      wG.source M.rho = M.y M.rho
  exact congrFun M.oppositeDarts.1 M.rho

theorem sourceWings_disjoint
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    Disjoint (M.sourceWing M.rho) (M.sourceWing M.sigma) := by
  rw [Finset.disjoint_left]
  intro edge hrho hsigma
  have hrhoData := (Finset.mem_filter.mp hrho).2
  have hsigmaData := (Finset.mem_filter.mp hsigma).2
  exact M.rho_ne_sigma (hrhoData.2.2.symm.trans hsigmaData.2.2)

theorem closingDomain_card
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.closingDomain.card = M.x M.rho + M.x M.sigma := by
  rw [closingDomain, Finset.card_union_of_disjoint M.sourceWings_disjoint,
    M.sourceWing_card, M.sourceWing_card]

theorem closingDomain_ne_source
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    edge.1 ≠ wG.source := by
  rcases Finset.mem_union.mp edge.2 with hrho | hsigma
  · exact (Finset.mem_filter.mp hrho).2.1
  · exact (Finset.mem_filter.mp hsigma).2.1

theorem closingDomain_center_mem
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    wG.center ∈ edge.1.1 := by
  rcases Finset.mem_union.mp edge.2 with hrho | hsigma
  · exact (Finset.mem_filter.mp hrho).2.2.1
  · exact (Finset.mem_filter.mp hsigma).2.2.1

theorem closingDomain_color
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    (LinePartitionG G H).color wG.source edge.1 = M.rho ∨
      (LinePartitionG G H).color wG.source edge.1 = M.sigma := by
  rcases Finset.mem_union.mp edge.2 with hrho | hsigma
  · exact Or.inl (Finset.mem_filter.mp hrho).2.2.2
  · exact Or.inr (Finset.mem_filter.mp hsigma).2.2.2

/-- The noncentral endpoint of a domain edge. -/
def domainOuterVertex
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) : X :=
  Sym2.Mem.other (M.closingDomain_center_mem edge)

theorem domain_center_adj
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    G.Adj wG.center (M.domainOuterVertex edge) := by
  unfold domainOuterVertex
  rw [← G.mem_edgeSet,
    Sym2.other_spec (M.closingDomain_center_mem edge)]
  exact edge.1.2

theorem domain_edge_value
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    edge.1.1 = s(wG.center, M.domainOuterVertex edge) :=
  (Sym2.other_spec (M.closingDomain_center_mem edge)).symm

theorem domainOuter_ne_sourceOuter
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    M.domainOuterVertex edge ≠ wG.sourceOuter := by
  intro heq
  apply M.closingDomain_ne_source edge
  apply Subtype.ext
  calc
    edge.1.1 = s(wG.center, M.domainOuterVertex edge) := M.domain_edge_value edge
    _ = s(wG.center, wG.sourceOuter) := congrArg _ heq
    _ = wG.source.1 := wG.source_eq.symm

/-- The wedge with the original source edge and one domain edge as target. -/
def domainWedge
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    RootWedge G :=
  RootWedge.ofAdjacentEdges wG.center_adj_sourceOuter
    (M.domain_center_adj edge) (M.domainOuter_ne_sourceOuter edge).symm

theorem domainWedge_center
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    (M.domainWedge edge).center = wG.center := by
  simp [domainWedge]

theorem domainWedge_source
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    (M.domainWedge edge).source = wG.source := by
  apply Subtype.ext
  simpa only [domainWedge, RootWedge.ofAdjacentEdges_source] using
    wG.source_eq.symm

theorem domainWedge_target
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    (M.domainWedge edge).target = edge.1 := by
  apply Subtype.ext
  simpa only [domainWedge, RootWedge.ofAdjacentEdges_target] using
    (M.domain_edge_value edge).symm

/-- The fixed `y`-centered `rho`-wedge supplied by the original closing
edge. -/
def outerRhoWedge
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) : RootWedge G :=
  RootWedge.ofAdjacentEdges wG.center_adj_sourceOuter.symm M.closedG
    wG.center_ne_targetOuter

theorem outerRhoWedge_center
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.outerRhoWedge.center = wG.sourceOuter := by
  simp [outerRhoWedge]

theorem outerRhoWedge_source
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.outerRhoWedge.source = wG.source := by
  apply Subtype.ext
  simp only [outerRhoWedge, RootWedge.ofAdjacentEdges_source]
  exact Sym2.eq_swap.trans wG.source_eq.symm

theorem outerRhoWedge_target
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.outerRhoWedge.target = wG.closingEdge M.closedG := by
  apply Subtype.ext
  rfl

theorem outerRhoWedge_closed
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.outerRhoWedge.IsClosed := by
  change G.Adj M.outerRhoWedge.sourceOuter M.outerRhoWedge.targetOuter
  simpa only [outerRhoWedge, RootWedge.ofAdjacentEdges_sourceOuter,
    RootWedge.ofAdjacentEdges_targetOuter] using wG.center_adj_targetOuter

/-- Closedness and the forced closing color for one domain wedge. -/
structure DomainWedgeClosingData
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) : Prop where
  closed : (M.domainWedge edge).IsClosed
  closingColor : (LinePartitionG G H).color (M.domainWedge edge).source
      ((M.domainWedge edge).closingEdge closed) = M.rho

/-- Every `rho`- or `sigma`-neighbor closes to a `rho`-neighbor at the
opposite endpoint. -/
theorem domainWedgeClosingData
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    DomainWedgeClosingData M edge := by
  let PG := LinePartitionG G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  have hxDart : dartProfile G PG (M.domainWedge edge).center
      (M.domainWedge edge).source = M.x := by
    rw [M.domainWedge_center, M.domainWedge_source]
  rcases M.closingDomain_color edge with hrho | hsigma
  · have hpairColor : PG.color (M.domainWedge edge).source
        (M.domainWedge edge).target =
        PG.color M.outerRhoWedge.source M.outerRhoWedge.target := by
      rw [M.domainWedge_source, M.domainWedge_target,
        M.outerRhoWedge_source, M.outerRhoWedge_target, hrho]
    have hclosed : (M.domainWedge edge).IsClosed := by
      by_contra hopen
      have hopenOuter := (Ctxt.wedgeOpennessCompatibleG G H
        (M.domainWedge edge) M.outerRhoWedge hpairColor).mp
          (show (M.domainWedge edge).IsOpen from hopen)
      exact hopenOuter M.outerRhoWedge_closed
    have hdiff := (M.domainWedge edge).closedWedgeDartDifference_of_color_eq
      G PG B.adjacencyCompatibleP M.outerRhoWedge hclosed
        M.outerRhoWedge_closed hpairColor
    have hyDart : dartProfile G PG M.outerRhoWedge.center
        M.outerRhoWedge.source = M.y := by
      rw [M.outerRhoWedge_center, M.outerRhoWedge_source,
        M.oppositeDarts.1]
    rw [hxDart, hyDart] at hdiff
    exact ⟨hclosed,
      (hdiff.labels_eq_of_same_profiles M.difference M.profiles_ne).1⟩
  · have hcross : (LinePartitionH G H).color wH.source wH.target =
        e (PG.color (M.domainWedge edge).source
          (M.domainWedge edge).target) := by
      calc
        (LinePartitionH G H).color wH.source wH.target = e M.gamma := M.color
        _ = e M.sigma := congrArg e M.sigma_eq_gamma.symm
        _ = e (PG.color (M.domainWedge edge).source
            (M.domainWedge edge).target) := by
          rw [M.domainWedge_source, M.domainWedge_target, hsigma]
    have hclosed : (M.domainWedge edge).IsClosed := by
      by_contra hopen
      have hopenH := (Ctxt.crossWedgeOpennessCompatible G H
        (M.domainWedge edge) wH hcross).mp
          (show (M.domainWedge edge).IsOpen from hopen)
      exact hopenH M.closedH
    have hdiff := closedWedgeDartDifference_transport G H Ctxt
      (M.domainWedge edge) wH hclosed M.closedH hcross
    rw [hxDart] at hdiff
    exact ⟨hclosed,
      (hdiff.labels_eq_of_same_profiles M.difference M.profiles_ne).1⟩

/-- The closing edge as an element of the opposite `rho` wing. -/
def closingImage
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    {edge : G.edgeSet // edge ∈ M.outerRhoWing} := by
  let D := M.domainWedgeClosingData edge
  let image := (M.domainWedge edge).closingEdge D.closed
  refine ⟨image, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
  refine ⟨?_, ?_, ?_⟩
  · intro heq
    apply (M.domainWedge edge).closingEdge_ne_source D.closed
    exact heq.trans (M.domainWedge_source edge).symm
  · have hmem := (M.domainWedge edge).sourceOuter_mem_closingEdge D.closed
    dsimp only [image]
    simpa only [domainWedge, RootWedge.ofAdjacentEdges_sourceOuter] using hmem
  · rw [← M.domainWedge_source edge]
    exact D.closingColor

theorem closingImage_value
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH)
    (edge : {edge : G.edgeSet // edge ∈ M.closingDomain}) :
    (M.closingImage edge).1.1 =
      s(wG.sourceOuter, M.domainOuterVertex edge) := by
  change ((M.domainWedge edge).closingEdge
    (M.domainWedgeClosingData edge).closed).1 = _
  simp only [RootWedge.closingEdge_val, domainWedge,
    RootWedge.ofAdjacentEdges_sourceOuter,
    RootWedge.ofAdjacentEdges_targetOuter]

theorem closingImage_injective
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    Function.Injective M.closingImage := by
  intro first second heq
  have hvalue := congrArg (fun edge => edge.1.1) heq
  rw [M.closingImage_value, M.closingImage_value] at hvalue
  have houter : M.domainOuterVertex first = M.domainOuterVertex second :=
    Sym2.congr_right.mp hvalue
  apply Subtype.ext
  apply Subtype.ext
  calc
    first.1.1 = s(wG.center, M.domainOuterVertex first) :=
      M.domain_edge_value first
    _ = s(wG.center, M.domainOuterVertex second) := congrArg _ houter
    _ = second.1.1 := (M.domain_edge_value second).symm

/-- The closing-edge injection gives the paper's final inequality. -/
theorem closingEdgeInjection
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.x M.rho + M.x M.sigma ≤ M.y M.rho := by
  have hcard := Fintype.card_le_of_injective M.closingImage
    M.closingImage_injective
  rw [Fintype.card_coe, Fintype.card_coe, M.closingDomain_card,
    M.outerRhoWing_card] at hcard
  exact hcard

/-- No transported closed relation can carry two different source-dart
profiles. -/
theorem false
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) : False :=
  M.difference.not_add_le_second_rho_of_second_sigma_pos M.rho_ne_sigma
    M.y_sigma_pos M.closingEdgeInjection

end CrossClosedSourceDartMismatch

end ILGProof.BackwardTransfer
