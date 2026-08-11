import ILGProof.BackwardTransfer.DartProfileRecovery
import ILGProof.BackwardTransfer.MatchingWitnessGeometry

/-!
# Closed-relation dart recovery

This file formalizes the subtraction-free closed-wedge dart identity behind
the closed-dart difference identity (A.11), its exact coordinate consequences
(A.12), and the associated coherent carrier.  The carrier is identified with a
natural weighted count, transported through every basis-algebra bridge, and
reduced to an ordinary triple-common-neighbor count when `R_rho` is
functional at the source edge.

The final cubic `K₄` argument and the later injection contradiction are not
silently assumed here.  The interface at the end isolates exactly the closed
source-dart constancy/transport obligation that those geometric arguments
must discharge.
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

/-! ## The closed-wedge dart balance -/

/-- The unit vector at a stable relation coordinate. -/
def relationUnitDartProfile (rho : C) : DartProfile (C := C) :=
  fun delta => if rho = delta then 1 else 0

/-- Add one stable-relation unit vector to a dart profile. -/
def dartProfilePlusRelation
    (profile : DartProfile (C := C)) (rho : C) : DartProfile (C := C) :=
  fun delta => profile delta + relationUnitDartProfile rho delta

/-- Subtraction-free closed-wedge listing.

The coordinate formula is needed only on adjacent line colors: the paper's
dart vector is indexed by the adjacent relations leaving the source fiber.
The explicit zero field records that a genuine dart profile vanishes on all
other stable colors. -/
structure ClosedWedgeDartBalance
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (gamma : C) (profile : DartProfile (C := C))
    (closingLegColor : C) : Prop where
  closing_adjacent : IsAdjacentLineColor G P closingLegColor
  coordinate : ∀ delta : C, IsAdjacentLineColor G P delta →
    profile delta + relationUnitDartProfile closingLegColor delta =
      relationUnitDartProfile gamma delta +
        dartRelationNeighborVector G P hAdj gamma delta
  zero_of_not_adjacent : ∀ delta : C, ¬IsAdjacentLineColor G P delta →
    profile delta = 0

/-- Coordinatewise closed-wedge identity

`d(center,source) + e_closing = e_gamma + h^d_gamma`.

This is the natural-number form of the direct listing immediately preceding
(A.11); no vector subtraction occurs. -/
theorem RootWedge.closed_dartProfile_balance_coordinate
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w : RootWedge G) (hclosed : w.IsClosed)
    (delta : C) (hdelta : IsAdjacentLineColor G P delta) :
    dartProfile G P w.center w.source delta +
        relationUnitDartProfile
          (P.color w.source (w.closingEdge hclosed)) delta =
      relationUnitDartProfile (P.color w.source w.target) delta +
        dartRelationNeighborVector G P hAdj
          (P.color w.source w.target) delta := by
  classical
  let wing : Finset G.edgeSet :=
    Finset.univ.filter fun middle : G.edgeSet =>
      middle ≠ w.source ∧ w.center ∈ middle.1 ∧
        P.color w.source middle = delta
  let rest : Finset G.edgeSet := wing.erase w.target
  let productSupport : Finset G.edgeSet :=
    Finset.univ.filter fun middle : G.edgeSet =>
      P.color w.source middle = delta ∧
        G.lineGraph.Adj middle w.target
  let closing := w.closingEdge hclosed
  have htargetMem : w.target ∈ wing ↔
      P.color w.source w.target = delta := by
    simp only [wing, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · exact fun h => h.2.2
    · intro hcolor
      exact ⟨w.adjacent.ne.symm, w.center_mem_target, hcolor⟩
  have hwingCard : wing.card =
      relationUnitDartProfile (P.color w.source w.target) delta +
        rest.card := by
    by_cases hcolor : P.color w.source w.target = delta
    · rw [show relationUnitDartProfile
          (P.color w.source w.target) delta = 1 by
            simp [relationUnitDartProfile, hcolor]]
      have hmem := htargetMem.mpr hcolor
      have hcard := Finset.card_erase_add_one hmem
      calc
        wing.card = rest.card + 1 := by
          simpa only [rest] using hcard.symm
        _ = 1 + rest.card := Nat.add_comm _ _
    · rw [show relationUnitDartProfile
          (P.color w.source w.target) delta = 0 by
            simp [relationUnitDartProfile, hcolor], Nat.zero_add]
      have hnot : w.target ∉ wing := fun hmem =>
        hcolor (htargetMem.mp hmem)
      simp only [rest, Finset.erase_eq_of_notMem hnot]
  have hclosingNotRest : closing ∉ rest := by
    intro hmem
    have hwing := (Finset.mem_erase.mp hmem).2
    have hdata := Finset.mem_filter.mp hwing
    exact w.center_not_mem_closingEdge hclosed hdata.2.2.1
  have hproductCard : productSupport.card =
      rest.card + relationUnitDartProfile
        (P.color w.source closing) delta := by
    by_cases hclosingColor : P.color w.source closing = delta
    · have heq : productSupport = insert closing rest := by
        ext middle
        constructor
        · intro hmiddle
          have hdata := Finset.mem_filter.mp hmiddle
          have hsourceMiddle : G.lineGraph.Adj w.source middle := by
            apply (hAdj.iff_of_color_eq
              (hdata.2.1.trans (P.color_representative delta).symm)).mpr
            exact hdelta
          rcases (w.isClosed_commonNeighbor_iff G hclosed middle).mp
              ⟨hsourceMiddle, hdata.2.2⟩ with hcenter | hclose
          · exact Finset.mem_insert_of_mem
              (Finset.mem_erase.mpr ⟨hcenter.2.2,
                Finset.mem_filter.mpr
                  ⟨Finset.mem_univ _, hcenter.2.1, hcenter.1,
                    hdata.2.1⟩⟩)
          · exact Finset.mem_insert.mpr (Or.inl hclose)
        · intro hmiddle
          rcases Finset.mem_insert.mp hmiddle with rfl | hrest
          · exact Finset.mem_filter.mpr
              ⟨Finset.mem_univ _, hclosingColor,
                w.closingEdge_adj_target hclosed⟩
          · have herase := Finset.mem_erase.mp hrest
            have hdata := Finset.mem_filter.mp herase.2
            have hcommon :=
              (w.isClosed_commonNeighbor_iff G hclosed middle).mpr
                (Or.inl ⟨hdata.2.2.1, hdata.2.1, herase.1⟩)
            exact Finset.mem_filter.mpr
              ⟨Finset.mem_univ _, hdata.2.2.2, hcommon.2⟩
      rw [heq, Finset.card_insert_of_notMem hclosingNotRest]
      simp [relationUnitDartProfile, hclosingColor]
    · have heq : productSupport = rest := by
        ext middle
        constructor
        · intro hmiddle
          have hdata := Finset.mem_filter.mp hmiddle
          have hsourceMiddle : G.lineGraph.Adj w.source middle := by
            apply (hAdj.iff_of_color_eq
              (hdata.2.1.trans (P.color_representative delta).symm)).mpr
            exact hdelta
          rcases (w.isClosed_commonNeighbor_iff G hclosed middle).mp
              ⟨hsourceMiddle, hdata.2.2⟩ with hcenter | hclose
          · exact Finset.mem_erase.mpr ⟨hcenter.2.2,
              Finset.mem_filter.mpr
                ⟨Finset.mem_univ _, hcenter.2.1, hcenter.1,
                  hdata.2.1⟩⟩
          · subst middle
            exact (hclosingColor hdata.2.1).elim
        · intro hmiddle
          have herase := Finset.mem_erase.mp hmiddle
          have hdata := Finset.mem_filter.mp herase.2
          have hcommon :=
            (w.isClosed_commonNeighbor_iff G hclosed middle).mpr
              (Or.inl ⟨hdata.2.2.1, hdata.2.1, herase.1⟩)
          exact Finset.mem_filter.mpr
            ⟨Finset.mem_univ _, hdata.2.2.2, hcommon.2⟩
      rw [heq]
      simp [relationUnitDartProfile, hclosingColor]
  have hproductCount : productSupport.card =
      dartRelationNeighborVector G P hAdj
        (P.color w.source w.target) delta := by
    change relationThenLineNeighborCount G P delta w.source w.target = _
    exact relationThenLineNeighborCount_eq_dartRelationNeighborVector
      G P hAdj (P.color w.source w.target) delta rfl
  change wing.card + _ = _ + _
  rw [hwingCard, ← hproductCount, hproductCard]
  simp only [closing]
  omega

/-- Every closed wedge realizes the packaged dart balance. -/
theorem RootWedge.closedWedgeDartBalance
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w : RootWedge G) (hclosed : w.IsClosed) :
    ClosedWedgeDartBalance G P hAdj
      (P.color w.source w.target)
      (dartProfile G P w.center w.source)
      (P.color w.source (w.closingEdge hclosed)) := by
  refine
    { closing_adjacent := ?_
      coordinate := ?_
      zero_of_not_adjacent := ?_ }
  · unfold IsAdjacentLineColor
    apply (hAdj.iff_of_color_eq ?_).mp
      (w.source_adj_closingEdge hclosed)
    exact (P.color_representative
      (P.color w.source (w.closingEdge hclosed))).symm
  · exact fun delta hdelta =>
      w.closed_dartProfile_balance_coordinate G P hAdj hclosed delta hdelta
  · intro delta hdelta
    exact dartProfile_eq_zero_of_not_adjacentLineColor G P hAdj
      w.center w.source w.center_mem_source delta hdelta

/-- Additive, `Nat`-safe form of (A.11):
`x + e_rho = y + e_sigma`. -/
def ClosedWedgeDartDifference
    (x y : DartProfile (C := C)) (rho sigma : C) : Prop :=
  dartProfilePlusRelation x rho = dartProfilePlusRelation y sigma

/-- Two closed-wedge balances for the same stable relation imply (A.11). -/
theorem ClosedWedgeDartBalance.difference
    {hAdj : AdjacencyCompatible P G.lineGraph.Adj}
    {gamma : C} {x y : DartProfile (C := C)} {rho sigma : C}
    (hx : ClosedWedgeDartBalance G P hAdj gamma x rho)
    (hy : ClosedWedgeDartBalance G P hAdj gamma y sigma) :
    ClosedWedgeDartDifference x y rho sigma := by
  funext delta
  by_cases hdelta : IsAdjacentLineColor G P delta
  · exact (hx.coordinate delta hdelta).trans (hy.coordinate delta hdelta).symm
  · have hrho : rho ≠ delta := fun h => hdelta (h ▸ hx.closing_adjacent)
    have hsigma : sigma ≠ delta := fun h => hdelta (h ▸ hy.closing_adjacent)
    simp [dartProfilePlusRelation, relationUnitDartProfile,
      hx.zero_of_not_adjacent delta hdelta,
      hy.zero_of_not_adjacent delta hdelta, hrho, hsigma]

/-- Same-root closed representatives of one relation satisfy (A.11). -/
theorem RootWedge.closedWedgeDartDifference_of_color_eq
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w₁ w₂ : RootWedge G) (hclosed₁ : w₁.IsClosed)
    (hclosed₂ : w₂.IsClosed)
    (hcolor : P.color w₁.source w₁.target =
      P.color w₂.source w₂.target) :
    ClosedWedgeDartDifference
      (dartProfile G P w₁.center w₁.source)
      (dartProfile G P w₂.center w₂.source)
      (P.color w₁.source (w₁.closingEdge hclosed₁))
      (P.color w₂.source (w₂.closingEdge hclosed₂)) := by
  have h₁ := w₁.closedWedgeDartBalance G P hAdj hclosed₁
  have h₂ := w₂.closedWedgeDartBalance G P hAdj hclosed₂
  rw [hcolor] at h₁
  exact h₁.difference G P h₂

/-! ## Exact coordinate consequences: equation (A.12) -/

/-- Coordinate form of the additive difference identity. -/
theorem ClosedWedgeDartDifference.coordinate
    {x y : DartProfile (C := C)} {rho sigma delta : C}
    (h : ClosedWedgeDartDifference x y rho sigma) :
    x delta + (if rho = delta then 1 else 0) =
      y delta + (if sigma = delta then 1 else 0) := by
  exact congrFun h delta

/-- Distinct dart profiles force distinct closing-leg relation labels. -/
theorem ClosedWedgeDartDifference.labels_ne_of_profiles_ne
    {x y : DartProfile (C := C)} {rho sigma : C}
    (h : ClosedWedgeDartDifference x y rho sigma) (hxy : x ≠ y) :
    rho ≠ sigma := by
  intro hrs
  subst sigma
  apply hxy
  funext delta
  exact Nat.add_right_cancel (h.coordinate (delta := delta))

/-- First distinguished coordinate of (A.12). -/
theorem ClosedWedgeDartDifference.second_rho_eq_first_rho_add_one
    {x y : DartProfile (C := C)} {rho sigma : C}
    (h : ClosedWedgeDartDifference x y rho sigma) (hne : rho ≠ sigma) :
    y rho = x rho + 1 := by
  have hc := h.coordinate (delta := rho)
  have hne' : sigma ≠ rho := Ne.symm hne
  simpa [hne, hne'] using hc.symm

/-- Second distinguished coordinate of (A.12). -/
theorem ClosedWedgeDartDifference.first_sigma_eq_second_sigma_add_one
    {x y : DartProfile (C := C)} {rho sigma : C}
    (h : ClosedWedgeDartDifference x y rho sigma) (hne : rho ≠ sigma) :
    x sigma = y sigma + 1 := by
  have hc := h.coordinate (delta := sigma)
  simpa [hne] using hc

/-- Away from the two distinguished labels, the dart coordinates agree. -/
theorem ClosedWedgeDartDifference.coordinate_eq_of_ne
    {x y : DartProfile (C := C)} {rho sigma delta : C}
    (h : ClosedWedgeDartDifference x y rho sigma)
    (hrho : rho ≠ delta) (hsigma : sigma ≠ delta) :
    x delta = y delta := by
  simpa [hrho, hsigma] using h.coordinate (delta := delta)

/-- Exact parameter form of (A.12): take `a=x_rho`, `b=y_sigma`. -/
theorem ClosedWedgeDartDifference.exists_A17_parameters
    {x y : DartProfile (C := C)} {rho sigma : C}
    (h : ClosedWedgeDartDifference x y rho sigma) (hne : rho ≠ sigma) :
    ∃ a b : Nat,
      x rho = a ∧ y rho = a + 1 ∧
      x sigma = b + 1 ∧ y sigma = b := by
  refine ⟨x rho, y sigma, rfl, ?_, ?_, rfl⟩
  · exact h.second_rho_eq_first_rho_add_one hne
  · exact h.first_sigma_eq_second_sigma_add_one hne

/-- Arithmetic core of the final injection contradiction following the
coherent-carrier construction.  If the `sigma` base multiplicity
`b=y_sigma` is positive, (A.12) makes the
paper's proposed injection inequality `x_rho+x_sigma ≤ y_rho` impossible. -/
theorem ClosedWedgeDartDifference.not_add_le_second_rho_of_second_sigma_pos
    {x y : DartProfile (C := C)} {rho sigma : C}
    (h : ClosedWedgeDartDifference x y rho sigma) (hne : rho ≠ sigma)
    (hpos : 0 < y sigma) :
    ¬x rho + x sigma ≤ y rho := by
  intro hle
  have hrho := h.second_rho_eq_first_rho_add_one hne
  have hsigma := h.first_sigma_eq_second_sigma_add_one hne
  omega

/-! ## The coherent carrier `Z_rho` -/

/-- The Hadamard-restricted first two stages
`(R_rho A) ∘ A` used in the closed-dart contradiction. -/
def dartCarrierStepElement (rho : C) : P.coherentAlgebra :=
  P.coherentHadamard
    (relationThenLineNeighborElement G P rho)
    (P.coherentPredicate G.lineGraph.Adj)

/-- The complete coherent carrier
`Z_rho = ((R_rho A) ∘ A) A`. -/
def dartCarrierElement (rho : C) : P.coherentAlgebra :=
  P.coherentMultiplication
    (dartCarrierStepElement G P rho)
    (P.coherentPredicate G.lineGraph.Adj)

/-- Natural weight represented by one entry of `(R_rho A) ∘ A`. -/
def dartCarrierStepWeight
    (rho : C) (edge middle : G.edgeSet) : Nat :=
  if G.lineGraph.Adj edge middle then
    relationThenLineNeighborCount G P rho edge middle
  else 0

/-- Natural weighted count represented by one entry of `Z_rho`. -/
def dartCarrierCount
    (rho : C) (edge other : G.edgeSet) : Nat :=
  ∑ middle : G.edgeSet,
    dartCarrierStepWeight G P rho edge middle *
      (if G.lineGraph.Adj middle other then 1 else 0)

/-- Exact entry formula for `(R_rho A) ∘ A`. -/
theorem dartCarrierStepElement_apply
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (rho : C) (edge middle : G.edgeSet) :
    ((dartCarrierStepElement G P rho : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge middle =
      (dartCarrierStepWeight G P rho edge middle : Real) := by
  change Matrix.hadamard
    ((relationThenLineNeighborElement G P rho : P.coherentAlgebra) :
      Matrix G.edgeSet G.edgeSet Real)
    ((P.coherentPredicate G.lineGraph.Adj : P.coherentAlgebra) :
      Matrix G.edgeSet G.edgeSet Real) edge middle = _
  rw [Matrix.hadamard_apply,
    relationThenLineNeighborElement_apply G P hAdj,
    P.coherentPredicate_coe G.lineGraph.Adj hAdj]
  by_cases hadj : G.lineGraph.Adj edge middle <;>
    simp [dartCarrierStepWeight, predicateMatrix, hadj]

/-- Exact natural-number entry formula for `Z_rho`. -/
theorem dartCarrierElement_apply
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (rho : C) (edge other : G.edgeSet) :
    ((dartCarrierElement G P rho : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      (dartCarrierCount G P rho edge other : Real) := by
  classical
  change
    (((dartCarrierStepElement G P rho : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) *
      ((P.coherentPredicate G.lineGraph.Adj : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real)) edge other = _
  rw [Matrix.mul_apply, P.coherentPredicate_coe G.lineGraph.Adj hAdj]
  simp only [dartCarrierStepElement_apply G P hAdj]
  unfold dartCarrierCount predicateMatrix
  norm_cast

/-- `Z_rho` is constant on every stable relation. -/
theorem dartCarrierCount_eq_of_color_eq
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (rho : C) {edge other edge' other' : G.edgeSet}
    (hcolor : P.color edge other = P.color edge' other') :
    dartCarrierCount G P rho edge other =
      dartCarrierCount G P rho edge' other' := by
  have hentry := P.coherentAlgebra_entry_eq_of_color_eq
    (dartCarrierElement G P rho).property hcolor
  rw [dartCarrierElement_apply G P hAdj,
    dartCarrierElement_apply G P hAdj] at hentry
  exact_mod_cast hentry

/-! ## Functionality and the unweighted carrier count -/

/-- A stable relation has one prescribed successor at a source line vertex. -/
def IsUniqueRelationSuccessor
    (rho : C) (edge target : G.edgeSet) : Prop :=
  P.color edge target = rho ∧
    ∀ other : G.edgeSet, P.color edge other = rho → other = target

/-- Out-valency one gives a unique successor at every source in the
relation's source fiber. -/
theorem existsUnique_relationSuccessor_of_outValency_eq_one
    (hSwap : SwapCompatible P) (rho : C) (edge : G.edgeSet)
    (hsource : P.color edge edge = P.sourceColor rho)
    (hout : P.outValency rho = 1) :
    ∃! target : G.edgeSet, P.color edge target = rho := by
  have hcard :
      (Finset.univ.filter fun target : G.edgeSet =>
        P.color edge target = rho).card = 1 := by
    rw [← P.outValency_eq_card hSwap rho edge hsource]
    exact hout
  obtain ⟨target, hsingleton⟩ := Finset.card_eq_one.mp hcard
  have htarget : P.color edge target = rho := by
    have : target ∈
        (Finset.univ.filter fun candidate : G.edgeSet =>
          P.color edge candidate = rho) := by
      rw [hsingleton]
      simp
    exact (Finset.mem_filter.mp this).2
  refine ⟨target, htarget, ?_⟩
  intro other hother
  have : other ∈
      (Finset.univ.filter fun candidate : G.edgeSet =>
        P.color edge candidate = rho) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, hother⟩
  rw [hsingleton] at this
  simpa using this

/-- Named-target form of out-valency-one functionality. -/
theorem isUniqueRelationSuccessor_of_outValency_eq_one
    (hSwap : SwapCompatible P) (rho : C) (edge target : G.edgeSet)
    (hsource : P.color edge edge = P.sourceColor rho)
    (hout : P.outValency rho = 1)
    (htarget : P.color edge target = rho) :
    IsUniqueRelationSuccessor G P rho edge target := by
  obtain ⟨chosen, hchosen, hunique⟩ :=
    existsUnique_relationSuccessor_of_outValency_eq_one
      G P hSwap rho edge hsource hout
  refine ⟨htarget, ?_⟩
  intro other hother
  exact (hunique other hother).trans (hunique target htarget).symm

/-- The zero/one endpoint split in the `a=0` branch of (A.12) forces the
corresponding stable relation to have out-valency one. -/
theorem RootWedge.outValency_eq_one_of_centerDart_zero_outerDart_one
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (w : RootWedge G) (rho : C)
    (hsource : P.sourceFiberColor hEq rho =
      P.diagonalFiberColor hEq w.source)
    (hrho : IsAdjacentLineColor G P rho)
    (hcenter : dartProfile G P w.center w.source rho = 0)
    (houter : dartProfile G P w.sourceOuter w.source rho = 1) :
    P.outValency rho = 1 := by
  have hsum := w.centerDart_add_sourceOuterDart_eq_outValency
    G P hEq hAdj hSwap rho hsource hrho
  rw [hcenter, houter] at hsum
  omega

/-- If the out-valency-one label is the closing leg, that closing edge is
the unique successor used by the coherent-carrier calculation. -/
theorem RootWedge.closingEdge_isUniqueRelationSuccessor
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P)
    (w : RootWedge G) (hclosed : w.IsClosed) (rho : C)
    (hsource : P.sourceFiberColor hEq rho =
      P.diagonalFiberColor hEq w.source)
    (hout : P.outValency rho = 1)
    (hclosing : P.color w.source (w.closingEdge hclosed) = rho) :
    IsUniqueRelationSuccessor G P rho w.source (w.closingEdge hclosed) := by
  have hsourceColor : P.color w.source w.source = P.sourceColor rho := by
    have h := congrArg Subtype.val hsource
    exact h.symm
  exact isUniqueRelationSuccessor_of_outValency_eq_one G P hSwap rho
    w.source (w.closingEdge hclosed) hsourceColor hout hclosing

/-- Under functionality, `R_rho A` is the adjacency row of the unique
`rho`-successor. -/
theorem relationThenLineNeighborCount_of_uniqueSuccessor
    (rho : C) (edge target middle : G.edgeSet)
    (hunique : IsUniqueRelationSuccessor G P rho edge target) :
    relationThenLineNeighborCount G P rho edge middle =
      if G.lineGraph.Adj target middle then 1 else 0 := by
  classical
  unfold relationThenLineNeighborCount
  by_cases hadj : G.lineGraph.Adj target middle
  · have heq :
        (Finset.univ.filter fun candidate : G.edgeSet =>
          P.color edge candidate = rho ∧
            G.lineGraph.Adj candidate middle) = {target} := by
      ext candidate
      simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_singleton]
      constructor
      · exact fun h => hunique.2 candidate h.1
      · rintro rfl
        exact ⟨hunique.1, hadj⟩
    rw [heq]
    simp [hadj]
  · have heq :
        (Finset.univ.filter fun candidate : G.edgeSet =>
          P.color edge candidate = rho ∧
            G.lineGraph.Adj candidate middle) = ∅ := by
      ext candidate
      constructor
      · intro hmem
        have hdata := (Finset.mem_filter.mp hmem).2
        have hEq := hunique.2 candidate hdata.1
        subst candidate
        exact (hadj hdata.2).elim
      · simp
    rw [heq]
    simp [hadj]

/-- Line vertices adjacent simultaneously to three prescribed line
vertices. -/
def tripleLineNeighborCount
    (first second third : G.edgeSet) : Nat :=
  (Finset.univ.filter fun middle : G.edgeSet =>
    G.lineGraph.Adj first middle ∧
      G.lineGraph.Adj second middle ∧
      G.lineGraph.Adj middle third).card

/-- Functionality turns the weighted `Z_rho` entry into the ordinary triple
common-neighbor count used by the coherent-carrier contradiction. -/
theorem dartCarrierCount_eq_tripleLineNeighborCount
    (rho : C) (edge target other : G.edgeSet)
    (hunique : IsUniqueRelationSuccessor G P rho edge target) :
    dartCarrierCount G P rho edge other =
      tripleLineNeighborCount G edge target other := by
  classical
  unfold dartCarrierCount dartCarrierStepWeight tripleLineNeighborCount
  calc
    (∑ middle : G.edgeSet,
        (if G.lineGraph.Adj edge middle then
          relationThenLineNeighborCount G P rho edge middle else 0) *
          (if G.lineGraph.Adj middle other then 1 else 0)) =
        ∑ middle : G.edgeSet,
          if G.lineGraph.Adj edge middle ∧
              G.lineGraph.Adj target middle ∧
              G.lineGraph.Adj middle other then 1 else 0 := by
      apply Finset.sum_congr rfl
      intro middle _
      rw [relationThenLineNeighborCount_of_uniqueSuccessor
        G P rho edge target middle hunique]
      by_cases hfirst : G.lineGraph.Adj edge middle <;>
        by_cases hsecond : G.lineGraph.Adj target middle <;>
        by_cases hthird : G.lineGraph.Adj middle other <;>
        simp [hfirst, hsecond, hthird]
    _ = (Finset.univ.filter fun middle : G.edgeSet =>
          G.lineGraph.Adj edge middle ∧
            G.lineGraph.Adj target middle ∧
            G.lineGraph.Adj middle other).card := by
      exact Finset.sum_boole (R := Nat)
        (fun middle : G.edgeSet =>
          G.lineGraph.Adj edge middle ∧
            G.lineGraph.Adj target middle ∧
            G.lineGraph.Adj middle other)
        Finset.univ

/-- In the closing realization, the carrier entry is zero: no
line vertex is adjacent to all three sides of a root triangle. -/
theorem RootWedge.tripleLineNeighborCount_closing_eq_zero
    (w : RootWedge G) (hclosed : w.IsClosed) :
    tripleLineNeighborCount G w.source (w.closingEdge hclosed) w.target =
      0 := by
  classical
  apply Finset.card_eq_zero.mpr
  apply Finset.eq_empty_of_forall_notMem
  intro middle hmiddle
  have hdata := (Finset.mem_filter.mp hmiddle).2
  have hsourceEq :
      w.source = (⟨s(w.center, w.sourceOuter),
        w.center_adj_sourceOuter⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact w.source_eq
  have htargetEq :
      w.target = (⟨s(w.center, w.targetOuter),
        w.center_adj_targetOuter⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact w.target_eq
  have hclosingEq :
      w.closingEdge hclosed =
        (⟨s(w.sourceOuter, w.targetOuter), hclosed⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact w.closingEdge_val hclosed
  rw [hsourceEq, htargetEq, hclosingEq] at hdata
  apply not_lineGraph_adjacent_to_triangle G
    w.center_adj_sourceOuter w.center_adj_targetOuter hclosed middle
  refine ⟨?_, ?_, ?_⟩
  · exact hdata.1
  · exact (G.lineGraph.adj_comm middle
      (⟨s(w.center, w.targetOuter), w.center_adj_targetOuter⟩ :
        G.edgeSet)).mp hdata.2.2
  · exact hdata.2.1

/-- A line vertex adjacent to three displayed spokes is an additional edge
at their common center.  Consequently the carrier's star entry is `degree-3`. -/
theorem RootWedge.tripleLineNeighborCount_thirdSpoke_eq_degree_sub_three
    (w : RootWedge G) {z : X} (hz : G.Adj w.center z)
    (hzSource : z ≠ w.sourceOuter) (hzTarget : z ≠ w.targetOuter) :
    tripleLineNeighborCount G w.source
        (⟨s(w.center, z), hz⟩ : G.edgeSet) w.target =
      G.degree w.center - 3 := by
  classical
  let third : G.edgeSet := ⟨s(w.center, z), hz⟩
  let triple : Finset G.edgeSet :=
    Finset.univ.filter fun middle : G.edgeSet =>
      G.lineGraph.Adj w.source middle ∧
        G.lineGraph.Adj third middle ∧
        G.lineGraph.Adj middle w.target
  have hsourceEq :
      w.source = (⟨s(w.center, w.sourceOuter),
        w.center_adj_sourceOuter⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact w.source_eq
  have htargetEq :
      w.target = (⟨s(w.center, w.targetOuter),
        w.center_adj_targetOuter⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact w.target_eq
  have hcharacterize (middle : G.edgeSet) :
      (G.lineGraph.Adj w.source middle ∧
          G.lineGraph.Adj third middle ∧
          G.lineGraph.Adj middle w.target) ↔
        w.center ∈ middle.1 ∧ middle ≠ w.source ∧
          middle ≠ third ∧ middle ≠ w.target := by
    have hBase := lineGraph_adjacent_to_three_spokes_iff G
      w.center_adj_sourceOuter hz w.center_adj_targetOuter
      hzSource.symm w.sourceOuter_ne_targetOuter hzTarget
      middle
    have h :
        (G.lineGraph.Adj w.source middle ∧
            G.lineGraph.Adj third middle ∧
            G.lineGraph.Adj w.target middle) ↔
          w.center ∈ middle.1 ∧ middle ≠ w.source ∧
            middle ≠ third ∧ middle ≠ w.target := by
      simpa only [hsourceEq, htargetEq, third] using hBase
    constructor
    · rintro ⟨hsource, hthird, htarget⟩
      exact h.mp ⟨hsource, hthird,
        (G.lineGraph.adj_comm middle w.target).mp htarget⟩
    · intro hout
      have hin := h.mpr hout
      exact ⟨hin.1, hin.2.1,
        (G.lineGraph.adj_comm w.target middle).mp hin.2.2⟩
  have htriple : triple =
      (((rootIncidentEdgeFinset G w.center).erase w.source).erase third).erase
        w.target := by
    ext middle
    simp only [triple, Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_erase, mem_rootIncidentEdgeFinset_iff]
    rw [hcharacterize middle]
    aesop
  have hsourceMem : w.source ∈ rootIncidentEdgeFinset G w.center := by
    exact (mem_rootIncidentEdgeFinset_iff G w.center w.source).mpr
      w.center_mem_source
  have hthirdMem : third ∈ rootIncidentEdgeFinset G w.center := by
    exact (mem_rootIncidentEdgeFinset_iff G w.center third).mpr (by
      simp [third])
  have htargetMem : w.target ∈ rootIncidentEdgeFinset G w.center := by
    exact (mem_rootIncidentEdgeFinset_iff G w.center w.target).mpr
      w.center_mem_target
  have hsourceThird : w.source ≠ third := by
    intro heq
    apply hzSource
    have hval := congrArg Subtype.val heq
    rw [w.source_eq] at hval
    exact (Sym2.congr_right.mp hval).symm
  have htargetThird : w.target ≠ third := by
    intro heq
    apply hzTarget
    have hval := congrArg Subtype.val heq
    rw [w.target_eq] at hval
    exact (Sym2.congr_right.mp hval).symm
  have hcard : triple.card = G.degree w.center - 3 := by
    have htargetAfter : w.target ∈
        ((rootIncidentEdgeFinset G w.center).erase w.source).erase third :=
      Finset.mem_erase.mpr
        ⟨htargetThird, Finset.mem_erase.mpr
          ⟨w.adjacent.ne.symm, htargetMem⟩⟩
    have hthirdAfter : third ∈
        (rootIncidentEdgeFinset G w.center).erase w.source :=
      Finset.mem_erase.mpr ⟨hsourceThird.symm, hthirdMem⟩
    rw [htriple,
      Finset.card_erase_of_mem htargetAfter,
      Finset.card_erase_of_mem hthirdAfter,
      Finset.card_erase_of_mem hsourceMem,
      rootIncidentEdgeFinset_card]
    omega
  exact hcard

/-- Closing-side exact count for a functional relation in the carrier construction. -/
theorem RootWedge.dartCarrierCount_closing_eq_zero
    (w : RootWedge G) (hclosed : w.IsClosed) (rho : C)
    (hunique : IsUniqueRelationSuccessor G P rho w.source
      (w.closingEdge hclosed)) :
    dartCarrierCount G P rho w.source w.target = 0 := by
  rw [dartCarrierCount_eq_tripleLineNeighborCount G P rho w.source
    (w.closingEdge hclosed) w.target hunique,
    w.tripleLineNeighborCount_closing_eq_zero G hclosed]

/-- Star-side exact count for a functional relation in the carrier construction. -/
theorem RootWedge.dartCarrierCount_thirdSpoke_eq_degree_sub_three
    (w : RootWedge G) (rho : C) {z : X} (hz : G.Adj w.center z)
    (hzSource : z ≠ w.sourceOuter) (hzTarget : z ≠ w.targetOuter)
    (hunique : IsUniqueRelationSuccessor G P rho w.source
      (⟨s(w.center, z), hz⟩ : G.edgeSet)) :
    dartCarrierCount G P rho w.source w.target = G.degree w.center - 3 := by
  rw [dartCarrierCount_eq_tripleLineNeighborCount G P rho w.source
    (⟨s(w.center, z), hz⟩ : G.edgeSet) w.target hunique,
    w.tripleLineNeighborCount_thirdSpoke_eq_degree_sub_three G hz
      hzSource hzTarget]

/-- Functionality rules out equality between the closing-leg label and the
original wedge label: target and closing edge would be two successors. -/
theorem RootWedge.closingLegColor_ne_pairColor_of_unique
    (w : RootWedge G) (hclosed : w.IsClosed) (rho : C)
    (hunique : IsUniqueRelationSuccessor G P rho w.source
      (w.closingEdge hclosed)) :
    rho ≠ P.color w.source w.target := by
  intro heq
  have htarget : P.color w.source w.target = rho := heq.symm
  have := hunique.2 w.target htarget
  exact w.closingEdge_ne_target hclosed this.symm

/-- Same-root `d≥4` contradiction furnished by the coherent carrier.  A stable relation
cannot have one functional representative whose successor is the closing
edge and another whose successor is a third spoke at a center of degree at
least four. -/
theorem not_functional_closing_vs_thirdSpoke_of_four_le_degree
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (wClosing wStar : RootWedge G) (hclosed : wClosing.IsClosed)
    (hpairColor : P.color wClosing.source wClosing.target =
      P.color wStar.source wStar.target)
    (rho : C)
    (huniqueClosing : IsUniqueRelationSuccessor G P rho wClosing.source
      (wClosing.closingEdge hclosed))
    {z : X} (hz : G.Adj wStar.center z)
    (hzSource : z ≠ wStar.sourceOuter)
    (hzTarget : z ≠ wStar.targetOuter)
    (huniqueStar : IsUniqueRelationSuccessor G P rho wStar.source
      (⟨s(wStar.center, z), hz⟩ : G.edgeSet))
    (hfour : 4 ≤ G.degree wStar.center) : False := by
  have hconst := dartCarrierCount_eq_of_color_eq G P hAdj rho hpairColor
  have hzero := wClosing.dartCarrierCount_closing_eq_zero
    G P hclosed rho huniqueClosing
  have hstar := wStar.dartCarrierCount_thirdSpoke_eq_degree_sub_three
    G P rho hz hzSource hzTarget huniqueStar
  rw [hzero, hstar] at hconst
  omega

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

/-- A basis-algebra bridge transports `(R_rho A) ∘ A`. -/
theorem map_dartCarrierStepElement
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (rho : C) :
    basisLinearEquiv P Q e (dartCarrierStepElement G P rho) =
      dartCarrierStepElement H Q (e rho) := by
  unfold dartCarrierStepElement
  rw [B.map_hadamard, B.map_relationThenLineNeighborElement rho,
    B.map_adjacency]

/-- A basis-algebra bridge transports the complete `Z_rho`. -/
theorem map_dartCarrierElement
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (rho : C) :
    basisLinearEquiv P Q e (dartCarrierElement G P rho) =
      dartCarrierElement H Q (e rho) := by
  unfold dartCarrierElement
  rw [B.map_mul, B.map_dartCarrierStepElement rho, B.map_adjacency]

/-- Corresponding stable entries of `Z_rho` agree. -/
theorem dartCarrierElement_entry_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (rho : C) {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    ((dartCarrierElement H Q (e rho) : Q.coherentAlgebra) :
        Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((dartCarrierElement G P rho : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := P.basisLinearEquiv_entry_eq_of_color_eq Q e
    (dartCarrierElement G P rho) hcolor
  rw [B.map_dartCarrierElement rho] at hentry
  exact hentry

/-- Natural-number transport of every coherent-carrier entry. -/
theorem dartCarrierCount_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (rho : C) {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    dartCarrierCount H Q (e rho) edge' other' =
      dartCarrierCount G P rho edge other := by
  have hentry := B.dartCarrierElement_entry_transport rho hcolor
  rw [dartCarrierElement_apply H Q B.adjacencyCompatibleQ,
    dartCarrierElement_apply G P B.adjacencyCompatibleP] at hentry
  exact_mod_cast hentry

end ILGProof.PairRefinement.StablePairPartition.BasisAlgebraBridge

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-! ## Cross-root difference identity and the remaining closed bridge -/

/-- Transported form of (A.11) for corresponding closed wedges. -/
theorem closedWedgeDartDifference_transport
    (Ctxt : ResidualContext G H)
    (wG : RootWedge G) (wH : RootWedge H)
    (hclosedG : wG.IsClosed) (hclosedH : wH.IsClosed)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target)) :
    ClosedWedgeDartDifference
      (dartProfile G (LinePartitionG G H) wG.center wG.source)
      (normalizedDartProfileH G H Ctxt.lineEquivalent
        wH.center wH.source)
      ((LinePartitionG G H).color wG.source (wG.closingEdge hclosedG))
      ((lineColorEquiv G H Ctxt.lineEquivalent).symm
        ((LinePartitionH G H).color wH.source
          (wH.closingEdge hclosedH))) := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  have hG := wG.closedWedgeDartBalance G PG
    B.adjacencyCompatibleP hclosedG
  have hH := wH.closedWedgeDartBalance H PH
    B.adjacencyCompatibleQ hclosedH
  funext delta
  by_cases hdelta : IsAdjacentLineColor G PG delta
  · have hdeltaH : IsAdjacentLineColor H PH (e delta) :=
      (B.adjacencyRepresentative_iff delta).mp hdelta
    have hcoordG := hG.coordinate delta hdelta
    have hcoordH := hH.coordinate (e delta) hdeltaH
    rw [hcolor, B.dartRelationNeighborVector_transport
      (PG.color wG.source wG.target) delta] at hcoordH
    have hgammaIndicator :
        relationUnitDartProfile (PG.color wG.source wG.target) delta =
          relationUnitDartProfile
            (e (PG.color wG.source wG.target)) (e delta) := by
      simp [relationUnitDartProfile]
    have hclosingIndicator :
        relationUnitDartProfile
            (e.symm (PH.color wH.source (wH.closingEdge hclosedH))) delta =
          relationUnitDartProfile
            (PH.color wH.source (wH.closingEdge hclosedH)) (e delta) := by
      have hiff :
          e.symm (PH.color wH.source (wH.closingEdge hclosedH)) = delta ↔
            PH.color wH.source (wH.closingEdge hclosedH) = e delta := by
        constructor
        · intro h
          calc
            PH.color wH.source (wH.closingEdge hclosedH) =
                e (e.symm
                  (PH.color wH.source (wH.closingEdge hclosedH))) :=
              (e.apply_symm_apply _).symm
            _ = e delta := congrArg e h
        · intro h
          calc
            e.symm (PH.color wH.source (wH.closingEdge hclosedH)) =
                e.symm (e delta) := congrArg e.symm h
            _ = delta := e.symm_apply_apply delta
      unfold relationUnitDartProfile
      simp only [hiff]
    rw [← hgammaIndicator] at hcoordH
    change
      dartProfile G PG wG.center wG.source delta +
          relationUnitDartProfile
            (PG.color wG.source (wG.closingEdge hclosedG)) delta =
        dartProfile H PH wH.center wH.source (e delta) +
          relationUnitDartProfile
            (e.symm (PH.color wH.source (wH.closingEdge hclosedH))) delta
    rw [hclosingIndicator]
    exact hcoordG.trans hcoordH.symm
  · have hdeltaH : ¬IsAdjacentLineColor H PH (e delta) := fun h =>
      hdelta ((B.adjacencyRepresentative_iff delta).mpr h)
    have hleft := hG.zero_of_not_adjacent delta hdelta
    have hright := hH.zero_of_not_adjacent (e delta) hdeltaH
    have hcloseG :
        PG.color wG.source (wG.closingEdge hclosedG) ≠ delta :=
      fun h => hdelta (h ▸ hG.closing_adjacent)
    have hcloseH :
        e.symm (PH.color wH.source (wH.closingEdge hclosedH)) ≠ delta := by
      intro h
      apply hdeltaH
      have := hH.closing_adjacent
      simpa only [← h, Equiv.apply_symm_apply] using this
    change
      dartProfile G PG wG.center wG.source delta +
          relationUnitDartProfile
            (PG.color wG.source (wG.closingEdge hclosedG)) delta =
        dartProfile H PH wH.center wH.source (e delta) +
          relationUnitDartProfile
            (e.symm (PH.color wH.source (wH.closingEdge hclosedH))) delta
    rw [hleft, hright]
    simp [relationUnitDartProfile, hcloseG, hcloseH]

/-- Cross-root `d≥4` contradiction furnished by transport of `Z_rho`.
The degree-three residue is exactly the exceptional case that still needs
the cubic `K₄` argument in the paper. -/
theorem ResidualContext.not_functional_closing_vs_thirdSpoke_of_four_le_degree
    (Ctxt : ResidualContext G H)
    (wG : RootWedge G) (wH : RootWedge H)
    (hclosedG : wG.IsClosed)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (rho : LineColorG G H)
    (huniqueG : IsUniqueRelationSuccessor G (LinePartitionG G H) rho
      wG.source (wG.closingEdge hclosedG))
    {z : Y} (hz : H.Adj wH.center z)
    (hzSource : z ≠ wH.sourceOuter)
    (hzTarget : z ≠ wH.targetOuter)
    (huniqueH : IsUniqueRelationSuccessor H (LinePartitionH G H)
      (lineColorEquiv G H Ctxt.lineEquivalent rho) wH.source
      (⟨s(wH.center, z), hz⟩ : H.edgeSet))
    (hfour : 4 ≤ H.degree wH.center) : False := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have htransport := B.dartCarrierCount_transport rho hcolor
  have hzero := wG.dartCarrierCount_closing_eq_zero G
    (LinePartitionG G H) hclosedG rho huniqueG
  have hstar := wH.dartCarrierCount_thirdSpoke_eq_degree_sub_three H
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent rho)
    hz hzSource hzTarget huniqueH
  rw [hstar, hzero] at htransport
  omega

/-- The exact unresolved geometric obligation from the closed-dart
contradiction: source
darts on corresponding closed relations are constant and transported.
Keeping all three clauses explicit avoids treating the hard contradiction as
already proved. -/
structure ClosedSourceDartProfileBridgeData
    (Ctxt : ResidualContext G H) : Prop where
  left_closed_const : ∀ (w₁ w₂ : RootWedge G),
    w₁.IsClosed → w₂.IsClosed →
    (LinePartitionG G H).color w₁.source w₁.target =
      (LinePartitionG G H).color w₂.source w₂.target →
    dartProfile G (LinePartitionG G H) w₁.center w₁.source =
      dartProfile G (LinePartitionG G H) w₂.center w₂.source
  right_closed_const : ∀ (w₁ w₂ : RootWedge H),
    w₁.IsClosed → w₂.IsClosed →
    (LinePartitionH G H).color w₁.source w₁.target =
      (LinePartitionH G H).color w₂.source w₂.target →
    dartProfile H (LinePartitionH G H) w₁.center w₁.source =
      dartProfile H (LinePartitionH G H) w₂.center w₂.source
  transport_closed : ∀ (wG : RootWedge G) (wH : RootWedge H),
    wG.IsClosed → wH.IsClosed →
    (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target) →
    dartProfile G (LinePartitionG G H) wG.center wG.source =
      normalizedDartProfileH G H Ctxt.lineEquivalent wH.center wH.source

/-- Complete source-dart bridge on stable adjacent relations. -/
structure SourceDartProfileBridgeData
    (Ctxt : ResidualContext G H) : Prop where
  left_const : ∀ (w₁ w₂ : RootWedge G),
    (LinePartitionG G H).color w₁.source w₁.target =
      (LinePartitionG G H).color w₂.source w₂.target →
    dartProfile G (LinePartitionG G H) w₁.center w₁.source =
      dartProfile G (LinePartitionG G H) w₂.center w₂.source
  right_const : ∀ (w₁ w₂ : RootWedge H),
    (LinePartitionH G H).color w₁.source w₁.target =
      (LinePartitionH G H).color w₂.source w₂.target →
    dartProfile H (LinePartitionH G H) w₁.center w₁.source =
      dartProfile H (LinePartitionH G H) w₂.center w₂.source
  transport : ∀ (wG : RootWedge G) (wH : RootWedge H),
    (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target) →
    dartProfile G (LinePartitionG G H) wG.center wG.source =
      normalizedDartProfileH G H Ctxt.lineEquivalent wH.center wH.source

/-- Wedge visibility combines the proved open branch with an explicitly
supplied closed bridge. -/
theorem ClosedSourceDartProfileBridgeData.toSourceDartProfileBridgeData
    (Ctxt : ResidualContext G H)
    (closedData : ClosedSourceDartProfileBridgeData G H Ctxt) :
    SourceDartProfileBridgeData G H Ctxt := by
  let openData := Ctxt.openDartProfileBridgeData G H
  refine
    { left_const := ?_
      right_const := ?_
      transport := ?_ }
  · intro w₁ w₂ hcolor
    by_cases hclosed₁ : w₁.IsClosed
    · have hclosed₂ : w₂.IsClosed := by
        by_contra hnot
        have hopen₂ : w₂.IsOpen := hnot
        have hopen₁ :=
          (Ctxt.wedgeOpennessCompatibleG G H w₁ w₂ hcolor).mpr hopen₂
        exact hopen₁ hclosed₁
      exact closedData.left_closed_const w₁ w₂ hclosed₁ hclosed₂ hcolor
    · have hopen₁ : w₁.IsOpen := hclosed₁
      have hopen₂ :=
        (Ctxt.wedgeOpennessCompatibleG G H w₁ w₂ hcolor).mp hopen₁
      exact openData.left_open_const w₁ w₂ hopen₁ hopen₂ hcolor
  · intro w₁ w₂ hcolor
    by_cases hclosed₁ : w₁.IsClosed
    · have hclosed₂ : w₂.IsClosed := by
        by_contra hnot
        have hopen₂ : w₂.IsOpen := hnot
        have hopen₁ :=
          (Ctxt.wedgeOpennessCompatibleH G H w₁ w₂ hcolor).mpr hopen₂
        exact hopen₁ hclosed₁
      exact closedData.right_closed_const w₁ w₂ hclosed₁ hclosed₂ hcolor
    · have hopen₁ : w₁.IsOpen := hclosed₁
      have hopen₂ :=
        (Ctxt.wedgeOpennessCompatibleH G H w₁ w₂ hcolor).mp hopen₁
      exact openData.right_open_const w₁ w₂ hopen₁ hopen₂ hcolor
  · intro wG wH hcolor
    by_cases hclosedG : wG.IsClosed
    · have hclosedH : wH.IsClosed := by
        by_contra hnot
        have hopenH : wH.IsOpen := hnot
        have hopenG :=
          (Ctxt.crossWedgeOpennessCompatible G H wG wH hcolor).mpr hopenH
        exact hopenG hclosedG
      exact closedData.transport_closed wG wH hclosedG hclosedH hcolor
    · have hopenG : wG.IsOpen := hclosedG
      have hopenH :=
        (Ctxt.crossWedgeOpennessCompatible G H wG wH hcolor).mp hopenG
      exact openData.transport_open wG wH hopenG hopenH hcolor

end ILGProof.BackwardTransfer
