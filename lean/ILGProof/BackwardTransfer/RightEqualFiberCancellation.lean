import ILGProof.BackwardTransfer.EqualFiberCancellation

/-!
# Right-root equal-fiber cancellation for backward transfer

This module transports the equal-fiber cancellation argument to the right
root.  Its fiber parameter remains in the canonical left line-fiber label
type; every occurrence on the right is reindexed by the stable line-algebra
fiber equivalence.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

include Ctxt

/-- The residual context with the two roots exchanged.  This is used only
to instantiate graph-generic incidence lemmas whose context argument carries
no mathematical data into their conclusion. -/
private theorem swappedResidualContext : ResidualContext H G where
  whitneyG := Ctxt.whitneyH
  whitneyH := Ctxt.whitneyG
  notDirectG := Ctxt.notDirectH
  notDirectH := Ctxt.notDirectG
  lineEquivalent := fun s gamma => (Ctxt.lineEquivalent s gamma).symm

private def arbitraryPositiveRightEndpoint (edge : H.edgeSet) : Y :=
  edge.1.out.1

/-- A proof-local orientation of the right line fiber corresponding to a
left fiber label.  As on the left, the orientation has no graph-invariant
meaning and is used only to extract the two linear cancellation equations. -/
def arbitraryRightOrientedEdgeFiber
    (fiber : FiberColor (LinePartitionG G H)) :
    OrientedEdgeFiber H (Label := Bool) where
  edges := edgeFiber H (LinePartitionH G H)
    ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
  endpointLabel := fun edge y =>
    decide (y = arbitraryPositiveRightEndpoint H edge)
  endpointLabel_ne := by
    intro edge hedge y z hy hz hyz
    have hedgeValue : edge.1 = s(y, z) :=
      (Sym2.mem_and_mem_iff hyz).mp ⟨hy, hz⟩
    have hchosen : arbitraryPositiveRightEndpoint H edge ∈ edge.1 :=
      Sym2.out_fst_mem edge.1
    rw [hedgeValue, Sym2.mem_iff] at hchosen
    rcases hchosen with hchosen | hchosen
    · have hyChosen : y = arbitraryPositiveRightEndpoint H edge :=
        hchosen.symm
      have hzChosen : z ≠ arbitraryPositiveRightEndpoint H edge := by
        intro hzc
        exact hyz (hyChosen.trans hzc.symm)
      simp [hyChosen, hzChosen]
    · have hzChosen : z = arbitraryPositiveRightEndpoint H edge :=
        hchosen.symm
      have hyChosen : y ≠ arbitraryPositiveRightEndpoint H edge := by
        intro hyc
        exact hyz (hyc.trans hzChosen.symm)
      simp [hyChosen, hzChosen]

/-- On the transported equal endpoint-dart fiber, the two normalized right
endpoint dart profiles agree. -/
theorem normalizedDartProfile_eq_of_equalFiber
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    {y z : Y} (hyz : y ≠ z) (hy : y ∈ edge.1) (hz : z ∈ edge.1) :
    normalizedDartProfileH G H Ctxt.lineEquivalent y edge =
      normalizedDartProfileH G H Ctxt.lineEquivalent z edge := by
  have hp :
      (transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent) edge).IsDiag := by
    rw [transportedEndpointDartProfiles_eq_endpointPair_of_mem
      G H Ctxt fiber hedge]
    exact hdiag
  have hedgeValue : edge.1 = s(y, z) :=
    (Sym2.mem_and_mem_iff hyz).mp ⟨hy, hz⟩
  unfold transportedEndpointDartProfiles at hp
  rw [hedgeValue, Sym2.map_mk, Sym2.mk_isDiag_iff] at hp
  exact hp

/-- Equal normalized endpoint dart profiles give equal normalized endpoint
star profiles by the transported form of the root identity (A.1). -/
theorem normalizedStarProfile_eq_of_equalFiber
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    {y z : Y} (hyz : y ≠ z) (hy : y ∈ edge.1) (hz : z ∈ edge.1) :
    normalizedStarProfileH G H Ctxt.lineEquivalent y =
      normalizedStarProfileH G H Ctxt.lineEquivalent z := by
  funext beta
  let P := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hfiber :
      P.diagonalFiberColor B.equalityCompatibleQ edge =
        B.fiberColorEquiv fiber :=
    (mem_edgeFiber_iff_diagonalFiberColor H P B.equalityCompatibleQ
      (B.fiberColorEquiv fiber) edge).mp hedge
  have hdart := normalizedDartProfile_eq_of_equalFiber G H Ctxt fiber
    hdiag hedge hyz hy hz
  have hyFormula := starProfile_eq_indicator_add_dartProfile_sum H P
    B.equalityCompatibleQ B.adjacencyCompatibleQ y edge hy
      (B.fiberColorEquiv fiber) (B.fiberColorEquiv beta) hfiber
  have hzFormula := starProfile_eq_indicator_add_dartProfile_sum H P
    B.equalityCompatibleQ B.adjacencyCompatibleQ z edge hz
      (B.fiberColorEquiv fiber) (B.fiberColorEquiv beta) hfiber
  have hdartNative :
      dartProfile H P y edge = dartProfile H P z edge := by
    funext rho
    obtain ⟨rhoG, rfl⟩ :=
      (lineColorEquiv G H Ctxt.lineEquivalent).surjective rho
    exact congrFun hdart rhoG
  -- The sum in (A.1) ranges over the whole target fiber.  Equality of the
  -- normalized dart-profile functions therefore rewrites it term by term.
  rw [hdartNative] at hyFormula
  change starProfile H P y (B.fiberColorEquiv beta) =
    starProfile H P z (B.fiberColorEquiv beta)
  exact hyFormula.trans hzFormula.symm

/-- No synchronized signed incidence choice is supported on the transported
right copy of an equal endpoint-dart fiber. -/
theorem rightSignedChoice_apply_eq_zero_on_equalFiber
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (index : (incidenceSystem G H Ctxt).Index)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    (y : Y) :
    (rightFrame G H Ctxt).incidence (some index) y edge = 0 := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hnot : edge ∉ edgeFiber H (LinePartitionH G H)
      (B.fiberColorEquiv index.1) := by
    intro hindex
    have hEq : index.1 = fiber := by
      apply B.fiberColorEquiv.injective
      apply Subtype.ext
      exact ((mem_edgeFiber_iff H (LinePartitionH G H)
        (B.fiberColorEquiv index.1) edge).mp hindex).symm.trans
          ((mem_edgeFiber_iff H (LinePartitionH G H)
            (B.fiberColorEquiv fiber) edge).mp hedge)
    apply index.2
    simpa only [hEq] using hdiag
  exact rightSignedChoice_apply_of_not_mem G H Ctxt index hnot

/-- On the transported equal fiber, arbitrary right signed incidence
cancels after every normalized star-profile projector and every member of
the transported right incidence family. -/
theorem right_equalFiber_signed_projected_incidence_diagonal_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (profile : RealizedStarProfileLabelG G H)
    (choice : (incidenceSystem G H Ctxt).Choice)
    (edge : H.edgeSet) :
    (Matrix.transpose
          (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
            ).signedIncidenceMatrix *
        normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile.1 *
        (rightFrame G H Ctxt).incidence choice) edge edge = 0 := by
  classical
  let F := arbitraryRightOrientedEdgeFiber G H Ctxt fiber
  let vertices :=
    normalizedStarProfileClassH G H Ctxt.lineEquivalent profile.1
  have hS : IncidenceSupported H ((rightFrame G H Ctxt).incidence choice) :=
    (incidenceSystem G H Ctxt).incidenceSupported_rightMatrix choice
  by_cases hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
  · have hedgeF : edge ∈ F.edges := by
      simpa only [F, arbitraryRightOrientedEdgeFiber] using hedge
    let y : Y := edge.1.out.1
    let z : Y := edge.1.out.2
    have hy : y ∈ edge.1 := Sym2.out_fst_mem edge.1
    have hz : z ∈ edge.1 := Sym2.out_snd_mem edge.1
    have hyz : y ≠ z := by
      intro hyz
      have hdiagMk : (s(y, z) : Sym2 Y).IsDiag :=
        Sym2.mk_isDiag_iff.mpr hyz
      have hdiagEdge : edge.1.IsDiag := by
        simpa only [y, z, edge.1.out_eq] using hdiagMk
      exact (H.not_isDiag_of_mem_edgeSet edge.2) hdiagEdge
    have hstar := normalizedStarProfile_eq_of_equalFiber G H Ctxt fiber
      hdiag hedge hyz hy hz
    have hvertices : y ∈ vertices ↔ z ∈ vertices := by
      simp only [vertices, mem_normalizedStarProfileClassH_iff]
      rw [hstar]
    have hSvalue :
        (rightFrame G H Ctxt).incidence choice y edge =
          (rightFrame G H Ctxt).incidence choice z edge := by
      cases choice with
      | none =>
          simp [rightFrame, ConcreteProfileOrientedRootFrames.rightFrame,
            ProfileIncidenceSystem.rightMatrix,
            unsignedIncidenceMatrix_apply, hy, hz]
      | some index =>
          rw [rightSignedChoice_apply_eq_zero_on_equalFiber G H Ctxt fiber
              hdiag index hedge y,
            rightSignedChoice_apply_eq_zero_on_equalFiber G H Ctxt fiber
              hdiag index hedge z]
    change (Matrix.transpose F.signedIncidenceMatrix *
      vertexClassProjector vertices *
      (rightFrame G H Ctxt).incidence choice) edge edge = 0
    exact signed_projected_diagonal_eq_zero_of_endpoint_data H G
      (swappedResidualContext G H Ctxt) F
      ((rightFrame G H Ctxt).incidence choice) hS vertices edge hedgeF
      hyz hy hz hvertices hSvalue
  · have hedgeF : edge ∉ F.edges := by
      simpa only [F, arbitraryRightOrientedEdgeFiber] using hedge
    change (Matrix.transpose F.signedIncidenceMatrix *
      vertexClassProjector vertices *
      (rightFrame G H Ctxt).incidence choice) edge edge = 0
    rw [transpose_mul_vertexClassProjector_mul_apply H
      F.signedIncidenceMatrix ((rightFrame G H Ctxt).incidence choice)
      F.incidenceSupported_signedIncidenceMatrix hS vertices edge edge]
    simp_rw [F.signedIncidenceMatrix_apply_of_not_mem hedgeF]
    simp

/-- Right-root counterpart of the literal equal-fiber factorization. -/
theorem right_equalFiber_signed_projected_factorization
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (profile : RealizedStarProfileLabelG G H)
    (choice : (incidenceSystem G H Ctxt).Choice) :
    Matrix.transpose
          (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
            ).signedIncidenceMatrix *
        (rightFrame G H Ctxt).projector profile *
        (rightFrame G H Ctxt).incidence choice =
      Matrix.hadamard
        (Matrix.transpose
            (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
              ).signedIncidenceMatrix *
          unsignedIncidenceMatrix H)
        (Matrix.transpose (unsignedIncidenceMatrix H) *
          (rightFrame G H Ctxt).projector profile *
          (rightFrame G H Ctxt).incidence choice) := by
  rw [rightFrame_projector_eq G H Ctxt profile]
  unfold normalizedStarProfileProjectorH
  apply signed_projected_factorization H G (swappedResidualContext G H Ctxt)
  · exact (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
      ).incidenceSupported_signedIncidenceMatrix
  · exact (incidenceSystem G H Ctxt).incidenceSupported_rightMatrix choice
  · exact right_equalFiber_signed_projected_incidence_diagonal_eq_zero
      G H Ctxt fiber hdiag profile choice
  · exact signedIncidence_transpose_mul_unsigned_diagonal_eq_zero H G
      (swappedResidualContext G H Ctxt)
      (arbitraryRightOrientedEdgeFiber G H Ctxt fiber)

/-- Summing right unsigned incidence over one adjacent stable-relation row
gives the corresponding native right dart-profile coordinate. -/
theorem right_relationUnsignedIncidenceSum_eq_dartProfile
    {edge : H.edgeSet} (y : Y)
    (rho : LineColorH G H)
    (hrho : IsAdjacentLineColor H (LinePartitionH G H) rho) :
    (∑ other ∈ (Finset.univ.filter fun other : H.edgeSet =>
        (LinePartitionH G H).color edge other = rho),
      unsignedIncidenceMatrix H y other) =
      (dartProfile H (LinePartitionH G H) y edge rho : Real) := by
  classical
  let P := LinePartitionH G H
  let relationRow : Finset H.edgeSet :=
    Finset.univ.filter fun other => P.color edge other = rho
  let dartRow : Finset H.edgeSet :=
    Finset.univ.filter fun other =>
      other ≠ edge ∧ y ∈ other.1 ∧ P.color edge other = rho
  have hline {other : H.edgeSet} (hcolor : P.color edge other = rho) :
      H.lineGraph.Adj edge other := by
    apply ((lineBasisBridge G H Ctxt.lineEquivalent).adjacencyCompatibleQ
      |>.iff_of_color_eq
        (hcolor.trans (P.color_representative rho).symm)).mpr
    exact hrho
  have hrow : dartRow = relationRow.filter fun other => y ∈ other.1 := by
    ext other
    simp only [dartRow, relationRow, Finset.mem_filter, Finset.mem_univ,
      true_and]
    constructor
    · rintro ⟨_, hyOther, hcolor⟩
      exact ⟨hcolor, hyOther⟩
    · rintro ⟨hcolor, hyOther⟩
      exact ⟨(hline hcolor).ne.symm, hyOther, hcolor⟩
  change (∑ other ∈ relationRow,
      unsignedIncidenceMatrix H y other) = (dartRow.card : Real)
  rw [hrow]
  simp [unsignedIncidenceMatrix_apply]

/-- Right counterpart of the signed row-sum identity: every adjacent stable relation has zero
signed row sum on the transported equal endpoint-dart fiber. -/
theorem right_equalFiber_relation_signedRowSum
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    (rho : LineColorH G H)
    (hrho : IsAdjacentLineColor H (LinePartitionH G H) rho) :
    (∑ other ∈ (Finset.univ.filter fun other : H.edgeSet =>
        (LinePartitionH G H).color edge other = rho),
      (Matrix.transpose
          (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
            ).signedIncidenceMatrix *
        unsignedIncidenceMatrix H) edge other) = 0 := by
  classical
  let F := arbitraryRightOrientedEdgeFiber G H Ctxt fiber
  obtain ⟨y, z, hedgeValue⟩ : ∃ y z : Y, edge.1 = s(y, z) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  have hyz : H.Adj y z := by
    rw [← H.mem_edgeSet, ← hedgeValue]
    exact edge.2
  have hy : y ∈ edge.1 := by rw [hedgeValue]; exact Sym2.mem_mk_left _ _
  have hz : z ∈ edge.1 := by rw [hedgeValue]; exact Sym2.mem_mk_right _ _
  have hprofilesNorm := normalizedDartProfile_eq_of_equalFiber G H Ctxt fiber
    hdiag hedge hyz.ne hy hz
  have hprofilesNative :
      dartProfile H (LinePartitionH G H) y edge =
        dartProfile H (LinePartitionH G H) z edge := by
    funext gamma
    obtain ⟨rhoG, rfl⟩ :=
      (lineColorEquiv G H Ctxt.lineEquivalent).surjective gamma
    exact congrFun hprofilesNorm rhoG
  have hopposite := F.signedIncidenceMatrix_opposite_of_endpoints
    (show edge ∈ F.edges by
      simpa only [F, arbitraryRightOrientedEdgeFiber] using hedge)
      hyz.ne hy hz
  have hmul (other : H.edgeSet) :
      (Matrix.transpose F.signedIncidenceMatrix * unsignedIncidenceMatrix H)
          edge other =
        ∑ x : Y, F.signedIncidenceMatrix x edge *
          unsignedIncidenceMatrix H x other := by
    rw [Matrix.mul_apply]
    rfl
  calc
    (∑ other ∈ (Finset.univ.filter fun other : H.edgeSet =>
          (LinePartitionH G H).color edge other = rho),
        (Matrix.transpose F.signedIncidenceMatrix * unsignedIncidenceMatrix H)
          edge other) =
        ∑ other ∈ (Finset.univ.filter fun other : H.edgeSet =>
          (LinePartitionH G H).color edge other = rho),
          ∑ x : Y, F.signedIncidenceMatrix x edge *
            unsignedIncidenceMatrix H x other := by
      apply Finset.sum_congr rfl
      intro other _
      exact hmul other
    _ = ∑ x : Y, F.signedIncidenceMatrix x edge *
          ∑ other ∈ (Finset.univ.filter fun other : H.edgeSet =>
            (LinePartitionH G H).color edge other = rho),
            unsignedIncidenceMatrix H x other := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro x _
      rw [Finset.mul_sum]
    _ = 0 := by
      rw [signedIncidence_column_weighted_sum H G
        (swappedResidualContext G H Ctxt) F hyz.ne hy hz
        (fun x => ∑ other ∈
          (Finset.univ.filter fun other : H.edgeSet =>
            (LinePartitionH G H).color edge other = rho),
          unsignedIncidenceMatrix H x other)]
      rw [right_relationUnsignedIncidenceSum_eq_dartProfile G H Ctxt y rho
          hrho,
        right_relationUnsignedIncidenceSum_eq_dartProfile G H Ctxt z rho
          hrho,
        hprofilesNative, hopposite]
      ring

/-- Right relationwise cancellation for every stable line color, including
equality and nonadjacency colors where the carrier itself vanishes. -/
theorem right_equalFiber_relation_signedRowSum_allColors
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    (rho : LineColorH G H) :
    (∑ other ∈ (Finset.univ.filter fun other : H.edgeSet =>
        (LinePartitionH G H).color edge other = rho),
      (Matrix.transpose
          (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
            ).signedIncidenceMatrix *
        unsignedIncidenceMatrix H) edge other) = 0 := by
  classical
  by_cases hrho : IsAdjacentLineColor H (LinePartitionH G H) rho
  · exact right_equalFiber_relation_signedRowSum G H Ctxt fiber hdiag
      hedge rho hrho
  · apply Finset.sum_eq_zero
    intro other hother
    have hcolor : (LinePartitionH G H).color edge other = rho :=
      (Finset.mem_filter.mp hother).2
    by_cases heq : edge = other
    · subst other
      exact signedIncidence_transpose_mul_unsigned_diagonal_eq_zero H G
        (swappedResidualContext G H Ctxt)
        (arbitraryRightOrientedEdgeFiber G H Ctxt fiber) edge
    · apply signedIncidence_transpose_mul_unsigned_eq_zero_of_not_adjacent
        H G (swappedResidualContext G H Ctxt)
        (arbitraryRightOrientedEdgeFiber G H Ctxt fiber) heq
      intro hadj
      apply hrho
      exact ((lineBasisBridge G H Ctxt.lineEquivalent).adjacencyCompatibleQ
        |>.iff_of_color_eq
          (hcolor.trans
            ((LinePartitionH G H).color_representative rho).symm)).mp hadj

/-- Right signed row-sum cancellation extended by linearity to every matrix in the transported
stable line coherent algebra. -/
theorem right_equalFiber_signedRow_dot_coherent_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    {W : Matrix H.edgeSet H.edgeSet Real}
    (hW : W ∈ (LinePartitionH G H).coherentAlgebra) :
    (∑ other : H.edgeSet,
      (Matrix.transpose
          (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
            ).signedIncidenceMatrix *
        unsignedIncidenceMatrix H) edge other * W edge other) = 0 := by
  classical
  induction hW using Submodule.span_induction with
  | mem W hW =>
      obtain ⟨rho, rfl⟩ := hW
      calc
        (∑ other : H.edgeSet,
            (Matrix.transpose
                (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
                  ).signedIncidenceMatrix *
              unsignedIncidenceMatrix H) edge other *
              (LinePartitionH G H).relationMatrixReal rho edge other) =
            ∑ other ∈ (Finset.univ.filter fun other : H.edgeSet =>
                (LinePartitionH G H).color edge other = rho),
              (Matrix.transpose
                  (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
                    ).signedIncidenceMatrix *
                unsignedIncidenceMatrix H) edge other := by
          rw [Finset.sum_filter]
          apply Finset.sum_congr rfl
          intro other _
          simp only [StablePairPartition.relationMatrixReal_apply]
          split_ifs <;> ring
        _ = 0 := right_equalFiber_relation_signedRowSum_allColors G H Ctxt
          fiber hdiag hedge rho
  | zero => simp
  | add A B hA hB ihA ihB =>
      simp only [Matrix.add_apply, mul_add, Finset.sum_add_distrib, ihA, ihB,
        add_zero]
  | smul r A hA ihA =>
      simp only [Matrix.smul_apply, smul_eq_mul]
      calc
        (∑ x : H.edgeSet,
            (Matrix.transpose
                (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
                  ).signedIncidenceMatrix *
              unsignedIncidenceMatrix H) edge x * (r * A edge x)) =
            ∑ x : H.edgeSet, r *
              ((Matrix.transpose
                  (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
                    ).signedIncidenceMatrix *
                unsignedIncidenceMatrix H) edge x * A edge x) := by
          apply Finset.sum_congr rfl
          intro x _
          ring
        _ = r * ∑ x : H.edgeSet,
            (Matrix.transpose
                (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
                  ).signedIncidenceMatrix *
              unsignedIncidenceMatrix H) edge x * A edge x := by
          rw [Finset.mul_sum]
        _ = 0 := by rw [ihA, mul_zero]

/-- The first right-root compressed diagonal vanishes for every
normal atom of the transported recovered root space. -/
theorem right_equalFiber_compress_normalAtom_diagonal_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (C D : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (rightFrame G H Ctxt).lineAlgebra)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)) :
    (Matrix.transpose
          (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
            ).signedIncidenceMatrix *
        (rightFrame G H Ctxt).normalAtom C D S T M *
        unsignedIncidenceMatrix H) edge edge = 0 := by
  classical
  let K : Matrix H.edgeSet H.edgeSet Real :=
    Matrix.transpose
        (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
          ).signedIncidenceMatrix *
      unsignedIncidenceMatrix H
  let Q : Matrix H.edgeSet H.edgeSet Real :=
    Matrix.transpose (unsignedIncidenceMatrix H) *
      (rightFrame G H Ctxt).projector C *
      (rightFrame G H Ctxt).incidence S
  let Q' : Matrix H.edgeSet H.edgeSet Real :=
    Matrix.transpose ((rightFrame G H Ctxt).incidence T) *
      (rightFrame G H Ctxt).projector D * unsignedIncidenceMatrix H
  let R : Matrix H.edgeSet H.edgeSet Real := (M : Matrix _ _ Real) * Q'
  let W : Matrix H.edgeSet H.edgeSet Real :=
    Matrix.hadamard Q (Matrix.transpose R)
  have hQ : Q ∈ (LinePartitionH G H).coherentAlgebra := by
    have h := (transportHypothesis G H Ctxt).rightClosure none S C
    have hSub : Q ∈ stableCoherentSubalgebra
        (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ := by
      simpa only [Q, rightFrame, ConcreteProfileOrientedRootFrames.rightFrame,
        ProfileIncidenceSystem.rightMatrix] using h
    exact (mem_stableCoherentSubalgebra_iff
      (LinePartitionH G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ Q).mp hSub
  have hQ' : Q' ∈ (LinePartitionH G H).coherentAlgebra := by
    have h := (transportHypothesis G H Ctxt).rightClosure T none D
    have hSub : Q' ∈ stableCoherentSubalgebra
        (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ := by
      simpa only [Q', rightFrame,
        ConcreteProfileOrientedRootFrames.rightFrame,
        ProfileIncidenceSystem.rightMatrix] using h
    exact (mem_stableCoherentSubalgebra_iff
      (LinePartitionH G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ Q').mp hSub
  have hR : R ∈ (LinePartitionH G H).coherentAlgebra := by
    exact (LinePartitionH G H).coherentAlgebra_mul_mem M.property hQ'
  have hW : W ∈ (LinePartitionH G H).coherentAlgebra := by
    apply (LinePartitionH G H).coherentAlgebra_hadamard_mem hQ
    exact (LinePartitionH G H).coherentAlgebra_transpose_mem
      (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ hR
  have hrow := right_equalFiber_signedRow_dot_coherent_eq_zero G H Ctxt fiber
    hdiag hedge hW
  have hfactor := right_equalFiber_signed_projected_factorization G H Ctxt
    fiber hdiag C S
  have hcompress :
      Matrix.transpose
            (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
              ).signedIncidenceMatrix *
          (rightFrame G H Ctxt).normalAtom C D S T M *
          unsignedIncidenceMatrix H =
        (Matrix.transpose
              (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
                ).signedIncidenceMatrix *
            (rightFrame G H Ctxt).projector C *
            (rightFrame G H Ctxt).incidence S) *
          (M : Matrix H.edgeSet H.edgeSet Real) * Q' := by
    simp only [ProfileOrientedRootFrame.normalAtom, Q', Matrix.mul_assoc]
  rw [hcompress, hfactor]
  change ((Matrix.hadamard K Q * (M : Matrix H.edgeSet H.edgeSet Real)) * Q')
    edge edge = 0
  rw [show (Matrix.hadamard K Q * (M : Matrix H.edgeSet H.edgeSet Real)) * Q' =
      Matrix.hadamard K Q * R by simp only [R, Matrix.mul_assoc]]
  rw [Matrix.mul_apply]
  calc
    (∑ other : H.edgeSet,
        Matrix.hadamard K Q edge other * R other edge) =
        ∑ other : H.edgeSet, K edge other * W edge other := by
      apply Finset.sum_congr rfl
      intro other _
      simp only [Matrix.hadamard_apply, W, Matrix.transpose_apply]
      ring
    _ = 0 := hrow

/-- First right-root compressed diagonal, extended from atoms to
the entire transported recovered root space by span induction. -/
theorem equalFiber_rightRoot_leftCompressedDiagonal_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {Z : Matrix Y Y Real}
    (hZ : Z ∈ (rightFrame G H Ctxt).rootSpace)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)) :
    (Matrix.transpose
          (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
            ).signedIncidenceMatrix *
        Z * unsignedIncidenceMatrix H) edge edge = 0 := by
  induction hZ using Submodule.span_induction with
  | mem Z hAtom =>
      rcases hAtom with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
      · exact right_equalFiber_signed_projected_incidence_diagonal_eq_zero
          G H Ctxt fiber hdiag C none edge
      · exact right_equalFiber_compress_normalAtom_diagonal_eq_zero
          G H Ctxt fiber hdiag C D S T M hedge
  | zero => simp
  | add A B hA hB ihA ihB =>
      simp only [Matrix.mul_add, Matrix.add_mul, Matrix.add_apply, ihA, ihB,
        add_zero]
  | smul r A hA ihA =>
      simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_apply,
        smul_eq_mul, ihA, mul_zero]

/-- Second right-root compressed diagonal, obtained from the first
for `Zᵀ` using transpose closure of the transported root space. -/
theorem equalFiber_rightRoot_rightCompressedDiagonal_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {Z : Matrix Y Y Real}
    (hZ : Z ∈ (rightFrame G H Ctxt).rootSpace)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)) :
    (Matrix.transpose (unsignedIncidenceMatrix H) * Z *
      (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
        ).signedIncidenceMatrix) edge edge = 0 := by
  have htranspose := equalFiber_rightRoot_leftCompressedDiagonal_eq_zero
    G H Ctxt fiber hdiag ((rightFrame G H Ctxt).transpose_mem_rootSpace hZ)
      hedge
  have hmatrix :
      Matrix.transpose
          (Matrix.transpose (unsignedIncidenceMatrix H) * Z *
            (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
              ).signedIncidenceMatrix) =
        Matrix.transpose
            (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
              ).signedIncidenceMatrix *
          Matrix.transpose Z * unsignedIncidenceMatrix H := by
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.mul_assoc]
  change (Matrix.transpose
      (Matrix.transpose (unsignedIncidenceMatrix H) * Z *
        (arbitraryRightOrientedEdgeFiber G H Ctxt fiber
          ).signedIncidenceMatrix)) edge edge = 0
  rw [hmatrix]
  exact htranspose

/-- Right-root endpoint symmetry: every transported recovered root-space
matrix has equal endpoint diagonals and equal two orientations on an edge of
the transported equal endpoint-profile fiber. -/
theorem equalFiber_rightRootSpace_endpoint_equalities
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {Z : Matrix Y Y Real}
    (hZ : Z ∈ (rightFrame G H Ctxt).rootSpace)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    {y z : Y} (hyz : y ≠ z) (hy : y ∈ edge.1) (hz : z ∈ edge.1) :
    Z y y = Z z z ∧ Z y z = Z z y := by
  apply endpoint_equalities_of_compressedDiagonals H G
    (swappedResidualContext G H Ctxt)
    (arbitraryRightOrientedEdgeFiber G H Ctxt fiber) Z
    (show edge ∈ (arbitraryRightOrientedEdgeFiber G H Ctxt fiber).edges by
      simpa only [arbitraryRightOrientedEdgeFiber] using hedge)
    hyz hy hz
  · exact equalFiber_rightRoot_leftCompressedDiagonal_eq_zero G H Ctxt
      fiber hdiag hZ hedge
  · exact equalFiber_rightRoot_rightCompressedDiagonal_eq_zero G H Ctxt
      fiber hdiag hZ hedge

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
