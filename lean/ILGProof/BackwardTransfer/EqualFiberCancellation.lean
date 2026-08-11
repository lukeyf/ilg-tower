import ILGProof.BackwardTransfer.RecoveredRootDiagonalNormalAtom

/-!
# Equal-fiber cancellation for backward transfer

This module formalizes the signed row-sum identity, endpoint symmetry, and
equal-fiber factorization used by the equal-fiber cancellation lemma.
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

private def arbitraryPositiveEndpoint (edge : G.edgeSet) : X :=
  edge.1.out.1

private theorem arbitraryPositiveEndpoint_mem (edge : G.edgeSet) :
    arbitraryPositiveEndpoint G edge ∈ edge.1 := by
  exact Sym2.out_fst_mem edge.1

/-- A proof-local orientation of an arbitrary line fiber.  The first entry
chosen by `Sym2.out` is declared positive; no graph invariant is attached to
this choice. -/
def arbitraryOrientedEdgeFiber
    (fiber : FiberColor (LinePartitionG G H)) :
    OrientedEdgeFiber G (Label := Bool) where
  edges := edgeFiber G (LinePartitionG G H) fiber
  endpointLabel := fun edge u => decide (u = arbitraryPositiveEndpoint G edge)
  endpointLabel_ne := by
    intro edge hedge u w hu hw huw
    have hedgeValue : edge.1 = s(u, w) :=
      (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
    have hchosen := arbitraryPositiveEndpoint_mem G H Ctxt edge
    rw [hedgeValue, Sym2.mem_iff] at hchosen
    rcases hchosen with hchosen | hchosen
    · have huChosen : u = arbitraryPositiveEndpoint G edge := hchosen.symm
      have hwChosen : w ≠ arbitraryPositiveEndpoint G edge := by
        intro hwc
        exact huw (huChosen.trans hwc.symm)
      simp [huChosen, hwChosen]
    · have hwChosen : w = arbitraryPositiveEndpoint G edge := hchosen.symm
      have huChosen : u ≠ arbitraryPositiveEndpoint G edge := by
        intro huc
        exact huw (huc.trans hwChosen.symm)
      simp [huChosen, hwChosen]

/-- On an equal endpoint-dart fiber, the two endpoint darts of every fiber
edge have identical profiles. -/
theorem dartProfile_eq_of_equalFiber
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    dartProfile G (LinePartitionG G H) u edge =
      dartProfile G (LinePartitionG G H) w edge := by
  have hp : (endpointDartProfiles G (LinePartitionG G H) edge).IsDiag := by
    rw [endpointDartProfiles_eq_endpointPair_of_mem G H Ctxt fiber hedge]
    exact hdiag
  have hedgeValue : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  unfold endpointDartProfiles at hp
  rw [hedgeValue, Sym2.map_mk, Sym2.mk_isDiag_iff] at hp
  exact hp

/-- Equal endpoint dart profiles determine equal endpoint star profiles by
the root identity (A.1). -/
theorem starProfile_eq_of_equalFiber
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    starProfile G (LinePartitionG G H) u =
      starProfile G (LinePartitionG G H) w := by
  funext beta
  let P := LinePartitionG G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hfiber : P.diagonalFiberColor B.equalityCompatibleP edge = fiber :=
    (mem_edgeFiber_iff_diagonalFiberColor G P B.equalityCompatibleP
      fiber edge).mp hedge
  have hdart := dartProfile_eq_of_equalFiber G H Ctxt fiber hdiag hedge
    huw hu hw
  have huFormula := starProfile_eq_indicator_add_dartProfile_sum G P
    B.equalityCompatibleP B.adjacencyCompatibleP u edge hu fiber beta hfiber
  have hwFormula := starProfile_eq_indicator_add_dartProfile_sum G P
    B.equalityCompatibleP B.adjacencyCompatibleP w edge hw fiber beta hfiber
  rw [hdart] at huFormula
  exact huFormula.trans hwFormula.symm

/-- None of the synchronized signed incidence choices is supported on an
equal endpoint-dart fiber. -/
theorem signedChoice_apply_eq_zero_on_equalFiber
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (index : (incidenceSystem G H Ctxt).Index)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    (u : X) :
    (leftFrame G H Ctxt).incidence (some index) u edge = 0 := by
  have hnot : edge ∉ edgeFiber G (LinePartitionG G H) index.1 := by
    intro hindex
    have hEq : index.1 = fiber := by
      apply Subtype.ext
      exact ((mem_edgeFiber_iff G (LinePartitionG G H) index.1 edge).mp
        hindex).symm.trans
          ((mem_edgeFiber_iff G (LinePartitionG G H) fiber edge).mp hedge)
    apply index.2
    simpa only [hEq] using hdiag
  exact leftSignedChoice_apply_of_not_mem G H Ctxt index hnot

/-- Summing unsigned incidence over one adjacent stable-relation row gives
the corresponding dart-profile coordinate. -/
theorem relationUnsignedIncidenceSum_eq_dartProfile
    {edge : G.edgeSet} (u : X)
    (rho : LineColorG G H)
    (hrho : IsAdjacentLineColor G (LinePartitionG G H) rho) :
    (∑ other ∈ (Finset.univ.filter fun other : G.edgeSet =>
        (LinePartitionG G H).color edge other = rho),
      unsignedIncidenceMatrix G u other) =
      (dartProfile G (LinePartitionG G H) u edge rho : Real) := by
  classical
  let P := LinePartitionG G H
  let relationRow : Finset G.edgeSet :=
    Finset.univ.filter fun other => P.color edge other = rho
  let dartRow : Finset G.edgeSet :=
    Finset.univ.filter fun other =>
      other ≠ edge ∧ u ∈ other.1 ∧ P.color edge other = rho
  have hline {other : G.edgeSet} (hcolor : P.color edge other = rho) :
      G.lineGraph.Adj edge other := by
    apply ((lineBasisBridge G H Ctxt.lineEquivalent).adjacencyCompatibleP
      |>.iff_of_color_eq
        (hcolor.trans (P.color_representative rho).symm)).mpr
    exact hrho
  have hrow : dartRow = relationRow.filter fun other => u ∈ other.1 := by
    ext other
    simp only [dartRow, relationRow, Finset.mem_filter, Finset.mem_univ,
      true_and]
    constructor
    · rintro ⟨_, huOther, hcolor⟩
      exact ⟨hcolor, huOther⟩
    · rintro ⟨hcolor, huOther⟩
      exact ⟨(hline hcolor).ne.symm, huOther, hcolor⟩
  change (∑ other ∈ relationRow,
      unsignedIncidenceMatrix G u other) = (dartRow.card : Real)
  rw [hrow]
  simp [unsignedIncidenceMatrix_apply]

/-- A signed-incidence column is supported on its two root endpoints, so a
weighted column sum reduces to those two entries. -/
theorem signedIncidence_column_weighted_sum
    (F : OrientedEdgeFiber G (Label := Bool))
    {edge : G.edgeSet}
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (weight : X → Real) :
    (∑ x : X, F.signedIncidenceMatrix x edge * weight x) =
      F.signedIncidenceMatrix u edge * weight u +
        F.signedIncidenceMatrix w edge * weight w := by
  classical
  have hedgeValue : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  calc
    (∑ x : X, F.signedIncidenceMatrix x edge * weight x) =
        ∑ x ∈ edge.1.toFinset,
          F.signedIncidenceMatrix x edge * weight x := by
      symm
      apply Finset.sum_subset (Finset.subset_univ _)
      intro x _ hx
      have hxEdge : x ∉ edge.1 := by
        simpa only [Sym2.mem_toFinset] using hx
      rw [F.signedIncidenceMatrix_apply_of_not_incident hxEdge]
      ring
    _ = F.signedIncidenceMatrix u edge * weight u +
          F.signedIncidenceMatrix w edge * weight w := by
      have hfinset : edge.1.toFinset = {u, w} := by
        rw [hedgeValue]
        ext x
        simp
      rw [hfinset]
      simp only [Finset.sum_insert, Finset.mem_singleton, huw,
        not_false_eq_true, Finset.sum_singleton]

/-- The analogous endpoint reduction for an unsigned-incidence column. -/
theorem unsignedIncidence_column_weighted_sum
    {edge : G.edgeSet} {u w : X}
    (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (weight : X → Real) :
    (∑ x : X, unsignedIncidenceMatrix G x edge * weight x) =
      weight u + weight w := by
  classical
  have hedgeValue : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  calc
    (∑ x : X, unsignedIncidenceMatrix G x edge * weight x) =
        ∑ x ∈ edge.1.toFinset,
          unsignedIncidenceMatrix G x edge * weight x := by
      symm
      apply Finset.sum_subset (Finset.subset_univ _)
      intro x _ hx
      have hxEdge : x ∉ edge.1 := by
        simpa only [Sym2.mem_toFinset] using hx
      rw [unsignedIncidenceMatrix_apply]
      simp [hxEdge]
    _ = weight u + weight w := by
      have hfinset : edge.1.toFinset = {u, w} := by
        rw [hedgeValue]
        ext x
        simp
      rw [hfinset]
      simp only [Finset.sum_insert, Finset.mem_singleton, huw,
        not_false_eq_true, Finset.sum_singleton]
      rw [unsignedIncidenceMatrix_apply, unsignedIncidenceMatrix_apply,
        if_pos hu, if_pos hw]
      ring

private theorem vertexClassProjector_univ_eq_one :
    vertexClassProjector (Finset.univ : Finset X) =
      (1 : Matrix X X Real) := by
  ext x y
  by_cases hxy : x = y
  · subst y
    simp [vertexClassProjector]
  · rw [vertexClassProjector_apply_of_ne _ hxy]
    simp [hxy]

/-- Away from the edge diagonal, unique shared endpoints give the Hadamard
factorization used by equal-fiber cancellation.  The two diagonal hypotheses isolate exactly the
extra cancellation that must be supplied by an equal fiber. -/
theorem signed_projected_factorization
    (U S : Matrix X G.edgeSet Real)
    (hU : IncidenceSupported G U) (hS : IncidenceSupported G S)
    (vertices : Finset X)
    (hProjectedDiagonal : ∀ edge : G.edgeSet,
      (Matrix.transpose U * vertexClassProjector vertices * S)
        edge edge = 0)
    (hUnsignedDiagonal : ∀ edge : G.edgeSet,
      (Matrix.transpose U * unsignedIncidenceMatrix G) edge edge = 0) :
    Matrix.transpose U * vertexClassProjector vertices * S =
      Matrix.hadamard
        (Matrix.transpose U * unsignedIncidenceMatrix G)
        (Matrix.transpose (unsignedIncidenceMatrix G) *
          vertexClassProjector vertices * S) := by
  classical
  ext edge other
  rw [Matrix.hadamard_apply]
  by_cases heq : edge = other
  · subst other
    rw [hProjectedDiagonal, hUnsignedDiagonal]
    ring
  · by_cases hadj : G.lineGraph.Adj edge other
    · let wedge : RootWedge G := ⟨edge, other, hadj⟩
      have hleft := transpose_mul_vertexClassProjector_mul_apply G U S hU hS
        vertices edge other
      have hright := transpose_mul_vertexClassProjector_mul_apply G
        (unsignedIncidenceMatrix G) S
        (incidenceSupported_unsignedIncidenceMatrix G) hS
        vertices edge other
      have hmiddle :
          (Matrix.transpose U * unsignedIncidenceMatrix G) edge other =
            ∑ x ∈ commonEndpointsIn G (Finset.univ : Finset X) edge other,
              U x edge * unsignedIncidenceMatrix G x other := by
        calc
          (Matrix.transpose U * unsignedIncidenceMatrix G) edge other =
              (Matrix.transpose U *
                vertexClassProjector (Finset.univ : Finset X) *
                unsignedIncidenceMatrix G) edge other := by
            rw [vertexClassProjector_univ_eq_one G H Ctxt]
            simp only [Matrix.mul_one]
          _ = _ := transpose_mul_vertexClassProjector_mul_apply G U
            (unsignedIncidenceMatrix G) hU
            (incidenceSupported_unsignedIncidenceMatrix G)
            (Finset.univ : Finset X) edge other
      rw [hleft, hright, hmiddle]
      change (∑ x ∈ commonEndpointsIn G vertices wedge.source wedge.target,
          U x wedge.source * S x wedge.target) = _
      rw [wedge.commonEndpointsIn_source_target vertices,
        wedge.commonEndpointsIn_source_target (Finset.univ : Finset X)]
      simp only [Finset.mem_univ, if_pos]
      by_cases hcenter : wedge.center ∈ vertices
      · rw [if_pos hcenter]
        simp only [Finset.sum_singleton]
        rw [unsignedIncidenceMatrix_apply, unsignedIncidenceMatrix_apply,
          if_pos wedge.center_mem_target, if_pos wedge.center_mem_source]
        ring
      · rw [if_neg hcenter]
        simp
    · have hemptySelected :
          commonEndpointsIn G vertices edge other = ∅ :=
        commonEndpointsIn_eq_empty_of_not_lineGraph_adj G vertices heq hadj
      have hemptyAll :
          commonEndpointsIn G (Finset.univ : Finset X) edge other = ∅ :=
        commonEndpointsIn_eq_empty_of_not_lineGraph_adj G
          (Finset.univ : Finset X) heq hadj
      rw [transpose_mul_vertexClassProjector_mul_apply G U S hU hS,
        transpose_mul_vertexClassProjector_mul_apply G
          (unsignedIncidenceMatrix G) S
          (incidenceSupported_unsignedIncidenceMatrix G) hS,
        show (Matrix.transpose U * unsignedIncidenceMatrix G) edge other =
            ∑ x ∈ commonEndpointsIn G (Finset.univ : Finset X) edge other,
              U x edge * unsignedIncidenceMatrix G x other by
          calc
            (Matrix.transpose U * unsignedIncidenceMatrix G) edge other =
                (Matrix.transpose U *
                  vertexClassProjector (Finset.univ : Finset X) *
                  unsignedIncidenceMatrix G) edge other := by
              rw [vertexClassProjector_univ_eq_one G H Ctxt]
              simp only [Matrix.mul_one]
            _ = _ := transpose_mul_vertexClassProjector_mul_apply G U
              (unsignedIncidenceMatrix G) hU
              (incidenceSupported_unsignedIncidenceMatrix G)
              (Finset.univ : Finset X) edge other,
        hemptySelected, hemptyAll]
      simp

/-- Every adjacent stable relation has zero signed row sum
on an equal endpoint-dart fiber. -/
theorem equalFiber_relation_signedRowSum
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    (rho : LineColorG G H)
    (hrho : IsAdjacentLineColor G (LinePartitionG G H) rho) :
    (∑ other ∈ (Finset.univ.filter fun other : G.edgeSet =>
        (LinePartitionG G H).color edge other = rho),
      (Matrix.transpose
          (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
        unsignedIncidenceMatrix G) edge other) = 0 := by
  classical
  let F := arbitraryOrientedEdgeFiber G H Ctxt fiber
  obtain ⟨u, w, hedgeValue⟩ : ∃ u w : X, edge.1 = s(u, w) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  have huw : G.Adj u w := by
    rw [← G.mem_edgeSet, ← hedgeValue]
    exact edge.2
  have hu : u ∈ edge.1 := by rw [hedgeValue]; exact Sym2.mem_mk_left _ _
  have hw : w ∈ edge.1 := by rw [hedgeValue]; exact Sym2.mem_mk_right _ _
  have hprofiles := dartProfile_eq_of_equalFiber G H Ctxt fiber hdiag hedge
    huw.ne hu hw
  have hopposite := F.signedIncidenceMatrix_opposite_of_endpoints
    hedge huw.ne hu hw
  have hmul (other : G.edgeSet) :
      (Matrix.transpose F.signedIncidenceMatrix * unsignedIncidenceMatrix G)
          edge other =
        ∑ x : X, F.signedIncidenceMatrix x edge *
          unsignedIncidenceMatrix G x other := by
    rw [Matrix.mul_apply]
    rfl
  calc
    (∑ other ∈ (Finset.univ.filter fun other : G.edgeSet =>
          (LinePartitionG G H).color edge other = rho),
        (Matrix.transpose F.signedIncidenceMatrix * unsignedIncidenceMatrix G)
          edge other) =
        ∑ other ∈ (Finset.univ.filter fun other : G.edgeSet =>
          (LinePartitionG G H).color edge other = rho),
          ∑ x : X, F.signedIncidenceMatrix x edge *
            unsignedIncidenceMatrix G x other := by
      apply Finset.sum_congr rfl
      intro other _
      exact hmul other
    _ = ∑ x : X, F.signedIncidenceMatrix x edge *
          ∑ other ∈ (Finset.univ.filter fun other : G.edgeSet =>
            (LinePartitionG G H).color edge other = rho),
            unsignedIncidenceMatrix G x other := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro x _
      rw [Finset.mul_sum]
    _ = 0 := by
      rw [signedIncidence_column_weighted_sum G H Ctxt F huw.ne hu hw
        (fun x => ∑ other ∈
          (Finset.univ.filter fun other : G.edgeSet =>
            (LinePartitionG G H).color edge other = rho),
          unsignedIncidenceMatrix G x other)]
      rw [relationUnsignedIncidenceSum_eq_dartProfile G H Ctxt u rho hrho,
        relationUnsignedIncidenceSum_eq_dartProfile G H Ctxt w rho hrho,
        hprofiles, hopposite]
      ring

/-- Endpoint symmetry follows formally from the two zero compressed diagonals,
for any proof-local orientation of the selected edge. -/
theorem endpoint_equalities_of_compressedDiagonals
    (F : OrientedEdgeFiber G (Label := Bool))
    (Z : Matrix X X Real)
    {edge : G.edgeSet} (hedge : edge ∈ F.edges)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hleft :
      (Matrix.transpose F.signedIncidenceMatrix * Z *
        unsignedIncidenceMatrix G) edge edge = 0)
    (hright :
      (Matrix.transpose (unsignedIncidenceMatrix G) * Z *
        F.signedIncidenceMatrix) edge edge = 0) :
    Z u u = Z w w ∧ Z u w = Z w u := by
  classical
  let sign := F.signedIncidenceMatrix
  let B := unsignedIncidenceMatrix G
  have hopposite : sign u edge = -sign w edge :=
    F.signedIncidenceMatrix_opposite_of_endpoints hedge huw hu hw
  have hsign : sign u edge ≠ 0 := by
    exact (F.signedIncidenceMatrix_ne_zero_iff u edge).mpr ⟨hedge, hu⟩
  have hleftExpansion :
      (Matrix.transpose sign * Z * B) edge edge =
        sign u edge * (Z u u + Z u w) +
          sign w edge * (Z w u + Z w w) := by
    have hsandwich := incidenceSandwich_apply_same
      (Matrix.transpose sign) (Matrix.transpose B) Z edge
    simp only [Matrix.transpose_transpose, Matrix.transpose_apply] at hsandwich
    rw [hsandwich]
    rw [signedIncidence_column_weighted_sum G H Ctxt F huw hu hw
      (fun x => ∑ y : X, Z x y * B y edge)]
    have huSum : (∑ y : X, Z u y * B y edge) = Z u u + Z u w := by
      calc
        (∑ y : X, Z u y * B y edge) =
            ∑ y : X, B y edge * Z u y := by
          apply Finset.sum_congr rfl
          intro y _
          ring
        _ = Z u u + Z u w :=
          unsignedIncidence_column_weighted_sum G H Ctxt huw hu hw
            (fun y => Z u y)
    have hwSum : (∑ y : X, Z w y * B y edge) = Z w u + Z w w := by
      calc
        (∑ y : X, Z w y * B y edge) =
            ∑ y : X, B y edge * Z w y := by
          apply Finset.sum_congr rfl
          intro y _
          ring
        _ = Z w u + Z w w :=
          unsignedIncidence_column_weighted_sum G H Ctxt huw hu hw
            (fun y => Z w y)
    rw [huSum, hwSum]
  have hrightExpansion :
      (Matrix.transpose B * Z * sign) edge edge =
        (Z u u + Z w u) * sign u edge +
          (Z u w + Z w w) * sign w edge := by
    have hsandwich := incidenceSandwich_apply_same
      (Matrix.transpose B) (Matrix.transpose sign) Z edge
    simp only [Matrix.transpose_transpose, Matrix.transpose_apply] at hsandwich
    rw [hsandwich]
    rw [unsignedIncidence_column_weighted_sum G H Ctxt huw hu hw
      (fun x => ∑ y : X, Z x y * sign y edge)]
    have huSum : (∑ y : X, Z u y * sign y edge) =
        Z u u * sign u edge + Z u w * sign w edge := by
      calc
        (∑ y : X, Z u y * sign y edge) =
            ∑ y : X, sign y edge * Z u y := by
          apply Finset.sum_congr rfl
          intro y _
          ring
        _ = sign u edge * Z u u + sign w edge * Z u w :=
          signedIncidence_column_weighted_sum G H Ctxt F huw hu hw
            (fun y => Z u y)
        _ = Z u u * sign u edge + Z u w * sign w edge := by ring
    have hwSum : (∑ y : X, Z w y * sign y edge) =
        Z w u * sign u edge + Z w w * sign w edge := by
      calc
        (∑ y : X, Z w y * sign y edge) =
            ∑ y : X, sign y edge * Z w y := by
          apply Finset.sum_congr rfl
          intro y _
          ring
        _ = sign u edge * Z w u + sign w edge * Z w w :=
          signedIncidence_column_weighted_sum G H Ctxt F huw hu hw
            (fun y => Z w y)
        _ = Z w u * sign u edge + Z w w * sign w edge := by ring
    rw [huSum, hwSum]
    ring
  rw [hleftExpansion] at hleft
  rw [hrightExpansion] at hright
  have hopposite' : sign w edge = -sign u edge := by
    rw [hopposite]
    ring
  rw [hopposite'] at hleft hright
  have hleftFactor : sign u edge *
      (Z u u + Z u w - Z w u - Z w w) = 0 := by
    nlinarith
  have hrightFactor : sign u edge *
      (Z u u + Z w u - Z u w - Z w w) = 0 := by
    nlinarith
  have hleftLinear : Z u u + Z u w - Z w u - Z w w = 0 :=
    (mul_eq_zero.mp hleftFactor).resolve_left hsign
  have hrightLinear : Z u u + Z w u - Z u w - Z w w = 0 :=
    (mul_eq_zero.mp hrightFactor).resolve_left hsign
  constructor <;> linarith

/-- Every signed-incidence column has total signed weight zero on its own
edge. Equivalently, its mixed Gram matrix with unsigned incidence has zero
diagonal. -/
theorem signedIncidence_transpose_mul_unsigned_diagonal_eq_zero
    (F : OrientedEdgeFiber G (Label := Bool)) (edge : G.edgeSet) :
    (Matrix.transpose F.signedIncidenceMatrix * unsignedIncidenceMatrix G)
      edge edge = 0 := by
  classical
  let u : X := edge.1.out.1
  let w : X := edge.1.out.2
  have hu : u ∈ edge.1 := Sym2.out_fst_mem edge.1
  have hw : w ∈ edge.1 := Sym2.out_snd_mem edge.1
  have huw : u ≠ w := by
    intro huw
    have hdiagMk : (s(u, w) : Sym2 X).IsDiag :=
      Sym2.mk_isDiag_iff.mpr huw
    have hdiag : edge.1.IsDiag := by
      simpa only [u, w, edge.1.out_eq] using hdiagMk
    exact (G.not_isDiag_of_mem_edgeSet edge.2) hdiag
  rw [Matrix.mul_apply]
  change (∑ x : X,
      F.signedIncidenceMatrix x edge * unsignedIncidenceMatrix G x edge) = 0
  rw [signedIncidence_column_weighted_sum G H Ctxt F huw hu hw]
  rw [unsignedIncidenceMatrix_apply, unsignedIncidenceMatrix_apply,
    if_pos hu, if_pos hw]
  by_cases hedge : edge ∈ F.edges
  · rw [F.signedIncidenceMatrix_opposite_of_endpoints hedge huw hu hw]
    ring
  · rw [F.signedIncidenceMatrix_apply_of_not_mem hedge,
      F.signedIncidenceMatrix_apply_of_not_mem hedge]
    ring

/-- Diagonal cancellation after a vertex-class projection only needs the
two endpoints to have the same class membership and the same right-hand
incidence value. -/
theorem signed_projected_diagonal_eq_zero_of_endpoint_data
    (F : OrientedEdgeFiber G (Label := Bool))
    (S : Matrix X G.edgeSet Real) (hS : IncidenceSupported G S)
    (vertices : Finset X) (edge : G.edgeSet) (hedge : edge ∈ F.edges)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hvertices : u ∈ vertices ↔ w ∈ vertices)
    (hSvalue : S u edge = S w edge) :
    (Matrix.transpose F.signedIncidenceMatrix *
        vertexClassProjector vertices * S) edge edge = 0 := by
  classical
  rw [transpose_mul_vertexClassProjector_mul_apply G
    F.signedIncidenceMatrix S
    F.incidenceSupported_signedIncidenceMatrix hS vertices edge edge]
  rw [commonEndpointsIn_same G vertices edge]
  have hedgeValue : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  have hfinset : edge.1.toFinset = {u, w} := by
    rw [hedgeValue]
    ext x
    simp
  rw [hfinset]
  have hopposite :=
    F.signedIncidenceMatrix_opposite_of_endpoints hedge huw hu hw
  by_cases huvertices : u ∈ vertices
  · have hwvertices : w ∈ vertices := hvertices.mp huvertices
    have hinter : {u, w} ∩ vertices = ({u, w} : Finset X) := by
      ext x
      simp only [Finset.mem_inter, Finset.mem_insert, Finset.mem_singleton]
      constructor
      · exact And.left
      · intro hx
        rcases hx with rfl | rfl
        · exact ⟨Or.inl rfl, huvertices⟩
        · exact ⟨Or.inr rfl, hwvertices⟩
    rw [hinter]
    simp only [Finset.sum_insert, Finset.mem_singleton, huw,
      not_false_eq_true, Finset.sum_singleton]
    rw [hSvalue, hopposite]
    ring
  · have hwvertices : w ∉ vertices := by
      exact fun hwvertices => huvertices (hvertices.mpr hwvertices)
    simp [huvertices, hwvertices]

/-- On an equal endpoint-dart fiber, arbitrary signed incidence cancels on
the diagonal after every realized star-profile projector and every member
of the transported incidence family. This is the diagonal input to the
equal-fiber factorization. -/
theorem equalFiber_signed_projected_incidence_diagonal_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (profile : RealizedStarProfileLabelG G H)
    (choice : (incidenceSystem G H Ctxt).Choice)
    (edge : G.edgeSet) :
    (Matrix.transpose
          (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
        vertexClassProjector
          (RealizedStarProfileLabel.vertexClass G (LinePartitionG G H)
            profile) *
        (leftFrame G H Ctxt).incidence choice) edge edge = 0 := by
  classical
  let F := arbitraryOrientedEdgeFiber G H Ctxt fiber
  let vertices :=
    RealizedStarProfileLabel.vertexClass G (LinePartitionG G H) profile
  have hS : IncidenceSupported G ((leftFrame G H Ctxt).incidence choice) := by
    exact (incidenceSystem G H Ctxt).incidenceSupported_leftMatrix choice
  by_cases hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber
  · have hedgeF : edge ∈ F.edges := by
      simpa only [F, arbitraryOrientedEdgeFiber] using hedge
    let u : X := edge.1.out.1
    let w : X := edge.1.out.2
    have hu : u ∈ edge.1 := Sym2.out_fst_mem edge.1
    have hw : w ∈ edge.1 := Sym2.out_snd_mem edge.1
    have huw : u ≠ w := by
      intro huw
      have hdiagMk : (s(u, w) : Sym2 X).IsDiag :=
        Sym2.mk_isDiag_iff.mpr huw
      have hdiagEdge : edge.1.IsDiag := by
        simpa only [u, w, edge.1.out_eq] using hdiagMk
      exact (G.not_isDiag_of_mem_edgeSet edge.2) hdiagEdge
    have hstar :
        starProfile G (LinePartitionG G H) u =
          starProfile G (LinePartitionG G H) w :=
      starProfile_eq_of_equalFiber G H Ctxt fiber hdiag hedge huw hu hw
    have hvertices : u ∈ vertices ↔ w ∈ vertices := by
      simp only [vertices, RealizedStarProfileLabel.mem_vertexClass_iff]
      rw [hstar]
    have hSvalue :
        (leftFrame G H Ctxt).incidence choice u edge =
          (leftFrame G H Ctxt).incidence choice w edge := by
      cases choice with
      | none =>
          simp [leftFrame, ConcreteProfileOrientedRootFrames.leftFrame,
            ProfileIncidenceSystem.leftMatrix,
            unsignedIncidenceMatrix_apply, hu, hw]
      | some index =>
          rw [signedChoice_apply_eq_zero_on_equalFiber G H Ctxt fiber hdiag
              index hedge u,
            signedChoice_apply_eq_zero_on_equalFiber G H Ctxt fiber hdiag
              index hedge w]
    exact signed_projected_diagonal_eq_zero_of_endpoint_data G H Ctxt F
      ((leftFrame G H Ctxt).incidence choice) hS vertices edge hedgeF
      huw hu hw hvertices hSvalue
  · have hedgeF : edge ∉ F.edges := by
      simpa only [F, arbitraryOrientedEdgeFiber] using hedge
    rw [transpose_mul_vertexClassProjector_mul_apply G
      F.signedIncidenceMatrix ((leftFrame G H Ctxt).incidence choice)
      F.incidenceSupported_signedIncidenceMatrix hS vertices edge edge]
    simp_rw [F.signedIncidenceMatrix_apply_of_not_mem hedgeF]
    simp

/-- Literal equal-fiber factorization. The arbitrary signed carrier
is the Hadamard product of its unsigned support carrier and the ordinary
projected mixed Gram matrix. -/
theorem equalFiber_signed_projected_factorization
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (profile : RealizedStarProfileLabelG G H)
    (choice : (incidenceSystem G H Ctxt).Choice) :
    Matrix.transpose
          (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
        (leftFrame G H Ctxt).projector profile *
        (leftFrame G H Ctxt).incidence choice =
      Matrix.hadamard
        (Matrix.transpose
            (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
          unsignedIncidenceMatrix G)
        (Matrix.transpose (unsignedIncidenceMatrix G) *
          (leftFrame G H Ctxt).projector profile *
          (leftFrame G H Ctxt).incidence choice) := by
  rw [leftFrame_projector_eq G H Ctxt profile]
  change Matrix.transpose
          (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
        vertexClassProjector
          (RealizedStarProfileLabel.vertexClass G (LinePartitionG G H)
            profile) *
        (leftFrame G H Ctxt).incidence choice =
      Matrix.hadamard
        (Matrix.transpose
            (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
          unsignedIncidenceMatrix G)
        (Matrix.transpose (unsignedIncidenceMatrix G) *
          vertexClassProjector
            (RealizedStarProfileLabel.vertexClass G (LinePartitionG G H)
              profile) *
          (leftFrame G H Ctxt).incidence choice)
  apply signed_projected_factorization G H Ctxt
  · exact (arbitraryOrientedEdgeFiber G H Ctxt fiber
      ).incidenceSupported_signedIncidenceMatrix
  · exact (incidenceSystem G H Ctxt).incidenceSupported_leftMatrix choice
  · exact equalFiber_signed_projected_incidence_diagonal_eq_zero G H Ctxt
      fiber hdiag profile choice
  · exact signedIncidence_transpose_mul_unsigned_diagonal_eq_zero G H Ctxt
      (arbitraryOrientedEdgeFiber G H Ctxt fiber)

/-- Signed/unsigned incidence has no entry between distinct nonadjacent line
vertices, because the two root edges have no common endpoint. -/
theorem signedIncidence_transpose_mul_unsigned_eq_zero_of_not_adjacent
    (F : OrientedEdgeFiber G (Label := Bool))
    {edge other : G.edgeSet} (hne : edge ≠ other)
    (hadj : ¬G.lineGraph.Adj edge other) :
    (Matrix.transpose F.signedIncidenceMatrix * unsignedIncidenceMatrix G)
      edge other = 0 := by
  classical
  calc
    (Matrix.transpose F.signedIncidenceMatrix * unsignedIncidenceMatrix G)
        edge other =
        (Matrix.transpose F.signedIncidenceMatrix *
          vertexClassProjector (Finset.univ : Finset X) *
          unsignedIncidenceMatrix G) edge other := by
      rw [vertexClassProjector_univ_eq_one G H Ctxt]
      simp only [Matrix.mul_one]
    _ = ∑ x ∈ commonEndpointsIn G (Finset.univ : Finset X) edge other,
          F.signedIncidenceMatrix x edge *
            unsignedIncidenceMatrix G x other :=
      transpose_mul_vertexClassProjector_mul_apply G
        F.signedIncidenceMatrix (unsignedIncidenceMatrix G)
        F.incidenceSupported_signedIncidenceMatrix
        (incidenceSupported_unsignedIncidenceMatrix G)
        (Finset.univ : Finset X) edge other
    _ = 0 := by
      rw [commonEndpointsIn_eq_empty_of_not_lineGraph_adj G
        (Finset.univ : Finset X) hne hadj]
      simp

/-- The relationwise signed row cancellation also holds for equality and
nonadjacency colors: there the carrier itself is zero. Thus it holds for
every stable line color. -/
theorem equalFiber_relation_signedRowSum_allColors
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    (rho : LineColorG G H) :
    (∑ other ∈ (Finset.univ.filter fun other : G.edgeSet =>
        (LinePartitionG G H).color edge other = rho),
      (Matrix.transpose
          (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
        unsignedIncidenceMatrix G) edge other) = 0 := by
  classical
  by_cases hrho : IsAdjacentLineColor G (LinePartitionG G H) rho
  · exact equalFiber_relation_signedRowSum G H Ctxt fiber hdiag hedge
      rho hrho
  · apply Finset.sum_eq_zero
    intro other hother
    have hcolor : (LinePartitionG G H).color edge other = rho :=
      (Finset.mem_filter.mp hother).2
    by_cases heq : edge = other
    · subst other
      exact signedIncidence_transpose_mul_unsigned_diagonal_eq_zero G H Ctxt
        (arbitraryOrientedEdgeFiber G H Ctxt fiber) edge
    · apply signedIncidence_transpose_mul_unsigned_eq_zero_of_not_adjacent
        G H Ctxt (arbitraryOrientedEdgeFiber G H Ctxt fiber) heq
      intro hadj
      apply hrho
      exact ((lineBasisBridge G H Ctxt.lineEquivalent).adjacencyCompatibleP
        |>.iff_of_color_eq
          (hcolor.trans
            ((LinePartitionG G H).color_representative rho).symm)).mp hadj

/-- Signed row-sum cancellation extended by linearity: on an equal fiber, the signed carrier row
is orthogonal to every matrix in the stable line coherent algebra. -/
theorem equalFiber_signedRow_dot_coherent_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    {W : Matrix G.edgeSet G.edgeSet Real}
    (hW : W ∈ (LinePartitionG G H).coherentAlgebra) :
    (∑ other : G.edgeSet,
      (Matrix.transpose
          (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
        unsignedIncidenceMatrix G) edge other * W edge other) = 0 := by
  classical
  induction hW using Submodule.span_induction with
  | mem W hW =>
      obtain ⟨rho, rfl⟩ := hW
      calc
        (∑ other : G.edgeSet,
            (Matrix.transpose
                (arbitraryOrientedEdgeFiber G H Ctxt fiber
                  ).signedIncidenceMatrix *
              unsignedIncidenceMatrix G) edge other *
              (LinePartitionG G H).relationMatrixReal rho edge other) =
            ∑ other ∈ (Finset.univ.filter fun other : G.edgeSet =>
                (LinePartitionG G H).color edge other = rho),
              (Matrix.transpose
                  (arbitraryOrientedEdgeFiber G H Ctxt fiber
                    ).signedIncidenceMatrix *
                unsignedIncidenceMatrix G) edge other := by
          rw [Finset.sum_filter]
          apply Finset.sum_congr rfl
          intro other _
          simp only [StablePairPartition.relationMatrixReal_apply]
          split_ifs <;> ring
        _ = 0 := equalFiber_relation_signedRowSum_allColors G H Ctxt fiber
          hdiag hedge rho
  | zero => simp
  | add A B hA hB ihA ihB =>
      simp only [Matrix.add_apply, mul_add, Finset.sum_add_distrib, ihA, ihB,
        add_zero]
  | smul r A hA ihA =>
      simp only [Matrix.smul_apply, smul_eq_mul]
      calc
        (∑ x : G.edgeSet,
            (Matrix.transpose
                (arbitraryOrientedEdgeFiber G H Ctxt fiber
                  ).signedIncidenceMatrix *
              unsignedIncidenceMatrix G) edge x * (r * A edge x)) =
            ∑ x : G.edgeSet, r *
              ((Matrix.transpose
                  (arbitraryOrientedEdgeFiber G H Ctxt fiber
                    ).signedIncidenceMatrix *
                unsignedIncidenceMatrix G) edge x * A edge x) := by
          apply Finset.sum_congr rfl
          intro x _
          ring
        _ = r * ∑ x : G.edgeSet,
            (Matrix.transpose
                (arbitraryOrientedEdgeFiber G H Ctxt fiber
                  ).signedIncidenceMatrix *
              unsignedIncidenceMatrix G) edge x * A edge x := by
          rw [Finset.mul_sum]
        _ = 0 := by rw [ihA, mul_zero]

/-- The first compressed diagonal vanishes for every normal atom
of the recovered root space. -/
theorem equalFiber_compress_normalAtom_diagonal_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (C D : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber) :
    (Matrix.transpose
          (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
        (leftFrame G H Ctxt).normalAtom C D S T M *
        unsignedIncidenceMatrix G) edge edge = 0 := by
  classical
  let K : Matrix G.edgeSet G.edgeSet Real :=
    Matrix.transpose
        (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
      unsignedIncidenceMatrix G
  let Q : Matrix G.edgeSet G.edgeSet Real :=
    Matrix.transpose (unsignedIncidenceMatrix G) *
      (leftFrame G H Ctxt).projector C *
      (leftFrame G H Ctxt).incidence S
  let Q' : Matrix G.edgeSet G.edgeSet Real :=
    Matrix.transpose ((leftFrame G H Ctxt).incidence T) *
      (leftFrame G H Ctxt).projector D * unsignedIncidenceMatrix G
  let R : Matrix G.edgeSet G.edgeSet Real := (M : Matrix _ _ Real) * Q'
  let W : Matrix G.edgeSet G.edgeSet Real :=
    Matrix.hadamard Q (Matrix.transpose R)
  have hQ : Q ∈ (LinePartitionG G H).coherentAlgebra := by
    have h := (transportHypothesis G H Ctxt).leftClosure none S C
    have hSub : Q ∈ stableCoherentSubalgebra
        (LinePartitionG G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP := by
      simpa only [Q, leftFrame, ConcreteProfileOrientedRootFrames.leftFrame,
        ProfileIncidenceSystem.leftMatrix] using h
    exact (mem_stableCoherentSubalgebra_iff
      (LinePartitionG G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP Q).mp hSub
  have hQ' : Q' ∈ (LinePartitionG G H).coherentAlgebra := by
    have h := (transportHypothesis G H Ctxt).leftClosure T none D
    have hSub : Q' ∈ stableCoherentSubalgebra
        (LinePartitionG G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP := by
      simpa only [Q', leftFrame, ConcreteProfileOrientedRootFrames.leftFrame,
        ProfileIncidenceSystem.leftMatrix] using h
    exact (mem_stableCoherentSubalgebra_iff
      (LinePartitionG G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP Q').mp hSub
  have hR : R ∈ (LinePartitionG G H).coherentAlgebra := by
    exact (LinePartitionG G H).coherentAlgebra_mul_mem M.property hQ'
  have hW : W ∈ (LinePartitionG G H).coherentAlgebra := by
    apply (LinePartitionG G H).coherentAlgebra_hadamard_mem hQ
    exact (LinePartitionG G H).coherentAlgebra_transpose_mem
      (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP hR
  have hrow := equalFiber_signedRow_dot_coherent_eq_zero G H Ctxt fiber
    hdiag hedge hW
  have hfactor := equalFiber_signed_projected_factorization G H Ctxt fiber
    hdiag C S
  have hcompress :
      Matrix.transpose
            (arbitraryOrientedEdgeFiber G H Ctxt fiber
              ).signedIncidenceMatrix *
          (leftFrame G H Ctxt).normalAtom C D S T M *
          unsignedIncidenceMatrix G =
        (Matrix.transpose
              (arbitraryOrientedEdgeFiber G H Ctxt fiber
                ).signedIncidenceMatrix *
            (leftFrame G H Ctxt).projector C *
            (leftFrame G H Ctxt).incidence S) *
          (M : Matrix G.edgeSet G.edgeSet Real) * Q' := by
    simp only [ProfileOrientedRootFrame.normalAtom, Q', Matrix.mul_assoc]
  rw [hcompress, hfactor]
  change ((Matrix.hadamard K Q * (M : Matrix G.edgeSet G.edgeSet Real)) * Q')
    edge edge = 0
  rw [show (Matrix.hadamard K Q * (M : Matrix G.edgeSet G.edgeSet Real)) * Q' =
      Matrix.hadamard K Q * R by simp only [R, Matrix.mul_assoc]]
  rw [Matrix.mul_apply]
  calc
    (∑ other : G.edgeSet,
        Matrix.hadamard K Q edge other * R other edge) =
        ∑ other : G.edgeSet, K edge other * W edge other := by
      apply Finset.sum_congr rfl
      intro other _
      simp only [Matrix.hadamard_apply, W, Matrix.transpose_apply]
      ring
    _ = 0 := hrow

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
