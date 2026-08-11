import ILGProof.BackwardTransfer.DartRowWeightConstancy
import ILGProof.BackwardTransfer.EndpointWeightIdentity
import ILGProof.BackwardTransfer.RecoveredRootDiagonalAtoms

/-!
# The explicit normal-atom diagonal formula

This file supplies the substantive equal-outer-projector case of the
diagonal-extraction lemma.
It groups source edges by diagonal fiber and then by the one or two endpoint
dart profiles on that fiber.  The multiplicities are the entries of
`Delta_alpha` and `Sigma_alpha`.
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
open EndpointWeightIdentity

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

include Ctxt

/-- Every edge in a diagonal fiber has the fiber's canonical unordered
endpoint-dart pair. -/
theorem endpointDartProfiles_eq_endpointPair_of_mem
    (fiber : FiberColor (LinePartitionG G H))
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber) :
    endpointDartProfiles G (LinePartitionG G H) edge =
      RecoveredProfileIncidenceSystem.endpointPair G H fiber := by
  have hedgeColor : (LinePartitionG G H).vertexColor edge = fiber.1 :=
    (mem_edgeFiber_iff G (LinePartitionG G H) fiber edge).mp hedge
  calc
    endpointDartProfiles G (LinePartitionG G H) edge =
        endpointDartProfiles G (LinePartitionG G H)
          (RecoveredProfileIncidenceSystem.representativeEdge G H fiber) :=
      (ResidualContext.endpointDartProfileBridgeData G H Ctxt).left_const
        (hedgeColor.trans
          (RecoveredProfileIncidenceSystem.representativeEdge_vertexColor
            G H fiber).symm)
    _ = RecoveredProfileIncidenceSystem.endpointPair G H fiber := rfl

/-- The normalized `H` endpoint-dart pair on the transported fiber is the
same common pair. -/
theorem transportedEndpointDartProfiles_eq_endpointPair_of_mem
    (fiber : FiberColor (LinePartitionG G H))
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)) :
    transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent) edge =
      RecoveredProfileIncidenceSystem.endpointPair G H fiber := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  have hedgeColor : PH.vertexColor edge = (B.fiberColorEquiv fiber).1 :=
    (mem_edgeFiber_iff H PH (B.fiberColorEquiv fiber) edge).mp hedge
  have htransportColor :
      e (PG.vertexColor
          (RecoveredProfileIncidenceSystem.representativeEdge G H fiber)) =
        PH.vertexColor edge := by
    calc
      e (PG.vertexColor
          (RecoveredProfileIncidenceSystem.representativeEdge G H fiber)) =
          e fiber.1 := congrArg e
            (RecoveredProfileIncidenceSystem.representativeEdge_vertexColor
              G H fiber)
      _ = (B.fiberColorEquiv fiber).1 :=
        (B.fiberColorEquiv_val fiber).symm
      _ = PH.vertexColor edge := hedgeColor.symm
  exact ((ResidualContext.endpointDartProfileBridgeData G H Ctxt).transport
    htransportColor).symm

/-- An incident dart in a fiber presents one of the two entries extracted
from that fiber's canonical endpoint pair. -/
theorem left_dartProfile_eq_endpointPair_out
    (fiber : FiberColor (LinePartitionG G H))
    {u : X} {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    (hu : u ∈ edge.1) :
    dartProfile G (LinePartitionG G H) u edge =
        (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 ∨
      dartProfile G (LinePartitionG G H) u edge =
        (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2 := by
  have hmem : dartProfile G (LinePartitionG G H) u edge ∈
      endpointDartProfiles G (LinePartitionG G H) edge := by
    exact Sym2.mem_map.mpr ⟨u, hu, rfl⟩
  rw [endpointDartProfiles_eq_endpointPair_of_mem G H Ctxt fiber hedge,
    ← (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out_eq]
      at hmem
  exact Sym2.mem_iff.mp hmem

theorem right_dartProfile_eq_endpointPair_out
    (fiber : FiberColor (LinePartitionG G H))
    {y : Y} {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    (hy : y ∈ edge.1) :
    normalizedDartProfileH G H Ctxt.lineEquivalent y edge =
        (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 ∨
      normalizedDartProfileH G H Ctxt.lineEquivalent y edge =
        (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2 := by
  have hmem : normalizedDartProfileH G H Ctxt.lineEquivalent y edge ∈
      transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent) edge := by
    exact Sym2.mem_map.mpr ⟨y, hy, rfl⟩
  rw [transportedEndpointDartProfiles_eq_endpointPair_of_mem
      G H Ctxt fiber hedge,
    ← (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out_eq]
      at hmem
  exact Sym2.mem_iff.mp hmem

/-- The graph-free unsigned endpoint count is the star-profile coordinate. -/
theorem left_unsignedEndpointCount_eq_starProfile
    (fiber : FiberColor (LinePartitionG G H)) (u : X) :
    unsignedEndpointCount
        (fiberIncidentEdges (edgeFiber G (LinePartitionG G H) fiber)
          (fun edge => u ∈ edge.1)) =
      (starProfile G (LinePartitionG G H) u fiber : Real) := by
  rw [unsignedEndpointCount_eq_card]
  norm_cast
  apply congrArg Finset.card
  ext edge
  simp [fiberIncidentEdges]

theorem right_unsignedEndpointCount_eq_normalizedStarProfile
    (fiber : FiberColor (LinePartitionG G H)) (y : Y) :
    unsignedEndpointCount
        (fiberIncidentEdges
          (edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
          (fun edge => y ∈ edge.1)) =
      (normalizedStarProfileH G H Ctxt.lineEquivalent y fiber : Real) := by
  rw [unsignedEndpointCount_eq_card]
  unfold normalizedStarProfileH starProfile
  norm_cast
  apply congrArg Finset.card
  ext edge
  simp [fiberIncidentEdges]

/-- The graph-free signed endpoint sum is exactly `Sigma_alpha(u,u)`. -/
theorem left_signedEndpointImbalance_eq_fiberImbalance
    (index : (incidenceSystem G H Ctxt).Index) (u : X) :
    signedEndpointImbalance
        (fiberIncidentEdges
          (edgeFiber G (LinePartitionG G H) index.1)
          (fun edge => u ∈ edge.1))
        (fun edge => dartProfile G (LinePartitionG G H) u edge)
        (RecoveredProfileIncidenceSystem.endpointPair G H index.1).out.1 =
      (leftFiberImbalance G H Ctxt index : Matrix X X Real) u u := by
  rw [leftFiberImbalance_apply_same]
  unfold signedEndpointImbalance
  let O := RecoveredProfileIncidenceSystem.orientation G H Ctxt index
  have hrestrict :
      ∑ edge : G.edgeSet,
          (leftFrame G H Ctxt).incidence (some index) u edge =
        ∑ edge ∈ fiberIncidentEdges
            (edgeFiber G (LinePartitionG G H) index.1)
            (fun edge => u ∈ edge.1),
          (leftFrame G H Ctxt).incidence (some index) u edge := by
    calc
      (∑ edge : G.edgeSet,
          (leftFrame G H Ctxt).incidence (some index) u edge) =
          ∑ edge : G.edgeSet,
            if edge ∈ edgeFiber G (LinePartitionG G H) index.1 ∧
                u ∈ edge.1 then
              (leftFrame G H Ctxt).incidence (some index) u edge else 0 := by
        apply Finset.sum_congr rfl
        intro edge _
        by_cases hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1
        · by_cases hu : u ∈ edge.1
          · simp [hedge, hu]
          · have hzero :
                (leftFrame G H Ctxt).incidence (some index) u edge = 0 := by
              change O.leftSignedIncidence u edge = 0
              exact O.incidenceSupported_leftSignedIncidence u edge hu
            rw [hzero]
            simp [hedge, hu]
        · rw [leftSignedChoice_apply_of_not_mem G H Ctxt index hedge]
          simp [hedge]
      _ = ∑ edge ∈ fiberIncidentEdges
            (edgeFiber G (LinePartitionG G H) index.1)
            (fun edge => u ∈ edge.1),
          (leftFrame G H Ctxt).incidence (some index) u edge := by
        have hselected :
            fiberIncidentEdges
                (edgeFiber G (LinePartitionG G H) index.1)
                (fun edge => u ∈ edge.1) =
              Finset.univ.filter (fun edge =>
                (LinePartitionG G H).vertexColor edge = index.1.1 ∧
                  u ∈ edge.1) := by
          ext edge
          simp only [mem_fiberIncidentEdges, mem_edgeFiber_iff,
            Finset.mem_filter, Finset.mem_univ, true_and]
        rw [hselected, Finset.sum_filter]
        simp only [mem_edgeFiber_iff]
  rw [hrestrict]
  symm
  apply Finset.sum_congr rfl
  intro edge hedge
  have hdata := mem_fiberIncidentEdges _ _ _ |>.mp hedge
  change O.leftSignedIncidence u edge = _
  rw [O.leftSignedIncidence_apply hdata.1 hdata.2]
  rfl

/-- The synchronized right signed endpoint sum is its transported
`Sigma_alpha(y,y)` entry. -/
theorem right_signedEndpointImbalance_eq_fiberImbalance
    (index : (incidenceSystem G H Ctxt).Index) (y : Y) :
    signedEndpointImbalance
        (fiberIncidentEdges
          (edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1))
          (fun edge => y ∈ edge.1))
        (fun edge => normalizedDartProfileH G H Ctxt.lineEquivalent y edge)
        (RecoveredProfileIncidenceSystem.endpointPair G H index.1).out.1 =
      (rightFiberImbalance G H Ctxt index : Matrix Y Y Real) y y := by
  rw [rightFiberImbalance_apply_same]
  unfold signedEndpointImbalance
  let O := RecoveredProfileIncidenceSystem.orientation G H Ctxt index
  have hrestrict :
      ∑ edge : H.edgeSet,
          (rightFrame G H Ctxt).incidence (some index) y edge =
        ∑ edge ∈ fiberIncidentEdges
            (edgeFiber H (LinePartitionH G H)
              ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
                index.1))
            (fun edge => y ∈ edge.1),
          (rightFrame G H Ctxt).incidence (some index) y edge := by
    calc
      (∑ edge : H.edgeSet,
          (rightFrame G H Ctxt).incidence (some index) y edge) =
          ∑ edge : H.edgeSet,
            if edge ∈ edgeFiber H (LinePartitionH G H)
                ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
                  index.1) ∧ y ∈ edge.1 then
              (rightFrame G H Ctxt).incidence (some index) y edge else 0 := by
        apply Finset.sum_congr rfl
        intro edge _
        by_cases hedge : edge ∈ edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1)
        · by_cases hy : y ∈ edge.1
          · simp [hedge, hy]
          · have hzero :
                (rightFrame G H Ctxt).incidence (some index) y edge = 0 := by
              change O.rightSignedIncidence y edge = 0
              exact O.incidenceSupported_rightSignedIncidence y edge hy
            rw [hzero]
            simp [hedge, hy]
        · rw [rightSignedChoice_apply_of_not_mem G H Ctxt index hedge]
          simp [hedge]
      _ = ∑ edge ∈ fiberIncidentEdges
            (edgeFiber H (LinePartitionH G H)
              ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
                index.1))
            (fun edge => y ∈ edge.1),
          (rightFrame G H Ctxt).incidence (some index) y edge := by
        have hselected :
            fiberIncidentEdges
                (edgeFiber H (LinePartitionH G H)
                  ((lineBasisBridge G H
                    Ctxt.lineEquivalent).fiberColorEquiv index.1))
                (fun edge => y ∈ edge.1) =
              Finset.univ.filter (fun edge =>
                (LinePartitionH G H).vertexColor edge =
                    lineColorEquiv G H Ctxt.lineEquivalent index.1.1 ∧
                  y ∈ edge.1) := by
          ext edge
          simp only [mem_fiberIncidentEdges, mem_edgeFiber_iff,
            BasisAlgebraBridge.fiberColorEquiv_val, Finset.mem_filter,
            Finset.mem_univ, true_and]
        rw [hselected, Finset.sum_filter]
        simp only [mem_edgeFiber_iff,
          BasisAlgebraBridge.fiberColorEquiv_val]
  rw [hrestrict]
  symm
  apply Finset.sum_congr rfl
  intro edge hedge
  have hdata := mem_fiberIncidentEdges _ _ _ |>.mp hedge
  change O.rightSignedIncidence y edge = _
  rw [O.rightSignedIncidence_apply hdata.1 hdata.2]
  rfl

/-! ## Fiberwise row sums -/

/-- Sum the normal-atom dart rows whose source edge lies in one left fiber. -/
def leftFiberRowSum
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (u : X) (fiber : FiberColor (LinePartitionG G H)) : Real :=
  ∑ edge ∈ edgeFiber G (LinePartitionG G H) fiber,
    leftDartRowWeight G H Ctxt S T M u edge

/-- The corresponding transported right fiber sum. -/
def rightFiberRowSum
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (y : Y) (fiber : FiberColor (LinePartitionG G H)) : Real :=
  ∑ edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber),
    rightDartRowWeight G H Ctxt S T M y edge

theorem leftFiberRowSum_eq_weightedEndpointSum
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (u : X) (fiber : FiberColor (LinePartitionG G H)) :
    leftFiberRowSum G H Ctxt S T M u fiber =
      weightedEndpointSum
        (fiberIncidentEdges (edgeFiber G (LinePartitionG G H) fiber)
          (fun edge => u ∈ edge.1))
        (fun edge => dartProfile G (LinePartitionG G H) u edge)
        (leftDartRowCoefficient G H Ctxt S T M fiber) := by
  classical
  unfold leftFiberRowSum weightedEndpointSum fiberIncidentEdges
  calc
    (∑ edge ∈ edgeFiber G (LinePartitionG G H) fiber,
        leftDartRowWeight G H Ctxt S T M u edge) =
        ∑ edge ∈ edgeFiber G (LinePartitionG G H) fiber,
          if u ∈ edge.1 then
            leftDartRowWeight G H Ctxt S T M u edge else 0 := by
      apply Finset.sum_congr rfl
      intro edge _
      by_cases hu : u ∈ edge.1
      · simp [hu]
      · have hzero : (leftFrame G H Ctxt).incidence S u edge = 0 := by
          exact (incidenceSystem G H Ctxt).incidenceSupported_leftMatrix S
            u edge hu
        unfold leftDartRowWeight
        rw [hzero]
        simp [hu]
    _ = ∑ edge ∈
          (edgeFiber G (LinePartitionG G H) fiber).filter
            (fun edge => u ∈ edge.1),
          leftDartRowWeight G H Ctxt S T M u edge := by
      simp [Finset.sum_filter]
    _ = ∑ edge ∈
          (edgeFiber G (LinePartitionG G H) fiber).filter
            (fun edge => u ∈ edge.1),
          leftDartRowCoefficient G H Ctxt S T M fiber
            (dartProfile G (LinePartitionG G H) u edge) := by
      apply Finset.sum_congr rfl
      intro edge hedge
      have hdata := Finset.mem_filter.mp hedge
      rw [leftDartRowWeight_eq_coefficient G H Ctxt S T M hdata.2]
      have hfiber :=
        (mem_edgeFiber_iff_diagonalFiberColor G (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
          fiber edge).mp hdata.1
      rw [hfiber]
    _ = ∑ edge ∈
          (edgeFiber G (LinePartitionG G H) fiber).filter
            (fun edge => u ∈ edge.1),
          leftDartRowCoefficient G H Ctxt S T M fiber
            ((fun edge => dartProfile G (LinePartitionG G H) u edge) edge) := by
      apply Finset.sum_congr rfl
      intro edge _
      rfl
    _ = _ := by
      congr 1
      ext edge
      simp

theorem rightFiberRowSum_eq_weightedEndpointSum
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (y : Y) (fiber : FiberColor (LinePartitionG G H)) :
    rightFiberRowSum G H Ctxt S T M y fiber =
      weightedEndpointSum
        (fiberIncidentEdges
          (edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
          (fun edge => y ∈ edge.1))
        (fun edge => normalizedDartProfileH G H Ctxt.lineEquivalent y edge)
        (leftDartRowCoefficient G H Ctxt S T M fiber) := by
  classical
  unfold rightFiberRowSum weightedEndpointSum fiberIncidentEdges
  calc
    (∑ edge ∈ edgeFiber H (LinePartitionH G H)
          ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber),
        rightDartRowWeight G H Ctxt S T M y edge) =
        ∑ edge ∈ edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber),
          if y ∈ edge.1 then
            rightDartRowWeight G H Ctxt S T M y edge else 0 := by
      apply Finset.sum_congr rfl
      intro edge _
      by_cases hy : y ∈ edge.1
      · simp [hy]
      · have hzero : (rightFrame G H Ctxt).incidence S y edge = 0 := by
          exact (incidenceSystem G H Ctxt).incidenceSupported_rightMatrix S
            y edge hy
        unfold rightDartRowWeight
        rw [hzero]
        simp [hy]
    _ = ∑ edge ∈
          (edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
          ).filter (fun edge => y ∈ edge.1),
          rightDartRowWeight G H Ctxt S T M y edge := by
      simp [Finset.sum_filter]
    _ = ∑ edge ∈
          (edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
          ).filter (fun edge => y ∈ edge.1),
          leftDartRowCoefficient G H Ctxt S T M fiber
            (normalizedDartProfileH G H Ctxt.lineEquivalent y edge) := by
      apply Finset.sum_congr rfl
      intro edge hedge
      have hdata := Finset.mem_filter.mp hedge
      rw [rightDartRowWeight_eq_coefficient G H Ctxt S T M hdata.2]
      have hfiber : normalizedEdgeFiberH G H Ctxt edge = fiber := by
        apply (lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv.injective
        simpa [normalizedEdgeFiberH] using
          (mem_edgeFiber_iff_diagonalFiberColor H (LinePartitionH G H)
            (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
            edge).mp hdata.1
      rw [hfiber]
    _ = ∑ edge ∈
          (edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
          ).filter (fun edge => y ∈ edge.1),
          leftDartRowCoefficient G H Ctxt S T M fiber
            ((fun edge =>
              normalizedDartProfileH G H Ctxt.lineEquivalent y edge) edge) := by
      apply Finset.sum_congr rfl
      intro edge _
      rfl
    _ = _ := by
      congr 1
      ext edge
      simp

/-- The exact `Delta/Sigma` formula for one left diagonal edge fiber. -/
theorem leftFiberRowSum_formula
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (u : X) (fiber : FiberColor (LinePartitionG G H)) :
    leftFiberRowSum G H Ctxt S T M u fiber =
      if hdiag :
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag then
        (starProfile G (LinePartitionG G H) u fiber : Real) *
          leftDartRowCoefficient G H Ctxt S T M fiber
            (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1
      else
        (((starProfile G (LinePartitionG G H) u fiber : Real) +
            (leftFiberImbalance G H Ctxt ⟨fiber, hdiag⟩ :
              Matrix X X Real) u u) / 2) *
            leftDartRowCoefficient G H Ctxt S T M fiber
              (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 +
        (((starProfile G (LinePartitionG G H) u fiber : Real) -
            (leftFiberImbalance G H Ctxt ⟨fiber, hdiag⟩ :
              Matrix X X Real) u u) / 2) *
            leftDartRowCoefficient G H Ctxt S T M fiber
              (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2 := by
  classical
  rw [leftFiberRowSum_eq_weightedEndpointSum]
  split_ifs with hdiag
  · have hout :
        (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 =
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2 := by
      rw [← (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out_eq]
        at hdiag
      exact hdiag
    rw [weightedEndpointSum_eq_single_type _ _ _
      (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1]
    · rw [left_unsignedEndpointCount_eq_starProfile G H Ctxt]
    · intro edge hedge
      have hdata := mem_fiberIncidentEdges _ _ _ |>.mp hedge
      rcases left_dartProfile_eq_endpointPair_out G H Ctxt fiber
          hdata.1 hdata.2 with h | h
      · exact h
      · exact h.trans hout.symm
  · let index : (incidenceSystem G H Ctxt).Index := ⟨fiber, hdiag⟩
    have hne := RecoveredProfileIncidenceSystem.endpointPair_out_ne G H index
    rw [fiberIncident_weightedSum_eq_delta_sigma_average _ _ _ _ hne]
    · rw [left_unsignedEndpointCount_eq_starProfile G H Ctxt,
        left_signedEndpointImbalance_eq_fiberImbalance G H Ctxt index]
    · intro edge hedge hu
      exact left_dartProfile_eq_endpointPair_out G H Ctxt fiber hedge hu

/-- The same fiber formula on `H`, with the identical common coefficients. -/
theorem rightFiberRowSum_formula
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (y : Y) (fiber : FiberColor (LinePartitionG G H)) :
    rightFiberRowSum G H Ctxt S T M y fiber =
      if hdiag :
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag then
        (normalizedStarProfileH G H Ctxt.lineEquivalent y fiber : Real) *
          leftDartRowCoefficient G H Ctxt S T M fiber
            (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1
      else
        (((normalizedStarProfileH G H Ctxt.lineEquivalent y fiber : Real) +
            (rightFiberImbalance G H Ctxt ⟨fiber, hdiag⟩ :
              Matrix Y Y Real) y y) / 2) *
            leftDartRowCoefficient G H Ctxt S T M fiber
              (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 +
        (((normalizedStarProfileH G H Ctxt.lineEquivalent y fiber : Real) -
            (rightFiberImbalance G H Ctxt ⟨fiber, hdiag⟩ :
              Matrix Y Y Real) y y) / 2) *
            leftDartRowCoefficient G H Ctxt S T M fiber
              (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2 := by
  classical
  rw [rightFiberRowSum_eq_weightedEndpointSum]
  split_ifs with hdiag
  · have hout :
        (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 =
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2 := by
      rw [← (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out_eq]
        at hdiag
      exact hdiag
    rw [weightedEndpointSum_eq_single_type _ _ _
      (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1]
    · rw [right_unsignedEndpointCount_eq_normalizedStarProfile G H Ctxt]
    · intro edge hedge
      have hdata := mem_fiberIncidentEdges _ _ _ |>.mp hedge
      rcases right_dartProfile_eq_endpointPair_out G H Ctxt fiber
          hdata.1 hdata.2 with h | h
      · exact h
      · exact h.trans hout.symm
  · let index : (incidenceSystem G H Ctxt).Index := ⟨fiber, hdiag⟩
    have hne := RecoveredProfileIncidenceSystem.endpointPair_out_ne G H index
    rw [fiberIncident_weightedSum_eq_delta_sigma_average _ _ _ _ hne]
    · rw [right_unsignedEndpointCount_eq_normalizedStarProfile G H Ctxt,
        right_signedEndpointImbalance_eq_fiberImbalance G H Ctxt index]
    · intro edge hedge hy
      exact right_dartProfile_eq_endpointPair_out G H Ctxt fiber hedge hy

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
