import ILGProof.BackwardTransfer.DartRowScalars
import ILGProof.BackwardTransfer.RecoveredSourceDartProfiles

/-!
# Same-root constancy of normal-atom dart-row weights

This file develops the one-root local calculation needed by the signature
cell proof of diagonal extraction.  A target incidence entry on an adjacent
edge is determined by the stable color of the ordered edge pair.  The full
normal-atom dart-row weight can therefore depend only on the source edge
fiber and source dart profile.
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

private abbrev CanonicalChoice :=
  (incidenceSystem G H Ctxt).Choice

/-- The representative root wedge of an adjacent stable line color. -/
def representativeWedgeG
    (rho : LineColorG G H)
    (hadj : IsAdjacentLineColor G (LinePartitionG G H) rho) :
    RootWedge G :=
  ⟨((LinePartitionG G H).representative rho).1,
    ((LinePartitionG G H).representative rho).2, hadj⟩

/-- The incidence scalar presented by the target dart of an adjacent stable
line color.  Nonadjacent colors receive zero; their source dart-profile
coordinates vanish in the later expansion. -/
def targetIncidenceScalarG
    (choice : CanonicalChoice G H Ctxt) (rho : LineColorG G H) : Real := by
  classical
  exact if hadj : IsAdjacentLineColor G (LinePartitionG G H) rho then
      let w := representativeWedgeG G H rho hadj
      incidenceScalar G H Ctxt choice
        ((LinePartitionG G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
          w.target)
        (dartProfile G (LinePartitionG G H) w.center w.target)
    else 0

/-- On an actual adjacent pair, the target incidence entry is the scalar
attached to that stable ordered-pair color. -/
theorem leftTargetIncidence_eq_targetIncidenceScalarG
    (choice : CanonicalChoice G H Ctxt)
    {u : X} {edge other : G.edgeSet}
    (hu : u ∈ edge.1) (hother : u ∈ other.1)
    (hadj : G.lineGraph.Adj edge other) :
    (leftFrame G H Ctxt).incidence choice u other =
      targetIncidenceScalarG G H Ctxt choice
        ((LinePartitionG G H).color edge other) := by
  let P := LinePartitionG G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let rho := P.color edge other
  have hrho : IsAdjacentLineColor G P rho := by
    unfold IsAdjacentLineColor
    exact (B.adjacencyCompatibleP.iff_of_color_eq
      (P.color_representative rho)).mpr hadj
  let wActual : RootWedge G := ⟨edge, other, hadj⟩
  let wRepresentative : RootWedge G := representativeWedgeG G H rho hrho
  let reverseActual : RootWedge G := ⟨other, edge, hadj.symm⟩
  let reverseRepresentative : RootWedge G :=
    ⟨wRepresentative.target, wRepresentative.source,
      wRepresentative.adjacent.symm⟩
  have hcenterActual : reverseActual.center = u := by
    exact (reverseActual.center_eq_of_mem_source_of_mem_target hother hu).symm
  have hcenterRepresentative :
      reverseRepresentative.center = wRepresentative.center := by
    exact (reverseRepresentative.center_eq_of_mem_source_of_mem_target
      wRepresentative.center_mem_target
      wRepresentative.center_mem_source).symm
  have hreverseColor :
      P.color reverseActual.source reverseActual.target =
        P.color reverseRepresentative.source reverseRepresentative.target := by
    calc
      P.color other edge = P.swappedColor (P.color edge other) :=
        (P.swappedColor_color B.swapCompatibleP edge other).symm
      _ = P.swappedColor rho := rfl
      _ = P.swappedColor
          (P.color wRepresentative.source wRepresentative.target) := by
        rw [show P.color wRepresentative.source wRepresentative.target = rho by
          exact P.color_representative rho]
      _ = P.color wRepresentative.target wRepresentative.source :=
        P.swappedColor_color B.swapCompatibleP _ _
  have hdart :=
    (recoveredSourceDartProfiles G H Ctxt).left_const
      reverseActual reverseRepresentative hreverseColor
  have hdart' :
      dartProfile G P u other =
        dartProfile G P wRepresentative.center wRepresentative.target := by
    simpa only [reverseActual, reverseRepresentative,
      hcenterActual, hcenterRepresentative] using hdart
  have hfiber :
      P.diagonalFiberColor B.equalityCompatibleP other =
        P.diagonalFiberColor B.equalityCompatibleP wRepresentative.target := by
    calc
      P.diagonalFiberColor B.equalityCompatibleP other =
          P.targetFiberColor B.equalityCompatibleP (P.color edge other) :=
        (P.targetFiberColor_color B.equalityCompatibleP edge other).symm
      _ = P.targetFiberColor B.equalityCompatibleP rho := rfl
      _ = P.targetFiberColor B.equalityCompatibleP
          (P.color wRepresentative.source wRepresentative.target) := by
        rw [show P.color wRepresentative.source wRepresentative.target = rho by
          exact P.color_representative rho]
      _ = P.diagonalFiberColor B.equalityCompatibleP
          wRepresentative.target :=
        P.targetFiberColor_color B.equalityCompatibleP _ _
  rw [leftIncidence_eq_incidenceScalar G H Ctxt choice hother]
  unfold targetIncidenceScalarG
  rw [dif_pos hrho]
  change incidenceScalar G H Ctxt choice
      (P.diagonalFiberColor B.equalityCompatibleP other)
        (dartProfile G P u other) =
    incidenceScalar G H Ctxt choice
      (P.diagonalFiberColor B.equalityCompatibleP wRepresentative.target)
        (dartProfile G P wRepresentative.center wRepresentative.target)
  rw [hfiber, hdart']

/-- The source-dart contribution of a normal atom before summing over the
incident source edges. -/
def leftDartRowWeight
    (S T : CanonicalChoice G H Ctxt)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (u : X) (edge : G.edgeSet) : Real :=
  (leftFrame G H Ctxt).incidence S u edge *
    ∑ other : G.edgeSet,
      (M : Matrix G.edgeSet G.edgeSet Real) edge other *
        (leftFrame G H Ctxt).incidence T u other

/-- The finite color-grouped formula for a dart-row weight. -/
def leftDartRowCoefficient
    (S T : CanonicalChoice G H Ctxt)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (fiber : FiberColor (LinePartitionG G H))
    (profile : DartProfile (C := LineColorG G H)) : Real :=
  incidenceScalar G H Ctxt S fiber profile *
    (lineRepresentativeValue (LinePartitionG G H)
        (M : Matrix G.edgeSet G.edgeSet Real) fiber.1 *
        incidenceScalar G H Ctxt T fiber profile +
      ∑ rho : LineColorG G H,
        (profile rho : Real) *
          lineRepresentativeValue (LinePartitionG G H)
            (M : Matrix G.edgeSet G.edgeSet Real) rho *
          targetIncidenceScalarG G H Ctxt T rho)

set_option maxHeartbeats 800000 in
-- The nested finite color partition requires extra elaboration heartbeats.
/-- Exact expansion: every actual source dart evaluates to the coefficient
of its recovered fiber and dart profile. -/
theorem leftDartRowWeight_eq_coefficient
    (S T : CanonicalChoice G H Ctxt)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    {u : X} {edge : G.edgeSet} (hu : u ∈ edge.1) :
    leftDartRowWeight G H Ctxt S T M u edge =
      leftDartRowCoefficient G H Ctxt S T M
        ((LinePartitionG G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP edge)
        (dartProfile G (LinePartitionG G H) u edge) := by
  classical
  let P := LinePartitionG G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let fiber := P.diagonalFiberColor B.equalityCompatibleP edge
  let profile := dartProfile G P u edge
  let summand : G.edgeSet → Real := fun other =>
    (M : Matrix G.edgeSet G.edgeSet Real) edge other *
      (leftFrame G H Ctxt).incidence T u other
  let incidentOthers : Finset G.edgeSet :=
    (Finset.univ.erase edge).filter fun other => u ∈ other.1
  have hS : (leftFrame G H Ctxt).incidence S u edge =
      incidenceScalar G H Ctxt S fiber profile := by
    exact leftIncidence_eq_incidenceScalar G H Ctxt S hu
  have hTself : (leftFrame G H Ctxt).incidence T u edge =
      incidenceScalar G H Ctxt T fiber profile := by
    exact leftIncidence_eq_incidenceScalar G H Ctxt T hu
  have hself : summand edge =
      lineRepresentativeValue P
          (M : Matrix G.edgeSet G.edgeSet Real) fiber.1 *
        incidenceScalar G H Ctxt T fiber profile := by
    unfold summand
    rw [hTself]
    have hvalue := lineRepresentativeValue_color P
      (M : Matrix G.edgeSet G.edgeSet Real) M.property edge edge
    change lineRepresentativeValue P
        (M : Matrix G.edgeSet G.edgeSet Real) fiber.1 =
      (M : Matrix G.edgeSet G.edgeSet Real) edge edge at hvalue
    rw [← hvalue]
  have hzero {other : G.edgeSet} (hother : u ∉ other.1) :
      (leftFrame G H Ctxt).incidence T u other = 0 := by
    exact (incidenceSystem G H Ctxt).incidenceSupported_leftMatrix T
      u other hother
  have herase :
      ∑ other ∈ Finset.univ.erase edge, summand other =
        ∑ other ∈ incidentOthers, summand other := by
    calc
      (∑ other ∈ Finset.univ.erase edge, summand other) =
          ∑ other ∈ Finset.univ.erase edge,
            if u ∈ other.1 then summand other else 0 := by
        apply Finset.sum_congr rfl
        intro other _
        by_cases hother : u ∈ other.1
        · simp [hother]
        · unfold summand
          rw [hzero hother]
          simp [hother]
      _ = ∑ other ∈ incidentOthers, summand other := by
        simp [incidentOthers, Finset.sum_filter]
  have hgroup :
      ∑ other ∈ incidentOthers, summand other =
        ∑ rho : LineColorG G H,
          (profile rho : Real) *
            lineRepresentativeValue P
              (M : Matrix G.edgeSet G.edgeSet Real) rho *
            targetIncidenceScalarG G H Ctxt T rho := by
    rw [← Finset.sum_fiberwise incidentOthers
      (fun other => P.color edge other) summand]
    apply Finset.sum_congr rfl
    intro rho _
    let colorEdges := incidentOthers.filter fun other =>
      P.color edge other = rho
    have hterm : ∀ other ∈ colorEdges,
        summand other =
          lineRepresentativeValue P
              (M : Matrix G.edgeSet G.edgeSet Real) rho *
            targetIncidenceScalarG G H Ctxt T rho := by
      intro other hother
      have hdata := Finset.mem_filter.mp hother
      have hincidentData := Finset.mem_filter.mp hdata.1
      have hne : other ≠ edge := (Finset.mem_erase.mp hincidentData.1).1
      have hotherInc : u ∈ other.1 := hincidentData.2
      have hadj : G.lineGraph.Adj edge other :=
        SimpleGraph.lineGraph_adj_iff_exists.mpr
          ⟨hne.symm, ⟨u, hu, hotherInc⟩⟩
      unfold summand
      rw [leftTargetIncidence_eq_targetIncidenceScalarG
        G H Ctxt T hu hotherInc hadj, hdata.2]
      rw [← lineRepresentativeValue_color P
        (M : Matrix G.edgeSet G.edgeSet Real) M.property edge other,
        hdata.2]
    have hcard : colorEdges.card = profile rho := by
      apply congrArg Finset.card
      ext other
      simp only [colorEdges, incidentOthers,
        Finset.mem_filter, Finset.mem_erase, Finset.mem_univ, true_and]
      aesop
    calc
      (∑ other ∈ incidentOthers with P.color edge other = rho,
          summand other) =
          ∑ _other ∈ colorEdges,
            lineRepresentativeValue P
                (M : Matrix G.edgeSet G.edgeSet Real) rho *
              targetIncidenceScalarG G H Ctxt T rho := by
        apply Finset.sum_congr
        · rfl
        · intro other hother
          exact hterm other hother
      _ = (colorEdges.card : Real) *
          (lineRepresentativeValue P
              (M : Matrix G.edgeSet G.edgeSet Real) rho *
            targetIncidenceScalarG G H Ctxt T rho) := by simp
      _ = (profile rho : Real) *
          lineRepresentativeValue P
            (M : Matrix G.edgeSet G.edgeSet Real) rho *
          targetIncidenceScalarG G H Ctxt T rho := by
        rw [hcard]
        ring
  have hsplit :
      ∑ other : G.edgeSet, summand other =
        summand edge +
          ∑ other ∈ Finset.univ.erase edge, summand other := by
    exact (Finset.add_sum_erase Finset.univ summand
      (Finset.mem_univ edge)).symm
  unfold leftDartRowWeight leftDartRowCoefficient
  change (leftFrame G H Ctxt).incidence S u edge *
      (∑ other : G.edgeSet, summand other) = _
  rw [hS, hsplit, hself, herase, hgroup]

/-- Consequently, equal source fibers and source dart profiles give equal
normal-atom row contributions. -/
theorem leftDartRowWeight_eq_of_fiber_dart
    (S T : CanonicalChoice G H Ctxt)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    {u v : X} {edge other : G.edgeSet}
    (hu : u ∈ edge.1) (hv : v ∈ other.1)
    (hfiber :
      (LinePartitionG G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP edge =
        (LinePartitionG G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP other)
    (hdart : dartProfile G (LinePartitionG G H) u edge =
      dartProfile G (LinePartitionG G H) v other) :
    leftDartRowWeight G H Ctxt S T M u edge =
      leftDartRowWeight G H Ctxt S T M v other := by
  rw [leftDartRowWeight_eq_coefficient G H Ctxt S T M hu,
    leftDartRowWeight_eq_coefficient G H Ctxt S T M hv,
    hfiber, hdart]

/-! ## Transported right-root row weights -/

/-- On an actual adjacent `H` pair, the target incidence entry is the same
common `G`-labelled target scalar. -/
theorem rightTargetIncidence_eq_targetIncidenceScalarG
    (choice : CanonicalChoice G H Ctxt)
    {y : Y} {edge other : H.edgeSet}
    (hy : y ∈ edge.1) (hother : y ∈ other.1)
    (hadj : H.lineGraph.Adj edge other) :
    (rightFrame G H Ctxt).incidence choice y other =
      targetIncidenceScalarG G H Ctxt choice
        ((lineColorEquiv G H Ctxt.lineEquivalent).symm
          ((LinePartitionH G H).color edge other)) := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  let rho := e.symm (PH.color edge other)
  have hrhoH : IsAdjacentLineColor H PH (e rho) := by
    unfold IsAdjacentLineColor
    rw [e.apply_symm_apply]
    exact (B.adjacencyCompatibleQ.iff_of_color_eq
      (PH.color_representative (PH.color edge other))).mpr hadj
  have hrho : IsAdjacentLineColor G PG rho :=
    (isAdjacentLineColor_transport G H Ctxt.lineEquivalent rho).mpr hrhoH
  let wG : RootWedge G := representativeWedgeG G H rho hrho
  let wH : RootWedge H := ⟨edge, other, hadj⟩
  let reverseG : RootWedge G :=
    ⟨wG.target, wG.source, wG.adjacent.symm⟩
  let reverseH : RootWedge H := ⟨other, edge, hadj.symm⟩
  have hcolor : PH.color wH.source wH.target =
      e (PG.color wG.source wG.target) := by
    change PH.color edge other = e (PG.color
      (PG.representative rho).1 (PG.representative rho).2)
    rw [PG.color_representative, e.apply_symm_apply]
  have hreverseColor :=
    Ctxt.reversePairColor_transport_of_pairColor G H hcolor
  have hcenterG : reverseG.center = wG.center := by
    exact (reverseG.center_eq_of_mem_source_of_mem_target
      wG.center_mem_target wG.center_mem_source).symm
  have hcenterH : reverseH.center = y := by
    exact (reverseH.center_eq_of_mem_source_of_mem_target hother hy).symm
  have hdart :=
    (recoveredSourceDartProfiles G H Ctxt).transport
      reverseG reverseH hreverseColor
  have hdart' :
      dartProfile G PG wG.center wG.target =
        normalizedDartProfileH G H Ctxt.lineEquivalent y other := by
    simpa only [reverseG, reverseH, hcenterG, hcenterH] using hdart
  have hfiber : normalizedEdgeFiberH G H Ctxt other =
      PG.diagonalFiberColor B.equalityCompatibleP wG.target := by
    exact normalizedEdgeFiberH_eq_of_vertexColor_transport G H Ctxt
      (Ctxt.targetVertexColor_transport_of_pairColor G H hcolor)
  rw [rightIncidence_eq_incidenceScalar G H Ctxt choice hother]
  unfold targetIncidenceScalarG
  rw [dif_pos hrho]
  change incidenceScalar G H Ctxt choice
      (normalizedEdgeFiberH G H Ctxt other)
        (normalizedDartProfileH G H Ctxt.lineEquivalent y other) =
    incidenceScalar G H Ctxt choice
      (PG.diagonalFiberColor B.equalityCompatibleP wG.target)
        (dartProfile G PG wG.center wG.target)
  rw [hfiber, hdart']

/-- The transported right-root dart-row contribution. -/
def rightDartRowWeight
    (S T : CanonicalChoice G H Ctxt)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (y : Y) (edge : H.edgeSet) : Real :=
  (rightFrame G H Ctxt).incidence S y edge *
    ∑ other : H.edgeSet,
      (lineEquiv G H Ctxt M : Matrix H.edgeSet H.edgeSet Real) edge other *
        (rightFrame G H Ctxt).incidence T y other

set_option maxHeartbeats 800000 in
-- The transported finite color partition has the same elaboration cost.
/-- The right dart row has the same common coefficient as its `G`-labelled
fiber and normalized dart profile. -/
theorem rightDartRowWeight_eq_coefficient
    (S T : CanonicalChoice G H Ctxt)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    {y : Y} {edge : H.edgeSet} (hy : y ∈ edge.1) :
    rightDartRowWeight G H Ctxt S T M y edge =
      leftDartRowCoefficient G H Ctxt S T M
        (normalizedEdgeFiberH G H Ctxt edge)
        (normalizedDartProfileH G H Ctxt.lineEquivalent y edge) := by
  classical
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  let fiber := normalizedEdgeFiberH G H Ctxt edge
  let profile := normalizedDartProfileH G H Ctxt.lineEquivalent y edge
  let transportedM := lineEquiv G H Ctxt M
  let summand : H.edgeSet → Real := fun other =>
    (transportedM : Matrix H.edgeSet H.edgeSet Real) edge other *
      (rightFrame G H Ctxt).incidence T y other
  let incidentOthers : Finset H.edgeSet :=
    (Finset.univ.erase edge).filter fun other => y ∈ other.1
  have hS : (rightFrame G H Ctxt).incidence S y edge =
      incidenceScalar G H Ctxt S fiber profile := by
    exact rightIncidence_eq_incidenceScalar G H Ctxt S hy
  have hTself : (rightFrame G H Ctxt).incidence T y edge =
      incidenceScalar G H Ctxt T fiber profile := by
    exact rightIncidence_eq_incidenceScalar G H Ctxt T hy
  have hselfColor : PH.color edge edge = e fiber.1 := by
    change PH.vertexColor edge = e fiber.1
    have hfiber : B.fiberColorEquiv fiber =
        PH.diagonalFiberColor B.equalityCompatibleQ edge := by
      dsimp [fiber, normalizedEdgeFiberH]
      rw [Equiv.apply_symm_apply]
    calc
      PH.vertexColor edge =
          (PH.diagonalFiberColor B.equalityCompatibleQ edge).1 := rfl
      _ = (B.fiberColorEquiv fiber).1 := congrArg Subtype.val hfiber.symm
      _ = e fiber.1 := B.fiberColorEquiv_val fiber
  have hself : summand edge =
      lineRepresentativeValue PG
          (M : Matrix G.edgeSet G.edgeSet Real) fiber.1 *
        incidenceScalar G H Ctxt T fiber profile := by
    unfold summand
    rw [hTself]
    calc
      (transportedM : Matrix H.edgeSet H.edgeSet Real) edge edge *
          incidenceScalar G H Ctxt T fiber profile =
          lineRepresentativeValue PH
              (transportedM : Matrix H.edgeSet H.edgeSet Real)
              (PH.color edge edge) *
            incidenceScalar G H Ctxt T fiber profile := by
        rw [lineRepresentativeValue_color PH
          (transportedM : Matrix H.edgeSet H.edgeSet Real)
          transportedM.property edge edge]
      _ = lineRepresentativeValue PH
              (transportedM : Matrix H.edgeSet H.edgeSet Real) (e fiber.1) *
            incidenceScalar G H Ctxt T fiber profile := by rw [hselfColor]
      _ = lineRepresentativeValue PG
              (M : Matrix G.edgeSet G.edgeSet Real) fiber.1 *
            incidenceScalar G H Ctxt T fiber profile := by
        rw [lineRepresentativeValue_lineEquiv G H Ctxt M fiber.1]
  have hzero {other : H.edgeSet} (hother : y ∉ other.1) :
      (rightFrame G H Ctxt).incidence T y other = 0 := by
    exact (incidenceSystem G H Ctxt).incidenceSupported_rightMatrix T
      y other hother
  have herase :
      ∑ other ∈ Finset.univ.erase edge, summand other =
        ∑ other ∈ incidentOthers, summand other := by
    calc
      (∑ other ∈ Finset.univ.erase edge, summand other) =
          ∑ other ∈ Finset.univ.erase edge,
            if y ∈ other.1 then summand other else 0 := by
        apply Finset.sum_congr rfl
        intro other _
        by_cases hother : y ∈ other.1
        · simp [hother]
        · unfold summand
          rw [hzero hother]
          simp [hother]
      _ = ∑ other ∈ incidentOthers, summand other := by
        simp [incidentOthers, Finset.sum_filter]
  have hgroup :
      ∑ other ∈ incidentOthers, summand other =
        ∑ rho : LineColorG G H,
          (profile rho : Real) *
            lineRepresentativeValue PG
              (M : Matrix G.edgeSet G.edgeSet Real) rho *
            targetIncidenceScalarG G H Ctxt T rho := by
    rw [← Finset.sum_fiberwise incidentOthers
      (fun other => e.symm (PH.color edge other)) summand]
    apply Finset.sum_congr rfl
    intro rho _
    let colorEdges := incidentOthers.filter fun other =>
      e.symm (PH.color edge other) = rho
    have hterm : ∀ other ∈ colorEdges,
        summand other =
          lineRepresentativeValue PG
              (M : Matrix G.edgeSet G.edgeSet Real) rho *
            targetIncidenceScalarG G H Ctxt T rho := by
      intro other hother
      have hdata := Finset.mem_filter.mp hother
      have hincidentData := Finset.mem_filter.mp hdata.1
      have hne : other ≠ edge := (Finset.mem_erase.mp hincidentData.1).1
      have hotherInc : y ∈ other.1 := hincidentData.2
      have hadj : H.lineGraph.Adj edge other :=
        SimpleGraph.lineGraph_adj_iff_exists.mpr
          ⟨hne.symm, ⟨y, hy, hotherInc⟩⟩
      have hcolor : PH.color edge other = e rho := by
        rw [← hdata.2, e.apply_symm_apply]
      unfold summand
      rw [rightTargetIncidence_eq_targetIncidenceScalarG
        G H Ctxt T hy hotherInc hadj, hdata.2]
      calc
        (transportedM : Matrix H.edgeSet H.edgeSet Real) edge other *
            targetIncidenceScalarG G H Ctxt T rho =
            lineRepresentativeValue PH
                (transportedM : Matrix H.edgeSet H.edgeSet Real)
                (PH.color edge other) *
              targetIncidenceScalarG G H Ctxt T rho := by
          rw [lineRepresentativeValue_color PH
            (transportedM : Matrix H.edgeSet H.edgeSet Real)
            transportedM.property edge other]
        _ = lineRepresentativeValue PH
                (transportedM : Matrix H.edgeSet H.edgeSet Real) (e rho) *
              targetIncidenceScalarG G H Ctxt T rho := by rw [hcolor]
        _ = lineRepresentativeValue PG
                (M : Matrix G.edgeSet G.edgeSet Real) rho *
              targetIncidenceScalarG G H Ctxt T rho := by
          rw [lineRepresentativeValue_lineEquiv G H Ctxt M rho]
    have hcard : colorEdges.card = profile rho := by
      apply congrArg Finset.card
      ext other
      simp only [colorEdges, incidentOthers, Finset.mem_filter, Finset.mem_erase,
        Finset.mem_univ, true_and]
      constructor
      · rintro ⟨⟨⟨hne, _⟩, hyOther⟩, hcolor⟩
        exact ⟨hne, hyOther, by
          calc
            PH.color edge other = e (e.symm (PH.color edge other)) :=
              (e.apply_symm_apply (PH.color edge other)).symm
            _ = e rho := congrArg e hcolor⟩
      · rintro ⟨hne, hyOther, hcolor⟩
        exact ⟨⟨⟨hne, trivial⟩, hyOther⟩, by
          calc
            e.symm (PH.color edge other) = e.symm (e rho) :=
              congrArg e.symm hcolor
            _ = rho := e.symm_apply_apply rho⟩
    calc
      (∑ other ∈ incidentOthers with
          e.symm (PH.color edge other) = rho, summand other) =
          ∑ _other ∈ colorEdges,
            lineRepresentativeValue PG
                (M : Matrix G.edgeSet G.edgeSet Real) rho *
              targetIncidenceScalarG G H Ctxt T rho := by
        apply Finset.sum_congr
        · rfl
        · intro other hother
          exact hterm other hother
      _ = (colorEdges.card : Real) *
          (lineRepresentativeValue PG
              (M : Matrix G.edgeSet G.edgeSet Real) rho *
            targetIncidenceScalarG G H Ctxt T rho) := by simp
      _ = (profile rho : Real) *
          lineRepresentativeValue PG
            (M : Matrix G.edgeSet G.edgeSet Real) rho *
          targetIncidenceScalarG G H Ctxt T rho := by
        rw [hcard]
        ring
  have hsplit :
      ∑ other : H.edgeSet, summand other =
        summand edge +
          ∑ other ∈ Finset.univ.erase edge, summand other := by
    exact (Finset.add_sum_erase Finset.univ summand
      (Finset.mem_univ edge)).symm
  unfold rightDartRowWeight leftDartRowCoefficient
  change (rightFrame G H Ctxt).incidence S y edge *
      (∑ other : H.edgeSet, summand other) = _
  rw [hS, hsplit, hself, herase, hgroup]

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
