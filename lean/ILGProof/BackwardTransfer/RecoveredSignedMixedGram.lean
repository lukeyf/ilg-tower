import ILGProof.BackwardTransfer.ConcreteProfileOrientedRootFrames
import ILGProof.BackwardTransfer.DartDeterminesStarTransport
import ILGProof.BackwardTransfer.RecoveredCentralStarProfiles
import ILGProof.BackwardTransfer.RecoveredSourceDartProfiles
import ILGProof.BackwardTransfer.SignedIncidenceTransport

/-!
# Discharging the signed mixed-Gram bridge

The recovered endpoint and source dart profiles synchronize every incidence
entry.  Equation (A.1) aligns the associated endpoint star profiles.  These
facts discharge both local clauses of `SignedMixedGramLocalBridgeData` for
arbitrary incidence choices.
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

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- Weighted diagonal endpoint sum for an explicitly displayed root edge. -/
theorem sum_commonEndpointsIn_same_mk
    {Z : Type*} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (vertices : Finset Z) (weight : Z → Real)
    {a b : Z} (hab : K.Adj a b) :
    (∑ z ∈ commonEndpointsIn K vertices
        (⟨s(a, b), hab⟩ : K.edgeSet) (⟨s(a, b), hab⟩ : K.edgeSet),
      weight z) =
      (if a ∈ vertices then weight a else 0) +
        (if b ∈ vertices then weight b else 0) := by
  rw [commonEndpointsIn_same]
  have htoFinset : s(a, b).toFinset = {a, b} := by
    ext z
    simp
  rw [htoFinset]
  by_cases ha : a ∈ vertices <;> by_cases hb : b ∈ vertices <;>
    simp [ha, hb, hab.ne]

/-- Diagonal mixed-Gram transport once the two endpoint darts have been
aligned in order. -/
theorem profileMixedGram_diagonal_transport_of_dart_alignment
    (Ctxt : ResidualContext G H)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H)) (S T : Sys.Choice)
    {u w : X} {y z : Y} (huw : G.Adj u w) (hyz : H.Adj y z)
    (hcolor : (LinePartitionH G H).color
        (⟨s(y, z), hyz⟩ : H.edgeSet) (⟨s(y, z), hyz⟩ : H.edgeSet) =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color
          (⟨s(u, w), huw⟩ : G.edgeSet) (⟨s(u, w), huw⟩ : G.edgeSet)))
    (hu : dartProfile G (LinePartitionG G H) u
        (⟨s(u, w), huw⟩ : G.edgeSet) =
      normalizedDartProfileH G H Ctxt.lineEquivalent y
        (⟨s(y, z), hyz⟩ : H.edgeSet))
    (hw : dartProfile G (LinePartitionG G H) w
        (⟨s(u, w), huw⟩ : G.edgeSet) =
      normalizedDartProfileH G H Ctxt.lineEquivalent z
        (⟨s(y, z), hyz⟩ : H.edgeSet)) :
    Sys.profileMixedGramH profile S T
        (⟨s(y, z), hyz⟩ : H.edgeSet) (⟨s(y, z), hyz⟩ : H.edgeSet) =
      Sys.profileMixedGramG profile S T
        (⟨s(u, w), huw⟩ : G.edgeSet)
          (⟨s(u, w), huw⟩ : G.edgeSet) := by
  let edgeG : G.edgeSet := ⟨s(u, w), huw⟩
  let edgeH : H.edgeSet := ⟨s(y, z), hyz⟩
  have hstarU := starProfile_transport_of_dartProfile_transport G H Ctxt
    (edge := edgeG) (edge' := edgeH) (u := u) (y := y)
    (Sym2.mem_mk_left u w) (Sym2.mem_mk_left y z) hcolor.symm hu
  have hstarW := starProfile_transport_of_dartProfile_transport G H Ctxt
    (edge := edgeG) (edge' := edgeH) (u := w) (y := z)
    (Sym2.mem_mk_right u w) (Sym2.mem_mk_right y z) hcolor.symm hw
  have hSU := Sys.matrixEntry_transport S
    (Sym2.mem_mk_left u w) (Sym2.mem_mk_left y z) hcolor.symm hu
  have hTU := Sys.matrixEntry_transport T
    (Sym2.mem_mk_left u w) (Sym2.mem_mk_left y z) hcolor.symm hu
  have hSW := Sys.matrixEntry_transport S
    (Sym2.mem_mk_right u w) (Sym2.mem_mk_right y z) hcolor.symm hw
  have hTW := Sys.matrixEntry_transport T
    (Sym2.mem_mk_right u w) (Sym2.mem_mk_right y z) hcolor.symm hw
  rw [Sys.profileMixedGramG_apply, Sys.profileMixedGramH_apply,
    sum_commonEndpointsIn_same_mk G
      (starProfileClass G (LinePartitionG G H) profile)
      (fun a => Sys.leftMatrix S a edgeG * Sys.leftMatrix T a edgeG) huw,
    sum_commonEndpointsIn_same_mk H
      (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
      (fun a => Sys.rightMatrix S a edgeH * Sys.rightMatrix T a edgeH) hyz]
  simp only [mem_starProfileClass_iff,
    mem_normalizedStarProfileClassH_iff]
  rw [hstarU, hstarW, hSU, hTU, hSW, hTW]

/-- The diagonal mixed-Gram clause for arbitrary synchronized incidence
choices. -/
theorem recoveredSignedMixedGram_diagonal
    (Ctxt : ResidualContext G H)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H)) (S T : Sys.Choice)
    {edge : G.edgeSet} {edge' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' edge' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge edge)) :
    Sys.profileMixedGramH profile S T edge' edge' =
      Sys.profileMixedGramG profile S T edge edge := by
  obtain ⟨u, w, hedge⟩ : ∃ u w : X, edge.1 = s(u, w) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  obtain ⟨y, z, hedge'⟩ : ∃ y z : Y, edge'.1 = s(y, z) := by
    rw [← Sym2.exists]
    exact ⟨edge'.1, rfl⟩
  have huw : G.Adj u w := by
    rw [← G.mem_edgeSet, ← hedge]
    exact edge.2
  have hyz : H.Adj y z := by
    rw [← H.mem_edgeSet, ← hedge']
    exact edge'.2
  have hedgeEq : edge = (⟨s(u, w), huw⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact hedge
  have hedgeEq' : edge' = (⟨s(y, z), hyz⟩ : H.edgeSet) := by
    apply Subtype.ext
    exact hedge'
  subst edge
  subst edge'
  have hpair := Ctxt.endpointDartProfileBridgeData G H |>.transport hcolor.symm
  change
    s(dartProfile G (LinePartitionG G H) u (⟨s(u, w), huw⟩ : G.edgeSet),
        dartProfile G (LinePartitionG G H) w (⟨s(u, w), huw⟩ : G.edgeSet)) =
      s(normalizedDartProfileH G H Ctxt.lineEquivalent y
          (⟨s(y, z), hyz⟩ : H.edgeSet),
        normalizedDartProfileH G H Ctxt.lineEquivalent z
          (⟨s(y, z), hyz⟩ : H.edgeSet)) at hpair
  rcases Sym2.eq_iff.mp hpair with halign | halign
  · exact profileMixedGram_diagonal_transport_of_dart_alignment
      G H Ctxt Sys profile S T huw hyz hcolor halign.1 halign.2
  · have hedgeSwap : (⟨s(y, z), hyz⟩ : H.edgeSet) =
        (⟨s(z, y), hyz.symm⟩ : H.edgeSet) := by
      apply Subtype.ext
      exact Sym2.eq_swap
    rw [hedgeSwap] at hcolor halign ⊢
    exact profileMixedGram_diagonal_transport_of_dart_alignment
      G H Ctxt Sys profile S T huw hyz.symm hcolor halign.1 halign.2

/-- Transporting an ordered pair color also transports the color of the
reversed ordered pair. -/
theorem ResidualContext.reversePairColor_transport_of_pairColor
    (Ctxt : ResidualContext G H)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    (LinePartitionH G H).color other' edge' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color other edge) := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  calc
    PH.color other' edge' = PH.swappedColor (PH.color edge' other') :=
      (PH.swappedColor_color B.swapCompatibleQ edge' other').symm
    _ = PH.swappedColor (e (PG.color edge other)) := congrArg _ hcolor
    _ = e (PG.swappedColor (PG.color edge other)) :=
      (B.swappedColor_eq (PG.color edge other)).symm
    _ = e (PG.color other edge) :=
      congrArg e (PG.swappedColor_color B.swapCompatibleP edge other)

/-- The adjacent mixed-Gram clause for arbitrary synchronized incidence
choices. -/
theorem recoveredSignedMixedGram_adjacent
    (Ctxt : ResidualContext G H)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H)) (S T : Sys.Choice)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hadj : G.lineGraph.Adj edge other)
    (hadj' : H.lineGraph.Adj edge' other')
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    Sys.profileMixedGramH profile S T edge' other' =
      Sys.profileMixedGramG profile S T edge other := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let wG : RootWedge G := ⟨edge, other, hadj⟩
  let wH : RootWedge H := ⟨edge', other', hadj'⟩
  let reverseG : RootWedge G := ⟨other, edge, hadj.symm⟩
  let reverseH : RootWedge H := ⟨other', edge', hadj'.symm⟩
  have hreverseColor := Ctxt.reversePairColor_transport_of_pairColor
    G H hcolor
  have hreverseGCenter : reverseG.center = wG.center := by
    exact wG.common_endpoint_unique reverseG.center_mem_target
      reverseG.center_mem_source wG.center_mem_source wG.center_mem_target
  have hreverseHCenter : reverseH.center = wH.center := by
    exact wH.common_endpoint_unique reverseH.center_mem_target
      reverseH.center_mem_source wH.center_mem_source wH.center_mem_target
  have hsourceDart :=
    (recoveredSourceDartProfiles G H Ctxt).transport wG wH hcolor
  have htargetDart :=
    (recoveredSourceDartProfiles G H Ctxt).transport
      reverseG reverseH hreverseColor
  change dartProfile G PG reverseG.center other =
    normalizedDartProfileH G H Ctxt.lineEquivalent reverseH.center other'
      at htargetDart
  rw [hreverseGCenter, hreverseHCenter] at htargetDart
  have hsourceEntry := Sys.matrixEntry_transport S wG.center_mem_source
    wH.center_mem_source
    (Ctxt.sourceVertexColor_transport_of_pairColor G H hcolor) hsourceDart
  have htargetEntry := Sys.matrixEntry_transport T wG.center_mem_target
    wH.center_mem_target
    (Ctxt.targetVertexColor_transport_of_pairColor G H hcolor) htargetDart
  have hcenterProfile :=
    (recoveredCentralStarProfiles G H Ctxt).transport wG wH hcolor
  rw [Sys.profileMixedGramG_apply, Sys.profileMixedGramH_apply,
    wG.commonEndpointsIn_source_target
      (starProfileClass G PG profile),
    wH.commonEndpointsIn_source_target
      (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)]
  have hmem : wG.center ∈ starProfileClass G PG profile ↔
      wH.center ∈ normalizedStarProfileClassH G H
        Ctxt.lineEquivalent profile := by
    rw [mem_starProfileClass_iff, mem_normalizedStarProfileClassH_iff,
      hcenterProfile]
    rfl
  by_cases hGmem : wG.center ∈ starProfileClass G PG profile
  · have hHmem := hmem.mp hGmem
    simp only [hGmem, hHmem, if_pos, Finset.sum_singleton]
    change Sys.rightMatrix S wH.center wH.source *
        Sys.rightMatrix T wH.center wH.target =
      Sys.leftMatrix S wG.center wG.source *
        Sys.leftMatrix T wG.center wG.target
    rw [hsourceEntry, htargetEntry]
  · have hHmem : wH.center ∉ normalizedStarProfileClassH G H
        Ctxt.lineEquivalent profile := fun h => hGmem (hmem.mpr h)
    simp [hGmem, hHmem]

/-- Full local signed mixed-Gram compatibility. -/
theorem recoveredSignedMixedGramLocalBridgeData
    (Ctxt : ResidualContext G H)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H)) (S T : Sys.Choice) :
    SignedMixedGramLocalBridgeData G H Ctxt Sys profile S T :=
  { diagonal := recoveredSignedMixedGram_diagonal G H Ctxt Sys profile S T
    adjacent := recoveredSignedMixedGram_adjacent G H Ctxt Sys profile S T }

/-- Every local signed mixed Gram needed by the concrete root frames
is now discharged. -/
theorem recoveredCompleteSignedMixedGramBridgeData
    (Ctxt : ResidualContext G H)
    (Sys : ProfileIncidenceSystem G H Ctxt) :
    CompleteSignedMixedGramBridgeData G H Ctxt Sys :=
  ⟨fun profile S T =>
    recoveredSignedMixedGramLocalBridgeData G H Ctxt Sys profile.1 S T⟩

end ILGProof.BackwardTransfer
