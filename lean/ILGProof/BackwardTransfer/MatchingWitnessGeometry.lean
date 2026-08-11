import ILGProof.BackwardTransfer.Incidence
import ILGProof.BackwardTransfer.MatchingWitnessPipeline
import ILGProof.BackwardTransfer.ProfileClassGeometry

/-!
# Exact matching-witness geometry

This file proves the two entry values in (A.8).  The hypotheses are the
local consequences of the mixed closed-wedge comparison that the calculation
actually uses:

* a distinguished `xi`-edge is incident with a vertex whose `xi` coordinate
  is one, hence it is the unique incident `xi`-edge there;
* the opposite endpoints of the cross edges have `xi` coordinate zero;
* in the same-clique case the distinguished vertex has degree `kappa + 1`.

Under those hypotheses, a cross edge has `W_xi`-weight one precisely toward
the line vertices adjacent both to it and to the distinguished `xi`-edge.
Three spokes then have `degree - 3` common line neighbors, while the three
sides of a triangle have none.  This yields exactly `kappa - 2` and `0`.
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

universe u

variable {X C : Type*}
variable [Fintype X] [DecidableEq X] [Fintype C] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-! ## Elementary incidence and line-graph geometry -/

/-- Actual root edges incident with one prescribed root vertex. -/
def rootIncidentEdgeFinset (vertex : X) : Finset G.edgeSet :=
  Finset.univ.filter fun edge : G.edgeSet => vertex ∈ edge.1

@[simp]
theorem mem_rootIncidentEdgeFinset_iff
    (vertex : X) (edge : G.edgeSet) :
    edge ∈ rootIncidentEdgeFinset G vertex ↔ vertex ∈ edge.1 := by
  simp [rootIncidentEdgeFinset]

/-- The root-incidence finset has cardinality equal to the root degree. -/
theorem rootIncidentEdgeFinset_card (vertex : X) :
    (rootIncidentEdgeFinset G vertex).card = G.degree vertex := by
  calc
    (rootIncidentEdgeFinset G vertex).card =
        Fintype.card {edge : G.edgeSet // vertex ∈ (edge.1 : Sym2 X)} := by
      exact (Fintype.card_subtype
        (fun edge : G.edgeSet => vertex ∈ (edge.1 : Sym2 X))).symm
    _ = Fintype.card (G.incidenceSet vertex) :=
      Fintype.card_congr (incidentEdgeEquiv G vertex)
    _ = G.degree vertex := G.card_incidenceSet_eq_degree vertex

/-- A line vertex adjacent to three spokes with pairwise distinct leaves is
exactly a fourth edge at their common center. -/
theorem lineGraph_adjacent_to_three_spokes_iff
    {center a b c : X}
    (hca : G.Adj center a) (hcb : G.Adj center b)
    (hcc : G.Adj center c)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c)
    (middle : G.edgeSet) :
    (G.lineGraph.Adj ⟨s(center, a), hca⟩ middle ∧
        G.lineGraph.Adj ⟨s(center, b), hcb⟩ middle ∧
        G.lineGraph.Adj ⟨s(center, c), hcc⟩ middle) ↔
      center ∈ middle.1 ∧
        middle ≠ ⟨s(center, a), hca⟩ ∧
        middle ≠ ⟨s(center, b), hcb⟩ ∧
        middle ≠ ⟨s(center, c), hcc⟩ := by
  constructor
  · rintro ⟨hma, hmb, hmc⟩
    obtain ⟨hneA, sharedA, hsharedSpokeA, hsharedMiddleA⟩ :=
      SimpleGraph.lineGraph_adj_iff_exists.mp hma
    obtain ⟨hneB, sharedB, hsharedSpokeB, hsharedMiddleB⟩ :=
      SimpleGraph.lineGraph_adj_iff_exists.mp hmb
    obtain ⟨hneC, sharedC, hsharedSpokeC, hsharedMiddleC⟩ :=
      SimpleGraph.lineGraph_adj_iff_exists.mp hmc
    have hcenter : center ∈ middle.1 := by
      by_contra hnotCenter
      have ha : a ∈ middle.1 := by
        have hs : sharedA = center ∨ sharedA = a := by
          simpa only [Sym2.mem_iff] using hsharedSpokeA
        rcases hs with rfl | rfl
        · exact (hnotCenter hsharedMiddleA).elim
        · exact hsharedMiddleA
      have hb : b ∈ middle.1 := by
        have hs : sharedB = center ∨ sharedB = b := by
          simpa only [Sym2.mem_iff] using hsharedSpokeB
        rcases hs with rfl | rfl
        · exact (hnotCenter hsharedMiddleB).elim
        · exact hsharedMiddleB
      have hc : c ∈ middle.1 := by
        have hs : sharedC = center ∨ sharedC = c := by
          simpa only [Sym2.mem_iff] using hsharedSpokeC
        rcases hs with rfl | rfl
        · exact (hnotCenter hsharedMiddleC).elim
        · exact hsharedMiddleC
      have hmiddle : middle.1 = s(a, b) :=
        (Sym2.mem_and_mem_iff hab).mp ⟨ha, hb⟩
      have hc' : c = a ∨ c = b := by
        rw [hmiddle] at hc
        simpa only [Sym2.mem_iff] using hc
      rcases hc' with hca' | hcb'
      · exact hac hca'.symm
      · exact hbc hcb'.symm
    refine ⟨hcenter, ?_, ?_, ?_⟩
    · exact fun h => hneA h.symm
    · exact fun h => hneB h.symm
    · exact fun h => hneC h.symm
  · rintro ⟨hcenter, hneA, hneB, hneC⟩
    refine ⟨?_, ?_, ?_⟩
    · exact SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hneA.symm, ⟨center, by simp, hcenter⟩⟩
    · exact SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hneB.symm, ⟨center, by simp, hcenter⟩⟩
    · exact SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hneC.symm, ⟨center, by simp, hcenter⟩⟩

/-- No line vertex is adjacent to all three sides of a root triangle. -/
theorem not_lineGraph_adjacent_to_triangle
    {a b c : X}
    (hab : G.Adj a b) (hac : G.Adj a c) (hbc : G.Adj b c)
    (middle : G.edgeSet) :
    ¬(G.lineGraph.Adj ⟨s(a, b), hab⟩ middle ∧
        G.lineGraph.Adj ⟨s(a, c), hac⟩ middle ∧
        G.lineGraph.Adj ⟨s(b, c), hbc⟩ middle) := by
  rintro ⟨hmAB, hmAC, hmBC⟩
  obtain ⟨hneAB, sharedAB, hsharedAB, hmiddleAB⟩ :=
    SimpleGraph.lineGraph_adj_iff_exists.mp hmAB
  obtain ⟨hneAC, sharedAC, hsharedAC, hmiddleAC⟩ :=
    SimpleGraph.lineGraph_adj_iff_exists.mp hmAC
  obtain ⟨hneBC, sharedBC, hsharedBC, hmiddleBC⟩ :=
    SimpleGraph.lineGraph_adj_iff_exists.mp hmBC
  have hmAB' : a ∈ middle.1 ∨ b ∈ middle.1 := by
    have hs : sharedAB = a ∨ sharedAB = b := by
      simpa only [Sym2.mem_iff] using hsharedAB
    rcases hs with rfl | rfl
    · exact Or.inl hmiddleAB
    · exact Or.inr hmiddleAB
  have hmAC' : a ∈ middle.1 ∨ c ∈ middle.1 := by
    have hs : sharedAC = a ∨ sharedAC = c := by
      simpa only [Sym2.mem_iff] using hsharedAC
    rcases hs with rfl | rfl
    · exact Or.inl hmiddleAC
    · exact Or.inr hmiddleAC
  have hmBC' : b ∈ middle.1 ∨ c ∈ middle.1 := by
    have hs : sharedBC = b ∨ sharedBC = c := by
      simpa only [Sym2.mem_iff] using hsharedBC
    rcases hs with rfl | rfl
    · exact Or.inl hmiddleBC
    · exact Or.inr hmiddleBC
  have habNe : a ≠ b := hab.ne
  have hacNe : a ≠ c := hac.ne
  have hbcNe : b ≠ c := hbc.ne
  rcases hmAB' with hma | hmb <;>
    rcases hmAC' with hma' | hmc <;>
    rcases hmBC' with hmb' | hmc'
  · apply hneAB
    apply Subtype.ext
    exact ((Sym2.mem_and_mem_iff habNe).mp ⟨hma, hmb'⟩).symm
  · apply hneAC
    apply Subtype.ext
    exact ((Sym2.mem_and_mem_iff hacNe).mp ⟨hma', hmc'⟩).symm
  · apply hneAB
    apply Subtype.ext
    exact ((Sym2.mem_and_mem_iff habNe).mp ⟨hma, hmb'⟩).symm
  · apply hneAC
    apply Subtype.ext
    exact ((Sym2.mem_and_mem_iff hacNe).mp ⟨hma, hmc⟩).symm
  · apply hneAB
    apply Subtype.ext
    exact ((Sym2.mem_and_mem_iff habNe).mp ⟨hma', hmb⟩).symm
  · apply hneBC
    apply Subtype.ext
    exact ((Sym2.mem_and_mem_iff hbcNe).mp ⟨hmb, hmc'⟩).symm
  · apply hneBC
    apply Subtype.ext
    exact ((Sym2.mem_and_mem_iff hbcNe).mp ⟨hmb', hmc⟩).symm
  · apply hneBC
    apply Subtype.ext
    exact ((Sym2.mem_and_mem_iff hbcNe).mp ⟨hmb, hmc⟩).symm

/-! ## The exact local `W_xi` relation -/

/-- Fiberwise common-neighbor counts are symmetric in their two line
vertices. -/
theorem pairFiberCommonNeighborCount_comm
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    (edge other : G.edgeSet) :
    pairFiberCommonNeighborCount G P hEq xi edge other =
      pairFiberCommonNeighborCount G P hEq xi other edge := by
  classical
  unfold pairFiberCommonNeighborCount
  apply congrArg Finset.card
  ext middle
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨he, ho, hxi⟩
    exact ⟨(G.lineGraph.adj_comm _ _).mp ho,
      (G.lineGraph.adj_comm _ _).mp he, hxi⟩
  · rintro ⟨ho, he, hxi⟩
    exact ⟨(G.lineGraph.adj_comm _ _).mp he,
      (G.lineGraph.adj_comm _ _).mp ho, hxi⟩

/-- The adjacency-restricted fiber-witness weight is symmetric. -/
theorem pairFiberWitnessWeight_comm
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    (edge other : G.edgeSet) :
    pairFiberWitnessWeight G P hEq xi edge other =
      pairFiberWitnessWeight G P hEq xi other edge := by
  unfold pairFiberWitnessWeight
  rw [pairFiberCommonNeighborCount_comm G P hEq xi edge other]
  by_cases hadj : G.lineGraph.Adj edge other
  · have hadj' : G.lineGraph.Adj other edge :=
      (G.lineGraph.adj_comm edge other).mp hadj
    simp [hadj, hadj']
  · have hadj' : ¬G.lineGraph.Adj other edge := by
      intro h
      exact hadj ((G.lineGraph.adj_comm other edge).mp h)
    simp [hadj, hadj']

/-- For a cross edge from a `xi`-coordinate-one endpoint to a
`xi`-coordinate-zero endpoint, the distinguished matching edge is the only
possible common `xi`-neighbor. -/
theorem pairFiberCommonNeighborCount_crossEdge
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    {z zbar y : X}
    (hzy : G.Adj z y) (hzzbar : G.Adj z zbar)
    (hone : starProfile G P z xi = 1)
    (hzero : starProfile G P y xi = 0)
    (hxi : (⟨s(z, zbar), hzzbar⟩ : G.edgeSet) ∈ edgeFiber G P xi)
    (middle : G.edgeSet) :
    pairFiberCommonNeighborCount G P hEq xi
        ⟨s(z, y), hzy⟩ middle =
      if G.lineGraph.Adj ⟨s(z, zbar), hzzbar⟩ middle then 1 else 0 := by
  classical
  let edge : G.edgeSet := ⟨s(z, y), hzy⟩
  let matching : G.edgeSet := ⟨s(z, zbar), hzzbar⟩
  obtain ⟨chosen, hchosen, hchosenUnique⟩ :=
    existsUnique_incident_edgeFiber_of_starProfile_coordinate_eq_one
      G P hone
  have hmatchingInc : matching ∈ edgeFiber G P xi ∧ z ∈ matching.1 := by
    exact ⟨hxi, by simp [matching]⟩
  have hmatchingChosen : matching = chosen :=
    hchosenUnique matching hmatchingInc
  have hyNotMatching : y ∉ matching.1 := by
    intro hy
    exact (not_mem_edgeFiber_of_starProfile_coordinate_eq_zero
      G P hzero hy) hxi
  have hedgeNeMatching : edge ≠ matching := by
    intro h
    apply hyNotMatching
    rw [← h]
    simp [edge]
  have hedgeMatching : G.lineGraph.Adj edge matching :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hedgeNeMatching, ⟨z, by simp [edge], by simp [matching]⟩⟩
  unfold pairFiberCommonNeighborCount
  by_cases hmatchingMiddle : G.lineGraph.Adj matching middle
  · have hfilter :
        (Finset.univ.filter fun candidate : G.edgeSet =>
          G.lineGraph.Adj edge candidate ∧
            G.lineGraph.Adj candidate middle ∧
            P.diagonalFiberColor hEq candidate = xi) = {matching} := by
      ext candidate
      simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_singleton]
      constructor
      · rintro ⟨hedgeCandidate, hcandidateMiddle, hcandidateColor⟩
        have hcandidateFiber : candidate ∈ edgeFiber G P xi :=
          (mem_edgeFiber_iff_diagonalFiberColor G P hEq xi candidate).mpr
            hcandidateColor
        obtain ⟨_, shared, hsharedEdge, hsharedCandidate⟩ :=
          SimpleGraph.lineGraph_adj_iff_exists.mp hedgeCandidate
        have hshared : shared = z ∨ shared = y := by
          simpa only [edge, Sym2.mem_iff] using hsharedEdge
        rcases hshared with rfl | rfl
        · have hcandidateChosen : candidate = chosen :=
            hchosenUnique candidate ⟨hcandidateFiber, hsharedCandidate⟩
          exact hcandidateChosen.trans hmatchingChosen.symm
        · exact (not_mem_edgeFiber_of_starProfile_coordinate_eq_zero
            G P hzero hsharedCandidate hcandidateFiber).elim
      · rintro rfl
        exact ⟨hedgeMatching, hmatchingMiddle, by
          exact (mem_edgeFiber_iff_diagonalFiberColor
            G P hEq xi matching).mp hxi⟩
    rw [hfilter]
    have hmatchingMiddle' :
        G.lineGraph.Adj ⟨s(z, zbar), hzzbar⟩ middle := by
      simpa only [matching] using hmatchingMiddle
    simp [hmatchingMiddle']
  · have hfilter :
        (Finset.univ.filter fun candidate : G.edgeSet =>
          G.lineGraph.Adj edge candidate ∧
            G.lineGraph.Adj candidate middle ∧
            P.diagonalFiberColor hEq candidate = xi) = ∅ := by
      ext candidate
      constructor
      · intro hcandidate
        have hdata := (Finset.mem_filter.mp hcandidate).2
        have hcandidateFiber : candidate ∈ edgeFiber G P xi :=
          (mem_edgeFiber_iff_diagonalFiberColor G P hEq xi candidate).mpr
            hdata.2.2
        obtain ⟨_, shared, hsharedEdge, hsharedCandidate⟩ :=
          SimpleGraph.lineGraph_adj_iff_exists.mp hdata.1
        have hshared : shared = z ∨ shared = y := by
          simpa only [edge, Sym2.mem_iff] using hsharedEdge
        have hcandidateEq : candidate = matching := by
          rcases hshared with rfl | rfl
          · have hcandidateChosen : candidate = chosen :=
              hchosenUnique candidate ⟨hcandidateFiber, hsharedCandidate⟩
            exact hcandidateChosen.trans hmatchingChosen.symm
          · exact (not_mem_edgeFiber_of_starProfile_coordinate_eq_zero
              G P hzero hsharedCandidate hcandidateFiber).elim
        have : G.lineGraph.Adj matching middle := by
          rw [← hcandidateEq]
          exact hdata.2.1
        exact (hmatchingMiddle this).elim
      · intro hcandidate
        simp at hcandidate
    rw [hfilter]
    have hmatchingMiddle' :
        ¬G.lineGraph.Adj ⟨s(z, zbar), hzzbar⟩ middle := by
      simpa only [matching] using hmatchingMiddle
    simp [hmatchingMiddle']

/-- Exact `W_xi`-entry characterization for one cross edge. -/
theorem pairFiberWitnessWeight_crossEdge
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    {z zbar y : X}
    (hzy : G.Adj z y) (hzzbar : G.Adj z zbar)
    (hone : starProfile G P z xi = 1)
    (hzero : starProfile G P y xi = 0)
    (hxi : (⟨s(z, zbar), hzzbar⟩ : G.edgeSet) ∈ edgeFiber G P xi)
    (middle : G.edgeSet) :
    pairFiberWitnessWeight G P hEq xi ⟨s(z, y), hzy⟩ middle =
      if G.lineGraph.Adj ⟨s(z, y), hzy⟩ middle ∧
          G.lineGraph.Adj ⟨s(z, zbar), hzzbar⟩ middle then 1 else 0 := by
  unfold pairFiberWitnessWeight
  rw [pairFiberCommonNeighborCount_crossEdge
    G P hEq xi hzy hzzbar hone hzero hxi middle]
  by_cases hedgeMiddle : G.lineGraph.Adj ⟨s(z, y), hzy⟩ middle <;>
    by_cases hmatchingMiddle :
      G.lineGraph.Adj ⟨s(z, zbar), hzzbar⟩ middle <;>
    simp [hedgeMiddle, hmatchingMiddle]

/-! ## The two values in (A.8) -/

/-- In the same-clique configuration, the exact two-step witness count is
the center degree minus the three displayed incident edges. -/
theorem pairFiberWitnessTwoStepWeight_sameClique_eq_degree_sub_three
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    {z zbar y w : X}
    (hzy : G.Adj z y) (hzw : G.Adj z w)
    (hzzbar : G.Adj z zbar) (hyw : y ≠ w)
    (hone : starProfile G P z xi = 1)
    (hzeroY : starProfile G P y xi = 0)
    (hzeroW : starProfile G P w xi = 0)
    (hxi : (⟨s(z, zbar), hzzbar⟩ : G.edgeSet) ∈ edgeFiber G P xi) :
    pairFiberWitnessTwoStepWeight G P hEq xi
        ⟨s(z, y), hzy⟩ ⟨s(z, w), hzw⟩ = G.degree z - 3 := by
  classical
  let edgeY : G.edgeSet := ⟨s(z, y), hzy⟩
  let edgeW : G.edgeSet := ⟨s(z, w), hzw⟩
  let matching : G.edgeSet := ⟨s(z, zbar), hzzbar⟩
  have hyNotMatching : y ∉ matching.1 := by
    intro hy
    exact (not_mem_edgeFiber_of_starProfile_coordinate_eq_zero
      G P hzeroY hy) hxi
  have hwNotMatching : w ∉ matching.1 := by
    intro hw
    exact (not_mem_edgeFiber_of_starProfile_coordinate_eq_zero
      G P hzeroW hw) hxi
  have hyzbar : y ≠ zbar := by
    intro h
    apply hyNotMatching
    simp [matching, h]
  have hwzbar : w ≠ zbar := by
    intro h
    apply hwNotMatching
    simp [matching, h]
  have htriple (middle : G.edgeSet) :
      (G.lineGraph.Adj edgeY middle ∧
          G.lineGraph.Adj edgeW middle ∧
          G.lineGraph.Adj matching middle) ↔
        z ∈ middle.1 ∧ middle ≠ edgeY ∧
          middle ≠ edgeW ∧ middle ≠ matching := by
    simpa only [edgeY, edgeW, matching] using
      lineGraph_adjacent_to_three_spokes_iff G
        hzy hzw hzzbar hyw hyzbar hwzbar middle
  let triple : Finset G.edgeSet :=
    Finset.univ.filter fun middle : G.edgeSet =>
      G.lineGraph.Adj edgeY middle ∧
        G.lineGraph.Adj edgeW middle ∧
        G.lineGraph.Adj matching middle
  have htripleErase : triple =
      (((rootIncidentEdgeFinset G z).erase edgeY).erase edgeW).erase
        matching := by
    ext middle
    simp only [triple, Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_erase, mem_rootIncidentEdgeFinset_iff]
    rw [htriple middle]
    aesop
  have hedgeYMem : edgeY ∈ rootIncidentEdgeFinset G z := by
    simp [edgeY]
  have hedgeWMem : edgeW ∈ rootIncidentEdgeFinset G z := by
    simp [edgeW]
  have hmatchingMem : matching ∈ rootIncidentEdgeFinset G z := by
    simp [matching]
  have hedgeYNeW : edgeY ≠ edgeW := by
    intro h
    apply hyw
    exact Sym2.congr_right.mp (congrArg Subtype.val h)
  have hedgeYNeMatching : edgeY ≠ matching := by
    intro h
    apply hyNotMatching
    rw [← h]
    simp [edgeY]
  have hedgeWNeMatching : edgeW ≠ matching := by
    intro h
    apply hwNotMatching
    rw [← h]
    simp [edgeW]
  have htripleCard : triple.card = G.degree z - 3 := by
    rw [htripleErase,
      Finset.card_erase_of_mem
        (Finset.mem_erase.mpr ⟨hedgeWNeMatching.symm,
          Finset.mem_erase.mpr
            ⟨hedgeYNeMatching.symm, hmatchingMem⟩⟩),
      Finset.card_erase_of_mem
        (Finset.mem_erase.mpr ⟨hedgeYNeW.symm, hedgeWMem⟩),
      Finset.card_erase_of_mem hedgeYMem,
      rootIncidentEdgeFinset_card]
    omega
  unfold pairFiberWitnessTwoStepWeight
  calc
    (∑ middle : G.edgeSet,
        pairFiberWitnessWeight G P hEq xi edgeY middle *
          pairFiberWitnessWeight G P hEq xi middle edgeW) =
        ∑ middle : G.edgeSet,
          if G.lineGraph.Adj edgeY middle ∧
              G.lineGraph.Adj edgeW middle ∧
              G.lineGraph.Adj matching middle then 1 else 0 := by
      apply Finset.sum_congr rfl
      intro middle _
      rw [pairFiberWitnessWeight_crossEdge
          G P hEq xi hzy hzzbar hone hzeroY hxi middle,
        pairFiberWitnessWeight_comm G P hEq xi middle edgeW,
        pairFiberWitnessWeight_crossEdge
          G P hEq xi hzw hzzbar hone hzeroW hxi middle]
      by_cases hy : G.lineGraph.Adj edgeY middle <;>
        by_cases hw : G.lineGraph.Adj edgeW middle <;>
        by_cases hm : G.lineGraph.Adj matching middle <;>
        simp [edgeY, edgeW, matching, hy, hw, hm]
    _ = triple.card := by
      exact Finset.sum_boole (R := Nat)
        (fun middle : G.edgeSet =>
          G.lineGraph.Adj edgeY middle ∧
            G.lineGraph.Adj edgeW middle ∧
            G.lineGraph.Adj matching middle)
        Finset.univ
    _ = G.degree z - 3 := htripleCard

/-- Same-clique form of (A.8): if the center has the one matching edge and
`kappa` remaining cross edges, the value is `kappa - 2`. -/
theorem pairFiberWitnessTwoStepWeight_sameClique
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    {z zbar y w : X} {kappa : Nat}
    (hzy : G.Adj z y) (hzw : G.Adj z w)
    (hzzbar : G.Adj z zbar) (hyw : y ≠ w)
    (hone : starProfile G P z xi = 1)
    (hzeroY : starProfile G P y xi = 0)
    (hzeroW : starProfile G P w xi = 0)
    (hxi : (⟨s(z, zbar), hzzbar⟩ : G.edgeSet) ∈ edgeFiber G P xi)
    (hdegree : G.degree z = kappa + 1) :
    pairFiberWitnessTwoStepWeight G P hEq xi
        ⟨s(z, y), hzy⟩ ⟨s(z, w), hzw⟩ = kappa - 2 := by
  rw [pairFiberWitnessTwoStepWeight_sameClique_eq_degree_sub_three
    G P hEq xi hzy hzw hzzbar hyw hone hzeroY hzeroW hxi, hdegree]
  omega

/-- Cross-match form of (A.8): the two cross edges completing the triangle
with the `xi`-matching edge have no common `W_xi`-neighbor. -/
theorem pairFiberWitnessTwoStepWeight_crossMatch
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    {z zbar y : X}
    (hzy : G.Adj z y) (hzbarY : G.Adj zbar y)
    (hzzbar : G.Adj z zbar)
    (honeZ : starProfile G P z xi = 1)
    (honeZbar : starProfile G P zbar xi = 1)
    (hzeroY : starProfile G P y xi = 0)
    (hxi : (⟨s(z, zbar), hzzbar⟩ : G.edgeSet) ∈ edgeFiber G P xi) :
    pairFiberWitnessTwoStepWeight G P hEq xi
        ⟨s(z, y), hzy⟩ ⟨s(zbar, y), hzbarY⟩ = 0 := by
  classical
  let edgeZ : G.edgeSet := ⟨s(z, y), hzy⟩
  let edgeZbar : G.edgeSet := ⟨s(zbar, y), hzbarY⟩
  let matching : G.edgeSet := ⟨s(z, zbar), hzzbar⟩
  unfold pairFiberWitnessTwoStepWeight
  apply Finset.sum_eq_zero
  intro middle _
  rw [pairFiberWitnessWeight_crossEdge
      G P hEq xi hzy hzzbar honeZ hzeroY hxi middle,
    pairFiberWitnessWeight_comm G P hEq xi middle edgeZbar]
  have hxiSymm :
      (⟨s(zbar, z), hzzbar.symm⟩ : G.edgeSet) ∈ edgeFiber G P xi := by
    simpa only [Sym2.eq_swap] using hxi
  rw [pairFiberWitnessWeight_crossEdge
    G P hEq xi hzbarY hzzbar.symm honeZbar hzeroY hxiSymm middle]
  have hnot := not_lineGraph_adjacent_to_triangle G
    hzzbar hzy hzbarY middle
  by_cases hz : G.lineGraph.Adj edgeZ middle <;>
    by_cases hzbar : G.lineGraph.Adj edgeZbar middle <;>
    by_cases hm : G.lineGraph.Adj matching middle
  · exact (hnot ⟨hm, hz, hzbar⟩).elim
  all_goals simp [edgeZ, edgeZbar, matching, hz, hzbar, hm]

end ILGProof.BackwardTransfer
