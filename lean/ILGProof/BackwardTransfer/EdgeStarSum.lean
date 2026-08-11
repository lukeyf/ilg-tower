import ILGProof.BackwardTransfer.LineBridge
import ILGProof.BackwardTransfer.RootProfileCounts

/-!
# Edge-fiber star sums

This file formalizes equation (A.5).  The adjacent out-valency from one
diagonal edge fiber to another is summed over its stable relation colors.
Adding the two copies of the edge itself gives the fixed sum of its endpoint
star profiles.  The definitions and proofs use additive `Nat` equations.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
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

/-- The total adjacent out-valency from edge fiber `alpha` to edge fiber
`beta`, summed over all stable adjacent relations in that block.  This is
the paper's `q_{alpha,beta}`. -/
def fiberAdjacentValency
    (hEq : EqualityCompatible P) (alpha beta : FiberColor P) : Nat :=
  ∑ rho : C,
    if IsWingRelation G P hEq alpha beta rho then P.outValency rho else 0

/-- The fixed sum of the two endpoint star profiles of an `alpha`-edge:
`c_alpha = (q_{alpha,beta})_beta + 2 e_alpha`. -/
def edgeStarSum
    (hEq : EqualityCompatible P) (alpha : FiberColor P) :
    FiberColor P → Nat :=
  fun beta => fiberAdjacentValency G P hEq alpha beta +
    if alpha = beta then 2 else 0

set_option maxHeartbeats 800000 in
-- The expanded finite partition proof needs additional elaboration budget.
/-- **Endpoint star sum, equation (A.5), coordinatewise.**

The proof partitions both endpoint wings relation by relation. -/
theorem starProfile_add_eq_edgeStarSum
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    {u v : X} (huv : G.Adj u v)
    (alpha beta : FiberColor P)
    (hedge : P.diagonalFiberColor hEq ⟨s(u, v), huv⟩ = alpha) :
    starProfile G P u beta + starProfile G P v beta =
      edgeStarSum G P hEq alpha beta := by
  have hu := starProfile_eq_indicator_add_dartProfile_sum
    G P hEq hAdj u ⟨s(u, v), huv⟩ (Sym2.mem_mk_left u v)
      alpha beta hedge
  have hv := starProfile_eq_indicator_add_dartProfile_sum
    G P hEq hAdj v ⟨s(u, v), huv⟩ (Sym2.mem_mk_right u v)
      alpha beta hedge
  let dartU : Nat :=
    ∑ rho : C,
      if IsWingRelation G P hEq alpha beta rho then
        dartProfile G P u ⟨s(u, v), huv⟩ rho
      else 0
  let dartV : Nat :=
    ∑ rho : C,
      if IsWingRelation G P hEq alpha beta rho then
        dartProfile G P v ⟨s(u, v), huv⟩ rho
      else 0
  have hdarts :
      dartU + dartV = fiberAdjacentValency G P hEq alpha beta := by
    dsimp [dartU, dartV]
    rw [fiberAdjacentValency, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro rho _
    by_cases hwing : IsWingRelation G P hEq alpha beta rho
    · rw [if_pos hwing, if_pos hwing, if_pos hwing]
      apply dartProfile_add_eq_outValency G P hEq hAdj hSwap huv rho
      · exact hwing.1.trans hedge.symm
      · exact hwing.2.2
    · simp only [if_neg hwing, Nat.zero_add]
  change starProfile G P u beta =
      (if alpha = beta then 1 else 0) + dartU at hu
  change starProfile G P v beta =
      (if alpha = beta then 1 else 0) + dartV at hv
  rw [hu, hv, edgeStarSum, ← hdarts]
  by_cases hab : alpha = beta
  · simp [hab]
    omega
  · simp [hab]

section Transport

variable {Y D : Type*}
variable [Fintype Y] [DecidableEq Y] [Fintype D] [DecidableEq D]
variable (H : SimpleGraph Y) [DecidableRel H.Adj]
variable (Q : StablePairPartition H.edgeSet D)
variable {e : C ≃ D}

/-- Being an adjacent stable relation in a specified source-target fiber
block is invariant under a basis-algebra bridge. -/
theorem isWingRelation_transport_iff
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (alpha beta : FiberColor P) (rho : C) :
    IsWingRelation H Q B.equalityCompatibleQ
        (B.fiberColorEquiv alpha) (B.fiberColorEquiv beta) (e rho) ↔
      IsWingRelation G P B.equalityCompatibleP alpha beta rho := by
  constructor
  · rintro ⟨hsource, htarget, hadj⟩
    refine ⟨?_, ?_, ?_⟩
    · apply B.fiberColorEquiv.injective
      rw [B.fiberColorEquiv_source]
      exact hsource
    · apply B.fiberColorEquiv.injective
      rw [B.fiberColorEquiv_target]
      exact htarget
    · exact (B.adjacencyRepresentative_iff rho).mpr hadj
  · rintro ⟨hsource, htarget, hadj⟩
    refine ⟨?_, ?_, ?_⟩
    · rw [← B.fiberColorEquiv_source, hsource]
    · rw [← B.fiberColorEquiv_target, htarget]
    · exact (B.adjacencyRepresentative_iff rho).mp hadj

/-- A basis-algebra bridge transports every `q_{alpha,beta}`. -/
theorem fiberAdjacentValency_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (alpha beta : FiberColor P) :
    fiberAdjacentValency H Q B.equalityCompatibleQ
        (B.fiberColorEquiv alpha) (B.fiberColorEquiv beta) =
      fiberAdjacentValency G P B.equalityCompatibleP alpha beta := by
  unfold fiberAdjacentValency
  symm
  apply Fintype.sum_equiv e
  intro rho
  have hwing := isWingRelation_transport_iff G P H Q B alpha beta rho
  by_cases h : IsWingRelation G P B.equalityCompatibleP alpha beta rho
  · have h' := hwing.mpr h
    simp [h, h', B.map_outValency]
  · have h' : ¬IsWingRelation H Q B.equalityCompatibleQ
        (B.fiberColorEquiv alpha) (B.fiberColorEquiv beta) (e rho) :=
      fun hH => h (hwing.mp hH)
    simp [h, h']

/-- A basis-algebra bridge transports every vector `c_alpha`. -/
theorem edgeStarSum_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (alpha beta : FiberColor P) :
    edgeStarSum H Q B.equalityCompatibleQ (B.fiberColorEquiv alpha)
        (B.fiberColorEquiv beta) =
      edgeStarSum G P B.equalityCompatibleP alpha beta := by
  rw [edgeStarSum, edgeStarSum,
    fiberAdjacentValency_transport G P H Q B alpha beta]
  by_cases h : alpha = beta
  · subst beta
    simp
  · have hmap : B.fiberColorEquiv alpha ≠ B.fiberColorEquiv beta :=
      B.fiberColorEquiv.injective.ne h
    simp [h, hmap]

end Transport

section LineBridge

universe u v

variable {X₁ : Type u} {Y₁ : Type v}
variable [Fintype X₁] [Fintype Y₁]
variable [DecidableEq X₁] [DecidableEq Y₁]
variable (G₁ : SimpleGraph X₁) (H₁ : SimpleGraph Y₁)
variable [DecidableRel G₁.Adj] [DecidableRel H₁.Adj]

/-- The canonical line-graph bridge transports `q_{alpha,beta}`. -/
theorem lineFiberAdjacentValency_transport
    (hLine : ExactGraphPairRefinementEquivalent G₁.lineGraph H₁.lineGraph)
    (alpha beta : FiberColor (LinePartitionG G₁ H₁)) :
    fiberAdjacentValency H₁ (LinePartitionH G₁ H₁)
        (lineBasisBridge G₁ H₁ hLine).equalityCompatibleQ
        ((lineBasisBridge G₁ H₁ hLine).fiberColorEquiv alpha)
        ((lineBasisBridge G₁ H₁ hLine).fiberColorEquiv beta) =
      fiberAdjacentValency G₁ (LinePartitionG G₁ H₁)
        (lineBasisBridge G₁ H₁ hLine).equalityCompatibleP alpha beta :=
  fiberAdjacentValency_transport G₁ (LinePartitionG G₁ H₁)
    H₁ (LinePartitionH G₁ H₁)
      (lineBasisBridge G₁ H₁ hLine) alpha beta

/-- The canonical line-graph bridge transports `c_alpha`. -/
theorem lineEdgeStarSum_transport
    (hLine : ExactGraphPairRefinementEquivalent G₁.lineGraph H₁.lineGraph)
    (alpha beta : FiberColor (LinePartitionG G₁ H₁)) :
    edgeStarSum H₁ (LinePartitionH G₁ H₁)
        (lineBasisBridge G₁ H₁ hLine).equalityCompatibleQ
        ((lineBasisBridge G₁ H₁ hLine).fiberColorEquiv alpha)
        ((lineBasisBridge G₁ H₁ hLine).fiberColorEquiv beta) =
      edgeStarSum G₁ (LinePartitionG G₁ H₁)
        (lineBasisBridge G₁ H₁ hLine).equalityCompatibleP alpha beta :=
  edgeStarSum_transport G₁ (LinePartitionG G₁ H₁)
    H₁ (LinePartitionH G₁ H₁)
      (lineBasisBridge G₁ H₁ hLine) alpha beta

end LineBridge

end ILGProof.BackwardTransfer
