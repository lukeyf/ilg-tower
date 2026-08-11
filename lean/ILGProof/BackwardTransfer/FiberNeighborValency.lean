import ILGProof.BackwardTransfer.EdgeStarSum

/-!
# Adjacent edge-fiber valencies

This file gives the direct counting interpretation of the quantity
`fiberAdjacentValency`.  For an edge in diagonal line-graph fiber `alpha`,
it is exactly the number of adjacent line-graph vertices in fiber `beta`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

variable {X C : Type*}
variable [Fintype X] [DecidableEq X] [Fintype C] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-- The stable adjacent-fiber valency is the actual number of line-graph
neighbors in the prescribed target diagonal fiber.

This is the fiberwise counting fact used in the exceptional endpoint-degree
collision argument: it lets equitability turn a relation/fiber count at one
edge into the same count at every edge in the source fiber. -/
theorem lineNeighborFiber_card_eq_fiberAdjacentValency
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (edge : G.edgeSet) (alpha beta : FiberColor P)
    (hedge : P.diagonalFiberColor hEq edge = alpha) :
    ((G.lineGraph.neighborFinset edge).filter fun other =>
        P.diagonalFiberColor hEq other = beta).card =
      fiberAdjacentValency G P hEq alpha beta := by
  classical
  let neighborBeta : Finset G.edgeSet :=
    (G.lineGraph.neighborFinset edge).filter fun other =>
      P.diagonalFiberColor hEq other = beta
  let relationColor : G.edgeSet → C := fun other => P.color edge other
  have hpartition := Finset.card_eq_sum_card_fiberwise
    (s := neighborBeta) (t := (Finset.univ : Finset C))
    (f := relationColor) (by simp)
  change neighborBeta.card = _
  rw [hpartition, fiberAdjacentValency]
  apply Finset.sum_congr rfl
  intro rho _
  by_cases hwing : IsWingRelation G P hEq alpha beta rho
  · rw [if_pos hwing]
    have hedgeSource : P.color edge edge = P.sourceColor rho := by
      have hedgeVal : P.vertexColor edge = alpha.1 := by
        simpa only [diagonalFiberColor_val] using congrArg Subtype.val hedge
      have hsourceVal : P.sourceColor rho = alpha.1 :=
        congrArg Subtype.val hwing.1
      exact hedgeVal.trans hsourceVal.symm
    rw [P.outValency_eq_card hSwap rho edge hedgeSource]
    congr 1
    ext other
    simp only [neighborBeta, relationColor, Finset.mem_filter,
      Finset.mem_univ, true_and, SimpleGraph.mem_neighborFinset]
    constructor
    · rintro ⟨⟨hadj, hbeta⟩, hcolor⟩
      exact hcolor
    · intro hcolor
      have hadj : G.lineGraph.Adj edge other := by
        apply (hAdj.iff_of_color_eq
          (hcolor.trans (P.color_representative rho).symm)).mpr
        exact hwing.2.2
      have htgt := P.targetFiberColor_color hEq edge other
      have htgtRho : P.targetFiberColor hEq rho =
          P.diagonalFiberColor hEq other := by
        simpa only [hcolor] using htgt
      exact ⟨⟨hadj, htgtRho.symm.trans hwing.2.1⟩, hcolor⟩
  · rw [if_neg hwing]
    apply Finset.card_eq_zero.mpr
    apply Finset.eq_empty_of_forall_notMem
    intro other hother
    apply hwing
    simp only [neighborBeta, relationColor, Finset.mem_filter,
      SimpleGraph.mem_neighborFinset] at hother
    rcases hother with ⟨⟨hadj, hbeta⟩, hcolor⟩
    have hsrc := P.sourceFiberColor_color hEq edge other
    have hsrcRho : P.sourceFiberColor hEq rho =
        P.diagonalFiberColor hEq edge := by
      simpa only [hcolor] using hsrc
    have htgt := P.targetFiberColor_color hEq edge other
    have htgtRho : P.targetFiberColor hEq rho =
        P.diagonalFiberColor hEq other := by
      simpa only [hcolor] using htgt
    refine ⟨hsrcRho.trans hedge, htgtRho.trans hbeta, ?_⟩
    apply (hAdj.iff_of_color_eq
      (hcolor.trans (P.color_representative rho).symm)).mp
    exact hadj

/-- Membership in `edgeFiber alpha` is a convenient equivalent hypothesis
for the same counting identity. -/
theorem lineNeighborFiber_card_eq_fiberAdjacentValency_of_mem_edgeFiber
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (edge : G.edgeSet) (alpha beta : FiberColor P)
    (hedge : edge ∈ edgeFiber G P alpha) :
    ((G.lineGraph.neighborFinset edge).filter fun other =>
        P.diagonalFiberColor hEq other = beta).card =
      fiberAdjacentValency G P hEq alpha beta := by
  apply lineNeighborFiber_card_eq_fiberAdjacentValency
    G P hEq hAdj hSwap edge alpha beta
  exact (mem_edgeFiber_iff_diagonalFiberColor G P hEq alpha edge).mp hedge

/-- Equitability in direct counting form: two line vertices in one stable
diagonal fiber have the same number of adjacent vertices in every target
diagonal fiber. -/
theorem lineNeighborFiber_card_eq_of_vertexColor_eq
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    (edge edge' : G.edgeSet)
    (hcolor : P.vertexColor edge = P.vertexColor edge')
    (beta : FiberColor P) :
    ((G.lineGraph.neighborFinset edge).filter fun other =>
        P.diagonalFiberColor hEq other = beta).card =
      ((G.lineGraph.neighborFinset edge').filter fun other =>
        P.diagonalFiberColor hEq other = beta).card := by
  let alpha := P.diagonalFiberColor hEq edge
  have hedge' : P.diagonalFiberColor hEq edge' = alpha := by
    apply Subtype.ext
    exact hcolor.symm
  rw [lineNeighborFiber_card_eq_fiberAdjacentValency
      G P hEq hAdj hSwap edge alpha beta rfl,
    lineNeighborFiber_card_eq_fiberAdjacentValency
      G P hEq hAdj hSwap edge' alpha beta hedge']

end ILGProof.BackwardTransfer
