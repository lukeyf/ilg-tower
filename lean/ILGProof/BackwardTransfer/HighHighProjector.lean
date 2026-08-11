import ILGProof.BackwardTransfer.EndpointDegreeRecovery
import ILGProof.BackwardTransfer.WedgeRelations
import ILGProof.PairRefinement.LevelSetTransport

/-!
# The high--high projector pipeline

This file formalizes the coherent-matrix construction used in the mixed-wedge
exclusion argument.  For a prescribed root degree `high`, the diagonal
projector `D_high` selects exactly the root edges whose two endpoints both
have degree `high`.  From line adjacency `A` we form

`M = A D_high`, `K = M Mᵀ`, `U = A ∘ 1[K = 1]`, and `U²`.

Thus `K` counts common high--high line neighbors, `U` selects adjacent pairs
with a unique such neighbor, and `U²` counts two-step walks in that selected
relation.  Every stage lies in the stable line-pair algebra and is transported
by the canonical basis-algebra bridge.  Root-wedge geometry is deliberately
kept out of this module.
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

variable {X : Type u} {Y : Type v} {C : Type*}
variable [Fintype X] [Fintype Y] [Fintype C]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-- A root edge whose two endpoint degrees are both `high`. -/
def IsHighHighEdge (high : Nat) (edge : G.edgeSet) : Prop :=
  edgeEndpointDegrees G edge = s(high, high)

/-- The diagonal pair predicate defining the high--high projector. -/
def highHighDiagonalPredicate (high : Nat)
    (edge other : G.edgeSet) : Prop :=
  edge = other ∧ IsHighHighEdge G high edge

/-- High--high common line neighbors of an ordered pair of root edges. -/
def highHighCommonNeighborFinset (high : Nat)
    (edge other : G.edgeSet) : Finset G.edgeSet := by
  classical
  exact Finset.univ.filter fun middle : G.edgeSet =>
    G.lineGraph.Adj edge middle ∧
      IsHighHighEdge G high middle ∧
      G.lineGraph.Adj middle other

/-- The number of high--high common line neighbors. -/
def highHighCommonNeighborCount (high : Nat)
    (edge other : G.edgeSet) : Nat :=
  (highHighCommonNeighborFinset G high edge other).card

/-- Line adjacency together with a unique high--high common line neighbor. -/
def uniqueHighHighStepPredicate (high : Nat)
    (edge other : G.edgeSet) : Prop :=
  G.lineGraph.Adj edge other ∧
    highHighCommonNeighborCount G high edge other = 1

/-- Intermediates of two consecutive unique-high--high steps. -/
def uniqueHighHighTwoStepFinset (high : Nat)
    (edge other : G.edgeSet) : Finset G.edgeSet := by
  classical
  exact Finset.univ.filter fun middle : G.edgeSet =>
    uniqueHighHighStepPredicate G high edge middle ∧
      uniqueHighHighStepPredicate G high middle other

/-- The number of two-step walks in the unique-high--high relation. -/
def uniqueHighHighTwoStepCount (high : Nat)
    (edge other : G.edgeSet) : Nat :=
  (uniqueHighHighTwoStepFinset G high edge other).card

/-- The coherent diagonal projector onto high--high root edges. -/
def highHighProjector (high : Nat) : P.coherentAlgebra :=
  P.coherentPredicate (highHighDiagonalPredicate G high)

/-- `A D_high`: line adjacency followed by the high--high projector. -/
def highHighIncidence (high : Nat) : P.coherentAlgebra :=
  P.coherentMultiplication
    (P.coherentPredicate G.lineGraph.Adj)
    (highHighProjector G P high)

/-- `(A D_high)(A D_high)ᵀ`, the high--high common-neighbor counter. -/
def highHighGram (hSwap : SwapCompatible P) (high : Nat) :
    P.coherentAlgebra :=
  P.coherentMultiplication
    (highHighIncidence G P high)
    (P.coherentTranspose hSwap (highHighIncidence G P high))

/-- The union of stable relations on which the high--high Gram entry is one. -/
def highHighLevelOne (hSwap : SwapCompatible P) (high : Nat) :
    P.coherentAlgebra :=
  P.levelRelationSum (highHighGram G P hSwap high) 1

/-- `A ∘ 1[K = 1]`, the unique-high--high step relation. -/
def uniqueHighHighStep (hSwap : SwapCompatible P) (high : Nat) :
    P.coherentAlgebra :=
  P.coherentHadamard
    (P.coherentPredicate G.lineGraph.Adj)
    (highHighLevelOne G P hSwap high)

/-- The square of the unique-high--high step relation. -/
def uniqueHighHighTwoStep (hSwap : SwapCompatible P) (high : Nat) :
    P.coherentAlgebra :=
  P.coherentMultiplication
    (uniqueHighHighStep G P hSwap high)
    (uniqueHighHighStep G P hSwap high)

/-! ## Predicate compatibility and endpoint-degree transport -/

variable (Ctxt : ResidualContext G H)

/-- The endpoint-degree package transports arbitrary root edges once their
diagonal line colors correspond. -/
theorem EndpointDegreeBridgeData.edgeEndpointDegrees_transport_of_vertexColor
    (data : EndpointDegreeBridgeData G H Ctxt)
    {edge : G.edgeSet} {other : H.edgeSet}
    (hcolor : lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor other) :
    edgeEndpointDegrees G edge = edgeEndpointDegrees H other := by
  rcases edge with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ u w =>
      rcases other with ⟨other, hother⟩
      induction other using Sym2.inductionOn with
      | _ x y =>
          change G.Adj u w at hedge
          change H.Adj x y at hother
          exact data.transport hedge hother hcolor

/-- The high--high diagonal predicate is constant on left stable colors. -/
theorem EndpointDegreeBridgeData.highHighDiagonalCompatible_G
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    PairPredicateCompatible (LinePartitionG G H)
      (highHighDiagonalPredicate G high) := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  refine ⟨?_⟩
  intro edge other edge' other' hcolor
  constructor
  · rintro ⟨rfl, hhigh⟩
    have heq : edge' = other' :=
      (B.equalityCompatibleP.iff_of_color_eq hcolor).mp rfl
    subst other'
    refine ⟨rfl, ?_⟩
    have hdegrees : edgeEndpointDegrees G edge =
        edgeEndpointDegrees G edge' := by
      apply data.left_const
      exact hcolor
    exact hdegrees.symm.trans hhigh
  · rintro ⟨rfl, hhigh⟩
    have heq : edge = other :=
      (B.equalityCompatibleP.iff_of_color_eq hcolor).mpr rfl
    subst other
    refine ⟨rfl, ?_⟩
    have hdegrees : edgeEndpointDegrees G edge =
        edgeEndpointDegrees G edge' := by
      apply data.left_const
      exact hcolor
    exact hdegrees.trans hhigh

/-- The high--high diagonal predicate is constant on right stable colors. -/
theorem EndpointDegreeBridgeData.highHighDiagonalCompatible_H
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    PairPredicateCompatible (LinePartitionH G H)
      (highHighDiagonalPredicate H high) := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  refine ⟨?_⟩
  intro edge other edge' other' hcolor
  constructor
  · rintro ⟨rfl, hhigh⟩
    have heq : edge' = other' :=
      (B.equalityCompatibleQ.iff_of_color_eq hcolor).mp rfl
    subst other'
    refine ⟨rfl, ?_⟩
    have hdegrees : edgeEndpointDegrees H edge =
        edgeEndpointDegrees H edge' := by
      apply data.right_const
      exact hcolor
    exact hdegrees.symm.trans hhigh
  · rintro ⟨rfl, hhigh⟩
    have heq : edge = other :=
      (B.equalityCompatibleQ.iff_of_color_eq hcolor).mpr rfl
    subst other
    refine ⟨rfl, ?_⟩
    have hdegrees : edgeEndpointDegrees H edge =
        edgeEndpointDegrees H edge' := by
      apply data.right_const
      exact hcolor
    exact hdegrees.trans hhigh

/-- The endpoint-degree bridge induces transport of the high--high diagonal
predicate under the canonical algebraic color equivalence. -/
theorem EndpointDegreeBridgeData.highHighDiagonalTransport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    PredicateTransport
      (lineBasisBridge G H Ctxt.lineEquivalent).toAlgebraicColorEquiv
      (highHighDiagonalPredicate G high)
      (highHighDiagonalPredicate H high) := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  refine
    { left_compatible := data.highHighDiagonalCompatible_G G H Ctxt high
      right_compatible := data.highHighDiagonalCompatible_H G H Ctxt high
      representative_iff := ?_ }
  intro rho
  constructor
  · rintro ⟨hdiagG, hhighG⟩
    have hdiagH : (QH.representative
          (lineColorEquiv G H Ctxt.lineEquivalent rho)).1 =
        (QH.representative
          (lineColorEquiv G H Ctxt.lineEquivalent rho)).2 :=
      (B.equalityRepresentative_iff rho).mp hdiagG
    refine ⟨hdiagH, ?_⟩
    have hvertexG : PG.vertexColor (PG.representative rho).1 = rho := by
      change PG.color (PG.representative rho).1
        (PG.representative rho).1 = rho
      calc
        PG.color (PG.representative rho).1 (PG.representative rho).1 =
            PG.color (PG.representative rho).1
              (PG.representative rho).2 :=
          congrArg (PG.color (PG.representative rho).1) hdiagG
        _ = rho := PG.color_representative rho
    have hvertexH : QH.vertexColor
          (QH.representative
            (lineColorEquiv G H Ctxt.lineEquivalent rho)).1 =
        lineColorEquiv G H Ctxt.lineEquivalent rho := by
      change QH.color
        (QH.representative
          (lineColorEquiv G H Ctxt.lineEquivalent rho)).1
        (QH.representative
          (lineColorEquiv G H Ctxt.lineEquivalent rho)).1 = _
      calc
        QH.color
            (QH.representative
              (lineColorEquiv G H Ctxt.lineEquivalent rho)).1
            (QH.representative
              (lineColorEquiv G H Ctxt.lineEquivalent rho)).1 =
          QH.color
            (QH.representative
              (lineColorEquiv G H Ctxt.lineEquivalent rho)).1
            (QH.representative
              (lineColorEquiv G H Ctxt.lineEquivalent rho)).2 :=
          congrArg
            (QH.color
              (QH.representative
                (lineColorEquiv G H Ctxt.lineEquivalent rho)).1)
            hdiagH
        _ = lineColorEquiv G H Ctxt.lineEquivalent rho :=
          QH.color_representative
            (lineColorEquiv G H Ctxt.lineEquivalent rho)
    have hdegrees :=
      data.edgeEndpointDegrees_transport_of_vertexColor G H Ctxt
        (edge := (PG.representative rho).1)
        (other := (QH.representative
          (lineColorEquiv G H Ctxt.lineEquivalent rho)).1)
        (by rw [hvertexG, hvertexH])
    exact hdegrees.symm.trans hhighG
  · rintro ⟨hdiagH, hhighH⟩
    have hdiagG : (PG.representative rho).1 =
        (PG.representative rho).2 :=
      (B.equalityRepresentative_iff rho).mpr hdiagH
    refine ⟨hdiagG, ?_⟩
    have hvertexG : PG.vertexColor (PG.representative rho).1 = rho := by
      change PG.color (PG.representative rho).1
        (PG.representative rho).1 = rho
      calc
        PG.color (PG.representative rho).1 (PG.representative rho).1 =
            PG.color (PG.representative rho).1
              (PG.representative rho).2 :=
          congrArg (PG.color (PG.representative rho).1) hdiagG
        _ = rho := PG.color_representative rho
    have hvertexH : QH.vertexColor
          (QH.representative
            (lineColorEquiv G H Ctxt.lineEquivalent rho)).1 =
        lineColorEquiv G H Ctxt.lineEquivalent rho := by
      change QH.color
        (QH.representative
          (lineColorEquiv G H Ctxt.lineEquivalent rho)).1
        (QH.representative
          (lineColorEquiv G H Ctxt.lineEquivalent rho)).1 = _
      calc
        QH.color
            (QH.representative
              (lineColorEquiv G H Ctxt.lineEquivalent rho)).1
            (QH.representative
              (lineColorEquiv G H Ctxt.lineEquivalent rho)).1 =
          QH.color
            (QH.representative
              (lineColorEquiv G H Ctxt.lineEquivalent rho)).1
            (QH.representative
              (lineColorEquiv G H Ctxt.lineEquivalent rho)).2 :=
          congrArg
            (QH.color
              (QH.representative
                (lineColorEquiv G H Ctxt.lineEquivalent rho)).1)
            hdiagH
        _ = lineColorEquiv G H Ctxt.lineEquivalent rho :=
          QH.color_representative
            (lineColorEquiv G H Ctxt.lineEquivalent rho)
    have hdegrees :=
      data.edgeEndpointDegrees_transport_of_vertexColor G H Ctxt
        (edge := (PG.representative rho).1)
        (other := (QH.representative
          (lineColorEquiv G H Ctxt.lineEquivalent rho)).1)
        (by rw [hvertexG, hvertexH])
    exact hdegrees.trans hhighH

/-! ## Exact entry formulas -/

variable {G} {P} {high : Nat}

/-- The projector is the advertised diagonal `0`--`1` matrix. -/
theorem highHighProjector_apply
    (hCompatible : PairPredicateCompatible P
      (highHighDiagonalPredicate G high))
    (edge other : G.edgeSet) :
    ((highHighProjector G P high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      @ite Real (highHighDiagonalPredicate G high edge other)
        (Classical.propDecidable _) 1 0 := by
  rw [highHighProjector, P.coherentPredicate_coe _ hCompatible]
  rfl

/-- `A D_high` records adjacency exactly when its column is high--high. -/
theorem highHighIncidence_apply
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hCompatible : PairPredicateCompatible P
      (highHighDiagonalPredicate G high))
    (edge other : G.edgeSet) :
    ((highHighIncidence G P high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      @ite Real
        (G.lineGraph.Adj edge other ∧ IsHighHighEdge G high other)
        (Classical.propDecidable _) 1 0 := by
  classical
  change
    (((P.coherentPredicate G.lineGraph.Adj : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) *
      ((highHighProjector G P high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real)) edge other = _
  rw [P.coherentPredicate_coe G.lineGraph.Adj hAdj]
  rw [Matrix.mul_apply]
  simp only [highHighProjector_apply hCompatible]
  rw [Finset.sum_eq_single other]
  · by_cases hadj : G.lineGraph.Adj edge other <;>
      by_cases hhigh : IsHighHighEdge G high other <;>
      simp [predicateMatrix, highHighDiagonalPredicate, hadj, hhigh]
  · intro middle _ hne
    simp [highHighDiagonalPredicate, hne]
  · simp

/-- The Gram entry is the number of common high--high line neighbors. -/
theorem highHighGram_apply
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hCompatible : PairPredicateCompatible P
      (highHighDiagonalPredicate G high))
    (hSwap : SwapCompatible P) (edge other : G.edgeSet) :
    ((highHighGram G P hSwap high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      (highHighCommonNeighborCount G high edge other : Real) := by
  classical
  change
    (((highHighIncidence G P high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) *
      Matrix.transpose
        ((highHighIncidence G P high : P.coherentAlgebra) :
          Matrix G.edgeSet G.edgeSet Real)) edge other = _
  rw [Matrix.mul_apply]
  simp only [Matrix.transpose_apply,
    highHighIncidence_apply hAdj hCompatible]
  unfold highHighCommonNeighborCount highHighCommonNeighborFinset
  trans
      ∑ middle : G.edgeSet,
        if G.lineGraph.Adj edge middle ∧
            IsHighHighEdge G high middle ∧
            G.lineGraph.Adj middle other then
          (1 : Real)
        else 0
  · apply Finset.sum_congr rfl
    intro middle _
    by_cases hleft : G.lineGraph.Adj edge middle
    · by_cases hhigh : IsHighHighEdge G high middle
      · by_cases hright : G.lineGraph.Adj middle other
        · have hright' : G.lineGraph.Adj other middle :=
            (G.lineGraph.adj_comm middle other).mp hright
          simp [hleft, hhigh, hright, hright']
        · have hright' : ¬G.lineGraph.Adj other middle := by
            intro h
            exact hright ((G.lineGraph.adj_comm other middle).mp h)
          simp [hleft, hhigh, hright, hright']
      · simp [hleft, hhigh]
    · simp [hleft]
  · exact Finset.sum_boole (R := Real)
      (fun middle : G.edgeSet =>
        G.lineGraph.Adj edge middle ∧
          IsHighHighEdge G high middle ∧
          G.lineGraph.Adj middle other)
      Finset.univ

/-- The level-one element is exactly the indicator that the high--high common
neighbor count is one. -/
theorem highHighLevelOne_apply
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hCompatible : PairPredicateCompatible P
      (highHighDiagonalPredicate G high))
    (hSwap : SwapCompatible P) (edge other : G.edgeSet) :
    ((highHighLevelOne G P hSwap high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      @ite Real (highHighCommonNeighborCount G high edge other = 1)
        (Classical.propDecidable _) 1 0 := by
  rw [highHighLevelOne, P.levelRelationSum_coe]
  rw [ILGProof.Matrix.levelIndicator_apply,
    highHighGram_apply hAdj hCompatible]
  norm_cast

/-- The Hadamard stage is exactly the unique-high--high step predicate. -/
theorem uniqueHighHighStep_apply
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hCompatible : PairPredicateCompatible P
      (highHighDiagonalPredicate G high))
    (hSwap : SwapCompatible P) (edge other : G.edgeSet) :
    ((uniqueHighHighStep G P hSwap high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      @ite Real (uniqueHighHighStepPredicate G high edge other)
        (Classical.propDecidable _) 1 0 := by
  change
    Matrix.hadamard
      ((P.coherentPredicate G.lineGraph.Adj : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real)
      ((highHighLevelOne G P hSwap high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other = _
  rw [Matrix.hadamard_apply,
    P.coherentPredicate_coe G.lineGraph.Adj hAdj,
    highHighLevelOne_apply hAdj hCompatible]
  by_cases hadj : G.lineGraph.Adj edge other <;>
    by_cases hone : highHighCommonNeighborCount G high edge other = 1 <;>
    simp [predicateMatrix, uniqueHighHighStepPredicate, hadj, hone]

/-- The final square counts two-step walks in the unique-high--high relation. -/
theorem uniqueHighHighTwoStep_apply
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hCompatible : PairPredicateCompatible P
      (highHighDiagonalPredicate G high))
    (hSwap : SwapCompatible P) (edge other : G.edgeSet) :
    ((uniqueHighHighTwoStep G P hSwap high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      (uniqueHighHighTwoStepCount G high edge other : Real) := by
  classical
  change
    (((uniqueHighHighStep G P hSwap high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) *
      ((uniqueHighHighStep G P hSwap high : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real)) edge other = _
  rw [Matrix.mul_apply]
  simp only [uniqueHighHighStep_apply hAdj hCompatible]
  unfold uniqueHighHighTwoStepCount uniqueHighHighTwoStepFinset
  trans
      ∑ middle : G.edgeSet,
        if uniqueHighHighStepPredicate G high edge middle ∧
            uniqueHighHighStepPredicate G high middle other then
          (1 : Real)
        else 0
  · apply Finset.sum_congr rfl
    intro middle _
    by_cases hleft : uniqueHighHighStepPredicate G high edge middle <;>
      by_cases hright : uniqueHighHighStepPredicate G high middle other <;>
      simp [hleft, hright]
  · exact Finset.sum_boole (R := Real)
      (fun middle : G.edgeSet =>
        uniqueHighHighStepPredicate G high edge middle ∧
          uniqueHighHighStepPredicate G high middle other)
      Finset.univ

/-! ## Transport of the complete pipeline -/

/-- The canonical basis map transports the high--high projector. -/
theorem EndpointDegreeBridgeData.map_highHighProjector
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (highHighProjector G (LinePartitionG G H) high) =
      highHighProjector H (LinePartitionH G H) high := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  apply (LinePartitionG G H).basisLinearEquiv_coherentPredicate
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent)
  intro rho
  have hrep :=
    (data.highHighDiagonalTransport G H Ctxt high).representative_iff rho
  simpa [BasisAlgebraBridge.toAlgebraicColorEquiv] using hrep

/-- The canonical basis map transports `A D_high`. -/
theorem EndpointDegreeBridgeData.map_highHighIncidence
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (highHighIncidence G (LinePartitionG G H) high) =
      highHighIncidence H (LinePartitionH G H) high := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  unfold highHighIncidence
  rw [B.map_mul, B.map_adjacency,
    EndpointDegreeBridgeData.map_highHighProjector
      (G := G) (H := H) (Ctxt := Ctxt) data high]

/-- The canonical basis map transports the high--high Gram element. -/
theorem EndpointDegreeBridgeData.map_highHighGram
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (highHighGram G (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high) =
      highHighGram H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ high := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  unfold highHighGram
  rw [B.map_mul, B.map_transpose,
    EndpointDegreeBridgeData.map_highHighIncidence
      (G := G) (H := H) (Ctxt := Ctxt) data high]

/-- The canonical basis map transports the Gram level-one union. -/
theorem EndpointDegreeBridgeData.map_highHighLevelOne
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (highHighLevelOne G (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high) =
      highHighLevelOne H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ high := by
  exact (LinePartitionG G H).basisLinearEquiv_levelRelationSum
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent)
    _ _ (EndpointDegreeBridgeData.map_highHighGram
      (G := G) (H := H) (Ctxt := Ctxt) data high) 1

/-- The canonical basis map transports the unique-high--high step relation. -/
theorem EndpointDegreeBridgeData.map_uniqueHighHighStep
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (uniqueHighHighStep G (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high) =
      uniqueHighHighStep H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ high := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  unfold uniqueHighHighStep
  rw [B.map_hadamard, B.map_adjacency,
    EndpointDegreeBridgeData.map_highHighLevelOne
      (G := G) (H := H) (Ctxt := Ctxt) data high]

/-- The canonical basis map transports the square of the selected relation. -/
theorem EndpointDegreeBridgeData.map_uniqueHighHighTwoStep
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (uniqueHighHighTwoStep G (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high) =
      uniqueHighHighTwoStep H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ high := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  unfold uniqueHighHighTwoStep
  rw [B.map_mul, EndpointDegreeBridgeData.map_uniqueHighHighStep
    (G := G) (H := H) (Ctxt := Ctxt) data high]

/-! Corresponding stable colors have equal entries at every pipeline stage. -/

theorem EndpointDegreeBridgeData.highHighProjector_entry_transport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    ((highHighProjector H (LinePartitionH G H) high :
        (LinePartitionH G H).coherentAlgebra) :
          Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((highHighProjector G (LinePartitionG G H) high :
        (LinePartitionG G H).coherentAlgebra) :
          Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := (LinePartitionG G H).basisLinearEquiv_entry_eq_of_color_eq
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent)
    (highHighProjector G (LinePartitionG G H) high) hcolor
  rw [EndpointDegreeBridgeData.map_highHighProjector
    (G := G) (H := H) (Ctxt := Ctxt) data high] at hentry
  exact hentry

theorem EndpointDegreeBridgeData.highHighIncidence_entry_transport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    ((highHighIncidence H (LinePartitionH G H) high :
        (LinePartitionH G H).coherentAlgebra) :
          Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((highHighIncidence G (LinePartitionG G H) high :
        (LinePartitionG G H).coherentAlgebra) :
          Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := (LinePartitionG G H).basisLinearEquiv_entry_eq_of_color_eq
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent)
    (highHighIncidence G (LinePartitionG G H) high) hcolor
  rw [EndpointDegreeBridgeData.map_highHighIncidence
    (G := G) (H := H) (Ctxt := Ctxt) data high] at hentry
  exact hentry

theorem EndpointDegreeBridgeData.highHighGram_entry_transport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    ((highHighGram H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ high :
          (LinePartitionH G H).coherentAlgebra) :
            Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((highHighGram G (LinePartitionG G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high :
          (LinePartitionG G H).coherentAlgebra) :
            Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := (LinePartitionG G H).basisLinearEquiv_entry_eq_of_color_eq
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent)
    (highHighGram G (LinePartitionG G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high) hcolor
  rw [EndpointDegreeBridgeData.map_highHighGram
    (G := G) (H := H) (Ctxt := Ctxt) data high] at hentry
  exact hentry

theorem EndpointDegreeBridgeData.highHighLevelOne_entry_transport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    ((highHighLevelOne H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ high :
          (LinePartitionH G H).coherentAlgebra) :
            Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((highHighLevelOne G (LinePartitionG G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high :
          (LinePartitionG G H).coherentAlgebra) :
            Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := (LinePartitionG G H).basisLinearEquiv_entry_eq_of_color_eq
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent)
    (highHighLevelOne G (LinePartitionG G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high) hcolor
  rw [EndpointDegreeBridgeData.map_highHighLevelOne
    (G := G) (H := H) (Ctxt := Ctxt) data high] at hentry
  exact hentry

theorem EndpointDegreeBridgeData.uniqueHighHighStep_entry_transport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    ((uniqueHighHighStep H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ high :
          (LinePartitionH G H).coherentAlgebra) :
            Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((uniqueHighHighStep G (LinePartitionG G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high :
          (LinePartitionG G H).coherentAlgebra) :
            Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := (LinePartitionG G H).basisLinearEquiv_entry_eq_of_color_eq
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent)
    (uniqueHighHighStep G (LinePartitionG G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high) hcolor
  rw [EndpointDegreeBridgeData.map_uniqueHighHighStep
    (G := G) (H := H) (Ctxt := Ctxt) data high] at hentry
  exact hentry

theorem EndpointDegreeBridgeData.uniqueHighHighTwoStep_entry_transport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    ((uniqueHighHighTwoStep H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ high :
          (LinePartitionH G H).coherentAlgebra) :
            Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((uniqueHighHighTwoStep G (LinePartitionG G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high :
          (LinePartitionG G H).coherentAlgebra) :
            Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := (LinePartitionG G H).basisLinearEquiv_entry_eq_of_color_eq
    (LinePartitionH G H) (lineColorEquiv G H Ctxt.lineEquivalent)
    (uniqueHighHighTwoStep G (LinePartitionG G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP high) hcolor
  rw [EndpointDegreeBridgeData.map_uniqueHighHighTwoStep
    (G := G) (H := H) (Ctxt := Ctxt) data high] at hentry
  exact hentry

end ILGProof.BackwardTransfer
