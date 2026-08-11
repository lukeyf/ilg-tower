import ILGProof.PairRefinement.FiberTransport
import ILGProof.PairRefinement.StablePairBridge
import Mathlib.Combinatorics.SimpleGraph.LineGraph

/-!
# Canonical stable transport for two line graphs

This module fixes concise names for the two common stable partitions and the
canonical operation-preserving bridge produced by exact pair refinement of
the line graphs.  Later backward-transfer modules use these definitions so
the root graphs remain `G,H` and their line graphs remain `G.lineGraph` and
`H.lineGraph` throughout.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- Stable colors on the `G` line graph at the common stabilization round. -/
abbrev LineColorG :=
  CommonGraphStableColorLeft G.lineGraph H.lineGraph

/-- Stable colors on the `H` line graph at the same common round. -/
abbrev LineColorH :=
  CommonGraphStableColorRight G.lineGraph H.lineGraph

/-- The common-round stable partition of `L(G)`. -/
abbrev LinePartitionG :=
  commonStablePartitionLeft
    (graphInitialColor G.lineGraph) (graphInitialColor H.lineGraph)

/-- The common-round stable partition of `L(H)`. -/
abbrev LinePartitionH :=
  commonStablePartitionRight
    (graphInitialColor G.lineGraph) (graphInitialColor H.lineGraph)

/-- The canonical bijection between stable line colors induced by equality
of every exact pair-refinement histogram. -/
noncomputable def lineColorEquiv
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph) :
    LineColorG G H ≃ LineColorH G H :=
  commonStableColorEquiv hLine

/-- The complete operation-preserving coherent-algebra bridge for the two
line graphs, using the canonical common-round color bijection. -/
theorem lineBasisBridge
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph) :
    StablePairPartition.BasisAlgebraBridge
      (LinePartitionG G H) (LinePartitionH G H)
      G.lineGraph.Adj H.lineGraph.Adj (lineColorEquiv G H hLine) := by
  let T := fullGraphStableTransport G.lineGraph H.lineGraph hLine
  exact StablePairPartition.BasisAlgebraBridge.ofAlgebraicColorEquiv
    T.algebraic rfl T.equality T.adjacency T.swap T.relationSizes

/-- A stable line color is adjacent when its relation is supported on
ordered adjacent line vertices, equivalently on ordered incident root
edges.  Compatibility of the stable coloring makes checking a
representative sufficient. -/
def IsAdjacentLineColorG (rho : LineColorG G H) : Prop :=
  G.lineGraph.Adj
    ((LinePartitionG G H).representative rho).1
    ((LinePartitionG G H).representative rho).2

def IsAdjacentLineColorH (rho : LineColorH G H) : Prop :=
  H.lineGraph.Adj
    ((LinePartitionH G H).representative rho).1
    ((LinePartitionH G H).representative rho).2

/-- A stable line color is disjoint when its representative root edges are
distinct and nonincident. -/
def IsDisjointLineColorG (rho : LineColorG G H) : Prop :=
  ((LinePartitionG G H).representative rho).1 ≠
      ((LinePartitionG G H).representative rho).2 ∧
    ¬G.lineGraph.Adj
      ((LinePartitionG G H).representative rho).1
      ((LinePartitionG G H).representative rho).2

def IsDisjointLineColorH (rho : LineColorH G H) : Prop :=
  ((LinePartitionH G H).representative rho).1 ≠
      ((LinePartitionH G H).representative rho).2 ∧
    ¬H.lineGraph.Adj
      ((LinePartitionH G H).representative rho).1
      ((LinePartitionH G H).representative rho).2

/-- Adjacency of stable line relations is transported. -/
theorem isAdjacentLineColor_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (rho : LineColorG G H) :
    IsAdjacentLineColorG G H rho ↔
      IsAdjacentLineColorH G H (lineColorEquiv G H hLine rho) := by
  exact (lineBasisBridge G H hLine).adjacencyRepresentative_iff rho

/-- Disjointness of stable line relations is transported. -/
theorem isDisjointLineColor_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (rho : LineColorG G H) :
    IsDisjointLineColorG G H rho ↔
      IsDisjointLineColorH G H (lineColorEquiv G H hLine rho) := by
  let B := lineBasisBridge G H hLine
  constructor
  · rintro ⟨hne, hnonadj⟩
    refine ⟨?_, ?_⟩
    · intro heq
      exact hne ((B.equalityRepresentative_iff rho).mpr heq)
    · intro hadj
      exact hnonadj ((B.adjacencyRepresentative_iff rho).mpr hadj)
  · rintro ⟨hne, hnonadj⟩
    refine ⟨?_, ?_⟩
    · intro heq
      exact hne ((B.equalityRepresentative_iff rho).mp heq)
    · intro hadj
      exact hnonadj ((B.adjacencyRepresentative_iff rho).mp hadj)

end ILGProof.BackwardTransfer
