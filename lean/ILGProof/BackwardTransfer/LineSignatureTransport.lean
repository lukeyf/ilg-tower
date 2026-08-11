import ILGProof.BackwardTransfer.LineBridge
import ILGProof.BackwardTransfer.LineLocalData
import ILGProof.PairRefinement.StableLocalData

/-!
# Transport and collision classification for line-local signatures

Equation (A.2) identifies the local common-neighbor multiset of a line
vertex with a three-parameter root signature.  Stable pair data makes that
multiset constant on a diagonal line fiber and transports it between the two
line graphs.  Combining these facts with the symbolic collision theorem for
the signature yields the precise dichotomy used at the start of Appendix A.2:
the sorted endpoint parameters agree, except for the single pendant/triangle
collision.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- The stable-refinement local multiset and the root/line-graph notation
`LD_G(e)` are definitionally counting the same objects. -/
theorem localCommonNeighborMultiset_lineGraph_eq
    (e : G.edgeSet) :
    localCommonNeighborMultiset G.lineGraph.Adj e =
      lineLocalDegreeMultiset G e := by
  classical
  have hneighbors :
      Finset.univ.filter (fun f : G.edgeSet => G.lineGraph.Adj e f) =
        G.lineGraph.neighborFinset e := by
    ext f
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      SimpleGraph.mem_neighborFinset]
  unfold localCommonNeighborMultiset lineLocalDegreeMultiset
  rw [hneighbors]
  apply Multiset.map_congr rfl
  intro f _
  unfold pairCommonNeighborCount lineCommonNeighborCount
  congr 1
  ext z
  simp only [Finset.mem_filter, Finset.mem_univ, true_and,
    Finset.mem_inter, SimpleGraph.mem_neighborFinset]
  exact and_congr_right fun _ => G.lineGraph.adj_comm z f

/-- Two line vertices in the same left diagonal stable fiber have identical
line-local signatures. -/
theorem lineLocalDegreeMultiset_eq_of_same_fiber_G
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    {e f : G.edgeSet}
    (hcolor : (LinePartitionG G H).vertexColor e =
      (LinePartitionG G H).vertexColor f) :
    lineLocalDegreeMultiset G e = lineLocalDegreeMultiset G f := by
  let B := lineBasisBridge G H hLine
  rw [← localCommonNeighborMultiset_lineGraph_eq G e,
    ← localCommonNeighborMultiset_lineGraph_eq G f]
  exact (LinePartitionG G H).localCommonNeighborMultiset_eq_of_vertexColor_eq
    G.lineGraph.Adj B.equalityCompatibleP B.adjacencyCompatibleP
      B.swapCompatibleP hcolor

/-- Right-side version of constancy on a diagonal stable fiber. -/
theorem lineLocalDegreeMultiset_eq_of_same_fiber_H
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    {e f : H.edgeSet}
    (hcolor : (LinePartitionH G H).vertexColor e =
      (LinePartitionH G H).vertexColor f) :
    lineLocalDegreeMultiset H e = lineLocalDegreeMultiset H f := by
  let B := lineBasisBridge G H hLine
  rw [← localCommonNeighborMultiset_lineGraph_eq H e,
    ← localCommonNeighborMultiset_lineGraph_eq H f]
  exact (LinePartitionH G H).localCommonNeighborMultiset_eq_of_vertexColor_eq
    H.lineGraph.Adj B.equalityCompatibleQ B.adjacencyCompatibleQ
      B.swapCompatibleQ hcolor

/-- Corresponding diagonal stable fibers in the two line graphs have the
same line-local signature. -/
theorem lineLocalDegreeMultiset_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (e : G.edgeSet) (f : H.edgeSet)
    (hfiber : lineColorEquiv G H hLine
        ((LinePartitionG G H).vertexColor e) =
      (LinePartitionH G H).vertexColor f) :
    lineLocalDegreeMultiset G e = lineLocalDegreeMultiset H f := by
  let B := lineBasisBridge G H hLine
  rw [← localCommonNeighborMultiset_lineGraph_eq G e,
    ← localCommonNeighborMultiset_lineGraph_eq H f]
  exact B.localCommonNeighborMultiset_eq e f hfiber

/-- The canonical sorted three-parameter description of a root edge:
endpoint excess degrees followed by the common-neighbor count. -/
def rootEdgeLocalParameters
    (G : SimpleGraph X) [DecidableRel G.Adj] (u v : X) :
    Nat × Nat × Nat :=
  (min (endpointExcess G u) (endpointExcess G v),
    max (endpointExcess G u) (endpointExcess G v),
    rootCommonNeighborCount G u v)

/-- Sorted form of equation (A.2). -/
theorem lineLocalDegreeMultiset_mk_eq_sortedLocalSignature
    {u v : X} (huv : G.Adj u v) :
    lineLocalDegreeMultiset G ⟨s(u, v), huv⟩ =
      localSignature
        (min (endpointExcess G u) (endpointExcess G v))
        (max (endpointExcess G u) (endpointExcess G v))
        (rootCommonNeighborCount G u v) := by
  rw [lineLocalDegreeMultiset_mk_eq_localSignature G huv]
  by_cases hle : endpointExcess G u ≤ endpointExcess G v
  · simp [Nat.min_eq_left hle, Nat.max_eq_right hle]
  · have hle' : endpointExcess G v ≤ endpointExcess G u :=
      Nat.le_of_not_ge hle
    rw [Nat.min_eq_right hle', Nat.max_eq_left hle',
      localSignature_comm]

/-- Within one left diagonal line fiber, the sorted endpoint parameters are
equal or form the unique exceptional collision pair. -/
theorem rootEdgeLocalParameters_collision_of_same_fiber_G
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    {u v x y : X} (huv : G.Adj u v) (hxy : G.Adj x y)
    (hcolor : (LinePartitionG G H).vertexColor ⟨s(u, v), huv⟩ =
      (LinePartitionG G H).vertexColor ⟨s(x, y), hxy⟩) :
    rootEdgeLocalParameters G u v = rootEdgeLocalParameters G x y ∨
      (rootEdgeLocalParameters G u v = (0, 2, 0) ∧
        rootEdgeLocalParameters G x y = (1, 1, 1)) ∨
      (rootEdgeLocalParameters G u v = (1, 1, 1) ∧
        rootEdgeLocalParameters G x y = (0, 2, 0)) := by
  have hsig :
      localSignature
          (min (endpointExcess G u) (endpointExcess G v))
          (max (endpointExcess G u) (endpointExcess G v))
          (rootCommonNeighborCount G u v) =
        localSignature
          (min (endpointExcess G x) (endpointExcess G y))
          (max (endpointExcess G x) (endpointExcess G y))
          (rootCommonNeighborCount G x y) := by
    rw [← lineLocalDegreeMultiset_mk_eq_sortedLocalSignature G huv,
      ← lineLocalDegreeMultiset_mk_eq_sortedLocalSignature G hxy]
    exact lineLocalDegreeMultiset_eq_of_same_fiber_G G H hLine hcolor
  have hcollision := (localSignature_sole_collision
    (min_le_max)
    (rootCommonNeighborCount_le_min_endpointExcess G huv)
    (min_le_max)
    (rootCommonNeighborCount_le_min_endpointExcess G hxy)).mp hsig
  simpa only [rootEdgeLocalParameters] using hcollision

/-- Across transported diagonal line fibers, the sorted endpoint parameters
are equal or form the unique exceptional collision pair. -/
theorem rootEdgeLocalParameters_collision_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    {u v : X} {x y : Y} (huv : G.Adj u v) (hxy : H.Adj x y)
    (hfiber : lineColorEquiv G H hLine
        ((LinePartitionG G H).vertexColor ⟨s(u, v), huv⟩) =
      (LinePartitionH G H).vertexColor ⟨s(x, y), hxy⟩) :
    rootEdgeLocalParameters G u v = rootEdgeLocalParameters H x y ∨
      (rootEdgeLocalParameters G u v = (0, 2, 0) ∧
        rootEdgeLocalParameters H x y = (1, 1, 1)) ∨
      (rootEdgeLocalParameters G u v = (1, 1, 1) ∧
        rootEdgeLocalParameters H x y = (0, 2, 0)) := by
  have hsig :
      localSignature
          (min (endpointExcess G u) (endpointExcess G v))
          (max (endpointExcess G u) (endpointExcess G v))
          (rootCommonNeighborCount G u v) =
        localSignature
          (min (endpointExcess H x) (endpointExcess H y))
          (max (endpointExcess H x) (endpointExcess H y))
          (rootCommonNeighborCount H x y) := by
    rw [← lineLocalDegreeMultiset_mk_eq_sortedLocalSignature G huv,
      ← lineLocalDegreeMultiset_mk_eq_sortedLocalSignature H hxy]
    exact lineLocalDegreeMultiset_transport G H hLine _ _ hfiber
  have hcollision := (localSignature_sole_collision
    (min_le_max)
    (rootCommonNeighborCount_le_min_endpointExcess G huv)
    (min_le_max)
    (rootCommonNeighborCount_le_min_endpointExcess H hxy)).mp hsig
  simpa only [rootEdgeLocalParameters] using hcollision

end ILGProof.BackwardTransfer
