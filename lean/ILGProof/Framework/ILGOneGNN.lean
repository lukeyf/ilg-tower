import Mathlib.Combinatorics.SimpleGraph.LineGraph

/-!
# ILG-1-GNNs are MPNNs on the line graph

This file formalizes the exact correspondence between one-dimensional
incidence-line-graph message passing on root edges and ordinary message
passing on the vertices of the line graph.

The formulation is deliberately independent of any numerical or machine
learning library.  Hidden states, messages, aggregate values, optional
line-adjacency features, and readout values are arbitrary types.  Every
layer is an ordinary pure function, and neighbor messages are retained as
exact multisets, so the model introduces no hashing or encoding collisions.
The user-supplied message, aggregation, and update maps may of course be
noninjective; the result says that both presentations apply those same maps
to exactly the same data.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.Framework

universe u h m a f o

variable {V : Type u} [Fintype V] [DecidableEq V]
variable (G : SimpleGraph V) [DecidableRel G.Adj]

/-! ## Root-edge and line-graph neighborhoods -/

/-- Two root edges are ILG neighbors when they are distinct and share a
root vertex.  This definition is stated directly on the root graph rather
than by referring to its line graph. -/
def RootEdgeAdjacent (edge other : G.edgeSet) : Prop :=
  edge ≠ other ∧
    ∃ vertex : V,
      vertex ∈ (edge.1 : Sym2 V) ∧ vertex ∈ (other.1 : Sym2 V)

/-- Direct root-edge adjacency is exactly adjacency in the line graph. -/
theorem rootEdgeAdjacent_iff_lineGraph_adj
    (edge other : G.edgeSet) :
    RootEdgeAdjacent G edge other ↔ G.lineGraph.Adj edge other := by
  exact SimpleGraph.lineGraph_adj_iff_exists.symm

/-- The finite root-edge neighborhood used by ILG message passing. -/
def rootEdgeNeighborFinset (edge : G.edgeSet) : Finset G.edgeSet := by
  classical
  exact Finset.univ.filter (RootEdgeAdjacent G edge)

/-- The ordinary neighborhood of the same edge viewed as a line-graph
vertex. -/
def lineNeighborFinset (edge : G.edgeSet) : Finset G.edgeSet := by
  classical
  letI : DecidableRel G.lineGraph.Adj := Classical.decRel _
  exact G.lineGraph.neighborFinset edge

@[simp]
theorem mem_rootEdgeNeighborFinset_iff
    (edge other : G.edgeSet) :
    other ∈ rootEdgeNeighborFinset G edge ↔
      RootEdgeAdjacent G edge other := by
  classical
  simp [rootEdgeNeighborFinset]

@[simp]
theorem mem_lineNeighborFinset_iff
    (edge other : G.edgeSet) :
    other ∈ lineNeighborFinset G edge ↔
      G.lineGraph.Adj edge other := by
  classical
  simp [lineNeighborFinset]

/-- The ILG root-edge neighborhood and the line-graph neighborhood are the
same finite collection of root edges. -/
theorem rootEdgeNeighborFinset_eq_lineNeighborFinset
    (edge : G.edgeSet) :
    rootEdgeNeighborFinset G edge = lineNeighborFinset G edge := by
  classical
  ext other
  simp [rootEdgeAdjacent_iff_lineGraph_adj]

/-! ## Exact message-passing layers -/

/-- One exact message-passing layer.

`adjacencyFeature receiver sender` may return an optional feature carried by
the corresponding line-graph adjacency.  It is queried only when `sender`
is a neighbor of `receiver`.  Taking the feature type to be `PUnit` and the
function constantly `none` models an architecture without adjacency
features. -/
structure ExactMessagePassingLayer
    (Edge : Type u) (Hidden : Type h) (Message : Type m)
    (Aggregate : Type a) (AdjacencyFeature : Type f) where
  adjacencyFeature : Edge → Edge → Option AdjacencyFeature
  message : Hidden → Hidden → Option AdjacencyFeature → Message
  aggregate : Multiset Message → Aggregate
  update : Hidden → Aggregate → Hidden

variable {Hidden : Type h} {Message : Type m} {Aggregate : Type a}
variable {AdjacencyFeature : Type f}
variable {Output : Type o}

/-- The exact multiset of messages received at a line-graph vertex. -/
def lineMessageMultiset
    (layer : ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (state : G.edgeSet → Hidden) (edge : G.edgeSet) : Multiset Message :=
  (lineNeighborFinset G edge).1.map fun other =>
    layer.message (state edge) (state other)
      (layer.adjacencyFeature edge other)

/-- The exact multiset of messages received at the corresponding root edge
by the ILG update. -/
def rootEdgeMessageMultiset
    (layer : ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (state : G.edgeSet → Hidden) (edge : G.edgeSet) : Multiset Message :=
  (rootEdgeNeighborFinset G edge).1.map fun other =>
    layer.message (state edge) (state other)
      (layer.adjacencyFeature edge other)

/-- Root-edge ILG and line-graph MPNN receive exactly the same message
multiset at every edge, for every possible hidden-state assignment. -/
theorem rootEdgeMessageMultiset_eq_lineMessageMultiset
    (layer : ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (state : G.edgeSet → Hidden) (edge : G.edgeSet) :
    rootEdgeMessageMultiset G layer state edge =
      lineMessageMultiset G layer state edge := by
  rw [rootEdgeMessageMultiset, lineMessageMultiset,
    rootEdgeNeighborFinset_eq_lineNeighborFinset]

/-- One ordinary MPNN step on `L(G)`. -/
def lineMPNNStep
    (layer : ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (state : G.edgeSet → Hidden) : G.edgeSet → Hidden :=
  fun edge =>
    layer.update (state edge)
      (layer.aggregate (lineMessageMultiset G layer state edge))

/-- One ILG-1-GNN step on the root edges of `G`. -/
def rootEdgeILGStep
    (layer : ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (state : G.edgeSet → Hidden) : G.edgeSet → Hidden :=
  fun edge =>
    layer.update (state edge)
      (layer.aggregate (rootEdgeMessageMultiset G layer state edge))

/-- A single shared layer produces identical hidden states in the two
presentations. -/
theorem rootEdgeILGStep_eq_lineMPNNStep
    (layer : ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (state : G.edgeSet → Hidden) :
    rootEdgeILGStep G layer state = lineMPNNStep G layer state := by
  funext edge
  simp only [rootEdgeILGStep, lineMPNNStep]
  rw [rootEdgeMessageMultiset_eq_lineMessageMultiset]

/-! ## Layered runs and invariant readout -/

/-- Run an arbitrary sequence of line-graph MPNN layers.  Layer `n` is used
to pass from depth `n` to depth `n + 1`. -/
def lineMPNNRun
    (layers : ℕ → ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (initial : G.edgeSet → Hidden) : ℕ → G.edgeSet → Hidden
  | 0 => initial
  | n + 1 => lineMPNNStep G (layers n) (lineMPNNRun layers initial n)

/-- Run the same arbitrary sequence of layers in root-edge ILG form. -/
def rootEdgeILGRun
    (layers : ℕ → ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (initial : G.edgeSet → Hidden) : ℕ → G.edgeSet → Hidden
  | 0 => initial
  | n + 1 => rootEdgeILGStep G (layers n) (rootEdgeILGRun layers initial n)

/-- ILG-1-GNN and the corresponding MPNN on `L(G)` have identical hidden
states after every layer. -/
theorem rootEdgeILGRun_eq_lineMPNNRun
    (layers : ℕ → ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (initial : G.edgeSet → Hidden) (depth : ℕ) :
    rootEdgeILGRun G layers initial depth =
      lineMPNNRun G layers initial depth := by
  induction depth with
  | zero => rfl
  | succ n ih =>
      rw [rootEdgeILGRun, lineMPNNRun, ih,
        rootEdgeILGStep_eq_lineMPNNStep]

/-- The multiset of all final edge states.  A function of this multiset is
permutation invariant by construction. -/
def edgeStateMultiset (state : G.edgeSet → Hidden) : Multiset Hidden :=
  Finset.univ.1.map state

/-- The two presentations expose the same multiset of hidden states after
every depth. -/
theorem rootEdgeILG_stateMultiset_eq_lineMPNN
    (layers : ℕ → ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (initial : G.edgeSet → Hidden)
    (depth : ℕ) :
    edgeStateMultiset G (rootEdgeILGRun G layers initial depth) =
      edgeStateMultiset G (lineMPNNRun G layers initial depth) := by
  rw [rootEdgeILGRun_eq_lineMPNNRun]

/-- Every shared permutation-invariant graph readout agrees for root-edge
ILG and line-graph MPNN at every depth.  Invariance is enforced by giving the
readout the multiset of final states rather than an ordering of the edges. -/
theorem rootEdgeILG_readout_eq_lineMPNN
    (layers : ℕ → ExactMessagePassingLayer G.edgeSet Hidden Message Aggregate
      AdjacencyFeature)
    (initial : G.edgeSet → Hidden) (readout : Multiset Hidden → Output)
    (depth : ℕ) :
    readout (edgeStateMultiset G (rootEdgeILGRun G layers initial depth)) =
      readout (edgeStateMultiset G (lineMPNNRun G layers initial depth)) := by
  rw [rootEdgeILG_stateMultiset_eq_lineMPNN]

end ILGProof.Framework
