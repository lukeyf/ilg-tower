import ILGProof.VertexRefinement.Exact
import ILGProof.Framework.ILGOneGNN

/-!
# Direct ILG-1-WL is ordinary 1-WL on the line graph

This file treats the one-dimensional case separately from tuple refinement.
Direct ILG-1-WL colors root edges and aggregates over the distinct root edges
that share an endpoint.  Every update retains the old color together with the
literal multiset of neighboring colors, so the construction is collision
free.

The root-edge neighborhood was defined directly from endpoint incidence in
`ILGOneGNN`.  Here it is used to prove that direct ILG-1-WL and ordinary exact
vertex 1-WL on `G.lineGraph` have literally equal colors at every round.
Consequently their induced partitions, graph signatures, color
multiplicities, and cross-graph equivalence notions agree exactly.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.Framework

open ILGProof.VertexRefinement

universe u v w

variable {V : Type u} [Fintype V] [DecidableEq V]
variable (G : SimpleGraph V) [DecidableRel G.Adj]

noncomputable local instance directILGOneLineGraphAdjDecidable :
    DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

/-! ## One direct root-edge refinement step -/

/-- The exact multiset of colors on the distinct root edges sharing an
endpoint with `edge`. -/
def rootEdgeNeighborColorMultiset {C : Type v}
    (color : G.edgeSet -> C) (edge : G.edgeSet) : Multiset C :=
  (rootEdgeNeighborFinset G edge).val.map color

/-- Direct endpoint-incidence aggregation is the ordinary neighbor-color
multiset at the corresponding vertex of the line graph. -/
theorem rootEdgeNeighborColorMultiset_eq_lineGraph
    {C : Type v} (color : G.edgeSet -> C) (edge : G.edgeSet) :
    rootEdgeNeighborColorMultiset G color edge =
      neighborColorMultiset G.lineGraph color edge := by
  unfold rootEdgeNeighborColorMultiset neighborColorMultiset
  rw [rootEdgeNeighborFinset_eq_lineNeighborFinset]
  rfl

/-- One collision-free direct ILG-1-WL refinement step on root edges. -/
def exactRootEdgeRefinement {C : Type v}
    (color : G.edgeSet -> C) : G.edgeSet -> C × Multiset C :=
  fun edge => (color edge, rootEdgeNeighborColorMultiset G color edge)

/-- Equality after one direct ILG-1-WL round is literal equality of the old
color and of the complete neighboring-color multiset. -/
theorem exactRootEdgeRefinement_eq_iff
    {C : Type v} (color : G.edgeSet -> C) (edge other : G.edgeSet) :
    exactRootEdgeRefinement G color edge =
        exactRootEdgeRefinement G color other ↔
      color edge = color other ∧
        rootEdgeNeighborColorMultiset G color edge =
          rootEdgeNeighborColorMultiset G color other := by
  simp [exactRootEdgeRefinement]

/-- A direct root-edge refinement step is literally the ordinary exact
vertex-refinement step on the line graph. -/
theorem exactRootEdgeRefinement_eq_lineGraph
    {C : Type v} (color : G.edgeSet -> C) :
    exactRootEdgeRefinement G color =
      exactVertexRefinement G.lineGraph color := by
  funext edge
  apply Prod.ext
  · rfl
  · exact rootEdgeNeighborColorMultiset_eq_lineGraph G color edge

/-! ## Iteration and uniform initial colors -/

/-- Direct ILG-1-WL iterated for `t` rounds from an arbitrary shared initial
edge coloring. -/
def iteratedExactRootEdgeRefinement
    {C : Type v} [DecidableEq C] (initial : G.edgeSet -> C) :
    (t : Nat) -> G.edgeSet -> IteratedVertexColor C t
  | 0 => initial
  | t + 1 =>
      exactRootEdgeRefinement G
        (iteratedExactRootEdgeRefinement initial t)

/-- From every initial root-edge coloring, the direct and line-graph colors
are literally equal at every finite round. -/
theorem iteratedExactRootEdgeRefinement_eq_lineGraph
    {C : Type v} [DecidableEq C] (initial : G.edgeSet -> C) (t : Nat) :
    iteratedExactRootEdgeRefinement G initial t =
      iteratedExactRefinement G.lineGraph initial t := by
  induction t with
  | zero => rfl
  | succ t ih =>
      simp only [iteratedExactRootEdgeRefinement, iteratedExactRefinement]
      rw [ih, exactRootEdgeRefinement_eq_lineGraph]

/-- The uniform root-edge initial color used for unlabeled ILG-1-WL. -/
def directILGOneInitialColor : G.edgeSet -> Unit :=
  fun _ => ()

/-- Direct ILG and line-graph 1-WL use literally the same uniform initial
coloring. -/
theorem directILGOneInitialColor_eq_lineGraph :
    directILGOneInitialColor G = uniformInitialColor G.edgeSet :=
  rfl

/-- The round-`t` direct ILG-1-WL coloring of root edges. -/
abbrev directILGOneColor (t : Nat) :
    G.edgeSet -> IteratedVertexColor Unit t :=
  iteratedExactRootEdgeRefinement G (directILGOneInitialColor G) t

/-- The round-`t` ordinary 1-WL coloring of the line graph. -/
abbrev lineGraphOneWLColor (t : Nat) :
    G.edgeSet -> IteratedVertexColor Unit t :=
  iteratedExactRefinement G.lineGraph (uniformInitialColor G.edgeSet) t

/-- Uniform direct ILG-1-WL and ordinary 1-WL on `L(G)` have literally equal
coloring functions at every round. -/
theorem directILGOneColor_eq_lineGraph (t : Nat) :
    directILGOneColor G t = lineGraphOneWLColor G t := by
  rw [directILGOneColor, lineGraphOneWLColor,
    directILGOneInitialColor_eq_lineGraph,
    iteratedExactRootEdgeRefinement_eq_lineGraph]

/-! ## Partitions, signatures, and graph equivalence -/

/-- The direct and line-graph round-`t` colorings induce literally the same
finite equality relation, hence the same vertex partition. -/
theorem directILGOnePartition_eq_lineGraph (t : Nat) :
    vertexColorEqualityFinset (directILGOneColor G t) =
      vertexColorEqualityFinset (lineGraphOneWLColor G t) := by
  rw [directILGOneColor_eq_lineGraph]

/-- Partition-level formulation of the preceding literal equality. -/
theorem directILGOne_sameVertexPartition_lineGraph (t : Nat) :
    SameVertexPartition (directILGOneColor G t)
      (lineGraphOneWLColor G t) := by
  rw [directILGOneColor_eq_lineGraph]
  intro edge other
  rfl

/-- The graph-level multiset signature of direct ILG-1-WL at round `t`. -/
def directILGOneSignature (t : Nat) :
    Multiset (IteratedVertexColor Unit t) :=
  colorHistogram (directILGOneColor G t)

/-- The corresponding ordinary 1-WL signature of the line graph. -/
def lineGraphOneWLSignature (t : Nat) :
    Multiset (IteratedVertexColor Unit t) :=
  colorHistogram (lineGraphOneWLColor G t)

/-- Direct ILG-1-WL and line-graph 1-WL have equal complete graph signatures
at every round. -/
theorem directILGOneSignature_eq_lineGraph (t : Nat) :
    directILGOneSignature G t = lineGraphOneWLSignature G t := by
  unfold directILGOneSignature lineGraphOneWLSignature
  rw [directILGOneColor_eq_lineGraph]

/-- Every exact color has the same multiplicity in the direct and line-graph
presentations. -/
theorem directILGOneColorMultiplicity_eq_lineGraph
    (t : Nat) (color : IteratedVertexColor Unit t) :
    colorMultiplicity (directILGOneColor G t) color =
      colorMultiplicity (lineGraphOneWLColor G t) color := by
  rw [directILGOneColor_eq_lineGraph]

/-- Two root graphs are direct-ILG-1-WL equivalent when their literal
root-edge color signatures agree at every finite round. -/
def DirectILGOneEquivalent
    {X : Type v} {Y : Type w}
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    (R : SimpleGraph X) [DecidableRel R.Adj]
    (S : SimpleGraph Y) [DecidableRel S.Adj] : Prop :=
  forall t, directILGOneSignature R t = directILGOneSignature S t

/-- Graph-level direct ILG-1-WL equivalence is exactly ordinary unlabeled
1-WL equivalence of the two line graphs. -/
theorem directILGOneEquivalent_iff_lineGraph
    {X : Type v} {Y : Type w}
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    (R : SimpleGraph X) [DecidableRel R.Adj]
    (S : SimpleGraph Y) [DecidableRel S.Adj] :
    DirectILGOneEquivalent R S ↔
      GraphOneWLEquivalent R.lineGraph S.lineGraph := by
  constructor
  · intro h t
    change lineGraphOneWLSignature R t = lineGraphOneWLSignature S t
    rw [← directILGOneSignature_eq_lineGraph R t,
      ← directILGOneSignature_eq_lineGraph S t]
    exact h t
  · intro h t
    rw [directILGOneSignature_eq_lineGraph R t,
      directILGOneSignature_eq_lineGraph S t]
    exact h t

end ILGProof.Framework
