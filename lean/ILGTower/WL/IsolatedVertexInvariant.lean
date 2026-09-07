import ILGTower.Theorem.Statement
import ILGProof.PairRefinement.GraphInvariants
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite

/-!
# Isolated vertices under stable paper-3-WL

Stable paper-3-WL is already bridged in `ILGProof` to exact pair
refinement.  Exact pair refinement supplies a bijection of the vertex sets
that preserves every vertex degree.  This module records that consequence at
the packaged tower interface and then restricts the bijection to isolated
vertices and to the corresponding singleton connected components.

The vertex bijection below is not asserted to preserve adjacency: doing so
would incorrectly make ordinary 3-WL a complete graph-isomorphism test.  Its
checked content is precisely preservation of the degree multiset, which is
enough for the isolated-vertex part of the disconnected tower reduction.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower
namespace IsolatedVertexInvariant

open ILGProof.Framework
open ILGProof.PairRefinement

universe u v w

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- Exact pair-refinement equivalence extracted from stable paper-3-WL. -/
theorem exactPairEquivalent_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    ExactGraphPairRefinementEquivalent G.graph H.graph := by
  apply pairRefinementEquivalent_of_tupleThreeEquivalent
  exact (stableGraphTupleRefinementEquivalent_iff_exact
    G.graph H.graph).1 h

/-- The canonical degree-preserving vertex bijection supplied by the exact
pair-refinement bridge.  It is deliberately not called a graph isomorphism. -/
noncomputable def degreePreservingVertexEquiv
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) : G.Vertex ≃ H.Vertex :=
  graphVertexEquiv G.graph H.graph
    (exactPairEquivalent_of_threeWLEquivalent h)

/-- The extracted vertex bijection preserves every individual degree. -/
@[simp]
theorem degreePreservingVertexEquiv_degree_eq
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) (x : G.Vertex) :
    H.graph.degree (degreePreservingVertexEquiv h x) = G.graph.degree x := by
  classical
  exact graphVertexEquiv_degree_eq G.graph H.graph
    (exactPairEquivalent_of_threeWLEquivalent h) x

/-- The multiset of vertex degrees of a packaged finite graph. -/
noncomputable def vertexDegreeMultiset (G : FiniteSimpleGraph.{u}) :
    Multiset Nat :=
  (Finset.univ : Finset G.Vertex).val.map fun x ↦ G.graph.degree x

/-- Stable paper-3-WL preserves the complete multiset of vertex degrees. -/
theorem vertexDegreeMultiset_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    vertexDegreeMultiset G = vertexDegreeMultiset H := by
  classical
  let e : G.Vertex ≃ H.Vertex := degreePreservingVertexEquiv h
  unfold vertexDegreeMultiset
  rw [← Multiset.map_univ_val_equiv e]
  simp only [Multiset.map_map, Function.comp_apply]
  apply Multiset.map_congr rfl
  intro x _hx
  exact (degreePreservingVertexEquiv_degree_eq h x).symm

/-- Equivalently, stable paper-3-WL preserves the multiplicity of every
degree value. -/
theorem degreeMultiplicity_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) (d : Nat) :
    degreeMultiplicity G.graph d = degreeMultiplicity H.graph d := by
  classical
  exact degreeMultiplicity_eq_of_exactGraphPairRefinementEquivalent
    G.graph H.graph (exactPairEquivalent_of_threeWLEquivalent h) d

/-- Vertices with no neighbours. -/
abbrev IsolatedVertex (G : FiniteSimpleGraph.{u}) :=
  {x : G.Vertex // G.graph.IsIsolated x}

noncomputable instance isolatedVertexFintype
    (G : FiniteSimpleGraph.{u}) : Fintype (IsolatedVertex G) :=
  Fintype.ofFinite _

/-- The degree-preserving vertex bijection carries isolated vertices exactly
to isolated vertices. -/
theorem degreePreservingVertexEquiv_isIsolated_iff
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) (x : G.Vertex) :
    H.graph.IsIsolated (degreePreservingVertexEquiv h x) ↔
      G.graph.IsIsolated x := by
  classical
  rw [← H.graph.degree_eq_zero, ← G.graph.degree_eq_zero,
    degreePreservingVertexEquiv_degree_eq]

/-- Stable paper-3-WL restricts to an exact bijection of isolated vertices. -/
noncomputable def isolatedVertexEquiv
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) : IsolatedVertex G ≃ IsolatedVertex H :=
  (degreePreservingVertexEquiv h).subtypeEquiv fun x ↦
    (degreePreservingVertexEquiv_isIsolated_iff h x).symm

/-- In particular, stable paper-3-WL preserves the number of isolated
vertices. -/
theorem card_isolatedVertex_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    Fintype.card (IsolatedVertex G) = Fintype.card (IsolatedVertex H) :=
  Fintype.card_congr (isolatedVertexEquiv h)

/-- Send an isolated vertex to its (necessarily singleton) connected
component. -/
def isolatedVertexComponentMap (G : FiniteSimpleGraph.{u}) :
    IsolatedVertex G → G.graph.ConnectedComponent :=
  fun x ↦ G.graph.connectedComponentMk x.1

/-- The connected components represented by isolated vertices.  This is the
precise component-level notion that disappears under the line transform. -/
abbrev IsolatedConnectedComponent (G : FiniteSimpleGraph.{u}) :=
  Set.range (isolatedVertexComponentMap G)

noncomputable instance isolatedConnectedComponentFintype
    (G : FiniteSimpleGraph.{u}) : Fintype (IsolatedConnectedComponent G) :=
  Fintype.ofFinite _

/-- Distinct isolated vertices lie in distinct connected components. -/
theorem isolatedVertexComponentMap_injective (G : FiniteSimpleGraph.{u}) :
    Function.Injective (isolatedVertexComponentMap G) := by
  intro x y hcomponent
  apply Subtype.ext
  by_contra hxy
  have hreachable : G.graph.Reachable x.1 y.1 :=
    SimpleGraph.ConnectedComponent.exact hcomponent
  exact SimpleGraph.not_reachable_of_left_degree_zero hxy
    (SimpleGraph.IsIsolated.degree_eq_zero G.graph x.1 x.2) hreachable

/-- Isolated vertices are canonically equivalent to isolated connected
components. -/
noncomputable def isolatedVertexComponentEquiv (G : FiniteSimpleGraph.{u}) :
    IsolatedVertex G ≃ IsolatedConnectedComponent G :=
  Equiv.ofInjective (isolatedVertexComponentMap G)
    (isolatedVertexComponentMap_injective G)

/-- Stable paper-3-WL therefore gives an exact bijection of the isolated
connected components, not merely equality of their counts. -/
noncomputable def isolatedConnectedComponentEquiv
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    IsolatedConnectedComponent G ≃ IsolatedConnectedComponent H :=
  (isolatedVertexComponentEquiv G).symm |>.trans <|
    (isolatedVertexEquiv h).trans (isolatedVertexComponentEquiv H)

/-- Stable paper-3-WL preserves the number of isolated connected
components. -/
theorem card_isolatedConnectedComponent_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    Fintype.card (IsolatedConnectedComponent G) =
      Fintype.card (IsolatedConnectedComponent H) := by
  classical
  exact Fintype.card_congr (isolatedConnectedComponentEquiv h)

/-- The all-depth tower hypothesis contains the root-depth invariant above. -/
theorem vertexDegreeMultiset_eq_of_allDepthThreeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) :
    vertexDegreeMultiset G = vertexDegreeMultiset H :=
  vertexDegreeMultiset_eq_of_threeWLEquivalent
    ((levelThreeWLEquivalent_zero G H).1 (h 0))

/-- All-depth tower equivalence gives the same exact isolated-component
bijection already at root depth. -/
noncomputable def isolatedConnectedComponentEquiv_of_allDepth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) :
    IsolatedConnectedComponent G ≃ IsolatedConnectedComponent H :=
  isolatedConnectedComponentEquiv
    ((levelThreeWLEquivalent_zero G H).1 (h 0))

/-- All-depth tower equivalence preserves the isolated-component count
already at depth zero. -/
theorem card_isolatedConnectedComponent_eq_of_allDepthThreeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) :
    Fintype.card (IsolatedConnectedComponent G) =
      Fintype.card (IsolatedConnectedComponent H) :=
  Fintype.card_congr (isolatedConnectedComponentEquiv_of_allDepth h)

end IsolatedVertexInvariant
end ILGTower
