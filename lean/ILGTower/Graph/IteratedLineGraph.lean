import Mathlib.Combinatorics.SimpleGraph.LineGraph

/-!
# Finite simple graphs and iterated line graphs

The vertex type changes after every line-graph transformation.  Packaging a
finite simple graph together with its carrier type makes the iteration an
ordinary recursive definition while retaining the exact mathlib line graph
at every level.
-/

set_option autoImplicit false

namespace ILGTower

universe u v w

/-- A finite simple graph packaged with its vertex type. -/
structure FiniteSimpleGraph where
  Vertex : Type u
  graph : SimpleGraph Vertex
  vertexFintype : Fintype Vertex

namespace FiniteSimpleGraph

instance (G : FiniteSimpleGraph.{u}) : Fintype G.Vertex := G.vertexFintype

/-- The packaged line graph.  Its vertices are exactly the edges of `G`. -/
noncomputable def lineGraph (G : FiniteSimpleGraph.{u}) :
    FiniteSimpleGraph.{u} := by
  classical
  exact
    { Vertex := G.graph.edgeSet
      graph := G.graph.lineGraph
      vertexFintype := G.graph.fintypeEdgeSet }

@[simp]
theorem lineGraph_graph (G : FiniteSimpleGraph.{u}) :
    G.lineGraph.graph = G.graph.lineGraph := by
  classical
  rfl

/-- The `r`-fold line graph, with `r = 0` returning the root graph. -/
noncomputable def iteratedLineGraph (G : FiniteSimpleGraph.{u}) :
    Nat → FiniteSimpleGraph.{u}
  | 0 => G
  | r + 1 => (iteratedLineGraph G r).lineGraph

@[simp]
theorem iteratedLineGraph_zero (G : FiniteSimpleGraph.{u}) :
    G.iteratedLineGraph 0 = G := rfl

@[simp]
theorem iteratedLineGraph_succ (G : FiniteSimpleGraph.{u}) (r : Nat) :
    G.iteratedLineGraph (r + 1) = (G.iteratedLineGraph r).lineGraph := rfl

/-- Splitting a line depth into two stages is the same as iterating once. -/
theorem iteratedLineGraph_add (G : FiniteSimpleGraph.{u}) (r s : Nat) :
    G.iteratedLineGraph (r + s) =
      (G.iteratedLineGraph r).iteratedLineGraph s := by
  induction s with
  | zero => simp
  | succ s ih =>
      simpa only [Nat.add_succ, iteratedLineGraph_succ] using
        congrArg lineGraph ih

/-- Isomorphism of packaged graphs; carrier types may differ. -/
def Isomorphic (G : FiniteSimpleGraph.{u})
    (H : FiniteSimpleGraph.{v}) : Prop :=
  Nonempty (G.graph ≃g H.graph)

theorem isomorphic_refl (G : FiniteSimpleGraph.{u}) : G.Isomorphic G :=
  ⟨SimpleGraph.Iso.refl⟩

theorem Isomorphic.symm {G : FiniteSimpleGraph.{u}}
    {H : FiniteSimpleGraph.{v}} (h : G.Isomorphic H) : H.Isomorphic G := by
  rcases h with ⟨e⟩
  exact ⟨e.symm⟩

theorem Isomorphic.trans {G : FiniteSimpleGraph.{u}}
    {H : FiniteSimpleGraph.{v}} {K : FiniteSimpleGraph.{w}}
    (hGH : G.Isomorphic H) (hHK : H.Isomorphic K) : G.Isomorphic K := by
  rcases hGH with ⟨eGH⟩
  rcases hHK with ⟨eHK⟩
  exact ⟨eGH.trans eHK⟩

/-- A graph isomorphism induces an isomorphism of line graphs. -/
theorem Isomorphic.lineGraph {G : FiniteSimpleGraph.{u}}
    {H : FiniteSimpleGraph.{v}} (h : G.Isomorphic H) :
    G.lineGraph.Isomorphic H.lineGraph := by
  rcases h with ⟨e⟩
  exact ⟨e.lineGraph⟩

/-- Graph isomorphism is preserved at every line depth. -/
theorem Isomorphic.iteratedLineGraph {G : FiniteSimpleGraph.{u}}
    {H : FiniteSimpleGraph.{v}} (h : G.Isomorphic H) (r : Nat) :
    (G.iteratedLineGraph r).Isomorphic (H.iteratedLineGraph r) := by
  induction r with
  | zero => simpa using h
  | succ r ih => simpa using ih.lineGraph

end FiniteSimpleGraph

end ILGTower
