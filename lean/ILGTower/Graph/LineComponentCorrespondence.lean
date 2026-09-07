import ILGTower.Graph.LineGeometry
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite

/-!
# Connected components under the line-graph operation

Every connected component of `L(G)` comes from exactly one connected
component of `G` that contains an edge.  Isolated root vertices disappear,
and there is no other loss at the level of component carriers.

This module proves the statement directly for arbitrary simple graphs.  The
result is the graph-theoretic component correspondence used by the
disconnected Line-WL tower reduction; it does not assume any refinement or
coherent-algebra input.
-/

set_option autoImplicit false

namespace ILGTower
namespace LineComponentCorrespondence

open scoped Sym2

universe u

variable {V : Type u} (G : SimpleGraph V)

/-- The root connected component containing an edge.  We select one endpoint
of the unordered edge; `edgeRootComponent_eq_of_mem` proves that the result is
independent of this selection. -/
noncomputable def edgeRootComponent (e : G.edgeSet) : G.ConnectedComponent :=
  G.connectedComponentMk e.1.out.1

/-- Every endpoint of an edge belongs to its selected root component. -/
theorem edgeRootComponent_eq_of_mem (e : G.edgeSet) {v : V}
    (hv : v ∈ (e : Sym2 V)) :
    edgeRootComponent G e = G.connectedComponentMk v := by
  classical
  have houtEdge : G.Adj e.1.out.1 e.1.out.2 := by
    rw [← G.mem_edgeSet]
    simpa only [e.1.out_eq] using e.2
  have hvCases : v = e.1.out.1 ∨ v = e.1.out.2 := by
    have hrepr : (e : Sym2 V) = s(e.1.out.1, e.1.out.2) := e.1.out_eq.symm
    rw [hrepr, Sym2.mem_iff] at hv
    exact hv
  rcases hvCases with rfl | rfl
  · rfl
  · exact
      SimpleGraph.ConnectedComponent.connectedComponentMk_eq_of_adj houtEdge

/-- Adjacent line vertices come from the same root connected component. -/
theorem edgeRootComponent_eq_of_lineGraph_adj {e f : G.edgeSet}
    (hef : G.lineGraph.Adj e f) :
    edgeRootComponent G e = edgeRootComponent G f := by
  obtain ⟨_ne, v, hve, hvf⟩ :=
    SimpleGraph.lineGraph_adj_iff_exists.mp hef
  exact (edgeRootComponent_eq_of_mem G e hve).trans
    (edgeRootComponent_eq_of_mem G f hvf).symm

/-- The selected root component is constant along a line-graph walk. -/
theorem edgeRootComponent_eq_of_lineGraph_walk {e f : G.edgeSet}
    (p : G.lineGraph.Walk e f) :
    edgeRootComponent G e = edgeRootComponent G f := by
  induction p with
  | nil => rfl
  | cons hef p ih =>
      exact (edgeRootComponent_eq_of_lineGraph_adj G hef).trans ih

/-- Send a connected component of the line graph to its root component. -/
noncomputable def lineComponentToRootComponent :
    G.lineGraph.ConnectedComponent → G.ConnectedComponent :=
  SimpleGraph.ConnectedComponent.lift (edgeRootComponent G) fun _ _ p _ ↦
    edgeRootComponent_eq_of_lineGraph_walk G p

@[simp]
theorem lineComponentToRootComponent_mk (e : G.edgeSet) :
    lineComponentToRootComponent G (G.lineGraph.connectedComponentMk e) =
      edgeRootComponent G e :=
  rfl

/-- A root component is visible in the line graph exactly when it contains an
edge.  The witness is phrased through `edgeRootComponent`, avoiding an
arbitrary orientation of the edge. -/
def RootComponentHasEdge (C : G.ConnectedComponent) : Prop :=
  ∃ e : G.edgeSet, edgeRootComponent G e = C

/-- Root components that survive one line transformation. -/
abbrev EdgefulRootComponent :=
  {C : G.ConnectedComponent // RootComponentHasEdge G C}

/-- The component map, with its exact edge-containing codomain. -/
noncomputable def lineComponentToEdgefulRootComponent
    (C : G.lineGraph.ConnectedComponent) : EdgefulRootComponent G := by
  refine ⟨lineComponentToRootComponent G C, ?_⟩
  obtain ⟨e, rfl⟩ := C.exists_rep
  exact ⟨e, rfl⟩

@[simp]
theorem lineComponentToEdgefulRootComponent_mk (e : G.edgeSet) :
    lineComponentToEdgefulRootComponent G
        (G.lineGraph.connectedComponentMk e) =
      ⟨edgeRootComponent G e, ⟨e, rfl⟩⟩ :=
  rfl

/-- Two line components with the same root component are equal. -/
theorem lineComponentToRootComponent_injective :
    Function.Injective (lineComponentToRootComponent G) := by
  intro C D hCD
  induction C using SimpleGraph.ConnectedComponent.ind with
  | _ e =>
      induction D using SimpleGraph.ConnectedComponent.ind with
      | _ f =>
          apply SimpleGraph.ConnectedComponent.sound
          have hRoot :
              G.connectedComponentMk e.1.out.1 =
                G.connectedComponentMk f.1.out.1 := by
            simpa only [lineComponentToRootComponent_mk,
              edgeRootComponent] using hCD
          obtain ⟨p⟩ := SimpleGraph.ConnectedComponent.exact hRoot
          exact LineGeometry.lineGraph_reachable_of_walk p
            (Sym2.out_fst_mem e.1) (Sym2.out_fst_mem f.1)

/-- Every edge-containing root component is hit by a line component. -/
theorem lineComponentToEdgefulRootComponent_surjective :
    Function.Surjective (lineComponentToEdgefulRootComponent G) := by
  rintro ⟨C, hC⟩
  obtain ⟨e, he⟩ := hC
  refine ⟨G.lineGraph.connectedComponentMk e, ?_⟩
  apply Subtype.ext
  simpa only [lineComponentToEdgefulRootComponent_mk] using he

/-- **Line-component correspondence.**  Connected components of `L(G)` are
canonically equivalent to the connected components of `G` containing at
least one edge.  In particular, isolated root components are precisely the
components omitted by the line transform. -/
noncomputable def lineComponentEquivEdgefulRootComponent :
    G.lineGraph.ConnectedComponent ≃ EdgefulRootComponent G :=
  Equiv.ofBijective (lineComponentToEdgefulRootComponent G) ⟨
    fun _ _ h ↦ lineComponentToRootComponent_injective G
      (congrArg Subtype.val h),
    lineComponentToEdgefulRootComponent_surjective G⟩

end LineComponentCorrespondence
end ILGTower
