import ILGTower.Algebra.CoherentPredicateTransport
import ILGTower.Algebra.DistanceTerm
import ILGTower.Combinatorics.NestedMatching
import ILGTower.Graph.LineComponentCorrespondence
import ILGTower.Graph.NonprolificRigidity
import ILGTower.WL.IsolatedVertexInvariant
import ILGProof.PairRefinement.StablePairBridge
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite

/-!
# Connected-component parabolics under stable paper-3-WL

This file develops the disconnected-graph interface needed by the Line-WL
tower proof.  The first layer is unconditional: finite reachability is one
fixed coherent term, so the stable-pair basis bridge transports the connected
component equivalence relation.  The component carrier is then packaged as a
finite simple graph, with no choice of a representative vertex.

The later lemmas keep multiplicities visible.  A diagonal stable fiber can
meet several isomorphic coherent components; consequently a vertex bijection
chosen independently inside each color fiber need not preserve components.
We therefore count fiber slices component by component before selecting any
matching.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower
namespace ComponentParabolicMatching

open scoped BigOperators Sym2
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.DistanceTerm
open _root_.ILGTower.NonprolificClassification
open _root_.ILGTower.LineComponentCorrespondence
open _root_.ILGTower.IsolatedVertexInvariant

universe u v w z

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Finite reachability as one coherent parabolic -/

/-- On a finite graph, a reachable pair has a path shorter than the number
of vertices, hence a walk of length at most that number.  The reverse
implication is immediate.  The statement is valid on the empty graph because
there are no pairs to consider. -/
theorem within_card_iff_reachable
    {X : Type u} [Fintype X] (G : SimpleGraph X) (x y : X) :
    Within G (Fintype.card X) x y ↔ G.Reachable x y := by
  constructor
  · rintro ⟨p, _hp⟩
    exact p.reachable
  · intro hxy
    obtain ⟨p, hp, _hlen⟩ := hxy.exists_path_of_dist
    exact ⟨p, (Nat.le_of_lt hp.length_lt)⟩

/-- The bounded-walk coherent term at the carrier cardinality is exactly the
connected-component equivalence relation. -/
theorem connectivityTerm_matrix
    {X : Type u} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] :
    CoherentTerm.matrixEval G.Adj
        (withinTerm (Fintype.card X)) =
      predicateMatrix G.Reachable := by
  rw [withinTerm_matrix]
  ext x y
  have hiff := within_card_iff_reachable G x y
  by_cases hxy : Within G (Fintype.card X) x y
  · have hr := hiff.mp hxy
    simp [predicateMatrix, hxy, hr]
  · have hr : ¬G.Reachable x y := fun h ↦ hxy (hiff.mpr h)
    simp [predicateMatrix, hxy, hr]

/-- Equality of the stable color of two pairs forces equality of their
reachability status.  Thus connectedness is a union of stable relations. -/
theorem reachableCompatible
    {X C : Type*} [Fintype X] [Fintype C]
    [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (P : StablePairPartition X C)
    (K : CoherentTerm.EvaluationContext P G.Adj) :
    PairPredicateCompatible P G.Reachable := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  have hentry := P.coherentAlgebra_entry_eq_of_color_eq
    (CoherentTerm.eval K (withinTerm (Fintype.card X))).property hcolor
  rw [CoherentTerm.eval_coe, connectivityTerm_matrix] at hentry
  by_cases hxy : G.Reachable x y <;>
    by_cases hxy' : G.Reachable x' y' <;>
      simp_all [predicateMatrix]

/-- Stable paper-3-WL supplies a basis-algebra bridge that transports the
literal connected-component equivalence relation.  The equality of carrier
orders is derived from the same refinement hypothesis, so both sides use the
same finite coherent expression. -/
theorem exists_basisBridge_reachabilityTransport
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    ∃ (e : CommonGraphStableColorLeft G.graph H.graph ≃
        CommonGraphStableColorRight G.graph H.graph)
      (B : BasisAlgebraBridge
        (commonStablePartitionLeft (graphInitialColor G.graph)
          (graphInitialColor H.graph))
        (commonStablePartitionRight (graphInitialColor G.graph)
          (graphInitialColor H.graph))
        G.graph.Adj H.graph.Adj e),
      PredicateTransport B.toAlgebraicColorEquiv
        G.graph.Reachable H.graph.Reachable := by
  classical
  let P := commonStablePartitionLeft (graphInitialColor G.graph)
    (graphInitialColor H.graph)
  let Q := commonStablePartitionRight (graphInitialColor G.graph)
    (graphInitialColor H.graph)
  have hPair := IsolatedVertexInvariant.exactPairEquivalent_of_threeWLEquivalent h
  obtain ⟨e, B⟩ :=
    (exactGraphPairRefinementEquivalent_iff_basisAlgebraBridge
      G.graph H.graph).1 hPair
  have hcard : Fintype.card G.Vertex = Fintype.card H.Vertex :=
    card_eq_of_exactGraphPairRefinementEquivalent G.graph H.graph hPair
  have hMap :
      basisLinearEquiv P Q e
          (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
            (withinTerm (Fintype.card G.Vertex))) =
        CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
          (withinTerm (Fintype.card H.Vertex)) := by
    rw [← hcard]
    exact CoherentTerm.BasisAlgebraBridge.map_eval B
      (withinTerm (Fintype.card G.Vertex))
  have hCompatP : PairPredicateCompatible P G.graph.Reachable :=
    reachableCompatible G.graph P
      (CoherentTerm.sourceEvaluationContext B)
  have hCompatQ : PairPredicateCompatible Q H.graph.Reachable :=
    reachableCompatible H.graph Q
      (CoherentTerm.targetEvaluationContext B)
  have hEvalP :
      CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (withinTerm (Fintype.card G.Vertex)) =
        P.coherentPredicate G.graph.Reachable := by
    apply Subtype.ext
    rw [CoherentTerm.eval_coe, connectivityTerm_matrix,
      P.coherentPredicate_coe G.graph.Reachable hCompatP]
  have hEvalQ :
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
          (withinTerm (Fintype.card H.Vertex)) =
        Q.coherentPredicate H.graph.Reachable := by
    apply Subtype.ext
    rw [CoherentTerm.eval_coe, connectivityTerm_matrix,
      Q.coherentPredicate_coe H.graph.Reachable hCompatQ]
  rw [hEvalP, hEvalQ] at hMap
  refine ⟨e, B, ?_⟩
  apply Algebra.CoherentPredicateTransport.predicateTransport_of_coherentLinearEquiv_map
    P Q B.toAlgebraicColorEquiv G.graph.Reachable H.graph.Reachable
    hCompatP hCompatQ
  simpa only [BasisAlgebraBridge.toAlgebraicColorEquiv,
    AlgebraicColorEquiv.coherentLinearEquiv] using hMap

/-! ## Packaged connected components -/

/-- A connected component, with its exact induced graph, as a packaged
finite simple graph. -/
def componentGraph (G : FiniteSimpleGraph.{u})
    (C : G.graph.ConnectedComponent) : FiniteSimpleGraph.{u} where
  Vertex := C
  graph := C.toSimpleGraph
  vertexFintype := Fintype.ofFinite C

theorem componentGraph_connected (G : FiniteSimpleGraph.{u})
    (C : G.graph.ConnectedComponent) :
    (componentGraph G C).graph.Connected :=
  C.connected_toSimpleGraph

@[simp]
theorem componentGraph_adj_iff (G : FiniteSimpleGraph.{u})
    (C : G.graph.ConnectedComponent) (x y : C) :
    (componentGraph G C).graph.Adj x y ↔ G.graph.Adj x.1 y.1 :=
  Iff.rfl

/-! ## Naturality of component restriction under the line graph -/

/-- The line component canonically corresponding to an edgeful root
component. -/
noncomputable def correspondingLineComponent
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (hK : RootComponentHasEdge G.graph K) :
    G.graph.lineGraph.ConnectedComponent :=
  (lineComponentEquivEdgefulRootComponent G.graph).symm ⟨K, hK⟩

/-- Ambient inclusion of the edges of an induced component, lifted to an
induced embedding of line graphs. -/
noncomputable def componentLineAmbientEmbedding
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent) :
    (componentGraph G K).lineGraph.graph ↪g G.graph.lineGraph :=
  (SimpleGraph.Copy.induce G.graph K.supp).toLineGraphEmbedding

@[simp]
theorem componentLineAmbientEmbedding_val
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (a : (componentGraph G K).lineGraph.Vertex) :
    (componentLineAmbientEmbedding G K a).1 =
      Sym2.map Subtype.val a.1 :=
  rfl

/-- Every edge coming from `K` has ambient root component exactly `K`. -/
theorem edgeRootComponent_componentLineAmbientEmbedding
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (a : (componentGraph G K).lineGraph.Vertex) :
    edgeRootComponent G.graph (componentLineAmbientEmbedding G K a) = K := by
  let v : K := a.1.out.1
  have hv : v.1 ∈ (componentLineAmbientEmbedding G K a).1 := by
    rw [componentLineAmbientEmbedding_val, Sym2.mem_map]
    exact ⟨v, Sym2.out_fst_mem a.1, rfl⟩
  calc
    edgeRootComponent G.graph (componentLineAmbientEmbedding G K a) =
        G.graph.connectedComponentMk v.1 :=
      edgeRootComponent_eq_of_mem G.graph
        (componentLineAmbientEmbedding G K a) hv
    _ = K := v.2

/-- The ambient image of every component edge lies in the canonically
corresponding line component. -/
theorem componentLineAmbientEmbedding_mem_corresponding
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (hK : RootComponentHasEdge G.graph K)
    (a : (componentGraph G K).lineGraph.Vertex) :
    (componentLineAmbientEmbedding G K a : G.lineGraph.Vertex) ∈
      correspondingLineComponent G K hK := by
  change G.graph.lineGraph.connectedComponentMk
      (componentLineAmbientEmbedding G K a) =
        correspondingLineComponent G K hK
  apply (lineComponentEquivEdgefulRootComponent G.graph).injective
  change (lineComponentEquivEdgefulRootComponent G.graph)
      (G.graph.lineGraph.connectedComponentMk
        (componentLineAmbientEmbedding G K a)) =
    (lineComponentEquivEdgefulRootComponent G.graph)
      ((lineComponentEquivEdgefulRootComponent G.graph).symm ⟨K, hK⟩)
  rw [(lineComponentEquivEdgefulRootComponent G.graph).apply_symm_apply]
  apply Subtype.ext
  change edgeRootComponent G.graph
    (componentLineAmbientEmbedding G K a) = K
  exact edgeRootComponent_componentLineAmbientEmbedding G K a

/-- Restrict the ambient line embedding to the corresponding connected
component. -/
noncomputable def componentLineCorrespondingEmbedding
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (hK : RootComponentHasEdge G.graph K) :
    (componentGraph G K).lineGraph.graph ↪g
      (componentGraph G.lineGraph
        (correspondingLineComponent G K hK)).graph where
  toFun a := ⟨componentLineAmbientEmbedding G K a,
    componentLineAmbientEmbedding_mem_corresponding G K hK a⟩
  inj' a b hab := by
    apply (componentLineAmbientEmbedding G K).injective
    exact congrArg Subtype.val hab
  map_rel_iff' := by
    intro a b
    exact (componentLineAmbientEmbedding G K).map_rel_iff

/-- The restricted line embedding is onto: an ambient edge in the
corresponding line component has both endpoints in the root component. -/
theorem componentLineCorrespondingEmbedding_surjective
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (hK : RootComponentHasEdge G.graph K) :
    Function.Surjective (componentLineCorrespondingEmbedding G K hK) := by
  intro f
  let C := correspondingLineComponent G K hK
  have hCmap : lineComponentToRootComponent G.graph C = K := by
    have h := congrArg Subtype.val
      ((lineComponentEquivEdgefulRootComponent G.graph).apply_symm_apply
        ⟨K, hK⟩)
    exact h
  have hroot : edgeRootComponent G.graph f.1 = K := by
    calc
      edgeRootComponent G.graph f.1 =
          lineComponentToRootComponent G.graph
            (G.lineGraph.graph.connectedComponentMk f.1) := rfl
      _ = lineComponentToRootComponent G.graph C := by
        rw [show G.lineGraph.graph.connectedComponentMk f.1 = C from f.2]
      _ = K := hCmap
  let x : G.Vertex := f.1.1.out.1
  let y : G.Vertex := f.1.1.out.2
  have hxEdge : x ∈ (f.1.1 : Sym2 G.Vertex) := Sym2.out_fst_mem _
  have hyEdge : y ∈ (f.1.1 : Sym2 G.Vertex) := Sym2.out_snd_mem _
  have hxK : x ∈ K := by
    change G.graph.connectedComponentMk x = K
    exact (edgeRootComponent_eq_of_mem G.graph f.1 hxEdge).symm.trans hroot
  have hyK : y ∈ K := by
    change G.graph.connectedComponentMk y = K
    exact (edgeRootComponent_eq_of_mem G.graph f.1 hyEdge).symm.trans hroot
  let xK : K := ⟨x, hxK⟩
  let yK : K := ⟨y, hyK⟩
  have hxyG : G.graph.Adj x y := by
    rw [← G.graph.mem_edgeSet]
    simpa only [x, y, f.1.1.out_eq] using f.1.2
  have hxyK : K.toSimpleGraph.Adj xK yK :=
    (K.toSimpleGraph_adj hxK hyK).2 hxyG
  let a : (componentGraph G K).lineGraph.Vertex :=
    ⟨s(xK, yK), (K.toSimpleGraph.mem_edgeSet).2 hxyK⟩
  refine ⟨a, ?_⟩
  apply Subtype.ext
  apply Subtype.ext
  change Sym2.map Subtype.val s(xK, yK) = f.1.1
  rw [Sym2.map_mk]
  exact f.1.1.out_eq

/-- **Component-line naturality.**  The line graph of an induced edgeful
component is isomorphic to the induced graph on its corresponding ambient
line component. -/
noncomputable def componentLineCorrespondingIso
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (hK : RootComponentHasEdge G.graph K) :
    (componentGraph G K).lineGraph.graph ≃g
      (componentGraph G.lineGraph
        (correspondingLineComponent G K hK)).graph := by
  let f := componentLineCorrespondingEmbedding G K hK
  let e := Equiv.ofBijective f
    ⟨f.injective, componentLineCorrespondingEmbedding_surjective G K hK⟩
  exact
    { __ := e
      map_rel_iff' := by
        intro a b
        exact f.map_rel_iff }

/-- Packaged isomorphism form of component-line naturality. -/
theorem componentLine_isomorphic_corresponding
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (hK : RootComponentHasEdge G.graph K) :
    (componentGraph G K).lineGraph.Isomorphic
      (componentGraph G.lineGraph
        (correspondingLineComponent G K hK)) :=
  ⟨componentLineCorrespondingIso G K hK⟩

/-- A component contains a diagonal stable fiber if it contains one vertex
of that fiber. -/
def ComponentContainsFiber
    {X C : Type*} [Fintype X] [DecidableEq C]
    (G : SimpleGraph X) (P : StablePairPartition X C)
    (K : G.ConnectedComponent) (alpha : FiberColor P) : Prop :=
  ∃ x : X, x ∈ K ∧ P.vertexColor x = alpha.1

/-- The vertices in a prescribed diagonal fiber lying in one component. -/
abbrev ComponentFiberSlice
    {X C : Type*} [Fintype X] [DecidableEq C]
    (G : SimpleGraph X) (P : StablePairPartition X C)
    (K : G.ConnectedComponent) (alpha : FiberColor P) :=
  {x : X // x ∈ K ∧ P.vertexColor x = alpha.1}

noncomputable instance componentFiberSliceFintype
    {X C : Type*} [Fintype X] [DecidableEq C]
    (G : SimpleGraph X) (P : StablePairPartition X C)
    (K : G.ConnectedComponent) (alpha : FiberColor P) :
    Fintype (ComponentFiberSlice G P K alpha) :=
  Fintype.ofFinite _

/-- Component membership is exactly root reachability. -/
theorem mem_component_iff_reachable
    {X : Type*} (G : SimpleGraph X)
    (K : G.ConnectedComponent) {x y : X} (hx : x ∈ K) :
    y ∈ K ↔ G.Reachable x y := by
  change G.connectedComponentMk x = K at hx
  change G.connectedComponentMk y = K ↔ G.Reachable x y
  constructor
  · intro hy
    exact SimpleGraph.ConnectedComponent.exact (hx.trans hy.symm)
  · intro hxy
    exact (SimpleGraph.ConnectedComponent.sound hxy).symm.trans hx

/-! ## Fiber groups inside the reachability parabolic -/

section FiberGroups

variable {X C : Type*} [Fintype X] [Fintype C]
variable [DecidableEq X] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition X C)

noncomputable local instance componentCarrierFintype
    (K : G.ConnectedComponent) : Fintype K :=
  Fintype.ofFinite _

/-- A stable relation lies in the component parabolic when one (hence every)
pair carrying it is reachable. -/
def IsReachableColor (rho : C) : Prop :=
  G.Reachable (P.representative rho).1 (P.representative rho).2

/-- Compatibility turns the representative definition into the expected
pointwise characterization. -/
theorem reachable_iff_isReachableColor
    (hReach : PairPredicateCompatible P G.Reachable) (x y : X) :
    G.Reachable x y ↔ IsReachableColor G P (P.color x y) := by
  exact P.predicate_iff_isPredicateColor G.Reachable hReach x y

/-- Two diagonal fibers cohabit a connected component precisely when a
reachable stable relation runs between them. -/
def FiberCohabits
    (hEq : EqualityCompatible P) (alpha beta : FiberColor P) : Prop :=
  ∃ rho : C, IsReachableColor G P rho ∧
    P.sourceFiberColor hEq rho = alpha ∧
    P.targetFiberColor hEq rho = beta

/-- A reachable stable relation is realized from every vertex in its source
fiber.  The resulting target remains in the same connected component. -/
theorem exists_color_target_in_component
    (hSwap : SwapCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) (rho : C)
    (hrho : IsReachableColor G P rho)
    {x : X} (hxK : x ∈ K)
    (hx : P.vertexColor x = P.sourceColor rho) :
    ∃ y : X, y ∈ K ∧ P.color x y = rho := by
  classical
  have hpos := P.outValency_pos hSwap rho
  rw [P.outValency_eq_card hSwap rho x hx] at hpos
  rw [Finset.card_pos] at hpos
  obtain ⟨y, hy⟩ := hpos
  have hcolor : P.color x y = rho := (Finset.mem_filter.mp hy).2
  have hreachable : G.Reachable x y := by
    apply (reachable_iff_isReachableColor G P hReach x y).mpr
    simpa only [hcolor] using hrho
  exact ⟨y, (mem_component_iff_reachable G K hxK).2 hreachable, hcolor⟩

/-- If a component contains one fiber in a cohabiting pair, it contains the
other. -/
theorem componentContainsFiber_of_fiberCohabits
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) {alpha beta : FiberColor P}
    (hK : ComponentContainsFiber G P K alpha)
    (hab : FiberCohabits G P hEq alpha beta) :
    ComponentContainsFiber G P K beta := by
  rcases hK with ⟨x, hxK, hxalpha⟩
  rcases hab with ⟨rho, hrho, hsource, htarget⟩
  have hxsource : P.vertexColor x = P.sourceColor rho := by
    have := congrArg Subtype.val hsource
    simpa only [sourceFiberColor_val, hxalpha] using this.symm
  obtain ⟨y, hyK, hxy⟩ := exists_color_target_in_component
    G P hSwap hReach K rho hrho hxK hxsource
  refine ⟨y, hyK, ?_⟩
  have hyTarget := P.targetColor_color hEq x y
  have ht := congrArg Subtype.val htarget
  calc
    P.vertexColor y = P.targetColor (P.color x y) := hyTarget.symm
    _ = P.targetColor rho := congrArg P.targetColor hxy
    _ = beta.1 := by simpa only [targetFiberColor_val] using ht

/-- The number of vertices of `alpha` in any component containing it,
expressed only through stable relation data. -/
def fiberSliceSize
    (hEq : EqualityCompatible P) (alpha : FiberColor P) : Nat :=
  ∑ rho : C,
    @ite Nat (IsReachableColor G P rho ∧
        P.sourceFiberColor hEq rho = alpha ∧
        P.targetFiberColor hEq rho = alpha) (Classical.propDecidable _) (
      P.outValency rho
    ) 0

/-- Every component containing a fixed diagonal fiber contains the same
number of vertices of that fiber.  This is the multiplicity statement that
prevents an arbitrary degree-preserving vertex bijection from being used in
place of parabolic calculus. -/
theorem card_componentFiberSlice_eq_fiberSliceSize
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha) :
    Fintype.card (ComponentFiberSlice G P K alpha) =
      fiberSliceSize (G := G) (P := P) hEq alpha := by
  classical
  rcases hK with ⟨x, hxK, hxalpha⟩
  let s : Finset X := Finset.univ.filter fun y ↦
    y ∈ K ∧ P.vertexColor y = alpha.1
  have hcardSlice :
      Fintype.card (ComponentFiberSlice G P K alpha) = s.card := by
    simpa [s, ComponentFiberSlice] using
      (Fintype.card_subtype
        (fun y : X ↦ y ∈ K ∧ P.vertexColor y = alpha.1))
  rw [hcardSlice]
  have hpartition :
      s.card = ∑ rho : C, (s.filter fun y ↦ P.color x y = rho).card := by
    simpa using
      (Finset.card_eq_sum_card_fiberwise
        (s := s) (t := Finset.univ) (f := fun y ↦ P.color x y)
        (by intro y _; simp))
  rw [hpartition, fiberSliceSize]
  apply Finset.sum_congr rfl
  intro rho _
  by_cases hgood : IsReachableColor G P rho ∧
      P.sourceFiberColor hEq rho = alpha ∧
      P.targetFiberColor hEq rho = alpha
  · rw [if_pos hgood]
    have hsource : P.sourceColor rho = alpha.1 := by
      simpa only [sourceFiberColor_val] using congrArg Subtype.val hgood.2.1
    have htarget : P.targetColor rho = alpha.1 := by
      simpa only [targetFiberColor_val] using congrArg Subtype.val hgood.2.2
    have hfilter :
        s.filter (fun y ↦ P.color x y = rho) =
          Finset.univ.filter (fun y ↦ P.color x y = rho) := by
      ext y
      simp only [s, Finset.mem_filter, Finset.mem_univ, true_and]
      constructor
      · exact fun hy ↦ hy.2
      · intro hxy
        have hreach : G.Reachable x y := by
          apply (reachable_iff_isReachableColor G P hReach x y).mpr
          simpa only [hxy] using hgood.1
        have hyK := (mem_component_iff_reachable G K hxK).2 hreach
        have hyalpha : P.vertexColor y = alpha.1 := by
          calc
            P.vertexColor y = P.targetColor (P.color x y) :=
              (P.targetColor_color hEq x y).symm
            _ = P.targetColor rho := congrArg P.targetColor hxy
            _ = alpha.1 := htarget
        exact ⟨⟨hyK, hyalpha⟩, hxy⟩
    rw [hfilter]
    symm
    apply P.outValency_eq_card hSwap rho x
    exact hxalpha.trans hsource.symm
  · rw [if_neg hgood]
    apply Finset.card_eq_zero.mpr
    apply Finset.eq_empty_of_forall_notMem
    intro y hy
    simp only [Finset.mem_filter, s, Finset.mem_univ, true_and] at hy
    apply hgood
    have hreach : G.Reachable x y :=
      (mem_component_iff_reachable G K hxK).1 hy.1.1
    refine ⟨?_,
      ?_, ?_⟩
    · simpa only [hy.2] using
        (reachable_iff_isReachableColor G P hReach x y).mp hreach
    · apply Subtype.ext
      change P.sourceColor rho = alpha.1
      calc
        P.sourceColor rho = P.sourceColor (P.color x y) :=
          congrArg P.sourceColor hy.2.symm
        _ = P.vertexColor x := P.sourceColor_color hEq x y
        _ = alpha.1 := hxalpha
    · apply Subtype.ext
      change P.targetColor rho = alpha.1
      calc
        P.targetColor rho = P.targetColor (P.color x y) :=
          congrArg P.targetColor hy.2.symm
        _ = P.vertexColor y := P.targetColor_color hEq x y
        _ = alpha.1 := hy.1.2

end FiberGroups

/-! ## Transport and multiplicity of fiber groups -/

section FiberTransport

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y]
variable [DecidableEq C] [DecidableEq D]
variable {G : SimpleGraph X} {H : SimpleGraph Y}
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {e : C ≃ D}

/-- Reachable stable colors are carried exactly to reachable stable colors. -/
theorem isReachableColor_iff_of_transport
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable) (rho : C) :
    IsReachableColor G P rho ↔ IsReachableColor H Q (e rho) :=
  T.representative_iff rho

/-- The bridge transports the cohabitation relation on diagonal fibers. -/
theorem fiberCohabits_iff
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (alpha beta : FiberColor P) :
    FiberCohabits G P B.equalityCompatibleP alpha beta ↔
      FiberCohabits H Q B.equalityCompatibleQ
        (B.fiberColorEquiv alpha) (B.fiberColorEquiv beta) := by
  constructor
  · rintro ⟨rho, hrho, hsource, htarget⟩
    refine ⟨e rho, (isReachableColor_iff_of_transport B T rho).mp hrho,
      ?_, ?_⟩
    · rw [← B.fiberColorEquiv_source rho, hsource]
    · rw [← B.fiberColorEquiv_target rho, htarget]
  · rintro ⟨delta, hdelta, hsource, htarget⟩
    let rho := e.symm delta
    have hdeltaEq : e rho = delta := e.apply_symm_apply delta
    refine ⟨rho, ?_, ?_, ?_⟩
    · apply (isReachableColor_iff_of_transport B T rho).mpr
      simpa only [hdeltaEq] using hdelta
    · apply B.fiberColorEquiv.injective
      rw [B.fiberColorEquiv_source]
      simpa only [hdeltaEq] using hsource
    · apply B.fiberColorEquiv.injective
      rw [B.fiberColorEquiv_target]
      simpa only [hdeltaEq] using htarget

/-- The uniform number of `alpha`-vertices in one component is transported
by the basis bridge. -/
theorem fiberSliceSize_eq
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (alpha : FiberColor P) :
    fiberSliceSize (G := H) (P := Q) B.equalityCompatibleQ
        (B.fiberColorEquiv alpha) =
      fiberSliceSize (G := G) (P := P) B.equalityCompatibleP alpha := by
  classical
  unfold fiberSliceSize
  symm
  apply Fintype.sum_equiv e
  intro rho
  have hreach := isReachableColor_iff_of_transport B T rho
  have hsource := B.fiberColorEquiv_source rho
  have htarget := B.fiberColorEquiv_target rho
  have hout := B.map_outValency rho
  by_cases hgood : IsReachableColor G P rho ∧
      P.sourceFiberColor B.equalityCompatibleP rho = alpha ∧
      P.targetFiberColor B.equalityCompatibleP rho = alpha
  · have hgoodQ : IsReachableColor H Q (e rho) ∧
        Q.sourceFiberColor B.equalityCompatibleQ (e rho) =
          B.fiberColorEquiv alpha ∧
        Q.targetFiberColor B.equalityCompatibleQ (e rho) =
          B.fiberColorEquiv alpha := by
      exact ⟨hreach.mp hgood.1,
        hsource.symm.trans (congrArg B.fiberColorEquiv hgood.2.1),
        htarget.symm.trans (congrArg B.fiberColorEquiv hgood.2.2)⟩
    simp [hgood, hgoodQ, hout]
  · have hgoodQ : ¬(IsReachableColor H Q (e rho) ∧
        Q.sourceFiberColor B.equalityCompatibleQ (e rho) =
          B.fiberColorEquiv alpha ∧
        Q.targetFiberColor B.equalityCompatibleQ (e rho) =
          B.fiberColorEquiv alpha) := by
      rintro ⟨hr, hs, ht⟩
      apply hgood
      refine ⟨hreach.mpr hr, ?_, ?_⟩
      · apply B.fiberColorEquiv.injective
        rw [hsource]
        exact hs
      · apply B.fiberColorEquiv.injective
        rw [htarget]
        exact ht
    simp [hgood, hgoodQ]

end FiberTransport

/-! ## Counting repeated components of one coherent fiber group -/

section ComponentMultiplicity

variable {X C : Type*} [Fintype X] [Fintype C]
variable [DecidableEq X] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition X C)

/-- Components meeting a prescribed diagonal fiber. -/
abbrev ComponentsContainingFiber (alpha : FiberColor P) :=
  {K : G.ConnectedComponent // ComponentContainsFiber G P K alpha}

noncomputable instance componentsContainingFiberFintype
    (alpha : FiberColor P) : Fintype (ComponentsContainingFiber G P alpha) :=
  Fintype.ofFinite _

/-- The whole diagonal fiber, presented as a type rather than a finset. -/
abbrev FiberVertex (alpha : FiberColor P) :=
  {x : X // P.vertexColor x = alpha.1}

noncomputable instance fiberVertexFintype
    (alpha : FiberColor P) : Fintype (FiberVertex P alpha) :=
  Fintype.ofFinite _

/-- Decompose a diagonal fiber into its slices over the connected components
that meet it. -/
noncomputable def componentFiberDecompositionEquiv (alpha : FiberColor P) :
    (Σ K : ComponentsContainingFiber G P alpha,
      ComponentFiberSlice G P K.1 alpha) ≃ FiberVertex P alpha where
  toFun z := ⟨z.2.1, z.2.2.2⟩
  invFun x := by
    let K : G.ConnectedComponent := G.connectedComponentMk x.1
    have hK : ComponentContainsFiber G P K alpha :=
      ⟨x.1, SimpleGraph.ConnectedComponent.connectedComponentMk_mem,
        x.2⟩
    exact ⟨⟨K, hK⟩,
      ⟨x.1, SimpleGraph.ConnectedComponent.connectedComponentMk_mem,
        x.2⟩⟩
  left_inv z := by
    rcases z with ⟨⟨K, hK⟩, ⟨x, hxK, hxalpha⟩⟩
    have hcomp : G.connectedComponentMk x = K := hxK
    subst K
    rfl
  right_inv x := by
    apply Subtype.ext
    rfl

/-- Cardinal form of the diagonal-fiber decomposition. -/
theorem card_componentsContainingFiber_mul_fiberSliceSize
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (alpha : FiberColor P) :
    Fintype.card (ComponentsContainingFiber G P alpha) *
        fiberSliceSize (G := G) (P := P) hEq alpha =
      (P.diagonalFiberFinset alpha).card := by
  classical
  calc
    Fintype.card (ComponentsContainingFiber G P alpha) *
          fiberSliceSize (G := G) (P := P) hEq alpha =
        ∑ K : ComponentsContainingFiber G P alpha,
          fiberSliceSize (G := G) (P := P) hEq alpha := by simp
    _ = ∑ K : ComponentsContainingFiber G P alpha,
          Fintype.card (ComponentFiberSlice G P K.1 alpha) := by
      apply Finset.sum_congr rfl
      intro K _
      symm
      exact card_componentFiberSlice_eq_fiberSliceSize
        G P hEq hSwap hReach K.1 alpha K.2
    _ = Fintype.card
          (Σ K : ComponentsContainingFiber G P alpha,
            ComponentFiberSlice G P K.1 alpha) :=
      (Fintype.card_sigma).symm
    _ = Fintype.card (FiberVertex P alpha) :=
      Fintype.card_congr (componentFiberDecompositionEquiv G P alpha)
    _ = (P.diagonalFiberFinset alpha).card := by
      simpa [FiberVertex, diagonalFiberFinset] using
        (Fintype.card_subtype
          (fun x : X ↦ P.vertexColor x = alpha.1))

/-- Every diagonal fiber occurs in at least one component, and its uniform
slice size is therefore positive. -/
theorem fiberSliceSize_pos
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (alpha : FiberColor P) :
    0 < fiberSliceSize (G := G) (P := P) hEq alpha := by
  let x := (P.representative alpha.1).1
  have hdiag := alpha.2
  have hxcolor : P.vertexColor x = alpha.1 := by
    change P.color x x = alpha.1
    calc
      P.color x x = P.color (P.representative alpha.1).1
          (P.representative alpha.1).2 := congrArg (P.color x) hdiag
      _ = alpha.1 := P.color_representative alpha.1
  let K := G.connectedComponentMk x
  have hK : ComponentContainsFiber G P K alpha :=
    ⟨x, SimpleGraph.ConnectedComponent.connectedComponentMk_mem, hxcolor⟩
  rw [← card_componentFiberSlice_eq_fiberSliceSize
    G P hEq hSwap hReach K alpha hK]
  exact Fintype.card_pos_iff.mpr
    ⟨⟨x, SimpleGraph.ConnectedComponent.connectedComponentMk_mem,
      hxcolor⟩⟩

end ComponentMultiplicity

section TransportedComponentMultiplicity

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y]
variable [DecidableEq C] [DecidableEq D]
variable {G : SimpleGraph X} {H : SimpleGraph Y}
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {e : C ≃ D}

/-- Corresponding diagonal fibers meet equally many connected components.
This is the class-multiplicity part of component-parabolic matching. -/
theorem card_componentsContainingFiber_eq
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (alpha : FiberColor P) :
    Fintype.card
        (ComponentsContainingFiber H Q (B.fiberColorEquiv alpha)) =
      Fintype.card (ComponentsContainingFiber G P alpha) := by
  classical
  let kP := fiberSliceSize (G := G) (P := P)
    B.equalityCompatibleP alpha
  let kQ := fiberSliceSize (G := H) (P := Q)
    B.equalityCompatibleQ (B.fiberColorEquiv alpha)
  have hk : kQ = kP := fiberSliceSize_eq B T alpha
  have hP := card_componentsContainingFiber_mul_fiberSliceSize
    G P B.equalityCompatibleP B.swapCompatibleP T.left_compatible alpha
  have hQ := card_componentsContainingFiber_mul_fiberSliceSize
    H Q B.equalityCompatibleQ B.swapCompatibleQ T.right_compatible
      (B.fiberColorEquiv alpha)
  have hfiber := B.diagonalFiberFinset_card_eq alpha
  have hmul :
      Fintype.card
          (ComponentsContainingFiber H Q (B.fiberColorEquiv alpha)) * kP =
        Fintype.card (ComponentsContainingFiber G P alpha) * kP := by
    calc
      Fintype.card
            (ComponentsContainingFiber H Q (B.fiberColorEquiv alpha)) * kP =
          Fintype.card
            (ComponentsContainingFiber H Q (B.fiberColorEquiv alpha)) * kQ :=
        congrArg
          (fun k ↦ Fintype.card
            (ComponentsContainingFiber H Q (B.fiberColorEquiv alpha)) * k)
          hk.symm
      _ = (Q.diagonalFiberFinset (B.fiberColorEquiv alpha)).card := hQ
      _ = (P.diagonalFiberFinset alpha).card := hfiber
      _ = Fintype.card (ComponentsContainingFiber G P alpha) * kP := hP.symm
  exact Nat.mul_right_cancel
    (fiberSliceSize_pos G P B.equalityCompatibleP B.swapCompatibleP
      T.left_compatible alpha) hmul

end TransportedComponentMultiplicity

/-! ## An actual bijection of connected components -/

section ComponentBijection

variable {X C : Type*} [Fintype X] [Fintype C]
variable [DecidableEq X] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition X C)

/-- The finite set of diagonal fibers occurring in a component. -/
def componentFiberSet (K : G.ConnectedComponent) : Finset (FiberColor P) :=
  by
    classical
    exact Finset.univ.filter fun alpha ↦ ComponentContainsFiber G P K alpha

@[simp]
theorem mem_componentFiberSet_iff
    (K : G.ConnectedComponent) (alpha : FiberColor P) :
    alpha ∈ componentFiberSet G P K ↔
      ComponentContainsFiber G P K alpha := by
  classical
  simp [componentFiberSet]

/-- Every component contains at least one diagonal fiber. -/
theorem componentFiberSet_nonempty
    (hEq : EqualityCompatible P) (K : G.ConnectedComponent) :
    (componentFiberSet G P K).Nonempty := by
  let x : X := K.out
  let alpha := P.diagonalFiberColor hEq x
  refine ⟨alpha, ?_⟩
  apply (mem_componentFiberSet_iff G P K alpha).2
  exact ⟨x, K.out_eq, rfl⟩

/-- A chosen finite order gives each fiber group a canonical anchor.  The
order is auxiliary; only equality of anchors is used. -/
def componentAnchor
    (ord : LinearOrder (FiberColor P))
    (hEq : EqualityCompatible P) (K : G.ConnectedComponent) : FiberColor P := by
  letI := ord
  exact (componentFiberSet G P K).min' (componentFiberSet_nonempty G P hEq K)

theorem componentAnchor_mem
    (ord : LinearOrder (FiberColor P))
    (hEq : EqualityCompatible P) (K : G.ConnectedComponent) :
    componentAnchor G P ord hEq K ∈ componentFiberSet G P K := by
  letI := ord
  exact Finset.min'_mem _ _

theorem componentContainsFiber_anchor
    (ord : LinearOrder (FiberColor P))
    (hEq : EqualityCompatible P) (K : G.ConnectedComponent) :
    ComponentContainsFiber G P K (componentAnchor G P ord hEq K) := by
  have h := componentAnchor_mem G P ord hEq K
  exact (mem_componentFiberSet_iff G P K _).1 h

/-- Two fibers appearing in one component cohabit in the parabolic. -/
theorem fiberCohabits_of_componentContainsFiber
    (hEq : EqualityCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) {alpha beta : FiberColor P}
    (hAlpha : ComponentContainsFiber G P K alpha)
    (hBeta : ComponentContainsFiber G P K beta) :
    FiberCohabits G P hEq alpha beta := by
  rcases hAlpha with ⟨x, hxK, hxalpha⟩
  rcases hBeta with ⟨y, hyK, hybeta⟩
  let rho := P.color x y
  have hreach : G.Reachable x y :=
    (mem_component_iff_reachable G K hxK).1 hyK
  refine ⟨rho, (reachable_iff_isReachableColor G P hReach x y).mp hreach,
    ?_, ?_⟩
  · apply Subtype.ext
    change P.sourceColor rho = alpha.1
    exact (P.sourceColor_color hEq x y).trans hxalpha
  · apply Subtype.ext
    change P.targetColor rho = beta.1
    exact (P.targetColor_color hEq x y).trans hybeta

/-- Components containing a common fiber contain exactly the same set of
diagonal fibers. -/
theorem componentFiberSet_eq_of_commonFiber
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    {K L : G.ConnectedComponent} {alpha : FiberColor P}
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber G P L alpha) :
    componentFiberSet G P K = componentFiberSet G P L := by
  apply Finset.ext
  intro beta
  rw [mem_componentFiberSet_iff, mem_componentFiberSet_iff]
  constructor
  · intro hBeta
    exact componentContainsFiber_of_fiberCohabits G P hEq hSwap hReach L hL
      (fiberCohabits_of_componentContainsFiber
        G P hEq hReach K hK hBeta)
  · intro hBeta
    exact componentContainsFiber_of_fiberCohabits G P hEq hSwap hReach K hK
      (fiberCohabits_of_componentContainsFiber
        G P hEq hReach L hL hBeta)

end ComponentBijection

section CrossComponentBijection

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y]
variable [DecidableEq C] [DecidableEq D]
variable {G : SimpleGraph X} {H : SimpleGraph Y}
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {e : C ≃ D}

/-- Pull the target component's fiber set back to source fiber labels. -/
def targetComponentFiberSet
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (L : H.ConnectedComponent) : Finset (FiberColor P) := by
  classical
  exact Finset.univ.filter fun alpha ↦
    ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)

@[simp]
theorem mem_targetComponentFiberSet_iff
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (L : H.ConnectedComponent) (alpha : FiberColor P) :
    alpha ∈ targetComponentFiberSet B L ↔
      ComponentContainsFiber H Q L (B.fiberColorEquiv alpha) := by
  classical
  simp [targetComponentFiberSet]

theorem targetComponentFiberSet_nonempty
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (L : H.ConnectedComponent) :
    (targetComponentFiberSet B L).Nonempty := by
  let y : Y := L.out
  let beta := Q.diagonalFiberColor B.equalityCompatibleQ y
  let alpha := B.fiberColorEquiv.symm beta
  refine ⟨alpha, ?_⟩
  apply (mem_targetComponentFiberSet_iff B L alpha).2
  have hbeta : B.fiberColorEquiv alpha = beta :=
    B.fiberColorEquiv.apply_symm_apply beta
  exact ⟨y, L.out_eq, by simpa only [hbeta] using
    (Q.diagonalFiberColor_val B.equalityCompatibleQ y).symm⟩

/-- Target anchor, expressed in the source fiber-label order. -/
def targetComponentAnchor
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (ord : LinearOrder (FiberColor P))
    (L : H.ConnectedComponent) : FiberColor P := by
  letI := ord
  exact (targetComponentFiberSet B L).min'
    (targetComponentFiberSet_nonempty B L)

theorem targetComponentAnchor_mem
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (ord : LinearOrder (FiberColor P))
    (L : H.ConnectedComponent) :
    targetComponentAnchor B ord L ∈ targetComponentFiberSet B L := by
  letI := ord
  exact Finset.min'_mem _ _

/-- Equal source fiber sets have equal anchors. -/
theorem componentAnchor_eq_of_fiberSet_eq
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (ord : LinearOrder (FiberColor P))
    {K L : G.ConnectedComponent}
    (hsets : componentFiberSet G P K = componentFiberSet G P L) :
    componentAnchor G P ord B.equalityCompatibleP K =
      componentAnchor G P ord B.equalityCompatibleP L := by
  letI := ord
  apply le_antisymm
  · apply Finset.min'_le
    rw [hsets]
    exact componentAnchor_mem G P ord B.equalityCompatibleP L
  · apply Finset.min'_le
    rw [← hsets]
    exact componentAnchor_mem G P ord B.equalityCompatibleP K

/-- Corresponding source and pulled-back target fiber sets have equal
anchors. -/
theorem componentAnchor_eq_target_of_fiberSet_eq
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (ord : LinearOrder (FiberColor P))
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (hsets : componentFiberSet G P K = targetComponentFiberSet B L) :
    componentAnchor G P ord B.equalityCompatibleP K =
      targetComponentAnchor B ord L := by
  letI := ord
  apply le_antisymm
  · apply Finset.min'_le
    rw [hsets]
    exact targetComponentAnchor_mem B ord L
  · apply Finset.min'_le
    rw [← hsets]
    exact componentAnchor_mem G P ord B.equalityCompatibleP K

/-- Components containing corresponding fibers have corresponding complete
fiber sets. -/
theorem componentFiberSet_eq_target_of_correspondingFiber
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    {K : G.ConnectedComponent} {L : H.ConnectedComponent}
    {alpha : FiberColor P}
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)) :
    componentFiberSet G P K = targetComponentFiberSet B L := by
  apply Finset.ext
  intro beta
  rw [mem_componentFiberSet_iff, mem_targetComponentFiberSet_iff]
  constructor
  · intro hBeta
    have hCohabit := fiberCohabits_of_componentContainsFiber
      G P B.equalityCompatibleP T.left_compatible K hK hBeta
    exact componentContainsFiber_of_fiberCohabits
      H Q B.equalityCompatibleQ B.swapCompatibleQ T.right_compatible L hL
      ((fiberCohabits_iff B T alpha beta).mp hCohabit)
  · intro hBeta
    have hCohabitQ := fiberCohabits_of_componentContainsFiber
      H Q B.equalityCompatibleQ T.right_compatible L hL hBeta
    exact componentContainsFiber_of_fiberCohabits
      G P B.equalityCompatibleP B.swapCompatibleP T.left_compatible K hK
      ((fiberCohabits_iff B T alpha beta).mpr hCohabitQ)

/-- Source components with a prescribed anchor. -/
abbrev ComponentsAtAnchor
    (ord : LinearOrder (FiberColor P))
    (hEq : EqualityCompatible P)
    (alpha : FiberColor P) :=
  {K : G.ConnectedComponent //
    componentAnchor G P ord hEq K = alpha}

/-- Target components with a prescribed pulled-back anchor. -/
abbrev TargetComponentsAtAnchor
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (ord : LinearOrder (FiberColor P))
    (alpha : FiberColor P) :=
  {L : H.ConnectedComponent // targetComponentAnchor B ord L = alpha}

/-- Once one source component has anchor `alpha`, having that anchor is
equivalent to merely containing the fiber `alpha`. -/
theorem componentAnchor_eq_iff_contains_of_witness
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (ord : LinearOrder (FiberColor P))
    {K₀ : G.ConnectedComponent} {alpha : FiberColor P}
    (hAnchor : componentAnchor G P ord B.equalityCompatibleP K₀ = alpha)
    (K : G.ConnectedComponent) :
    componentAnchor G P ord B.equalityCompatibleP K = alpha ↔
      ComponentContainsFiber G P K alpha := by
  have hK₀ : ComponentContainsFiber G P K₀ alpha := by
    rw [← hAnchor]
    exact componentContainsFiber_anchor G P ord B.equalityCompatibleP K₀
  constructor
  · intro hK
    rw [← hK]
    exact componentContainsFiber_anchor G P ord B.equalityCompatibleP K
  · intro hK
    have hsets := componentFiberSet_eq_of_commonFiber
      G P B.equalityCompatibleP B.swapCompatibleP T.left_compatible hK hK₀
    calc
      componentAnchor G P ord B.equalityCompatibleP K =
          componentAnchor G P ord B.equalityCompatibleP K₀ :=
        componentAnchor_eq_of_fiberSet_eq B ord hsets
      _ = alpha := hAnchor

/-- Relative to the same source witness, a target component has pulled-back
anchor `alpha` exactly when it contains the transported fiber. -/
theorem targetComponentAnchor_eq_iff_contains_of_sourceWitness
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (ord : LinearOrder (FiberColor P))
    {K₀ : G.ConnectedComponent} {alpha : FiberColor P}
    (hAnchor : componentAnchor G P ord B.equalityCompatibleP K₀ = alpha)
    (L : H.ConnectedComponent) :
    targetComponentAnchor B ord L = alpha ↔
      ComponentContainsFiber H Q L (B.fiberColorEquiv alpha) := by
  have hK₀ : ComponentContainsFiber G P K₀ alpha := by
    rw [← hAnchor]
    exact componentContainsFiber_anchor G P ord B.equalityCompatibleP K₀
  constructor
  · intro hL
    have hmem := targetComponentAnchor_mem B ord L
    apply (mem_targetComponentFiberSet_iff B L alpha).1
    simpa [hL] using hmem
  · intro hL
    have hsets := componentFiberSet_eq_target_of_correspondingFiber
      B T hK₀ hL
    calc
      targetComponentAnchor B ord L =
          componentAnchor G P ord B.equalityCompatibleP K₀ :=
        (componentAnchor_eq_target_of_fiberSet_eq B ord K₀ L hsets).symm
      _ = alpha := hAnchor

/-- For every anchor label, the source and target contain equally many
components with that anchor. -/
theorem card_componentsAtAnchor_eq
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (ord : LinearOrder (FiberColor P)) (alpha : FiberColor P) :
    Fintype.card (ComponentsAtAnchor (G := G) (P := P)
        ord B.equalityCompatibleP alpha) =
      Fintype.card (TargetComponentsAtAnchor B ord alpha) := by
  classical
  by_cases hSource : Nonempty (ComponentsAtAnchor (G := G) (P := P)
      ord B.equalityCompatibleP alpha)
  · obtain ⟨K₀⟩ := hSource
    let sourceEquiv :
        ComponentsAtAnchor (G := G) (P := P)
            ord B.equalityCompatibleP alpha ≃
          ComponentsContainingFiber G P alpha :=
      (Equiv.refl G.ConnectedComponent).subtypeEquiv fun K ↦
        componentAnchor_eq_iff_contains_of_witness
          B T ord K₀.2 K
    let targetEquiv :
        TargetComponentsAtAnchor B ord alpha ≃
          ComponentsContainingFiber H Q (B.fiberColorEquiv alpha) :=
      (Equiv.refl H.ConnectedComponent).subtypeEquiv fun L ↦
        targetComponentAnchor_eq_iff_contains_of_sourceWitness
          B T ord K₀.2 L
    calc
      Fintype.card (ComponentsAtAnchor (G := G) (P := P)
          ord B.equalityCompatibleP alpha) =
          Fintype.card (ComponentsContainingFiber G P alpha) :=
        Fintype.card_congr sourceEquiv
      _ = Fintype.card
          (ComponentsContainingFiber H Q (B.fiberColorEquiv alpha)) :=
        (card_componentsContainingFiber_eq B T alpha).symm
      _ = Fintype.card (TargetComponentsAtAnchor B ord alpha) :=
        (Fintype.card_congr targetEquiv).symm
  · have hSourceEmpty :
        IsEmpty (ComponentsAtAnchor (G := G) (P := P)
          ord B.equalityCompatibleP alpha) :=
      ⟨fun K ↦ hSource ⟨K⟩⟩
    have hTargetEmpty : IsEmpty (TargetComponentsAtAnchor B ord alpha) := by
      refine ⟨fun L ↦ ?_⟩
      apply hSource
      let x := (P.representative alpha.1).1
      have hxcolor : P.vertexColor x = alpha.1 := by
        change P.color x x = alpha.1
        have hdiag := alpha.2
        calc
          P.color x x = P.color (P.representative alpha.1).1
              (P.representative alpha.1).2 := congrArg (P.color x) hdiag
          _ = alpha.1 := P.color_representative alpha.1
      let K := G.connectedComponentMk x
      have hK : ComponentContainsFiber G P K alpha :=
        ⟨x, SimpleGraph.ConnectedComponent.connectedComponentMk_mem, hxcolor⟩
      have hL : ComponentContainsFiber H Q L.1
          (B.fiberColorEquiv alpha) := by
        have hmem := targetComponentAnchor_mem B ord L.1
        apply (mem_targetComponentFiberSet_iff B L.1 alpha).1
        simpa [L.2] using hmem
      have hsets := componentFiberSet_eq_target_of_correspondingFiber
        B T hK hL
      refine ⟨K, ?_⟩
      calc
        componentAnchor G P ord B.equalityCompatibleP K =
            targetComponentAnchor B ord L.1 :=
          componentAnchor_eq_target_of_fiberSet_eq B ord K L.1 hsets
        _ = alpha := L.2
    exact (Fintype.card_eq_zero_iff.mpr hSourceEmpty).trans
      (Fintype.card_eq_zero_iff.mpr hTargetEmpty).symm

/-- **Component-parabolic carrier bijection.**  Any basis-algebra bridge
transporting reachability induces an actual bijection of the connected
component sets, including repeated coherent component types. -/
noncomputable def componentEquivOfReachabilityTransport
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable) :
    G.ConnectedComponent ≃ H.ConnectedComponent := by
  classical
  let ord : LinearOrder (FiberColor P) :=
    (Fintype.equivFin (FiberColor P)).linearOrder
  let familyEquiv : ∀ alpha : FiberColor P,
      ComponentsAtAnchor (G := G) (P := P)
          ord B.equalityCompatibleP alpha ≃
        TargetComponentsAtAnchor B ord alpha :=
    fun alpha ↦ Fintype.equivOfCardEq
      (card_componentsAtAnchor_eq B T ord alpha)
  exact (Equiv.sigmaFiberEquiv
      (componentAnchor G P ord B.equalityCompatibleP)).symm |>.trans
    ((Equiv.sigmaCongrRight familyEquiv).trans
      (Equiv.sigmaFiberEquiv (targetComponentAnchor B ord)))

/-- The component bijection preserves its canonical fiber-group anchor. -/
theorem componentEquivOfReachabilityTransport_anchor
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) :
    let ord : LinearOrder (FiberColor P) :=
      (Fintype.equivFin (FiberColor P)).linearOrder
    componentAnchor G P ord B.equalityCompatibleP K =
      targetComponentAnchor B ord
        (componentEquivOfReachabilityTransport B T K) := by
  classical
  let ord : LinearOrder (FiberColor P) :=
    (Fintype.equivFin (FiberColor P)).linearOrder
  let f := componentAnchor G P ord B.equalityCompatibleP
  let g := targetComponentAnchor B ord
  let familyEquiv : ∀ alpha : FiberColor P,
      {K : G.ConnectedComponent // f K = alpha} ≃
        {L : H.ConnectedComponent // g L = alpha} :=
    fun alpha ↦ Fintype.equivOfCardEq
      (card_componentsAtAnchor_eq B T ord alpha)
  let source : Σ alpha, {K : G.ConnectedComponent // f K = alpha} :=
    (Equiv.sigmaFiberEquiv f).symm K
  let targetAt : {L : H.ConnectedComponent // g L = source.1} :=
    familyEquiv source.1 source.2
  have hsource : source.1 = f K := by simp [source]
  have htarget : g targetAt.1 = source.1 := targetAt.2
  change f K = g targetAt.1
  exact hsource.symm.trans htarget.symm

end CrossComponentBijection

/-! ## Packaged consequence for paper-3-WL -/

/-- Stable paper-3-WL induces an actual bijection of the connected-component
carriers.  This includes isolated components and is not merely equality of
the number of components. -/
noncomputable def componentEquiv_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    G.graph.ConnectedComponent ≃ H.graph.ConnectedComponent := by
  classical
  let hex := exists_basisBridge_reachabilityTransport h
  let e := Classical.choose hex
  let hB := Classical.choose_spec hex
  let B := Classical.choose hB
  let T := Classical.choose_spec hB
  exact componentEquivOfReachabilityTransport B T

/-- In particular stable paper-3-WL preserves the exact number of connected
components. -/
theorem card_connectedComponent_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    Fintype.card G.graph.ConnectedComponent =
      Fintype.card H.graph.ConnectedComponent :=
  Fintype.card_congr (componentEquiv_of_threeWLEquivalent h)

/-- The root-depth instance gives the same component carrier bijection under
the all-depth tower hypothesis. -/
noncomputable def componentEquiv_of_allDepth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) :
    G.graph.ConnectedComponent ≃ H.graph.ConnectedComponent :=
  componentEquiv_of_threeWLEquivalent
    ((levelThreeWLEquivalent_zero G H).1 (h 0))

/-! ## Restricting a stable partition to one component -/

section RestrictedPartition

variable {X C : Type*} [Fintype X] [Fintype C]
variable [DecidableEq X] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition X C)

noncomputable local instance restrictedComponentCarrierFintype
    (K : G.ConnectedComponent) : Fintype K :=
  Fintype.ofFinite _

/-- Global stable colors actually realized on ordered pairs inside `K`. -/
abbrev ComponentStableColor (K : G.ConnectedComponent) :=
  {rho : C // ∃ x y : K, P.color x.1 y.1 = rho}

noncomputable instance componentStableColorFintype
    (K : G.ConnectedComponent) : Fintype (ComponentStableColor G P K) :=
  Fintype.ofFinite _

/-- Restriction of the global stable coloring to the component carrier. -/
def componentStableColor
    (K : G.ConnectedComponent) (x y : K) : ComponentStableColor G P K :=
  ⟨P.color x.1 y.1, ⟨x, y, rfl⟩⟩

@[simp]
theorem componentStableColor_val
    (K : G.ConnectedComponent) (x y : K) :
    (componentStableColor G P K x y).1 = P.color x.1 y.1 :=
  rfl

/-- Every component-stable color lies in the reachability parabolic. -/
theorem componentStableColor_isReachable
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) (rho : ComponentStableColor G P K) :
    IsReachableColor G P rho.1 := by
  rcases rho.2 with ⟨x, y, hxy⟩
  have hreach : G.Reachable x.1 y.1 :=
    K.reachable_of_mem_supp x.2 y.2
  apply (reachable_iff_isReachableColor G P hReach x.1 y.1).mp at hreach
  simpa only [hxy] using hreach

/-- Restricting the replacement variable to a connected component does not
change the multiplicity of two component-stable relation colors. -/
theorem component_tokenMultiplicity_eq
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent)
    (alpha beta : ComponentStableColor G P K) (x y : K) :
    tokenMultiplicity (componentStableColor G P K) alpha beta x y =
      tokenMultiplicity P.color alpha.1 beta.1 x.1 y.1 := by
  classical
  unfold tokenMultiplicity
  apply Finset.card_bij (fun z _hz ↦ z.1)
  · intro z hz
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hz ⊢
    exact ⟨congrArg Subtype.val hz.1, congrArg Subtype.val hz.2⟩
  · intro z₁ _hz₁ z₂ _hz₂ heq
    exact Subtype.ext heq
  · intro z hz
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hz
    have hbetaReach := componentStableColor_isReachable
      G P hReach K beta
    have hxz : G.Reachable x.1 z := by
      apply (reachable_iff_isReachableColor G P hReach x.1 z).mpr
      simpa only [hz.2] using hbetaReach
    let zK : K := ⟨z, (mem_component_iff_reachable G K x.2).2 hxz⟩
    refine ⟨zK, ?_, rfl⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    apply And.intro
    · apply Subtype.ext
      exact hz.1
    · apply Subtype.ext
      exact hz.2

/-- The literal restriction of a stable pair partition is again stable.
The proof uses reachability to show that no replacement vertex contributing
to a component relation can lie outside the component. -/
def componentStablePartition
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) :
    StablePairPartition K (ComponentStableColor G P K) where
  color := componentStableColor G P K
  color_surjective := by
    intro rho
    rcases rho.2 with ⟨x, y, hxy⟩
    refine ⟨(x, y), ?_⟩
    apply Subtype.ext
    exact hxy
  token_stable := by
    intro x y x' y' hcolor alpha beta
    rw [component_tokenMultiplicity_eq G P hReach K,
      component_tokenMultiplicity_eq G P hReach K]
    apply P.token_stable
    exact congrArg Subtype.val hcolor

/-- Equality remains visible after restriction. -/
theorem componentStablePartition_equalityCompatible
    (hEq : EqualityCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) :
    EqualityCompatible (componentStablePartition G P hReach K) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  have hval := hEq.iff_of_color_eq (congrArg Subtype.val hcolor)
  constructor
  · intro hxy
    apply Subtype.ext
    exact hval.mp (congrArg Subtype.val hxy)
  · intro hxy
    apply Subtype.ext
    exact hval.mpr (congrArg Subtype.val hxy)

/-- Adjacency remains visible after restriction. -/
theorem componentStablePartition_adjacencyCompatible
    (hAdj : AdjacencyCompatible P G.Adj)
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) :
    AdjacencyCompatible (componentStablePartition G P hReach K)
      K.toSimpleGraph.Adj := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply hAdj.iff_of_color_eq
  exact congrArg Subtype.val hcolor

/-- Token stability plus compatibility with the initial coloring is enough
to show that a stable partition refines every literal exact-refinement
round.  This is the direct induction that prevents the component argument
from assuming the desired refinement equivalence through its packaging. -/
theorem refinesExactRounds_of_initialCompatible
    {A KColor Base : Type*} [Fintype A]
    [DecidableEq KColor] [DecidableEq Base]
    (R : StablePairPartition A KColor)
    (initial : A → A → Base)
    (hInitial : ∀ {x y x' y' : A},
      R.color x y = R.color x' y' →
        initial x y = initial x' y') :
    R.RefinesExactRounds initial := by
  classical
  intro s
  induction s with
  | zero =>
      intro x y x' y' hcolor
      exact hInitial hcolor
  | succ s ih =>
      intro x y x' y' hcolor
      apply Prod.ext
      · exact ih hcolor
      · let label : KColor → IteratedExactColor Base s := fun rho ↦
          iteratedExactRefinement initial s
            (R.representative rho).1 (R.representative rho).2
        let mapToken : (KColor × KColor) →
            (IteratedExactColor Base s × IteratedExactColor Base s) :=
          fun token ↦ (label token.1, label token.2)
        have hfactor (a b : A) :
            replacementTokenMultiset
                (iteratedExactRefinement initial s) a b =
              (replacementTokenMultiset R.color a b).map mapToken := by
          unfold replacementTokenMultiset
          rw [Multiset.map_map]
          apply Multiset.map_congr rfl
          intro z _hz
          simp only [Function.comp_apply, mapToken, label]
          apply Prod.ext
          · exact ih (R.color_representative (R.color z b)).symm
          · exact ih (R.color_representative (R.color a z)).symm
        have hstable :
            replacementTokenMultiset R.color x y =
              replacementTokenMultiset R.color x' y' := by
          apply Multiset.ext.mpr
          rintro ⟨alpha, beta⟩
          rw [replacementTokenMultiset_count,
            replacementTokenMultiset_count]
          exact R.token_stable hcolor alpha beta
        simp only [iteratedExactRefinement, exactJointRefinement_snd]
        rw [hfactor x y, hfactor x' y', hstable]

/-- Equality and adjacency compatibility specialize the preceding induction
to the paper's three-valued graph initial coloring. -/
theorem refinesGraphExactRounds_of_compatible
    {A KColor : Type*} [Fintype A] [DecidableEq KColor]
    (J : SimpleGraph A)
    (R : StablePairPartition A KColor)
    (hEq : EqualityCompatible R)
    (hAdj : AdjacencyCompatible R J.Adj) :
    R.RefinesExactRounds (graphInitialColor J) := by
  apply refinesExactRounds_of_initialCompatible R (graphInitialColor J)
  intro x y x' y' hcolor
  have heq := hEq.iff_of_color_eq hcolor
  have hadj := hAdj.iff_of_color_eq hcolor
  by_cases hxy : x = y
  · have hxy' : x' = y' := heq.mp hxy
    simp [graphInitialColor, hxy, hxy']
  · have hxy' : x' ≠ y' := fun h ↦ hxy (heq.mpr h)
    by_cases ha : J.Adj x y
    · have ha' : J.Adj x' y' := hadj.mp ha
      simp [graphInitialColor, hxy, hxy', ha, ha']
    · have ha' : ¬J.Adj x' y' := fun h ↦ ha (hadj.mpr h)
      simp [graphInitialColor, hxy, hxy', ha, ha']

end RestrictedPartition

/-! ## Local coherent data of a component restriction -/

section RestrictedCoherentData

variable {X C : Type*} [Fintype X] [Fintype C]
variable [DecidableEq X] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition X C)

noncomputable local instance restrictedDataCarrierFintype
    (K : G.ConnectedComponent) : Fintype K := Fintype.ofFinite _

/-- Intersection counts of realized component colors are unchanged when the
intermediate vertex is restricted to the component. -/
theorem component_intersectionCount_eq
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent)
    (rho sigma : ComponentStableColor G P K) (x y : K) :
    intersectionCount (componentStableColor G P K) rho sigma x y =
      intersectionCount P.color rho.1 sigma.1 x.1 y.1 := by
  rw [intersectionCount_eq_tokenMultiplicity,
    component_tokenMultiplicity_eq G P hReach K,
    intersectionCount_eq_tokenMultiplicity]

/-- Hence the restricted coherent configuration has literally the same
intersection numbers as the ambient stable partition on its realized
colors. -/
theorem component_intersectionNumber_eq
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent)
    (rho sigma tau : ComponentStableColor G P K) :
    (componentStablePartition G P hReach K).intersectionNumber rho sigma tau =
      P.intersectionNumber rho.1 sigma.1 tau.1 := by
  rcases tau.2 with ⟨x, y, hxy⟩
  have hlocal : componentStableColor G P K x y = tau := by
    apply Subtype.ext
    exact hxy
  rw [(componentStablePartition G P hReach K).intersectionNumber_eq_count
      rho sigma tau hlocal]
  change intersectionCount (componentStableColor G P K)
    rho sigma x y = P.intersectionNumber rho.1 sigma.1 tau.1
  rw [component_intersectionCount_eq G P hReach K]
  exact (P.intersectionNumber_eq_count rho.1 sigma.1 tau.1 hxy).symm

/-- The vertices of a component lying in a prescribed global diagonal
fiber, viewed either before or after packaging the component carrier. -/
noncomputable def componentVertexFiberEquiv
    (K : G.ConnectedComponent) (alpha : FiberColor P) :
    {x : K // P.vertexColor x.1 = alpha.1} ≃
      ComponentFiberSlice G P K alpha where
  toFun x := ⟨x.1.1, x.1.2, x.2⟩
  invFun x := ⟨⟨x.1, x.2.1⟩, x.2.2⟩
  left_inv x := by cases x; rfl
  right_inv x := by cases x; rfl

/-- A row of a component relation has the ambient out-valency on its source
fiber and is empty off that fiber. -/
theorem component_relationRow_card
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) (rho : ComponentStableColor G P K)
    (x : K) :
    ((Finset.univ : Finset K).filter fun y ↦
        componentStableColor G P K x y = rho).card =
      if P.vertexColor x.1 =
          (P.sourceFiberColor hEq rho.1).1 then
        P.outValency rho.1 else 0 := by
  classical
  let alpha := P.sourceFiberColor hEq rho.1
  by_cases hx : P.vertexColor x.1 = alpha.1
  · rw [if_pos hx]
    have hxSource : P.color x.1 x.1 = P.sourceColor rho.1 := by
      change P.color x.1 x.1 = P.sourceColor rho.1 at hx
      exact hx
    rw [P.outValency_eq_card hSwap rho.1 x.1 hxSource]
    apply Finset.card_bij (fun y _hy ↦ y.1)
    · intro y hy
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy ⊢
      exact congrArg Subtype.val hy
    · intro y₁ _hy₁ y₂ _hy₂ heq
      exact Subtype.ext heq
    · intro y hy
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy
      have hrho := componentStableColor_isReachable G P hReach K rho
      have hxy : G.Reachable x.1 y := by
        apply (reachable_iff_isReachableColor G P hReach x.1 y).mpr
        simpa only [hy] using hrho
      let yK : K := ⟨y, (mem_component_iff_reachable G K x.2).2 hxy⟩
      refine ⟨yK, ?_, rfl⟩
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      apply Subtype.ext
      exact hy
  · rw [if_neg hx]
    apply Finset.card_eq_zero.mpr
    apply Finset.eq_empty_of_forall_notMem
    intro y hy
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy
    apply hx
    have hsource := P.sourceColor_color hEq x.1 y.1
    change P.vertexColor x.1 = P.sourceColor rho.1
    exact hsource.symm.trans
      (congrArg P.sourceColor (congrArg Subtype.val hy))

/-- Exact support size of a relation inside a component.  It factors as the
uniform size of its source-fiber slice times its ambient out-valency. -/
theorem component_relationSize_eq
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P)
    (hReach : PairPredicateCompatible P G.Reachable)
    (K : G.ConnectedComponent) (rho : ComponentStableColor G P K) :
    (componentStablePartition G P hReach K).relationSize rho =
      fiberSliceSize (G := G) (P := P) hEq
          (P.sourceFiberColor hEq rho.1) * P.outValency rho.1 := by
  classical
  let alpha := P.sourceFiberColor hEq rho.1
  have hContains : ComponentContainsFiber G P K alpha := by
    rcases rho.2 with ⟨x, y, hxy⟩
    refine ⟨x.1, x.2, ?_⟩
    change P.vertexColor x.1 = P.sourceColor rho.1
    exact (P.sourceColor_color hEq x.1 y.1).symm.trans
      (congrArg P.sourceColor hxy)
  change ((Finset.univ : Finset (K × K)).filter fun xy ↦
      componentStableColor G P K xy.1 xy.2 = rho).card = _
  rw [Finset.card_eq_sum_ones, Finset.sum_filter,
    Fintype.sum_prod_type]
  simp_rw [show ∀ x : K,
      (∑ y : K,
        if componentStableColor G P K x y = rho then 1 else 0) =
        ((Finset.univ : Finset K).filter fun y ↦
          componentStableColor G P K x y = rho).card by
      intro x
      rw [Finset.card_eq_sum_ones, Finset.sum_filter]]
  simp_rw [component_relationRow_card G P hEq hSwap hReach K rho]
  have hcard :
      ((Finset.univ : Finset K).filter fun x ↦
        P.vertexColor x.1 = alpha.1).card =
        Fintype.card (ComponentFiberSlice G P K alpha) := by
    rw [← Fintype.card_subtype]
    exact Fintype.card_congr (componentVertexFiberEquiv G P K alpha)
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
  rw [hcard, card_componentFiberSlice_eq_fiberSliceSize
    G P hEq hSwap hReach K alpha hContains]
  rfl

end RestrictedCoherentData

/-! ## Transporting the restricted color types -/

section RestrictedColorTransport

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y]
variable [DecidableEq C] [DecidableEq D]
variable {G : SimpleGraph X} {H : SimpleGraph Y}
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {e : C ≃ D}

noncomputable local instance sourceRestrictedCarrierFintype
    (K : G.ConnectedComponent) : Fintype K := Fintype.ofFinite _

noncomputable local instance targetRestrictedCarrierFintype
    (L : H.ConnectedComponent) : Fintype L := Fintype.ofFinite _

/-- The source diagonal fiber of a component-stable relation occurs in that
component. -/
theorem componentContainsFiber_sourceFiberColor
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (K : G.ConnectedComponent) (rho : ComponentStableColor G P K) :
    ComponentContainsFiber G P K
      (P.sourceFiberColor B.equalityCompatibleP rho.1) := by
  rcases rho.2 with ⟨x, y, hxy⟩
  refine ⟨x.1, x.2, ?_⟩
  have hsource := P.sourceColor_color B.equalityCompatibleP x.1 y.1
  change P.vertexColor x.1 = P.sourceColor rho.1
  exact hsource.symm.trans (congrArg P.sourceColor hxy)

/-- The target analogue of `componentContainsFiber_sourceFiberColor`. -/
theorem targetComponentContainsFiber_sourceFiberColor
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (L : H.ConnectedComponent) (delta : ComponentStableColor H Q L) :
    ComponentContainsFiber H Q L
      (Q.sourceFiberColor B.equalityCompatibleQ delta.1) := by
  rcases delta.2 with ⟨x, y, hxy⟩
  refine ⟨x.1, x.2, ?_⟩
  have hsource := Q.sourceColor_color B.equalityCompatibleQ x.1 y.1
  change Q.vertexColor x.1 = Q.sourceColor delta.1
  exact hsource.symm.trans (congrArg Q.sourceColor hxy)

/-- Corresponding components carry equivalent realized stable-color types;
the equivalence is the restriction of the global stable-color bijection. -/
noncomputable def componentStableColorEquiv
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)) :
    ComponentStableColor G P K ≃ ComponentStableColor H Q L where
  toFun rho := by
    let beta := P.sourceFiberColor B.equalityCompatibleP rho.1
    have hKbeta : ComponentContainsFiber G P K beta :=
      componentContainsFiber_sourceFiberColor B K rho
    have hsets := componentFiberSet_eq_target_of_correspondingFiber
      B T hK hL
    have hLbeta : ComponentContainsFiber H Q L
        (B.fiberColorEquiv beta) := by
      apply (mem_targetComponentFiberSet_iff B L beta).1
      rw [← hsets]
      exact (mem_componentFiberSet_iff G P K beta).2 hKbeta
    let x := Classical.choose hLbeta
    have hxprops := Classical.choose_spec hLbeta
    have hxL : x ∈ L := hxprops.1
    have hxbeta : Q.vertexColor x = (B.fiberColorEquiv beta).1 := hxprops.2
    have hxsource : Q.vertexColor x = Q.sourceColor (e rho.1) := by
      have hmap := congrArg Subtype.val (B.fiberColorEquiv_source rho.1)
      calc
        Q.vertexColor x = (B.fiberColorEquiv beta).1 := hxbeta
        _ = Q.sourceColor (e rho.1) := by
          simpa only [beta, sourceFiberColor_val] using hmap
    have hrho : IsReachableColor H Q (e rho.1) :=
      (isReachableColor_iff_of_transport B T rho.1).mp
        (componentStableColor_isReachable G P T.left_compatible K rho)
    let hyex := exists_color_target_in_component
      H Q B.swapCompatibleQ T.right_compatible L (e rho.1) hrho hxL hxsource
    let y := Classical.choose hyex
    have hyprops := Classical.choose_spec hyex
    have hyL : y ∈ L := hyprops.1
    have hxy : Q.color x y = e rho.1 := hyprops.2
    exact ⟨e rho.1, ⟨⟨x, hxL⟩, ⟨y, hyL⟩, hxy⟩⟩
  invFun delta := by
    let gamma := Q.sourceFiberColor B.equalityCompatibleQ delta.1
    let beta := B.fiberColorEquiv.symm gamma
    have hLgamma : ComponentContainsFiber H Q L gamma :=
      targetComponentContainsFiber_sourceFiberColor B L delta
    have hsets := componentFiberSet_eq_target_of_correspondingFiber
      B T hK hL
    have hKbeta : ComponentContainsFiber G P K beta := by
      apply (mem_componentFiberSet_iff G P K beta).1
      rw [hsets]
      apply (mem_targetComponentFiberSet_iff B L beta).2
      simpa only [beta, B.fiberColorEquiv.apply_symm_apply] using hLgamma
    let x := Classical.choose hKbeta
    have hxprops := Classical.choose_spec hKbeta
    have hxK : x ∈ K := hxprops.1
    have hxbeta : P.vertexColor x = beta.1 := hxprops.2
    let rho := e.symm delta.1
    have hxsource : P.vertexColor x = P.sourceColor rho := by
      have herho : e rho = delta.1 := e.apply_symm_apply delta.1
      have hbetaFiber :
          beta = P.sourceFiberColor B.equalityCompatibleP rho := by
        apply B.fiberColorEquiv.injective
        calc
          B.fiberColorEquiv beta = gamma :=
            B.fiberColorEquiv.apply_symm_apply gamma
          _ = Q.sourceFiberColor B.equalityCompatibleQ delta.1 := rfl
          _ = Q.sourceFiberColor B.equalityCompatibleQ (e rho) := by
            rw [herho]
          _ = B.fiberColorEquiv
              (P.sourceFiberColor B.equalityCompatibleP rho) :=
            (B.fiberColorEquiv_source rho).symm
      exact hxbeta.trans (congrArg Subtype.val hbetaFiber)
    have hrho : IsReachableColor G P rho := by
      apply (isReachableColor_iff_of_transport B T rho).mpr
      simpa only [rho, e.apply_symm_apply] using
        componentStableColor_isReachable H Q T.right_compatible L delta
    let hyex := exists_color_target_in_component
      G P B.swapCompatibleP T.left_compatible K rho hrho hxK hxsource
    let y := Classical.choose hyex
    have hyprops := Classical.choose_spec hyex
    have hyK : y ∈ K := hyprops.1
    have hxy : P.color x y = rho := hyprops.2
    exact ⟨rho, ⟨⟨x, hxK⟩, ⟨y, hyK⟩, hxy⟩⟩
  left_inv rho := by
    apply Subtype.ext
    exact e.left_inv rho.1
  right_inv delta := by
    apply Subtype.ext
    exact e.right_inv delta.1

@[simp]
theorem componentStableColorEquiv_val
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha))
    (rho : ComponentStableColor G P K) :
    (componentStableColorEquiv B T K L alpha hK hL rho).1 = e rho.1 :=
  by simp [componentStableColorEquiv]

/-- The restricted color bijection preserves every intersection number, so
it is an algebraic color equivalence of the two component restrictions. -/
noncomputable def componentAlgebraicColorEquiv
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)) :
    AlgebraicColorEquiv
      (componentStablePartition G P T.left_compatible K)
      (componentStablePartition H Q T.right_compatible L) where
  colorEquiv := componentStableColorEquiv B T K L alpha hK hL
  intersectionNumber_eq := by
    intro rho sigma tau
    rw [component_intersectionNumber_eq H Q T.right_compatible L,
      componentStableColorEquiv_val B T K L alpha hK hL,
      componentStableColorEquiv_val B T K L alpha hK hL,
      componentStableColorEquiv_val B T K L alpha hK hL,
      B.intersectionNumber_eq,
      component_intersectionNumber_eq G P T.left_compatible K]

/-- Corresponding restricted relations have equal support sizes.  The proof
uses the component-fiber slice formula, not a chosen vertex bijection. -/
theorem component_relationSize_transport
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)) :
    RelationSizeTransport
      (componentAlgebraicColorEquiv B T K L alpha hK hL) := by
  intro rho
  let E := componentStableColorEquiv B T K L alpha hK hL
  let beta := P.sourceFiberColor B.equalityCompatibleP rho.1
  have hsource :
      Q.sourceFiberColor B.equalityCompatibleQ (e rho.1) =
        B.fiberColorEquiv beta := by
    exact (B.fiberColorEquiv_source rho.1).symm
  change (componentStablePartition H Q T.right_compatible L).relationSize
      (componentStableColorEquiv B T K L alpha hK hL rho) =
    (componentStablePartition G P T.left_compatible K).relationSize rho
  rw [component_relationSize_eq H Q B.equalityCompatibleQ
      B.swapCompatibleQ T.right_compatible L,
    componentStableColorEquiv_val B T K L alpha hK hL,
    hsource,
    fiberSliceSize_eq B T beta,
    B.map_outValency,
    component_relationSize_eq G P B.equalityCompatibleP
      B.swapCompatibleP T.left_compatible K]

/-- Any globally transported color-compatible predicate restricts to the
paired components.  The representative proof is made explicit so this does
not conceal a vertex correspondence. -/
theorem component_predicateTransport
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha))
    {q : X → X → Prop} {r : Y → Y → Prop}
    (U : PredicateTransport B.toAlgebraicColorEquiv q r) :
    PredicateTransport
      (componentAlgebraicColorEquiv B T K L alpha hK hL)
      (fun x y : K ↦ q x.1 y.1) (fun x y : L ↦ r x.1 y.1) := by
  let RP := componentStablePartition G P T.left_compatible K
  let RQ := componentStablePartition H Q T.right_compatible L
  let E := componentAlgebraicColorEquiv B T K L alpha hK hL
  refine
    { left_compatible := ⟨?_⟩
      right_compatible := ⟨?_⟩
      representative_iff := ?_ }
  · intro x y x' y' hcolor
    apply U.left_compatible.iff_of_color_eq
    exact congrArg Subtype.val hcolor
  · intro x y x' y' hcolor
    apply U.right_compatible.iff_of_color_eq
    exact congrArg Subtype.val hcolor
  · intro rho
    let a := RP.representative rho
    let b := RQ.representative (E.colorEquiv rho)
    have ha : P.color a.1.1 a.2.1 = rho.1 := by
      exact congrArg Subtype.val (RP.color_representative rho)
    have hb : Q.color b.1.1 b.2.1 = e rho.1 := by
      calc
        Q.color b.1.1 b.2.1 = (E.colorEquiv rho).1 :=
          congrArg Subtype.val (RQ.color_representative (E.colorEquiv rho))
        _ = e rho.1 := componentStableColorEquiv_val
          B T K L alpha hK hL rho
    calc
      q a.1.1 a.2.1 ↔
          q (P.representative rho.1).1 (P.representative rho.1).2 :=
        U.left_compatible.iff_of_color_eq
          (ha.trans (P.color_representative rho.1).symm)
      _ ↔ r (Q.representative (e rho.1)).1
          (Q.representative (e rho.1)).2 := U.representative_iff rho.1
      _ ↔ r b.1.1 b.2.1 :=
        U.right_compatible.iff_of_color_eq
          ((Q.color_representative (e rho.1)).trans hb.symm)

/-- Equality transport for paired component restrictions. -/
theorem component_equalityTransport
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)) :
    EqualityTransport
      (componentAlgebraicColorEquiv B T K L alpha hK hL) := by
  let U := component_predicateTransport B T K L alpha hK hL
    B.toEqualityTransport
  refine
    { left_compatible := componentStablePartition_equalityCompatible
        G P B.equalityCompatibleP T.left_compatible K
      right_compatible := componentStablePartition_equalityCompatible
        H Q B.equalityCompatibleQ T.right_compatible L
      representative_iff := ?_ }
  intro rho
  simpa only [Subtype.ext_iff] using U.representative_iff rho

/-- Adjacency transport for paired induced component graphs. -/
theorem component_adjacencyTransport
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)) :
    AdjacencyTransport
      (componentAlgebraicColorEquiv B T K L alpha hK hL)
      K.toSimpleGraph.Adj L.toSimpleGraph.Adj := by
  let U := component_predicateTransport B T K L alpha hK hL
    B.toAdjacencyTransport
  exact U

/-- The two paired induced components have identical literal exact
pair-refinement histograms at every round. -/
theorem component_exactGraphPairRefinementEquivalent
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)) :
    ExactGraphPairRefinementEquivalent K.toSimpleGraph L.toSimpleGraph := by
  let RP := componentStablePartition G P T.left_compatible K
  let RQ := componentStablePartition H Q T.right_compatible L
  let E := componentAlgebraicColorEquiv B T K L alpha hK hL
  apply E.exactGraphPairRefinementEquivalent_of_refines
    RP RQ K.toSimpleGraph L.toSimpleGraph
  · apply refinesGraphExactRounds_of_compatible K.toSimpleGraph RP
    · exact componentStablePartition_equalityCompatible
        G P B.equalityCompatibleP T.left_compatible K
    · exact componentStablePartition_adjacencyCompatible
        G P B.adjacencyCompatibleP T.left_compatible K
  · apply refinesGraphExactRounds_of_compatible L.toSimpleGraph RQ
    · exact componentStablePartition_equalityCompatible
        H Q B.equalityCompatibleQ T.right_compatible L
    · exact componentStablePartition_adjacencyCompatible
        H Q B.adjacencyCompatibleQ T.right_compatible L
  · exact component_equalityTransport B T K L alpha hK hL
  · exact component_adjacencyTransport B T K L alpha hK hL
  · exact component_relationSize_transport B T K L alpha hK hL

/-- Consequently the paired induced components are paper-3-WL equivalent. -/
theorem component_stableThreeWLEquivalent
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable)
    (K : G.ConnectedComponent) (L : H.ConnectedComponent)
    (alpha : FiberColor P)
    (hK : ComponentContainsFiber G P K alpha)
    (hL : ComponentContainsFiber H Q L (B.fiberColorEquiv alpha)) :
    ILGProof.Framework.StableGraphTupleRefinementEquivalent (k := 3)
      K.toSimpleGraph L.toSimpleGraph := by
  apply (ILGProof.Framework.stableGraphTupleRefinementEquivalent_iff_exact
    K.toSimpleGraph L.toSimpleGraph).2
  exact tupleThreeEquivalent_of_pairRefinementEquivalent
    (component_exactGraphPairRefinementEquivalent B T K L alpha hK hL)

/-- The reachability bridge supplies a perfect matching of all connected
components in which every matched induced pair is paper-3-WL equivalent. -/
theorem hasPerfectMatching_component_stableThreeWL_of_bridge
    (B : BasisAlgebraBridge P Q G.Adj H.Adj e)
    (T : PredicateTransport B.toAlgebraicColorEquiv
      G.Reachable H.Reachable) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.ConnectedComponent) (L : H.ConnectedComponent) ↦
      ILGProof.Framework.StableGraphTupleRefinementEquivalent (k := 3)
        K.toSimpleGraph L.toSimpleGraph) := by
  classical
  let ord : LinearOrder (FiberColor P) :=
    (Fintype.equivFin (FiberColor P)).linearOrder
  let m := componentEquivOfReachabilityTransport B T
  refine ⟨m, ?_⟩
  intro K
  let alpha := componentAnchor G P ord B.equalityCompatibleP K
  have hK : ComponentContainsFiber G P K alpha :=
    componentContainsFiber_anchor G P ord B.equalityCompatibleP K
  have hanchor : alpha = targetComponentAnchor B ord (m K) := by
    simpa only [alpha, ord, m] using
      componentEquivOfReachabilityTransport_anchor B T K
  have hmem : alpha ∈ targetComponentFiberSet B (m K) := by
    rw [hanchor]
    exact targetComponentAnchor_mem B ord (m K)
  have hL : ComponentContainsFiber H Q (m K)
      (B.fiberColorEquiv alpha) :=
    (mem_targetComponentFiberSet_iff B (m K) alpha).1 hmem
  exact component_stableThreeWLEquivalent B T K (m K) alpha hK hL

end RestrictedColorTransport

/-! ## Public component-matching consequences -/

/-- Stable paper-3-WL gives a perfect matching of the connected components,
with paper-3-WL equivalent induced graphs on every matched pair. -/
theorem hasPerfectMatching_components_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        ThreeWLEquivalent (componentGraph G K) (componentGraph H L)) := by
  classical
  obtain ⟨e, B, T⟩ := exists_basisBridge_reachabilityTransport h
  obtain ⟨m, hm⟩ :=
    hasPerfectMatching_component_stableThreeWL_of_bridge B T
  refine ⟨m, ?_⟩
  intro K
  unfold ThreeWLEquivalent
  exact hm K

/-- At every line depth, an all-depth tower equivalence supplies such a
perfect matching of the components present at that depth.  Isolated
components are included at depth zero; precisely the edgeful components
survive into the next depth by `LineComponentCorrespondence`. -/
theorem hasPerfectMatching_components_at_depth_of_allDepth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) (r : Nat) :
    NestedMatching.HasPerfectMatching
      (fun (K : (G.iteratedLineGraph r).graph.ConnectedComponent)
          (L : (H.iteratedLineGraph r).graph.ConnectedComponent) ↦
        ThreeWLEquivalent
          (componentGraph (G.iteratedLineGraph r) K)
          (componentGraph (H.iteratedLineGraph r) L)) := by
  apply hasPerfectMatching_components_of_threeWLEquivalent
  exact h r

/-- Root-depth spelling of the preceding all-depth component matching. -/
theorem hasPerfectMatching_root_components_of_allDepth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        ThreeWLEquivalent (componentGraph G K) (componentGraph H L)) := by
  exact hasPerfectMatching_components_of_threeWLEquivalent
    ((levelThreeWLEquivalent_zero G H).1 (h 0))

/-- The same component matching closes every certified nonprolific matched
pair outright.  The certificate covers the singleton, path, cycle, and claw
branches, and the conclusion is an actual induced-component isomorphism. -/
theorem hasPerfectMatching_components_with_nonprolific_rigidity
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        ThreeWLEquivalent (componentGraph G K) (componentGraph H L) ∧
          ((CertifiedNonprolific (componentGraph G K).graph ∨
            CertifiedNonprolific (componentGraph H L).graph) →
            (componentGraph G K).Isomorphic (componentGraph H L))) := by
  obtain ⟨m, hm⟩ := hasPerfectMatching_components_of_threeWLEquivalent h
  refine ⟨m, fun K ↦ ⟨hm K, ?_⟩⟩
  intro hNonprolific
  exact
    isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific_either
      (hm K) (componentGraph_connected G K)
      (componentGraph_connected H (m K)) hNonprolific

/-- All-depth root form of the certified nonprolific component closure. -/
theorem hasPerfectMatching_root_components_with_nonprolific_rigidity
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        ThreeWLEquivalent (componentGraph G K) (componentGraph H L) ∧
          ((CertifiedNonprolific (componentGraph G K).graph ∨
            CertifiedNonprolific (componentGraph H L).graph) →
            (componentGraph G K).Isomorphic (componentGraph H L))) := by
  apply hasPerfectMatching_components_with_nonprolific_rigidity
  exact (levelThreeWLEquivalent_zero G H).1 (h 0)

/-- Reindex the next-level component matching along the checked canonical
correspondence between line-graph components and edgeful root components. -/
theorem hasPerfectMatching_edgefulRootComponents_of_lineThreeWL
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (h : ThreeWLEquivalent G.lineGraph H.lineGraph) :
    NestedMatching.HasPerfectMatching
      (fun (K : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent G.graph)
          (L : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent H.graph) ↦
        ThreeWLEquivalent
          (componentGraph G.lineGraph
            ((_root_.ILGTower.LineComponentCorrespondence.lineComponentEquivEdgefulRootComponent
              G.graph).symm K))
          (componentGraph H.lineGraph
            ((_root_.ILGTower.LineComponentCorrespondence.lineComponentEquivEdgefulRootComponent
              H.graph).symm L))) := by
  classical
  obtain ⟨m, hm⟩ := hasPerfectMatching_components_of_threeWLEquivalent h
  let eG :=
    _root_.ILGTower.LineComponentCorrespondence.lineComponentEquivEdgefulRootComponent
      G.graph
  let eH :=
    _root_.ILGTower.LineComponentCorrespondence.lineComponentEquivEdgefulRootComponent
      H.graph
  let matching :
      _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent G.graph ≃
        _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent H.graph :=
    eG.symm.trans (m.trans eH)
  refine ⟨matching, ?_⟩
  intro K
  change ThreeWLEquivalent
    (componentGraph G.lineGraph (eG.symm K))
    (componentGraph H.lineGraph (eH.symm (matching K)))
  have hmatch : eH.symm (matching K) = m (eG.symm K) := by
    change eH.symm (eH (m (eG.symm K))) = m (eG.symm K)
    exact eH.symm_apply_apply (m (eG.symm K))
  rw [hmatch]
  exact hm (eG.symm K)

/-- After the naturality isomorphisms are inserted, the same reindexed
matching is a genuine level-one paper-3-WL matching of the edgeful root
component graphs themselves. -/
theorem hasPerfectMatching_edgefulRootComponents_levelOne
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (h : ThreeWLEquivalent G.lineGraph H.lineGraph) :
    NestedMatching.HasPerfectMatching
      (fun (K : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent
            G.graph)
          (L : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent
            H.graph) ↦
        LevelThreeWLEquivalent 1
          (componentGraph G K.1) (componentGraph H L.1)) := by
  obtain ⟨m, hm⟩ :=
    hasPerfectMatching_edgefulRootComponents_of_lineThreeWL G H h
  refine ⟨m, ?_⟩
  intro K
  have hLeft : ThreeWLEquivalent
      (componentGraph G K.1).lineGraph
      (componentGraph G.lineGraph
        (correspondingLineComponent G K.1 K.2)) :=
    ThreeWLEquivalent.of_iso
      (componentLineCorrespondingIso G K.1 K.2)
  have hRight : ThreeWLEquivalent
      (componentGraph H.lineGraph
        (correspondingLineComponent H (m K).1 (m K).2))
      (componentGraph H (m K).1).lineGraph :=
    ThreeWLEquivalent.of_iso
      (componentLineCorrespondingIso H (m K).1 (m K).2).symm
  have hMiddle : ThreeWLEquivalent
      (componentGraph G.lineGraph
        (correspondingLineComponent G K.1 K.2))
      (componentGraph H.lineGraph
        (correspondingLineComponent H (m K).1 (m K).2)) := by
    simpa only [correspondingLineComponent] using hm K
  change ThreeWLEquivalent
    (componentGraph G K.1).lineGraph
    (componentGraph H (m K).1).lineGraph
  exact (hLeft.trans hMiddle).trans hRight

/-- All-depth tower equivalence therefore matches precisely the edgeful
components at every stage through their actual next-level line components.
The complementary omitted components are the isolated singleton components,
whose exact multiplicity is already transported by
`IsolatedVertexInvariant.isolatedConnectedComponentEquiv_of_allDepth`. -/
theorem hasPerfectMatching_edgefulComponents_at_depth_of_allDepth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) (r : Nat) :
    NestedMatching.HasPerfectMatching
      (fun (K : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent
            (G.iteratedLineGraph r).graph)
          (L : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent
            (H.iteratedLineGraph r).graph) ↦
        ThreeWLEquivalent
          (componentGraph (G.iteratedLineGraph r).lineGraph
            ((_root_.ILGTower.LineComponentCorrespondence.lineComponentEquivEdgefulRootComponent
                (G.iteratedLineGraph r).graph).symm K))
          (componentGraph (H.iteratedLineGraph r).lineGraph
            ((_root_.ILGTower.LineComponentCorrespondence.lineComponentEquivEdgefulRootComponent
                (H.iteratedLineGraph r).graph).symm L))) := by
  apply hasPerfectMatching_edgefulRootComponents_of_lineThreeWL
  have hNext : ThreeWLEquivalent
      (G.iteratedLineGraph (r + 1))
      (H.iteratedLineGraph (r + 1)) := by
    simpa only [LevelThreeWLEquivalent] using h (r + 1)
  simpa only [FiniteSimpleGraph.iteratedLineGraph_succ] using hNext

/-- Naturality upgrades the preceding stage-`r` edgeful matching to an
actual level-one matching of the stage-`r` component graphs. -/
theorem hasPerfectMatching_edgefulComponents_levelOne_at_depth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) (r : Nat) :
    NestedMatching.HasPerfectMatching
      (fun (K : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent
            (G.iteratedLineGraph r).graph)
          (L : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent
            (H.iteratedLineGraph r).graph) ↦
        LevelThreeWLEquivalent 1
          (componentGraph (G.iteratedLineGraph r) K.1)
          (componentGraph (H.iteratedLineGraph r) L.1)) := by
  apply hasPerfectMatching_edgefulRootComponents_levelOne
  have hNext : ThreeWLEquivalent
      (G.iteratedLineGraph (r + 1))
      (H.iteratedLineGraph (r + 1)) := by
    simpa only [LevelThreeWLEquivalent] using h (r + 1)
  simpa only [FiniteSimpleGraph.iteratedLineGraph_succ] using hNext

/-- Exact disconnected-root decomposition: isolated singleton components
are matched by the checked degree-zero invariant, while every edgeful root
component participates in a genuine level-one component matching. -/
theorem isolated_and_edgeful_component_matching_of_allDepth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) :
    Nonempty
        (IsolatedConnectedComponent G ≃
          IsolatedConnectedComponent H) ∧
      NestedMatching.HasPerfectMatching
        (fun (K : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent
              G.graph)
            (L : _root_.ILGTower.LineComponentCorrespondence.EdgefulRootComponent
              H.graph) ↦
          LevelThreeWLEquivalent 1
            (componentGraph G K.1) (componentGraph H L.1)) := by
  refine ⟨⟨isolatedConnectedComponentEquiv_of_allDepth h⟩, ?_⟩
  exact hasPerfectMatching_edgefulComponents_levelOne_at_depth h 0

end ComponentParabolicMatching
end ILGTower
