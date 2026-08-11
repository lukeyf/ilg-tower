import ILGTower.Graph.KneserCenterRelation
import ILGProof.PairRefinement.CoherentAlgebra

/-!
# Root adjacency as a quotient of adjacency on the second line graph

The vertices of `L²(G)` are two-edge wedges in `G`.  The centre map sends a
wedge to its common root endpoint.  This file proves the exact geometry of
adjacency between two distinct centre fibres:

* two second-line vertices with different centres are adjacent precisely
  when they share a constituent root edge;
* that shared edge is necessarily the root edge joining their centres;
* consequently cross-fibre adjacency can only occur over an edge of `G`;
* if both endpoints have degree at least two, every edge of `G` has such a
  cross-fibre adjacency witness.

Thus, under minimum degree at least two (and in particular under the
degree-five hypothesis used for Kneser centre recovery), the quotient of
cross-fibre adjacency by the centre fibres is exactly `G`.

The final section records the corresponding matrix statement.  If `E` is
the `0`--`1` matrix of equality of centres and `A` is the adjacency matrix
of `L²(G)`, then the positive support of `E * A * E`, after deleting the
diagonal centre blocks, is constant on centre blocks and quotients exactly
to root adjacency.  These are finite graph and matrix facts only; no
Weisfeiler--Leman transport claim is made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.CenterQuotientMediator

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.KneserCenterRelation
open ILGTower.LineTwoCenter

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance rootLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-! ## Canonical edges and second-line vertices -/

/-- The root edge determined by an adjacency proof.  Proof irrelevance makes
this independent of the particular proof supplied. -/
def rootEdge {u v : X} (huv : G.Adj u v) : G.edgeSet :=
  ⟨s(u, v), huv⟩

@[simp]
theorem rootEdge_val {u v : X} (huv : G.Adj u v) :
    (rootEdge G huv).1 = s(u, v) :=
  rfl

theorem left_mem_rootEdge {u v : X} (huv : G.Adj u v) :
    u ∈ (rootEdge G huv).1 :=
  Sym2.mem_mk_left _ _

theorem right_mem_rootEdge {u v : X} (huv : G.Adj u v) :
    v ∈ (rootEdge G huv).1 :=
  Sym2.mem_mk_right _ _

/-- Regard two adjacent root edges as the corresponding vertex of `L²(G)`. -/
def lineTwoVertexOfAdjacentEdges {e f : G.edgeSet}
    (hef : G.lineGraph.Adj e f) : LineTwoVertex G :=
  ⟨s(e, f), hef⟩

@[simp]
theorem left_mem_lineTwoVertexOfAdjacentEdges {e f : G.edgeSet}
    (hef : G.lineGraph.Adj e f) :
    e ∈ (lineTwoVertexOfAdjacentEdges G hef).1 :=
  Sym2.mem_mk_left _ _

@[simp]
theorem right_mem_lineTwoVertexOfAdjacentEdges {e f : G.edgeSet}
    (hef : G.lineGraph.Adj e f) :
    f ∈ (lineTwoVertexOfAdjacentEdges G hef).1 :=
  Sym2.mem_mk_right _ _

/-- If the two constituent root edges meet at `u`, the associated
second-line vertex has centre `u`. -/
theorem center_lineTwoVertexOfAdjacentEdges
    {e f : G.edgeSet} (hef : G.lineGraph.Adj e f) {u : X}
    (hue : u ∈ e.1) (huf : u ∈ f.1) :
    center G (lineTwoVertexOfAdjacentEdges G hef) = u := by
  have hmem : lineTwoVertexOfAdjacentEdges G hef ∈ centerFiber G u := by
    apply (mem_centerFiber_iff_of_pair_eq G u
      (lineTwoVertexOfAdjacentEdges G hef) (e := e) (f := f) rfl).mpr
    exact ⟨hue, huf⟩
  exact hmem

/-! ## Exact cross-fibre adjacency -/

/-- For vertices with different root centres, second-line adjacency is
exactly the existence of a shared constituent root edge. -/
theorem lineTwo_adj_iff_exists_shared_constituent
    {y z : LineTwoVertex G} (hcenter : center G y ≠ center G z) :
    G.lineGraph.lineGraph.Adj y z ↔
      ∃ e : G.edgeSet, e ∈ y.1 ∧ e ∈ z.1 := by
  constructor
  · intro hadj
    exact (SimpleGraph.lineGraph_adj_iff_exists.mp hadj).2
  · intro hshared
    apply SimpleGraph.lineGraph_adj_iff_exists.mpr
    refine ⟨?_, hshared⟩
    intro hyz
    exact hcenter (congrArg (center G) hyz)

/-- A constituent shared by wedges centred at distinct `u` and `v` is the
unique root edge `s(u,v)`. -/
theorem shared_constituent_val_eq_root_pair
    {u v : X} (huv : u ≠ v) {y z : LineTwoVertex G}
    (hy : center G y = u) (hz : center G z = v)
    {e : G.edgeSet} (hey : e ∈ y.1) (hez : e ∈ z.1) :
    e.1 = s(u, v) := by
  have hue : u ∈ e.1 := by
    rw [← hy]
    exact center_mem_constituent G y hey
  have hve : v ∈ e.1 := by
    rw [← hz]
    exact center_mem_constituent G z hez
  exact Sym2.eq_of_ne_mem huv hue hve
    (Sym2.mem_mk_left _ _) (Sym2.mem_mk_right _ _)

/-- Cross-fibre adjacency forces adjacency of the two root centres.  No
degree hypothesis is needed in this direction. -/
theorem root_adj_of_lineTwo_adj
    {u v : X} (huv : u ≠ v) {y z : LineTwoVertex G}
    (hy : center G y = u) (hz : center G z = v)
    (hadj : G.lineGraph.lineGraph.Adj y z) :
    G.Adj u v := by
  have hcenter : center G y ≠ center G z := by
    intro h
    exact huv (hy.symm.trans (h.trans hz))
  obtain ⟨e, hey, hez⟩ :=
    (lineTwo_adj_iff_exists_shared_constituent G hcenter).mp hadj
  have he := shared_constituent_val_eq_root_pair G huv hy hz hey hez
  rw [← G.mem_edgeSet, ← he]
  exact e.2

/-- With an explicit root adjacency proof, cross-fibre adjacency says
exactly that both wedges contain the canonical edge joining their centres. -/
theorem lineTwo_adj_iff_rootEdge_mem
    {u v : X} (huv : G.Adj u v) {y z : LineTwoVertex G}
    (hy : center G y = u) (hz : center G z = v) :
    G.lineGraph.lineGraph.Adj y z ↔
      rootEdge G huv ∈ y.1 ∧ rootEdge G huv ∈ z.1 := by
  have hcenter : center G y ≠ center G z := by
    intro h
    exact huv.ne (hy.symm.trans (h.trans hz))
  rw [lineTwo_adj_iff_exists_shared_constituent G hcenter]
  constructor
  · rintro ⟨e, hey, hez⟩
    have heVal := shared_constituent_val_eq_root_pair G huv.ne hy hz hey hez
    have he : e = rootEdge G huv := Subtype.ext heVal
    simpa only [he] using And.intro hey hez
  · rintro ⟨hey, hez⟩
    exact ⟨rootEdge G huv, hey, hez⟩

/-! ## Existence of cross-fibre witnesses -/

/-- There is an adjacency witness between the centre fibres over `u` and
`v`. -/
def CenterFiberAdjacency (u v : X) : Prop :=
  ∃ y z : LineTwoVertex G,
    center G y = u ∧ center G z = v ∧
      G.lineGraph.lineGraph.Adj y z

/-- At a vertex of degree at least two, every distinguished incident edge
has a different incident edge beside it. -/
theorem exists_ne_incidentEdge
    (u : X) (hdegree : 2 ≤ G.degree u) (e₀ : IncidentEdge G u) :
    ∃ e : IncidentEdge G u, e ≠ e₀ := by
  have hcard : 1 < Fintype.card (IncidentEdge G u) := by
    rw [card_incidentEdge G u]
    omega
  exact Fintype.exists_ne_of_one_lt_card hcard e₀

private theorem exists_alternate_at_left
    {u v : X} (huv : G.Adj u v) (hdegree : 2 ≤ G.degree u) :
    ∃ e : IncidentEdge G u, e.1 ≠ rootEdge G huv := by
  let e₀ : IncidentEdge G u :=
    ⟨rootEdge G huv, left_mem_rootEdge G huv⟩
  obtain ⟨e, he⟩ := exists_ne_incidentEdge G u hdegree e₀
  refine ⟨e, ?_⟩
  intro hval
  exact he (Subtype.ext hval)

private theorem exists_alternate_at_right
    {u v : X} (huv : G.Adj u v) (hdegree : 2 ≤ G.degree v) :
    ∃ e : IncidentEdge G v, e.1 ≠ rootEdge G huv := by
  let e₀ : IncidentEdge G v :=
    ⟨rootEdge G huv, right_mem_rootEdge G huv⟩
  obtain ⟨e, he⟩ := exists_ne_incidentEdge G v hdegree e₀
  refine ⟨e, ?_⟩
  intro hval
  exact he (Subtype.ext hval)

/-- Every root edge has a cross-fibre adjacency witness when each endpoint
has one additional incident edge.  Degree two is the exact local condition
needed by this construction. -/
theorem centerFiberAdjacency_of_root_adj
    {u v : X} (huv : G.Adj u v)
    (hdegreeU : 2 ≤ G.degree u) (hdegreeV : 2 ≤ G.degree v) :
    CenterFiberAdjacency G u v := by
  obtain ⟨eu, heu⟩ := exists_alternate_at_left G huv hdegreeU
  obtain ⟨ev, hev⟩ := exists_alternate_at_right G huv hdegreeV
  let e := rootEdge G huv
  have hlineU : G.lineGraph.Adj e eu.1 :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨heu.symm, ⟨u, left_mem_rootEdge G huv, eu.2⟩⟩
  have hlineV : G.lineGraph.Adj e ev.1 :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hev.symm, ⟨v, right_mem_rootEdge G huv, ev.2⟩⟩
  let y := lineTwoVertexOfAdjacentEdges G hlineU
  let z := lineTwoVertexOfAdjacentEdges G hlineV
  have hy : center G y = u :=
    center_lineTwoVertexOfAdjacentEdges G hlineU
      (left_mem_rootEdge G huv) eu.2
  have hz : center G z = v :=
    center_lineTwoVertexOfAdjacentEdges G hlineV
      (right_mem_rootEdge G huv) ev.2
  refine ⟨y, z, hy, hz, ?_⟩
  apply (lineTwo_adj_iff_rootEdge_mem G huv hy hz).mpr
  exact ⟨left_mem_lineTwoVertexOfAdjacentEdges G hlineU,
    left_mem_lineTwoVertexOfAdjacentEdges G hlineV⟩

/-- **Root adjacency quotient theorem, local form.**  For distinct root
vertices whose degrees are at least two, adjacency of their centre fibres
is equivalent to root adjacency. -/
theorem centerFiberAdjacency_iff_root_adj
    {u v : X} (huv : u ≠ v)
    (hdegreeU : 2 ≤ G.degree u) (hdegreeV : 2 ≤ G.degree v) :
    CenterFiberAdjacency G u v ↔ G.Adj u v := by
  constructor
  · rintro ⟨y, z, hy, hz, hadj⟩
    exact root_adj_of_lineTwo_adj G huv hy hz hadj
  · intro hadj
    exact centerFiberAdjacency_of_root_adj G hadj hdegreeU hdegreeV

/-- The degree-five regime needed for centre recovery is more than enough
for the quotient mediator. -/
theorem centerFiberAdjacency_iff_root_adj_of_degree_five
    (hdegree : ∀ w : X, 5 ≤ G.degree w) {u v : X} (huv : u ≠ v) :
    CenterFiberAdjacency G u v ↔ G.Adj u v :=
  centerFiberAdjacency_iff_root_adj G huv
    (le_trans (by omega) (hdegree u))
    (le_trans (by omega) (hdegree v))

/-! ## The block-constant lifted relation -/

/-- Delete the diagonal centre blocks from the fibre adjacency witness
relation. -/
def RootAdjacencyLift (y z : LineTwoVertex G) : Prop :=
  center G y ≠ center G z ∧
    CenterFiberAdjacency G (center G y) (center G z)

/-- Under minimum degree two, the lifted relation is literally root
adjacency evaluated on the two centre labels. -/
theorem rootAdjacencyLift_iff_root_adj
    (hdegree : ∀ w : X, 2 ≤ G.degree w)
    (y z : LineTwoVertex G) :
    RootAdjacencyLift G y z ↔ G.Adj (center G y) (center G z) := by
  constructor
  · rintro ⟨hne, hwitness⟩
    exact (centerFiberAdjacency_iff_root_adj G hne
      (hdegree (center G y)) (hdegree (center G z))).mp hwitness
  · intro hadj
    refine ⟨hadj.ne, ?_⟩
    exact (centerFiberAdjacency_iff_root_adj G hadj.ne
      (hdegree (center G y)) (hdegree (center G z))).mpr hadj

/-- The lifted relation is constant on every pair of centre blocks. -/
theorem rootAdjacencyLift_congr_center
    {y y' z z' : LineTwoVertex G}
    (hy : center G y = center G y') (hz : center G z = center G z') :
    RootAdjacencyLift G y z ↔ RootAdjacencyLift G y' z' := by
  simp only [RootAdjacencyLift, hy, hz]

/-! ## Positive support of `E * A * E` -/

private theorem predicateMatrix_apply_nonneg
    {W : Type*} (R : W → W → Prop) (x y : W) :
    0 ≤ predicateMatrix R x y := by
  classical
  by_cases hR : R x y <;> simp [predicateMatrix, hR]

private theorem predicateMatrix_mul_apply_nonneg
    {W : Type*} [Fintype W]
    (R S : W → W → Prop) (x z : W) :
    0 ≤ (predicateMatrix R * predicateMatrix S) x z := by
  classical
  rw [Matrix.mul_apply]
  exact Finset.sum_nonneg fun y _ ↦
    mul_nonneg (predicateMatrix_apply_nonneg R x y)
      (predicateMatrix_apply_nonneg S y z)

/-- A product of two `0`--`1` predicate matrices has positive entry exactly
when the two relations have a composable witness. -/
private theorem predicateMatrix_mul_pos_iff
    {W : Type*} [Fintype W]
    (R S : W → W → Prop) (x z : W) :
    0 < (predicateMatrix R * predicateMatrix S) x z ↔
      ∃ y : W, R x y ∧ S y z := by
  classical
  rw [Matrix.mul_apply]
  rw [Finset.sum_pos_iff_of_nonneg]
  · simp only [Finset.mem_univ, true_and]
    constructor
    · rintro ⟨y, hypos⟩
      by_cases hR : R x y
      · by_cases hS : S y z
        · exact ⟨y, hR, hS⟩
        · simp [predicateMatrix, hS] at hypos
      · simp [predicateMatrix, hR] at hypos
    · rintro ⟨y, hR, hS⟩
      refine ⟨y, ?_⟩
      simp [predicateMatrix, hR, hS]
  · intro y _
    exact mul_nonneg (predicateMatrix_apply_nonneg R x y)
      (predicateMatrix_apply_nonneg S y z)

/-- Positive support of a triple product of predicate matrices is relational
triple composition. -/
private theorem predicateMatrix_mul_mul_pos_iff
    {W : Type*} [Fintype W]
    (R S T : W → W → Prop) (x w : W) :
    0 < (predicateMatrix R * predicateMatrix S * predicateMatrix T) x w ↔
      ∃ y z : W, R x y ∧ S y z ∧ T z w := by
  classical
  constructor
  · intro hpos
    rw [Matrix.mul_apply] at hpos
    have hnonneg : ∀ z ∈ (Finset.univ : Finset W),
        0 ≤ (predicateMatrix R * predicateMatrix S) x z *
          predicateMatrix T z w := by
      intro z _
      exact mul_nonneg (predicateMatrix_mul_apply_nonneg R S x z)
        (predicateMatrix_apply_nonneg T z w)
    obtain ⟨z, _hzmem, hzpos⟩ :=
      (Finset.sum_pos_iff_of_nonneg hnonneg).mp hpos
    have hT : T z w := by
      by_contra hnot
      simp [predicateMatrix, hnot] at hzpos
    have hRSpos : 0 < (predicateMatrix R * predicateMatrix S) x z := by
      simpa [predicateMatrix, hT] using hzpos
    obtain ⟨y, hRy, hSz⟩ :=
      (predicateMatrix_mul_pos_iff R S x z).mp hRSpos
    exact ⟨y, z, hRy, hSz, hT⟩
  · rintro ⟨y, z, hRy, hSz, hTw⟩
    have hRSpos : 0 < (predicateMatrix R * predicateMatrix S) x z :=
      (predicateMatrix_mul_pos_iff R S x z).mpr ⟨y, hRy, hSz⟩
    rw [Matrix.mul_apply]
    apply Finset.sum_pos'
    · intro q _
      exact mul_nonneg (predicateMatrix_mul_apply_nonneg R S x q)
        (predicateMatrix_apply_nonneg T q w)
    · refine ⟨z, Finset.mem_univ z, ?_⟩
      simpa [predicateMatrix, hTw] using hRSpos

/-- The centre-equivalence matrix `E`. -/
def sameCenterMatrix :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  predicateMatrix (fun y z ↦ center G y = center G z)

/-- The adjacency matrix `A` of `L²(G)`. -/
def lineTwoAdjacencyMatrix :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  predicateMatrix G.lineGraph.lineGraph.Adj

/-- The unnormalised block-spread matrix `E * A * E`.  Its values include
fibre multiplicities; its support is the invariant needed for the quotient. -/
def centerBlockSpreadMatrix :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  sameCenterMatrix G * lineTwoAdjacencyMatrix G * sameCenterMatrix G

/-- Positive support of `E * A * E` is exactly existence of an adjacency
witness between the two labelled centre fibres. -/
theorem centerBlockSpreadMatrix_pos_iff
    (y z : LineTwoVertex G) :
    0 < centerBlockSpreadMatrix G y z ↔
      CenterFiberAdjacency G (center G y) (center G z) := by
  rw [show centerBlockSpreadMatrix G =
      predicateMatrix (fun a b : LineTwoVertex G ↦ center G a = center G b) *
        predicateMatrix G.lineGraph.lineGraph.Adj *
          predicateMatrix (fun a b : LineTwoVertex G ↦
            center G a = center G b) by rfl]
  rw [predicateMatrix_mul_mul_pos_iff]
  constructor
  · rintro ⟨p, q, hyp, hpq, hqz⟩
    exact ⟨p, q, hyp.symm, hqz, hpq⟩
  · rintro ⟨p, q, hp, hq, hpq⟩
    exact ⟨p, q, hp.symm, hpq, hq⟩

/-- Delete the diagonal centre blocks from the positive support of
`E * A * E`. -/
def CenterBlockSpreadSupport (y z : LineTwoVertex G) : Prop :=
  center G y ≠ center G z ∧ 0 < centerBlockSpreadMatrix G y z

/-- The masked block-spread support is exactly the lifted fibre relation. -/
theorem centerBlockSpreadSupport_iff_rootAdjacencyLift
    (y z : LineTwoVertex G) :
    CenterBlockSpreadSupport G y z ↔ RootAdjacencyLift G y z := by
  rw [CenterBlockSpreadSupport, RootAdjacencyLift,
    centerBlockSpreadMatrix_pos_iff]

/-- The block-spread support is constant on pairs of centre fibres. -/
theorem centerBlockSpreadSupport_congr_center
    {y y' z z' : LineTwoVertex G}
    (hy : center G y = center G y') (hz : center G z = center G z') :
    CenterBlockSpreadSupport G y z ↔
      CenterBlockSpreadSupport G y' z' := by
  rw [centerBlockSpreadSupport_iff_rootAdjacencyLift,
    centerBlockSpreadSupport_iff_rootAdjacencyLift]
  exact rootAdjacencyLift_congr_center G hy hz

/-- **Block-spread quotient theorem.**  Under minimum root degree two, the
masked positive support of `E * A * E` quotients exactly to adjacency in
`G`. -/
theorem centerBlockSpreadSupport_iff_root_adj
    (hdegree : ∀ w : X, 2 ≤ G.degree w)
    (y z : LineTwoVertex G) :
    CenterBlockSpreadSupport G y z ↔
      G.Adj (center G y) (center G z) := by
  rw [centerBlockSpreadSupport_iff_rootAdjacencyLift]
  exact rootAdjacencyLift_iff_root_adj G hdegree y z

end ILGTower.CenterQuotientMediator
