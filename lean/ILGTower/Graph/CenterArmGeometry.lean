import ILGTower.Graph.CenterQuotientMediator
import Mathlib.LinearAlgebra.Matrix.Hadamard

/-!
# The three centre fibres reached by one second-line arm step

A vertex `y` of `L²(G)` is a two-edge root wedge.  Besides its root centre,
the wedge has two outer endpoints, one on each constituent root edge.  This
file identifies the centres visible after one adjacency step from `y` in
`L²(G)`:

* every adjacent second-line vertex is centred at the centre of `y` or at
  one of its two outer endpoints;
* if the history centre has degree at least three and the two outer
  endpoints have degree at least two, all three possibilities occur.

Equivalently, if `A` is the adjacency matrix of `L²(G)` and `E` is the
`0`--`1` matrix of equality of root centres, the positive support of
`A * E` consists of exactly these three centre fibres.  Hadamard masking by
inequality of centres removes the history-centre fibre and leaves exactly
the two outer fibres.

The development is purely graph-theoretic and finite-matrix level.  It does
not assert coherent-algebra membership or Weisfeiler--Leman transport.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.CenterArmGeometry

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.CenterQuotientMediator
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

/-! ## The two outer endpoints of a second-line history -/

/-- The noncentral endpoint on the canonically oriented source root edge. -/
def sourceOuterEndpoint (y : LineTwoVertex G) : X :=
  (orientedRootWedge G y).sourceOuter

/-- The noncentral endpoint on the canonically oriented target root edge. -/
def targetOuterEndpoint (y : LineTwoVertex G) : X :=
  (orientedRootWedge G y).targetOuter

@[simp]
theorem orientedRootWedge_center (y : LineTwoVertex G) :
    (orientedRootWedge G y).center = center G y :=
  rfl

/-- The source constituent edge joins the history centre to the source
outer endpoint. -/
theorem oriented_source_edge_eq (y : LineTwoVertex G) :
    (orientedRootWedge G y).source.1 =
      s(center G y, sourceOuterEndpoint G y) := by
  exact (orientedRootWedge G y).source_eq

/-- The target constituent edge joins the history centre to the target
outer endpoint. -/
theorem oriented_target_edge_eq (y : LineTwoVertex G) :
    (orientedRootWedge G y).target.1 =
      s(center G y, targetOuterEndpoint G y) := by
  exact (orientedRootWedge G y).target_eq

theorem center_adj_sourceOuterEndpoint (y : LineTwoVertex G) :
    G.Adj (center G y) (sourceOuterEndpoint G y) := by
  rw [← G.mem_edgeSet, ← oriented_source_edge_eq G y]
  exact (orientedRootWedge G y).source.2

theorem center_adj_targetOuterEndpoint (y : LineTwoVertex G) :
    G.Adj (center G y) (targetOuterEndpoint G y) := by
  rw [← G.mem_edgeSet, ← oriented_target_edge_eq G y]
  exact (orientedRootWedge G y).target.2

theorem center_ne_sourceOuterEndpoint (y : LineTwoVertex G) :
    center G y ≠ sourceOuterEndpoint G y :=
  (orientedRootWedge G y).center_ne_sourceOuter

theorem center_ne_targetOuterEndpoint (y : LineTwoVertex G) :
    center G y ≠ targetOuterEndpoint G y :=
  (orientedRootWedge G y).center_ne_targetOuter

theorem sourceOuterEndpoint_ne_targetOuterEndpoint (y : LineTwoVertex G) :
    sourceOuterEndpoint G y ≠ targetOuterEndpoint G y :=
  (orientedRootWedge G y).sourceOuter_ne_targetOuter

/-- The two constituent root edges of a history are precisely the source
and target edges of its canonical orientation. -/
theorem constituent_iff_source_or_target
    (y : LineTwoVertex G) (e : G.edgeSet) :
    e ∈ y.1 ↔
      e = (orientedRootWedge G y).source ∨
        e = (orientedRootWedge G y).target := by
  rw [← orientedRootWedge_pair G y, Sym2.mem_iff]

/-! ## Object-level arm reachability -/

/-- A root label `u` is reached from the history `y` when some second-line
neighbour of `y` has centre `u`. -/
def CenterArmReach (y : LineTwoVertex G) (u : X) : Prop :=
  ∃ p : LineTwoVertex G,
    G.lineGraph.lineGraph.Adj y p ∧ center G p = u

/-- Every reached centre is the history centre or one of its two outer
endpoints.  This direction has no degree hypothesis. -/
theorem centerArmReach_only_center_or_outer
    (y : LineTwoVertex G) (u : X)
    (hreach : CenterArmReach G y u) :
    u = center G y ∨
      u = sourceOuterEndpoint G y ∨
        u = targetOuterEndpoint G y := by
  obtain ⟨p, hyp, hpcenter⟩ := hreach
  obtain ⟨e, hey, hep⟩ :=
    (SimpleGraph.lineGraph_adj_iff_exists.mp hyp).2
  have hpe : center G p ∈ e.1 := center_mem_constituent G p hep
  rcases (constituent_iff_source_or_target G y e).mp hey with he | he
  · rw [he, oriented_source_edge_eq G y, Sym2.mem_iff] at hpe
    rcases hpe with hcenter | houter
    · exact Or.inl (hpcenter.symm.trans hcenter)
    · exact Or.inr (Or.inl (hpcenter.symm.trans houter))
  · rw [he, oriented_target_edge_eq G y, Sym2.mem_iff] at hpe
    rcases hpe with hcenter | houter
    · exact Or.inl (hpcenter.symm.trans hcenter)
    · exact Or.inr (Or.inr (hpcenter.symm.trans houter))

/-- At degree at least three, there is an incident edge different from two
prescribed incident edges. -/
theorem exists_ne_ne_incidentEdge
    (u : X) (hdegree : 3 ≤ G.degree u)
    (e₁ e₂ : IncidentEdge G u) :
    ∃ e : IncidentEdge G u, e ≠ e₁ ∧ e ≠ e₂ := by
  classical
  let forbidden : Finset (IncidentEdge G u) := {e₁, e₂}
  have hforbidden : forbidden.card ≤ 2 := by
    change ({e₁, e₂} : Finset (IncidentEdge G u)).card ≤ 2
    calc
      ({e₁, e₂} : Finset (IncidentEdge G u)).card ≤
          ({e₂} : Finset (IncidentEdge G u)).card + 1 :=
        Finset.card_insert_le e₁ {e₂}
      _ = 2 := by simp
  have huniv : 3 ≤ (Finset.univ : Finset (IncidentEdge G u)).card := by
    simpa only [Finset.card_univ, card_incidentEdge G u] using hdegree
  have hlt : forbidden.card <
      (Finset.univ : Finset (IncidentEdge G u)).card :=
    lt_of_le_of_lt hforbidden (lt_of_lt_of_le (by omega) huniv)
  obtain ⟨e, he⟩ := Finset.sdiff_nonempty_of_card_lt_card hlt
  have hnot : e ∉ forbidden := (Finset.mem_sdiff.mp he).2
  refine ⟨e, ?_⟩
  simpa only [forbidden, Finset.mem_insert, Finset.mem_singleton,
    not_or] using hnot

private theorem centerArmReach_of_constituent_outer
    {y : LineTwoVertex G} {e : G.edgeSet} (hey : e ∈ y.1)
    {u : X} (hue : u ∈ e.1) (hcenter : center G y ≠ u)
    (hdegree : 2 ≤ G.degree u) :
    CenterArmReach G y u := by
  let eAtU : IncidentEdge G u := ⟨e, hue⟩
  obtain ⟨f, hf⟩ := exists_ne_incidentEdge G u hdegree eAtU
  have hfe : f.1 ≠ e := by
    intro h
    exact hf (Subtype.ext h)
  have hline : G.lineGraph.Adj e f.1 :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hfe.symm, ⟨u, hue, f.2⟩⟩
  let p := lineTwoVertexOfAdjacentEdges G hline
  have hpcenter : center G p = u :=
    center_lineTwoVertexOfAdjacentEdges G hline hue f.2
  refine ⟨p, ?_, hpcenter⟩
  apply SimpleGraph.lineGraph_adj_iff_exists.mpr
  refine ⟨?_, ⟨e, hey,
    left_mem_lineTwoVertexOfAdjacentEdges G hline⟩⟩
  intro hyp
  apply hcenter
  exact (congrArg (center G) hyp).trans hpcenter

/-- The source outer centre is reached when it has one incident edge besides
the source constituent edge. -/
theorem centerArmReach_sourceOuterEndpoint
    (y : LineTwoVertex G)
    (hdegree : 2 ≤ G.degree (sourceOuterEndpoint G y)) :
    CenterArmReach G y (sourceOuterEndpoint G y) := by
  let w := orientedRootWedge G y
  apply centerArmReach_of_constituent_outer G
      (y := y) (e := w.source)
  · exact (constituent_iff_source_or_target G y w.source).mpr (Or.inl rfl)
  · exact w.sourceOuter_mem_source
  · exact center_ne_sourceOuterEndpoint G y
  · exact hdegree

/-- The target outer centre is reached when it has one incident edge besides
the target constituent edge. -/
theorem centerArmReach_targetOuterEndpoint
    (y : LineTwoVertex G)
    (hdegree : 2 ≤ G.degree (targetOuterEndpoint G y)) :
    CenterArmReach G y (targetOuterEndpoint G y) := by
  let w := orientedRootWedge G y
  apply centerArmReach_of_constituent_outer G
      (y := y) (e := w.target)
  · exact (constituent_iff_source_or_target G y w.target).mpr (Or.inr rfl)
  · exact w.targetOuter_mem_target
  · exact center_ne_targetOuterEndpoint G y
  · exact hdegree

/-- The history centre itself is reached when there is a third root edge
through it besides the two history constituents. -/
theorem centerArmReach_center
    (y : LineTwoVertex G) (hdegree : 3 ≤ G.degree (center G y)) :
    CenterArmReach G y (center G y) := by
  let w := orientedRootWedge G y
  let sourceAtCenter : IncidentEdge G (center G y) :=
    ⟨w.source, w.center_mem_source⟩
  let targetAtCenter : IncidentEdge G (center G y) :=
    ⟨w.target, w.center_mem_target⟩
  obtain ⟨g, hgsource, hgtarget⟩ :=
    exists_ne_ne_incidentEdge G (center G y) hdegree
      sourceAtCenter targetAtCenter
  have hgSourceVal : g.1 ≠ w.source := by
    intro h
    exact hgsource (Subtype.ext h)
  have hgTargetVal : g.1 ≠ w.target := by
    intro h
    exact hgtarget (Subtype.ext h)
  have hline : G.lineGraph.Adj w.source g.1 :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hgSourceVal.symm,
        ⟨center G y, w.center_mem_source, g.2⟩⟩
  let p := lineTwoVertexOfAdjacentEdges G hline
  have hpcenter : center G p = center G y :=
    center_lineTwoVertexOfAdjacentEdges G hline w.center_mem_source g.2
  refine ⟨p, ?_, hpcenter⟩
  apply SimpleGraph.lineGraph_adj_iff_exists.mpr
  refine ⟨?_, ⟨w.source,
    (constituent_iff_source_or_target G y w.source).mpr (Or.inl rfl),
    left_mem_lineTwoVertexOfAdjacentEdges G hline⟩⟩
  intro hyp
  have hgp : g.1 ∈ p.1 :=
    right_mem_lineTwoVertexOfAdjacentEdges G hline
  have hgy : g.1 ∈ y.1 := by
    exact Eq.mpr
      (congrArg (fun q : LineTwoVertex G ↦ g.1 ∈ q.1) hyp) hgp
  rcases (constituent_iff_source_or_target G y g.1).mp hgy with h | h
  · exact hgSourceVal h
  · exact hgTargetVal h

/-- **Exact local arm geometry.**  Under the sharp local degree conditions,
the reached root labels are exactly the history centre and its two outer
endpoints. -/
theorem centerArmReach_iff_center_or_outer
    (y : LineTwoVertex G) (u : X)
    (hcenterDegree : 3 ≤ G.degree (center G y))
    (hsourceDegree : 2 ≤ G.degree (sourceOuterEndpoint G y))
    (htargetDegree : 2 ≤ G.degree (targetOuterEndpoint G y)) :
    CenterArmReach G y u ↔
      u = center G y ∨
        u = sourceOuterEndpoint G y ∨
          u = targetOuterEndpoint G y := by
  constructor
  · exact centerArmReach_only_center_or_outer G y u
  · rintro (h | h | h)
    · rw [h]
      exact centerArmReach_center G y hcenterDegree
    · rw [h]
      exact centerArmReach_sourceOuterEndpoint G y hsourceDegree
    · rw [h]
      exact centerArmReach_targetOuterEndpoint G y htargetDegree

/-- Minimum degree five, used elsewhere for centre recovery, implies all
local arm-existence hypotheses. -/
theorem centerArmReach_iff_center_or_outer_of_degree_five
    (hdegree : ∀ x : X, 5 ≤ G.degree x)
    (y : LineTwoVertex G) (u : X) :
    CenterArmReach G y u ↔
      u = center G y ∨
        u = sourceOuterEndpoint G y ∨
          u = targetOuterEndpoint G y :=
  centerArmReach_iff_center_or_outer G y u
    (le_trans (by omega) (hdegree (center G y)))
    (le_trans (by omega) (hdegree (sourceOuterEndpoint G y)))
    (le_trans (by omega) (hdegree (targetOuterEndpoint G y)))

/-! ## Matrix support of `A * E` -/

private theorem predicateMatrix_apply_nonneg
    {W : Type*} (R : W → W → Prop) (x y : W) :
    0 ≤ predicateMatrix R x y := by
  classical
  by_cases hR : R x y <;> simp [predicateMatrix, hR]

/-- A product of two predicate matrices has positive entry exactly when
the two relations have a composable witness. -/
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

/-- The arm-spread matrix `A * E`, with `A` the adjacency matrix of `L²(G)`
and `E` equality of root centres. -/
def centerArmSpreadMatrix :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  lineTwoAdjacencyMatrix G * sameCenterMatrix G

/-- Positive support of `A * E` is exactly object-level arm reachability. -/
theorem centerArmSpreadMatrix_pos_iff
    (y z : LineTwoVertex G) :
    0 < centerArmSpreadMatrix G y z ↔
      CenterArmReach G y (center G z) := by
  change
    0 < (predicateMatrix G.lineGraph.lineGraph.Adj *
      predicateMatrix (fun p q : LineTwoVertex G ↦
        center G p = center G q)) y z ↔ _
  rw [predicateMatrix_mul_pos_iff]
  rfl

/-- Under the local degree hypotheses, `support(A * E)` is exactly the
history-centre fibre together with the two outer-endpoint centre fibres. -/
theorem centerArmSpreadMatrix_pos_iff_center_or_outer
    (y z : LineTwoVertex G)
    (hcenterDegree : 3 ≤ G.degree (center G y))
    (hsourceDegree : 2 ≤ G.degree (sourceOuterEndpoint G y))
    (htargetDegree : 2 ≤ G.degree (targetOuterEndpoint G y)) :
    0 < centerArmSpreadMatrix G y z ↔
      center G z = center G y ∨
        center G z = sourceOuterEndpoint G y ∨
          center G z = targetOuterEndpoint G y := by
  rw [centerArmSpreadMatrix_pos_iff]
  exact centerArmReach_iff_center_or_outer G y (center G z)
    hcenterDegree hsourceDegree htargetDegree

/-- Degree-five specialization of the exact `A * E` support theorem. -/
theorem centerArmSpreadMatrix_pos_iff_center_or_outer_of_degree_five
    (hdegree : ∀ x : X, 5 ≤ G.degree x)
    (y z : LineTwoVertex G) :
    0 < centerArmSpreadMatrix G y z ↔
      center G z = center G y ∨
        center G z = sourceOuterEndpoint G y ∨
          center G z = targetOuterEndpoint G y := by
  rw [centerArmSpreadMatrix_pos_iff]
  exact centerArmReach_iff_center_or_outer_of_degree_five G hdegree
    y (center G z)

/-! ## Masking out the history-centre fibre -/

/-- The `0`--`1` mask of pairs with different centre labels. -/
def differentCenterMaskMatrix :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  predicateMatrix (fun y z ↦ center G y ≠ center G z)

/-- Mask `A * E` by inequality of centres. -/
def centerArmMaskedMatrix :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  (centerArmSpreadMatrix G).hadamard (differentCenterMaskMatrix G)

/-- Before any degree hypothesis, the masked positive support is arm
reachability together with inequality from the history centre. -/
theorem centerArmMaskedMatrix_pos_iff
    (y z : LineTwoVertex G) :
    0 < centerArmMaskedMatrix G y z ↔
      center G y ≠ center G z ∧
        CenterArmReach G y (center G z) := by
  change
    0 < centerArmSpreadMatrix G y z *
      predicateMatrix (fun p q : LineTwoVertex G ↦
        center G p ≠ center G q) y z ↔ _
  by_cases hcenter : center G y = center G z
  · simp [predicateMatrix, hcenter]
  · simp [predicateMatrix, hcenter, centerArmSpreadMatrix_pos_iff G y z]

/-- **Two-arm support theorem.**  After masking out the history-centre
fibre, positive support consists exactly of the two outer-endpoint fibres. -/
theorem centerArmMaskedMatrix_pos_iff_outer
    (y z : LineTwoVertex G)
    (hcenterDegree : 3 ≤ G.degree (center G y))
    (hsourceDegree : 2 ≤ G.degree (sourceOuterEndpoint G y))
    (htargetDegree : 2 ≤ G.degree (targetOuterEndpoint G y)) :
    0 < centerArmMaskedMatrix G y z ↔
      center G z = sourceOuterEndpoint G y ∨
        center G z = targetOuterEndpoint G y := by
  rw [centerArmMaskedMatrix_pos_iff]
  rw [centerArmReach_iff_center_or_outer G y (center G z)
    hcenterDegree hsourceDegree htargetDegree]
  constructor
  · rintro ⟨hne, hcenter | hsource | htarget⟩
    · exact (hne hcenter.symm).elim
    · exact Or.inl hsource
    · exact Or.inr htarget
  · intro houter
    refine ⟨?_, Or.inr houter⟩
    rcases houter with hsource | htarget
    · intro h
      exact center_ne_sourceOuterEndpoint G y (h.trans hsource)
    · intro h
      exact center_ne_targetOuterEndpoint G y (h.trans htarget)

/-- Degree-five specialization of the masked two-arm theorem. -/
theorem centerArmMaskedMatrix_pos_iff_outer_of_degree_five
    (hdegree : ∀ x : X, 5 ≤ G.degree x)
    (y z : LineTwoVertex G) :
    0 < centerArmMaskedMatrix G y z ↔
      center G z = sourceOuterEndpoint G y ∨
        center G z = targetOuterEndpoint G y :=
  centerArmMaskedMatrix_pos_iff_outer G y z
    (le_trans (by omega) (hdegree (center G y)))
    (le_trans (by omega) (hdegree (sourceOuterEndpoint G y)))
    (le_trans (by omega) (hdegree (targetOuterEndpoint G y)))

end ILGTower.CenterArmGeometry
