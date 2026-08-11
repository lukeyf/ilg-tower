import ILGProof.PairRefinement.FiberStructure
import ILGProof.PairRefinement.LineGraphInvariants

/-!
# Root star and dart profiles

This file introduces the root-graph counting data used in Appendix A.2.
The stable partition lives on the vertices of the line graph, namely the
edges of the root graph.  Star profiles count incident root edges by their
diagonal stable fiber, while dart profiles refine one endpoint wing of an
edge by the stable relation from that edge to the other incident edges.

The main theorem is the exact additive counting identity (A.1).  Profiles
are `Nat`-valued, and no subtraction of count vectors is used.
-/

set_option autoImplicit false

namespace ILGProof.BackwardTransfer

open scoped BigOperators

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

variable {X C : Type*}
variable [Fintype X] [DecidableEq X] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-- The coordinate type of a root star profile. -/
abbrev StarProfile := FiberColor P → Nat

/-- The coordinate type of a root dart profile. -/
abbrev DartProfile := C → Nat

/-- The incidence condition defining a root dart. -/
def IsDart (u : X) (edge : G.edgeSet) : Prop := u ∈ edge.1

/-- The root edges in one diagonal stable fiber of the line graph. -/
def edgeFiber (alpha : FiberColor P) : Finset G.edgeSet :=
  Finset.univ.filter fun edge => P.vertexColor edge = alpha.1

omit [DecidableEq X] in
@[simp]
theorem mem_edgeFiber_iff (alpha : FiberColor P) (edge : G.edgeSet) :
    edge ∈ edgeFiber G P alpha ↔ P.vertexColor edge = alpha.1 := by
  simp [edgeFiber]

omit [DecidableEq X] in
/-- Membership in an edge fiber can equivalently be expressed using the
packaged diagonal-fiber color. -/
theorem mem_edgeFiber_iff_diagonalFiberColor
    (hEq : EqualityCompatible P) (alpha : FiberColor P)
    (edge : G.edgeSet) :
    edge ∈ edgeFiber G P alpha ↔
      P.diagonalFiberColor hEq edge = alpha := by
  rw [mem_edgeFiber_iff]
  constructor
  · intro h
    apply Subtype.ext
    exact h
  · intro h
    exact congrArg Subtype.val h

/-- The star profile of a root vertex: the `alpha` coordinate counts the
incident root edges in diagonal line-graph fiber `alpha`. -/
def starProfile (u : X) : StarProfile G P :=
  fun alpha => ((edgeFiber G P alpha).filter fun edge => u ∈ edge.1).card

/-- The dart profile at the endpoint `u` of `edge`.  It is defined on all
pairs `(u,edge)`; the recovery theorems use it under the dart condition
`u ∈ edge.1`. -/
def dartProfile (u : X) (edge : G.edgeSet) : DartProfile (C := C) :=
  fun rho =>
    (Finset.univ.filter fun other : G.edgeSet =>
      other ≠ edge ∧ u ∈ other.1 ∧ P.color edge other = rho).card

/-- A stable relation color whose support consists of adjacent vertices in
the line graph.  Adjacency compatibility makes the representative-based
definition independent of the representative. -/
def IsAdjacentLineColor (rho : C) : Prop :=
  G.lineGraph.Adj (P.representative rho).1 (P.representative rho).2

/-- The relations occurring in the `(alpha,beta)` summand of (A.1). -/
noncomputable def IsWingRelation
    (hEq : EqualityCompatible P) (alpha beta : FiberColor P)
    (rho : C) : Prop :=
  P.sourceFiberColor hEq rho = alpha ∧
    P.targetFiberColor hEq rho = beta ∧
    IsAdjacentLineColor G P rho

noncomputable instance isWingRelationDecidable
    (hEq : EqualityCompatible P) (alpha beta : FiberColor P) (rho : C) :
    Decidable (IsWingRelation G P hEq alpha beta rho) :=
  Classical.propDecidable _

/-- **Star from one dart, equation (A.1).**

If `edge` lies in diagonal fiber `alpha` and is incident with `u`, its own
contribution to the `beta` coordinate is `1[alpha = beta]`.  Every other
incident `beta`-edge belongs to exactly one adjacent stable relation from
source fiber `alpha` to target fiber `beta`, and is counted in the
corresponding dart-profile coordinate. -/
theorem starProfile_eq_indicator_add_dartProfile_sum
    [Fintype C]
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (u : X) (edge : G.edgeSet) (hu : u ∈ edge.1)
    (alpha beta : FiberColor P)
    (hedge : P.diagonalFiberColor hEq edge = alpha) :
    starProfile G P u beta =
      (if alpha = beta then 1 else 0) +
        ∑ rho : C,
          if IsWingRelation G P hEq alpha beta rho then
            dartProfile G P u edge rho
          else 0 := by
  classical
  let incidentBeta : Finset G.edgeSet :=
    (edgeFiber G P beta).filter fun other => u ∈ other.1
  let otherBeta : Finset G.edgeSet := incidentBeta.erase edge
  let relationColor : G.edgeSet → C := fun other => P.color edge other
  have hedge_mem_iff : edge ∈ incidentBeta ↔ alpha = beta := by
    simp only [incidentBeta, Finset.mem_filter, mem_edgeFiber_iff]
    constructor
    · rintro ⟨hbeta, _⟩
      apply Subtype.ext
      have hdiag : P.vertexColor edge = alpha.1 := by
        simpa only [diagonalFiberColor_val] using congrArg Subtype.val hedge
      exact hdiag.symm.trans hbeta
    · intro hab
      subst beta
      refine ⟨?_, hu⟩
      simpa only [diagonalFiberColor_val] using
        congrArg Subtype.val hedge
  have hfiber :
      otherBeta.card =
        ∑ rho : C,
          if IsWingRelation G P hEq alpha beta rho then
            dartProfile G P u edge rho
          else 0 := by
    have hpartition := Finset.card_eq_sum_card_fiberwise
      (s := otherBeta) (t := (Finset.univ : Finset C))
      (f := relationColor) (by simp)
    rw [hpartition]
    apply Finset.sum_congr rfl
    intro rho _
    by_cases hwing : IsWingRelation G P hEq alpha beta rho
    · rw [if_pos hwing]
      apply congrArg Finset.card
      ext other
      simp only [Finset.mem_filter, Finset.mem_erase, otherBeta, incidentBeta,
        mem_edgeFiber_iff, relationColor, Finset.mem_univ,
        true_and]
      constructor
      · rintro ⟨⟨hne, ⟨hbeta, hui⟩⟩, hcolor⟩
        exact ⟨hne, hui, hcolor⟩
      · rintro ⟨hne, hui, hcolor⟩
        refine ⟨⟨hne, ?_, hui⟩, hcolor⟩
        have htgt := P.targetFiberColor_color hEq edge other
        have htgtRho : P.targetFiberColor hEq rho =
            P.diagonalFiberColor hEq other := by
          simpa only [hcolor] using htgt
        have hbetaFiber : P.diagonalFiberColor hEq other = beta := by
          exact htgtRho.symm.trans hwing.2.1
        exact congrArg Subtype.val hbetaFiber
    · rw [if_neg hwing]
      apply Finset.card_eq_zero.mpr
      apply Finset.eq_empty_of_forall_notMem
      intro other hother
      apply hwing
      simp only [Finset.mem_filter, Finset.mem_erase, otherBeta, incidentBeta,
        mem_edgeFiber_iff, relationColor] at hother
      rcases hother with ⟨⟨hne, hbeta, hui⟩, hcolor⟩
      have hsrc := P.sourceFiberColor_color hEq edge other
      have htgt := P.targetFiberColor_color hEq edge other
      have hsrcRho : P.sourceFiberColor hEq rho =
          P.diagonalFiberColor hEq edge := by
        simpa only [hcolor] using hsrc
      have htgtRho : P.targetFiberColor hEq rho =
          P.diagonalFiberColor hEq other := by
        simpa only [hcolor] using htgt
      have hadjEdges : G.lineGraph.Adj edge other :=
        SimpleGraph.lineGraph_adj_iff_exists.mpr
          ⟨hne.symm, ⟨u, hu, hui⟩⟩
      have hrepresentative :
          IsAdjacentLineColor G P rho := by
        unfold IsAdjacentLineColor
        apply (hAdj.iff_of_color_eq ?_).mp hadjEdges
        exact hcolor.trans (P.color_representative rho).symm
      refine ⟨?_, ?_, hrepresentative⟩
      · exact hsrcRho.trans hedge
      · apply Subtype.ext
        exact congrArg Subtype.val htgtRho |>.trans hbeta
  change incidentBeta.card = _
  by_cases hab : alpha = beta
  · rw [if_pos hab]
    have hedgeMem : edge ∈ incidentBeta := hedge_mem_iff.mpr hab
    have hcard := Finset.card_erase_add_one hedgeMem
    calc
      incidentBeta.card = otherBeta.card + 1 := by
        simpa only [otherBeta] using hcard.symm
      _ = 1 + otherBeta.card := Nat.add_comm _ _
      _ = 1 + ∑ rho : C,
            if IsWingRelation G P hEq alpha beta rho then
              dartProfile G P u edge rho
            else 0 := congrArg (fun n => 1 + n) hfiber
  · rw [if_neg hab]
    have hedgeNotMem : edge ∉ incidentBeta := by
      simpa only [hedge_mem_iff] using hab
    calc
      incidentBeta.card = otherBeta.card := by
        simp only [otherBeta, Finset.erase_eq_of_notMem hedgeNotMem]
      _ = 0 + ∑ rho : C,
            if IsWingRelation G P hEq alpha beta rho then
              dartProfile G P u edge rho
            else 0 := by simpa only [Nat.zero_add] using hfiber

end ILGProof.BackwardTransfer
