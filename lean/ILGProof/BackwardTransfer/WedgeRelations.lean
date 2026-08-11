import ILGProof.BackwardTransfer.RootWedge
import ILGProof.BackwardTransfer.RootProfiles

/-!
# Stable relations represented by root wedges

This file is the dependency-light interface between root-wedge geometry and
stable pair colors on a line graph.  It deliberately precedes both wedge-type
visibility and star-profile recovery, so neither development depends on the
other.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

variable {X C : Type*}
variable [Fintype X] [DecidableEq X] [Fintype C] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-- Turn a pair carrying an adjacent stable color into its canonical root
wedge. -/
def coloredRootWedge
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (gamma : C) (hGammaAdj : IsAdjacentLineColor G P gamma)
    (edge other : G.edgeSet) (hcolor : P.color edge other = gamma) :
    RootWedge G where
  source := edge
  target := other
  adjacent := by
    apply (hAdj.iff_of_color_eq
      (hcolor.trans (P.color_representative gamma).symm)).mpr
    exact hGammaAdj

/-- A stable adjacent relation leaving `alpha` whose every represented root
wedge is open.  Stable colors are realized, so the relation is automatically
nonempty; positive out-valency then supplies a successor at every edge in
its source fiber. -/
structure IsOpenOutgoingRelation
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (alpha : FiberColor P) (gamma : C) : Prop where
  sourceFiber : P.sourceFiberColor hEq gamma = alpha
  adjacent : IsAdjacentLineColor G P gamma
  isOpen : ∀ (edge other : G.edgeSet)
      (hcolor : P.color edge other = gamma),
    (coloredRootWedge G P hAdj gamma adjacent edge other hcolor).IsOpen

/-- Openness is constant on every adjacent stable relation.  This is the
precise interface supplied by wedge-type visibility and consumed by the
closed-wedge branch of star-profile recovery. -/
def WedgeOpennessCompatible : Prop :=
  ∀ w₁ w₂ : RootWedge G,
    P.color w₁.source w₁.target = P.color w₂.source w₂.target →
      (w₁.IsOpen ↔ w₂.IsOpen)

variable {Y D : Type*}
variable [Fintype Y] [DecidableEq Y] [Fintype D] [DecidableEq D]
variable (H : SimpleGraph Y) [DecidableRel H.Adj]
variable (Q : StablePairPartition H.edgeSet D)

/-- Openness agrees for every pair of root wedges whose stable line colors
correspond under a prescribed color equivalence.  This dependency-light
interface is the output of mixed-wedge exclusion and the input to transported
star-profile recovery. -/
def CrossWedgeOpennessCompatible (e : C ≃ D) : Prop :=
  ∀ (wG : RootWedge G) (wH : RootWedge H),
    Q.color wH.source wH.target = e (P.color wG.source wG.target) →
      (wG.IsOpen ↔ wH.IsOpen)

end ILGProof.BackwardTransfer
