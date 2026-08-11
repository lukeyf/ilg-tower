import ILGProof.BackwardTransfer.EndpointCollision
import Mathlib.Data.Sym.Sym2.Order

/-!
# Recovered unordered endpoint degrees

The exceptional local-signature collision has been eliminated in the
residual branch.  This file repackages the exact parameter result in the
form used by the remaining Appendix A constructions: every diagonal line
fiber fixes the unordered pair of root endpoint degrees, and these pairs
transport across the canonical line bridge.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- The unordered pair of root degrees at the endpoints of a root edge. -/
def edgeEndpointDegrees (edge : G.edgeSet) : Sym2 Nat :=
  edge.1.map (fun x => G.degree x)

@[simp]
theorem edgeEndpointDegrees_mk {u v : X} (huv : G.Adj u v) :
    edgeEndpointDegrees G (⟨s(u, v), huv⟩ : G.edgeSet) =
      s(G.degree u, G.degree v) := by
  simp [edgeEndpointDegrees]

/-- Equality of the sorted A.2 parameter triples implies equality of the
unordered endpoint-degree pairs. -/
theorem edgeEndpointDegrees_mk_eq_of_rootEdgeLocalParameters_eq
    {u v : X} {x y : Y} (huv : G.Adj u v) (hxy : H.Adj x y)
    (hparameters : rootEdgeLocalParameters G u v =
      rootEdgeLocalParameters H x y) :
    edgeEndpointDegrees G (⟨s(u, v), huv⟩ : G.edgeSet) =
      edgeEndpointDegrees H (⟨s(x, y), hxy⟩ : H.edgeSet) := by
  have hparts := hparameters
  unfold rootEdgeLocalParameters at hparts
  simp only [Prod.mk.injEq] at hparts
  have hexcess :
      s(endpointExcess G u, endpointExcess G v) =
        s(endpointExcess H x, endpointExcess H y) := by
    apply Sym2.inf_eq_inf_and_sup_eq_sup.mp
    constructor
    · simpa using hparts.1
    · simpa using hparts.2.1
  have hmapped := congrArg (Sym2.map fun n : Nat => n + 1) hexcess
  have hu := degree_eq_endpointExcess_add_one_of_adj G huv
  have hv := degree_eq_endpointExcess_add_one_of_adj G huv.symm
  have hx := degree_eq_endpointExcess_add_one_of_adj H hxy
  have hy := degree_eq_endpointExcess_add_one_of_adj H hxy.symm
  simpa [hu, hv, hx, hy] using hmapped

variable (Ctxt : ResidualContext G H)

/-- Corresponding residual line fibers have the same unordered endpoint
degrees. -/
theorem ResidualContext.edgeEndpointDegrees_transport
    {u v : X} {x y : Y} (huv : G.Adj u v) (hxy : H.Adj x y)
    (hfiber : lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor
          (⟨s(u, v), huv⟩ : G.edgeSet)) =
      (LinePartitionH G H).vertexColor
        (⟨s(x, y), hxy⟩ : H.edgeSet)) :
    edgeEndpointDegrees G (⟨s(u, v), huv⟩ : G.edgeSet) =
      edgeEndpointDegrees H (⟨s(x, y), hxy⟩ : H.edgeSet) := by
  apply edgeEndpointDegrees_mk_eq_of_rootEdgeLocalParameters_eq G H huv hxy
  exact ResidualContext.rootEdgeLocalParameters_transport G H Ctxt
    huv hxy hfiber

/-- Endpoint degrees are constant within every left diagonal line fiber. -/
theorem ResidualContext.edgeEndpointDegrees_eq_of_vertexColor_eq_G
    (Ctxt : ResidualContext G H) (edge other : G.edgeSet)
    (hcolor : (LinePartitionG G H).vertexColor edge =
      (LinePartitionG G H).vertexColor other) :
    edgeEndpointDegrees G edge = edgeEndpointDegrees G other := by
  rcases edge with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ u v =>
      rcases other with ⟨other, hother⟩
      induction other using Sym2.inductionOn with
      | _ a b =>
          change G.Adj u v at hedge
          change G.Adj a b at hother
          apply edgeEndpointDegrees_mk_eq_of_rootEdgeLocalParameters_eq
            G G hedge hother
          exact ResidualContext.rootEdgeLocalParameters_eq_of_same_fiber_G
            G H Ctxt hedge hother hcolor

/-- Endpoint degrees are constant within every right diagonal line fiber. -/
theorem ResidualContext.edgeEndpointDegrees_eq_of_vertexColor_eq_H
    (Ctxt : ResidualContext G H) (edge other : H.edgeSet)
    (hcolor : (LinePartitionH G H).vertexColor edge =
      (LinePartitionH G H).vertexColor other) :
    edgeEndpointDegrees H edge = edgeEndpointDegrees H other := by
  rcases edge with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ x y =>
      rcases other with ⟨other, hother⟩
      induction other using Sym2.inductionOn with
      | _ a b =>
          change H.Adj x y at hedge
          change H.Adj a b at hother
          apply edgeEndpointDegrees_mk_eq_of_rootEdgeLocalParameters_eq
            H H hedge hother
          exact ResidualContext.rootEdgeLocalParameters_eq_of_same_fiber_H
            G H Ctxt hedge hother hcolor

/-- The endpoint-degree data needed by the later high--high projector
construction, bundled at the canonical residual line bridge. -/
structure EndpointDegreeBridgeData : Prop where
  left_const : ∀ {edge other : G.edgeSet},
    (LinePartitionG G H).vertexColor edge =
      (LinePartitionG G H).vertexColor other →
    edgeEndpointDegrees G edge = edgeEndpointDegrees G other
  right_const : ∀ {edge other : H.edgeSet},
    (LinePartitionH G H).vertexColor edge =
      (LinePartitionH G H).vertexColor other →
    edgeEndpointDegrees H edge = edgeEndpointDegrees H other
  transport : ∀ {u v : X} {x y : Y},
    (huv : G.Adj u v) → (hxy : H.Adj x y) →
    lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor
          (⟨s(u, v), huv⟩ : G.edgeSet)) =
      (LinePartitionH G H).vertexColor
        (⟨s(x, y), hxy⟩ : H.edgeSet) →
    edgeEndpointDegrees G (⟨s(u, v), huv⟩ : G.edgeSet) =
      edgeEndpointDegrees H (⟨s(x, y), hxy⟩ : H.edgeSet)

/-- The residual collision-elimination theorem supplies the complete
endpoint-degree bridge package. -/
theorem ResidualContext.endpointDegreeBridgeData :
    EndpointDegreeBridgeData G H Ctxt where
  left_const hcolor :=
    ResidualContext.edgeEndpointDegrees_eq_of_vertexColor_eq_G
      G H Ctxt _ _ hcolor
  right_const hcolor :=
    ResidualContext.edgeEndpointDegrees_eq_of_vertexColor_eq_H
      G H Ctxt _ _ hcolor
  transport huv hxy hfiber :=
    ResidualContext.edgeEndpointDegrees_transport G H Ctxt huv hxy hfiber

end ILGProof.BackwardTransfer
