import ILGTower.Logic.Interpretation
import ILGTower.Theorem.RegularDepthHierarchy

/-!
# Explicit published counting-logic inputs

These propositions are assumptions at the boundary of the formalization,
not declarations of new axioms. They contain no iterated-line-graph claim.

`ThreeWLCharacterization` is the standard equivalence of three-variable
counting logic and separate-coordinate 3-WL (equivalently pair folklore WL).

`LinearCubicCFILowerBound` is the linear-order cubic CFI family: Cai--Fuerer--
Immerman (1992), Corollary 6.5, with the uncolored representatives justified
by Chen--Flum--Liu (2025), Corollary 7.11 and equation (12.1). The latter
retains nonisomorphism after forgetting colors. For a cubic base each gadget
has ten vertices and is connected and cubic, so the order remains linear.
The integer constant absorbs the fixed construction factors and small sizes.

The paper-specific history interpretation and preservation of hardness under
line transformation must be proved separately; neither is an input here.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.Counting

local instance (G : FiniteSimpleGraph.{0}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

def ThreeWLCharacterization : Prop :=
  ∀ G H : FiniteSimpleGraph.{0}, GraphEquivalent 3 G H ↔ ThreeWLEquivalent G H

/-- Connected cubic graphs in the ordinary, uncolored graph signature. -/
def ConnectedCubic (G : FiniteSimpleGraph.{0}) : Prop :=
  G.graph.Connected ∧ G.graph.IsRegularOfDegree 3

theorem ConnectedCubic.regularDomain {G : FiniteSimpleGraph.{0}}
    (hG : ConnectedCubic G) : RegularDepthHierarchy.ConnectedRegularAtLeastThree G :=
  ⟨hG.1, 3, Nat.le_refl 3, hG.2⟩

/-- Published root-graph hardness, with an explicit linear order bound.
No line transformation appears in this premise. -/
def LinearCubicCFILowerBound : Prop :=
  ∃ C : Nat, 1 ≤ C ∧ ∀ k : Nat, 1 ≤ k →
    ∃ G H : FiniteSimpleGraph.{0},
      ConnectedCubic G ∧ ConnectedCubic H ∧
      Fintype.card G.Vertex = Fintype.card H.Vertex ∧
      k ≤ Fintype.card G.Vertex ∧ Fintype.card G.Vertex ≤ C * k ∧
      ¬ G.Isomorphic H ∧ GraphEquivalent k G H

end ILGTower.Counting
