import ILGTower.Algebra.OddCanonicalEndpointSemantics
import ILGTower.Graph.HighDegreeTail

/-!
# All old coherent terms on the common odd-successor root anchor

The physical fourth-line carrier over even level `m` is definitionally even
level `m+2`, and its original-root label is the existing composite centre.
The established uniform root-inflation syntax therefore transports every
old coherent matrix onto exactly the same canonical anchor as the new odd
endpoint row.  The old prefix and the current degree-five bound suffice:
degree growth supplies the one additional intermediate even-level bound.

The same syntax works simultaneously for any family of old terms and on
both graphs.  The root parabolic and its nonuniform intrinsic normalizer
are included explicitly; there is no quotient-alignment or coverage premise.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.OddCanonicalAnchorInflation

open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.OddCanonicalEndpointSemantics
open ILGTower.Algebra.RootTermInflation
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeTail
open ILGTower.NestedCenterBlocks
open ILGProof.PairRefinement.StablePairPartition

universe u v w

local instance anchorInflationVertexDecidableEq (K : FiniteSimpleGraph) :
    DecidableEq K.Vertex := Classical.decEq _
local instance anchorInflationAdjDecidable (K : FiniteSimpleGraph) :
    DecidableRel K.graph.Adj := Classical.decRel _
local instance anchorInflationLineAdjDecidable
    {X : Type*} (A : SimpleGraph X) : DecidableRel A.lineGraph.Adj :=
  Classical.decRel _
local instance anchorInflationPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- Degree growth extends the existing prefix through both new centre steps. -/
theorem anchorPrefix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x) : Prefix G (m + 2) 5 := by
  have hNext : EvenMinDegreeAtLeast G (m + 1) 5 :=
    minDegree_five_iteratedLineGraph (evenLevel G m) hDegree 2
  constructor
  intro i hi
  by_cases hOld : i < m
  · exact P.minDegree i hOld
  · have hCases : i = m ∨ i = m + 1 := by omega
    rcases hCases with rfl | rfl
    · exact hDegree
    · exact hNext

/-- One uniform expression carries each old term to the final common anchor. -/
def anchorInflateTerm (m : Nat) (t : CoherentTerm) : CoherentTerm :=
  rootInflateTerm (m + 2) t

/-- Exact matrix semantics on the same literal fourth-line carrier as the
new odd endpoint row. -/
theorem anchorInflateTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x) (t : CoherentTerm) :
    CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj (anchorInflateTerm m t) =
      inflate (originalRoot G m) (CoherentTerm.matrixEval G.graph.Adj t) :=
  rootInflateTerm_matrix G (m + 2) (anchorPrefix G m P hDegree).minDegree t

/-- Pointwise old-term semantics uses exactly the endpoint row's root map. -/
theorem anchorInflateTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x) (t : CoherentTerm)
    (z w : LineFourVertex (evenGraph G m)) :
    CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj (anchorInflateTerm m t) z w =
      CoherentTerm.matrixEval G.graph.Adj t (originalRoot G m z) (originalRoot G m w) := by
  rw [anchorInflateTerm_matrix G m P hDegree]
  rfl

/-- All retained old expressions use one common final anchor simultaneously.
The index family need not even be finite for this semantic assertion. -/
theorem anchorInflateTerm_family
    {I : Type w} (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x) (terms : I → CoherentTerm) :
    ∀ i, CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj
        (anchorInflateTerm m (terms i)) =
      inflate (originalRoot G m) (CoherentTerm.matrixEval G.graph.Adj (terms i)) :=
  fun i ↦ anchorInflateTerm_matrix G m P hDegree (terms i)

/-- The same family of expressions has exact old-matrix semantics on both
graphs; shared syntax needs no independent quotient-alignment hypothesis. -/
theorem anchorInflateTerm_family_pair
    {I : Type w} (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (m : Nat) (PG : Prefix G m 5) (PH : Prefix H m 5)
    (hDegreeG : ∀ x, 5 ≤ (evenGraph G m).degree x)
    (hDegreeH : ∀ x, 5 ≤ (evenGraph H m).degree x) (terms : I → CoherentTerm) :
    ∀ i,
      CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj
          (anchorInflateTerm m (terms i)) =
        inflate (originalRoot G m) (CoherentTerm.matrixEval G.graph.Adj (terms i)) ∧
      CoherentTerm.matrixEval (evenGraph H (m + 2)).Adj
          (anchorInflateTerm m (terms i)) =
        inflate (originalRoot H m) (CoherentTerm.matrixEval H.graph.Adj (terms i)) :=
  fun i ↦ ⟨anchorInflateTerm_matrix G m PG hDegreeG (terms i),
    anchorInflateTerm_matrix H m PH hDegreeH (terms i)⟩

/-- The final root parabolic is equality of the endpoint row's root labels. -/
theorem anchorParabolicTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x) :
    CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj (rootParabolicTerm (m + 2)) =
      predicateMatrix (fun z w ↦ originalRoot G m z = originalRoot G m w) :=
  rootParabolicTerm_matrix G (m + 2) (anchorPrefix G m P hDegree).minDegree

/-- The established coherent normalizer is the direct reciprocal normalizer
of these same original-root fibres, including nonuniform fibre sizes. -/
theorem anchorNormalizerTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x) :
    CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj (rootNormalizerTerm (m + 2)) =
      normalizer (originalRoot G m) := by
  rw [rootNormalizerTerm_matrix G (m + 2) (anchorPrefix G m P hDegree).minDegree]
  unfold rootNormalizer
  congr 1
  exact Subsingleton.elim _ _

end ILGTower.Algebra.OddCanonicalAnchorInflation
