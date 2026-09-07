import ILGTower.Algebra.OddCanonicalAnchorRow
import ILGTower.Algebra.RecoveredOddEndpointGramTerm

/-!
# Original endpoint semantics of the canonical fourth-line odd row

The current-even-level incidence row and the original odd-history endpoint
row are the same matrix after the explicit current-line carrier equivalence.
Consequently the actual normalized fourth-line row has exactly the two
original endpoint indicators on every selected shortest odd history.

Both its source histories and its final original-root labels have actual
physical representatives.  These statements use the constructed internal
histories and canonical centre maps, without a postulated carrier cover or
a rectangular transport assumption.  Coherent term construction is separate
from these semantic identities.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.OddCanonicalEndpointSemantics

open ILGProof.BackwardTransfer
open ILGTower.Algebra.OddAnchorInternalRow
open ILGTower.Algebra.OddCanonicalAnchorRow
open ILGTower.Algebra.OddCurrentLineTransport
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RecoveredOddEndpointGramTerm
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.EvenEndpointGeodesicSemantics
open ILGTower.FourStepTagGeometry
open ILGTower.InternalTagCanonicalAnchor
open ILGTower.NestedCenterBlocks
open ILGTower.OddAnchorInternalClasses
open ILGTower.OddEndpointGram
open ILGTower.OddShortestPathSelector

universe u

local instance canonicalEndpointVertexDecidableEq (K : FiniteSimpleGraph.{u}) :
    DecidableEq K.Vertex := Classical.decEq _
local instance canonicalEndpointAdjDecidable (K : FiniteSimpleGraph.{u}) :
    DecidableRel K.graph.Adj := Classical.decRel _
local instance canonicalEndpointLineAdjDecidable
    {X : Type u} (A : SimpleGraph X) : DecidableRel A.lineGraph.Adj :=
  Classical.decRel _
local instance canonicalEndpointPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- The source edge class expressed as an original recursive odd history. -/
def sourceHistory (G : FiniteSimpleGraph.{u}) (m : Nat)
    (t : LineFourVertex (evenGraph G m)) : OddVertex G m :=
  (oddToCurrentLineEquiv G m).symm (sourceClass (evenGraph G m) t)

/-- The final canonical target label in the original root graph. -/
def originalRoot (G : FiniteSimpleGraph.{u}) (m : Nat)
    (z : LineFourVertex (evenGraph G m)) : G.Vertex :=
  rootCenter G m (canonicalRoot (evenGraph G m) z)

/-- This is the existing canonical root map at the final even level; both
the physical carrier and the composite centre map align definitionally. -/
theorem originalRoot_eq_rootCenter
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (z : LineFourVertex (evenGraph G m)) :
    originalRoot G m z = rootCenter G (m + 2) z := rfl

/-- The current incidence-times-alternating row is exactly the existing
original odd endpoint row, with the carrier cast explicit. -/
theorem current_incidence_alternating_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : OddVertex G m) (z : EvenVertex G m) :
    ((unsignedIncidenceMatrix (evenGraph G m)).transpose * alternatingMatrix G m)
        (oddToCurrentLineEquiv G m h) z = oddEndpointRowMatrix G m h z := by
  rw [oddEndpointRowMatrix,
    oddParentIncidenceMatrix_eq_currentParentIncidenceMatrix]
  rfl

/-- Global original-history semantics, including all zero source rows. -/
theorem canonicalRow_alternating_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x)
    (t z : LineFourVertex (evenGraph G m)) :
    canonicalRow (evenGraph G m) (alternatingMatrix G m) t z =
      if InternalSource (evenGraph G m) t then
        oddEndpointRowMatrix G m (sourceHistory G m t)
          (canonicalRoot (evenGraph G m) z) else 0 := by
  rw [canonicalRow_apply (evenGraph G m) hDegree]
  have h := current_incidence_alternating_apply G m (sourceHistory G m t)
    (canonicalRoot (evenGraph G m) z)
  simpa only [sourceHistory, Equiv.apply_symm_apply] using congrArg
    (fun a : ℝ ↦ if InternalSource (evenGraph G m) t then a else 0) h

/-- On an actual selected shortest odd source, the full canonical row is
the original two-endpoint indicator on every ambient target. -/
theorem canonicalRow_alternating_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x)
    (t : LineFourVertex (evenGraph G m))
    (ht : InternalSource (evenGraph G m) t) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m (sourceHistory G m t))
    (hy : y ∈ oddRootSupport G m (sourceHistory G m t))
    (hDist : G.graph.dist x y = 2 * m + 1)
    (z : LineFourVertex (evenGraph G m)) :
    canonicalRow (evenGraph G m) (alternatingMatrix G m) t z =
      endpointIndicator x y (originalRoot G m z) := by
  rw [canonicalRow_alternating_apply G m hDegree, if_pos ht]
  exact oddEndpointRowMatrix_apply_of_geodesic G m P
    (sourceHistory G m t) hx hy hDist (canonicalRoot (evenGraph G m) z)

/-- Every original odd history occurs as an actual internal source class. -/
theorem sourceHistory_covers_odd_histories
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x)
    (h : OddVertex G m) :
    ∃ t : LineFourVertex (evenGraph G m),
      InternalSource (evenGraph G m) t ∧ sourceHistory G m t = h := by
  obtain ⟨t, ht, hClass⟩ := sourceInternalClass_covers_edges
    (evenGraph G m) hDegree (oddToCurrentLineEquiv G m h)
  refine ⟨t, ht, ?_⟩
  unfold sourceHistory sourceClass
  rw [hClass, Equiv.symm_apply_apply]

/-- Every original root has an actual full canonical target representative. -/
theorem originalRoot_surjective
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x) :
    Function.Surjective (originalRoot G m) :=
  P.rootSurjectiveOfFive.comp (canonicalRoot_surjective (evenGraph G m) hDegree)

/-- A chosen original shortest odd history has an actual physical source
whose entire canonical row records its prescribed original endpoints. -/
theorem exists_source_with_endpoint_row
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (hDegree : ∀ x, 5 ≤ (evenGraph G m).degree x)
    (h : OddVertex G m) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m h) (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1) :
    ∃ t : LineFourVertex (evenGraph G m),
      InternalSource (evenGraph G m) t ∧ sourceHistory G m t = h ∧
      ∀ z, canonicalRow (evenGraph G m) (alternatingMatrix G m) t z =
        endpointIndicator x y (originalRoot G m z) := by
  obtain ⟨t, ht, hh⟩ := sourceHistory_covers_odd_histories G m hDegree h
  refine ⟨t, ht, hh, ?_⟩
  intro z
  apply canonicalRow_alternating_apply_of_geodesic G m P hDegree t ht
  · rwa [hh]
  · rwa [hh]
  · exact hDist

end ILGTower.Algebra.OddCanonicalEndpointSemantics
