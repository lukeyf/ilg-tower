import ILGTower.Algebra.InternalClassLift
import ILGTower.Algebra.IntersectionNormalizedIncidence
import ILGTower.Graph.InternalTagCanonicalAnchor

/-!
# Actual class labels in the fourth-line odd anchor

This module identifies the generic internal-edge lift with the physical
source and target classes used by the odd anchor.  The source consists of
internal edges of the edge-centred blocks outside the padded domain.  The
target consists exactly of the already constructed internal four-line tags.
Both kinds of class are nonempty at minimum degree five, and the target's
generic internal class label equals the full canonical composite root label.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.OddAnchorInternalClasses

open ILGTower.Algebra.InternalClassLift
open ILGTower.Algebra.IntersectionNormalizedIncidence
open ILGTower.FourStepTagGeometry
open ILGTower.LineTwoCenter
open ILGTower.OddAnchorGeometry
open ILGTower.InternalTagCanonicalAnchor

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance oddInternalLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _
local instance oddInternalLineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj := Classical.decRel _
local instance oddInternalLineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _

/-- The generic source internal class is the literal restricted edge-centre
class from the geometric witness theorem. -/
theorem sourceInternalAt_iff (h : G.edgeSet) (t : LineFourVertex G) :
    InternalAt G.lineGraph.lineGraph.lineGraph
      (fun eta ↦ ¬IsPadded G eta) (center G.lineGraph) h t ↔
      ∀ eta ∈ t.1, center G.lineGraph eta = h ∧ ¬IsPadded G eta := by
  simp only [InternalAt, and_comm]

/-- Every root edge has an actual internal fourth-line source history. -/
theorem exists_sourceInternalAt
    (hDegree : ∀ x, 5 ≤ G.degree x) (h : G.edgeSet) :
    ∃ t : LineFourVertex G,
      InternalAt G.lineGraph.lineGraph.lineGraph
        (fun eta ↦ ¬IsPadded G eta) (center G.lineGraph) h t := by
  obtain ⟨t, ht⟩ := exists_internal_edge_outside_padded G hDegree h
  exact ⟨t, (sourceInternalAt_iff G h t).mpr ht⟩

/-- The first-parent class map records the exact prescribed root edge on
every source internal class. -/
theorem sourceInternalClass_eq_of_internalAt
    (h : G.edgeSet) (t : LineFourVertex G)
    (ht : InternalAt G.lineGraph.lineGraph.lineGraph
      (fun eta ↦ ¬IsPadded G eta) (center G.lineGraph) h t) :
    internalClass G.lineGraph.lineGraph.lineGraph (center G.lineGraph) t = h :=
  (ht t.1.out.1 (Sym2.out_fst_mem t.1)).2

/-- Every edge label occurs on the actual selected source domain. -/
theorem sourceInternalClass_covers_edges
    (hDegree : ∀ x, 5 ≤ G.degree x) (h : G.edgeSet) :
    ∃ t : LineFourVertex G,
      Internal G.lineGraph.lineGraph.lineGraph
        (fun eta ↦ ¬IsPadded G eta) (center G.lineGraph) t ∧
      internalClass G.lineGraph.lineGraph.lineGraph (center G.lineGraph) t = h := by
  obtain ⟨t, ht⟩ := exists_sourceInternalAt G hDegree h
  exact ⟨t, ⟨h, ht⟩, sourceInternalClass_eq_of_internalAt G h t ht⟩

/-- The generic target internal class is exactly the physical internal tag
over the same root vertex. -/
theorem targetInternalAt_iff (u : X) (t : LineFourVertex G) :
    InternalAt G.lineGraph.lineGraph.lineGraph
      (IsPadded G) (paddedRoot G) u t ↔ IsInternalAt G u t := by
  constructor
  · intro ht eta heta
    have hAt := (isPaddedAt_paddedRoot_iff G eta).mpr (ht eta heta).1
    rwa [(ht eta heta).2] at hAt
  · intro ht eta heta
    exact ⟨⟨u, ht eta heta⟩, paddedRoot_eq_of_paddedAt G (ht eta heta)⟩

/-- Global target-domain identification, without making any root choice. -/
theorem targetInternal_iff (t : LineFourVertex G) :
    Internal G.lineGraph.lineGraph.lineGraph (IsPadded G) (paddedRoot G) t ↔
      ∃ u, IsInternalAt G u t := by
  simp only [Internal, targetInternalAt_iff]

/-- On every actual target class, the generic internal-class label equals
the full canonical two-successive-centre anchor label. -/
theorem targetInternalClass_eq_canonicalRoot (t : LineFourVertex G)
    (ht : Internal G.lineGraph.lineGraph.lineGraph
      (IsPadded G) (paddedRoot G) t) :
    internalClass G.lineGraph.lineGraph.lineGraph (paddedRoot G) t =
      canonicalRoot G t := by
  have hAt := internalAt_internalClass G.lineGraph.lineGraph.lineGraph
    (IsPadded G) (paddedRoot G) t ht
  exact (canonicalRoot_eq_of_internal G
    ((targetInternalAt_iff G _ t).mp hAt)).symm

/-- The whole target internal parabolic uses the full canonical root labels,
including its zero rows and columns outside the selected target domain. -/
theorem targetInternalClassRelation_iff_canonicalRoot
    (t s : LineFourVertex G) :
    ClassRelation
      (Internal G.lineGraph.lineGraph.lineGraph (IsPadded G) (paddedRoot G))
      (internalClass G.lineGraph.lineGraph.lineGraph (paddedRoot G)) t s ↔
    ClassRelation
      (Internal G.lineGraph.lineGraph.lineGraph (IsPadded G) (paddedRoot G))
      (canonicalRoot G) t s := by
  constructor
  · rintro ⟨ht, hs, hEq⟩
    exact ⟨ht, hs, (targetInternalClass_eq_canonicalRoot G t ht).symm.trans
      (hEq.trans (targetInternalClass_eq_canonicalRoot G s hs))⟩
  · rintro ⟨ht, hs, hEq⟩
    exact ⟨ht, hs, (targetInternalClass_eq_canonicalRoot G t ht).trans
      (hEq.trans (targetInternalClass_eq_canonicalRoot G s hs).symm)⟩

/-- Every root vertex has a nonempty actual target internal class. -/
theorem exists_targetInternalAt
    (hDegree : ∀ x, 5 ≤ G.degree x) (u : X) :
    ∃ t : LineFourVertex G,
      InternalAt G.lineGraph.lineGraph.lineGraph
        (IsPadded G) (paddedRoot G) u t := by
  obtain ⟨h, hh⟩ := internalRoot_surjective G hDegree u
  refine ⟨internalEmbedding G h, (targetInternalAt_iff G u _).mpr ?_⟩
  have hAt : IsInternalAt G (internalRoot G h) (internalEmbedding G h) := h.2
  rwa [hh] at hAt

/-- Every root label occurs on the actual selected target domain, and the
same witness belongs to its canonically indexed full anchor block. -/
theorem targetInternalClass_covers_roots
    (hDegree : ∀ x, 5 ≤ G.degree x) (u : X) :
    ∃ t : LineFourVertex G,
      Internal G.lineGraph.lineGraph.lineGraph (IsPadded G) (paddedRoot G) t ∧
      internalClass G.lineGraph.lineGraph.lineGraph (paddedRoot G) t = u ∧
      canonicalRoot G t = u := by
  obtain ⟨t, ht⟩ := exists_targetInternalAt G hDegree u
  have hDomain : Internal G.lineGraph.lineGraph.lineGraph
      (IsPadded G) (paddedRoot G) t := ⟨u, ht⟩
  have hClass : internalClass G.lineGraph.lineGraph.lineGraph (paddedRoot G) t = u :=
    (ht t.1.out.1 (Sym2.out_fst_mem t.1)).2
  exact ⟨t, hDomain, hClass,
    (targetInternalClass_eq_canonicalRoot G t hDomain).symm.trans hClass⟩

end ILGTower.OddAnchorInternalClasses
