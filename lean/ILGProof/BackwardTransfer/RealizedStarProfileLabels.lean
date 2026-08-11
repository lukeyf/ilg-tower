import ILGProof.BackwardTransfer.ProfileClassGeometry
import ILGProof.BackwardTransfer.SignedIncidence

/-!
# Finite labels for realized root star profiles

The profile functions themselves take values in `Nat`, so their ambient
function type is generally infinite.  The mixed-Gram construction in
Appendix A.3 uses only profile
classes that actually occur on root vertices.  This file packages those
realized values as a finite type and proves that their diagonal class
projectors are a complete pairwise-orthogonal family.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe u v

variable {X : Type u} {C : Type v}
variable [Fintype X] [Fintype C] [DecidableEq X] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : ILGProof.PairRefinement.StablePairPartition G.edgeSet C)

/-- A star-profile value that is attained by at least one root vertex. -/
def RealizedStarProfileLabel :=
  {profile : StarProfile G P // ∃ u : X, starProfile G P u = profile}

namespace RealizedStarProfileLabel

instance instFinite : Finite (RealizedStarProfileLabel G P) :=
  Finite.of_surjective
    (fun u : X =>
      (⟨starProfile G P u, ⟨u, rfl⟩⟩ : RealizedStarProfileLabel G P))
    (by
      intro profile
      obtain ⟨u, hu⟩ := profile.2
      refine ⟨u, ?_⟩
      apply Subtype.ext
      exact hu)

noncomputable instance instFintype : Fintype (RealizedStarProfileLabel G P) :=
  Fintype.ofFinite _

noncomputable instance instDecidableEq :
    DecidableEq (RealizedStarProfileLabel G P) :=
  Classical.decEq _

/-- The realized profile label of a specified root vertex. -/
def ofVertex (u : X) : RealizedStarProfileLabel G P :=
  ⟨starProfile G P u, ⟨u, rfl⟩⟩

@[simp]
theorem ofVertex_val (u : X) :
    (ofVertex G P u).1 = starProfile G P u :=
  rfl

/-- The vertex class indexed by a realized profile label. -/
def vertexClass (profile : RealizedStarProfileLabel G P) : Finset X :=
  starProfileClass G P profile.1

@[simp]
theorem mem_vertexClass_iff
    (profile : RealizedStarProfileLabel G P) (u : X) :
    u ∈ vertexClass G P profile ↔ starProfile G P u = profile.1 :=
  mem_starProfileClass_iff G P profile.1 u

@[simp]
theorem mem_vertexClass_ofVertex (u : X) :
    u ∈ vertexClass G P (ofVertex G P u) := by
  rw [mem_vertexClass_iff]
  rfl

/-- Equality of realized labels is exactly equality of their profile
functions. -/
theorem ext_iff
    {profile other : RealizedStarProfileLabel G P} :
    profile = other ↔ profile.1 = other.1 := by
  constructor
  · exact congrArg Subtype.val
  · exact Subtype.ext

/-- Distinct realized profile classes are disjoint. -/
theorem disjoint_vertexClass_of_ne
    {profile other : RealizedStarProfileLabel G P}
    (hne : profile ≠ other) :
    Disjoint (vertexClass G P profile) (vertexClass G P other) := by
  rw [Finset.disjoint_left]
  intro u hu hv
  apply hne
  apply Subtype.ext
  calc
    profile.1 = starProfile G P u :=
      ((mem_vertexClass_iff G P profile u).mp hu).symm
    _ = other.1 := (mem_vertexClass_iff G P other u).mp hv

/-- The diagonal projector of a realized profile class. -/
def projector (profile : RealizedStarProfileLabel G P) :
    Matrix X X Real :=
  vertexClassProjector (vertexClass G P profile)

@[simp]
theorem projector_apply_same
    (profile : RealizedStarProfileLabel G P) (u : X) :
    projector G P profile u u = if u ∈ vertexClass G P profile then 1 else 0 :=
  vertexClassProjector_apply_same _ _

theorem projector_apply_of_ne
    (profile : RealizedStarProfileLabel G P) {u w : X} (huw : u ≠ w) :
    projector G P profile u w = 0 :=
  vertexClassProjector_apply_of_ne _ huw

@[simp]
theorem projector_transpose
    (profile : RealizedStarProfileLabel G P) :
    Matrix.transpose (projector G P profile) = projector G P profile :=
  vertexClassProjector_transpose _

/-- The realized projectors are pairwise orthogonal idempotents. -/
theorem projector_mul
    (profile other : RealizedStarProfileLabel G P) :
    projector G P profile * projector G P other =
      if profile = other then projector G P profile else 0 := by
  classical
  ext u w
  rw [Matrix.mul_apply]
  by_cases huw : u = w
  · subst w
    rw [Finset.sum_eq_single u]
    · by_cases hprofiles : profile = other
      · subst other
        by_cases hu : u ∈ vertexClass G P profile
        · simp [projector_apply_same, hu]
        · simp [projector_apply_same, hu]
      · have hdisjoint := disjoint_vertexClass_of_ne G P hprofiles
        by_cases hu : u ∈ vertexClass G P profile
        · have hnot : u ∉ vertexClass G P other :=
            Finset.disjoint_left.mp hdisjoint hu
          simp [projector_apply_same, hu, hnot, hprofiles]
        · simp [projector_apply_same, hu, hprofiles]
    · intro z _ hzu
      rw [projector_apply_of_ne G P profile hzu.symm]
      simp
    · simp
  · have hsum :
        ∑ z,
            projector G P profile u z * projector G P other z w = 0 := by
      apply Finset.sum_eq_zero
      intro z _
      by_cases huz : u = z
      · subst z
        rw [projector_apply_of_ne G P other huw]
        simp
      · rw [projector_apply_of_ne G P profile huz]
        simp
    rw [hsum]
    by_cases hprofiles : profile = other
    · rw [if_pos hprofiles, projector_apply_of_ne G P profile huw]
    · simp [hprofiles]

/-- Every root vertex lies in exactly one realized profile class. -/
theorem existsUnique_mem_vertexClass (u : X) :
    ∃! profile : RealizedStarProfileLabel G P,
      u ∈ vertexClass G P profile := by
  refine ⟨ofVertex G P u, mem_vertexClass_ofVertex G P u, ?_⟩
  intro profile hu
  apply Subtype.ext
  exact (mem_vertexClass_iff G P profile u).mp hu |>.symm

/-- The realized profile projectors sum to the root identity matrix. -/
theorem projector_sum :
    (∑ profile : RealizedStarProfileLabel G P, projector G P profile) =
      (1 : Matrix X X Real) := by
  classical
  ext u w
  by_cases huw : u = w
  · subst w
    simp only [Matrix.sum_apply, projector_apply_same, Matrix.one_apply,
      if_pos]
    let selected := ofVertex G P u
    calc
      ∑ profile : RealizedStarProfileLabel G P,
          (if u ∈ vertexClass G P profile then (1 : Real) else 0) =
          ∑ profile : RealizedStarProfileLabel G P,
            if profile = selected then (1 : Real) else 0 := by
              apply Finset.sum_congr rfl
              intro profile _
              have hiff : u ∈ vertexClass G P profile ↔
                  profile = selected := by
                constructor
                · intro hu
                  exact (existsUnique_mem_vertexClass G P u).unique hu
                    (mem_vertexClass_ofVertex G P u)
                · rintro rfl
                  exact mem_vertexClass_ofVertex G P u
              simp only [hiff]
      _ = 1 := by simp
  · simp only [Matrix.sum_apply, Matrix.one_apply, if_neg huw]
    apply Finset.sum_eq_zero
    intro profile _
    exact projector_apply_of_ne G P profile huw

/-- The trace of a realized profile projector is its class size. -/
theorem trace_projector
    (profile : RealizedStarProfileLabel G P) :
    Matrix.trace (projector G P profile) =
      ((vertexClass G P profile).card : Real) := by
  classical
  rw [Matrix.trace]
  simp only [Matrix.diag, projector_apply_same]
  change
    (∑ u : X, if u ∈ vertexClass G P profile then (1 : Real) else 0) =
      ((vertexClass G P profile).card : Real)
  calc
    (∑ u : X, if u ∈ vertexClass G P profile then (1 : Real) else 0) =
        (((Finset.univ : Finset X).filter fun u =>
          u ∈ vertexClass G P profile).card : Real) := by
      simpa only [] using
        (Finset.sum_boole (R := Real)
          (fun u : X => u ∈ vertexClass G P profile)
          (Finset.univ : Finset X))
    _ = ((vertexClass G P profile).card : Real) := by
      norm_cast
      apply congrArg Finset.card
      ext u
      simp [vertexClass, starProfileClass]

end RealizedStarProfileLabel

end ILGProof.BackwardTransfer
