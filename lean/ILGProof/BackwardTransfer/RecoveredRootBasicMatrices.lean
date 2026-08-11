import ILGProof.BackwardTransfer.IncidenceAllOnes
import ILGProof.BackwardTransfer.RecoveredConcreteRootTransport

/-!
# Basic root matrices in the recovered algebra

This file recovers and transports the root identity, adjacency, and all-ones
matrices in the final part of Appendix A.3.  The unblocked unsigned-incidence
sandwich is a sum of profile-blocked normal atoms.  Profile-weighted
projectors give the degree and reciprocal-degree diagonals.  Consequently
the identity, adjacency, and all-ones root matrices belong to the concrete
root algebra and are transported by `Omega`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

abbrev LeftRootAlgebra :=
  (leftFrame G H Ctxt).rootAlgebra
    (transportHypothesis G H Ctxt).leftClosure

abbrev RightRootAlgebra :=
  (rightFrame G H Ctxt).rootAlgebra
    (transportHypothesis G H Ctxt).rightClosure

/-- One left profile projector as a root-algebra element. -/
def leftProjectorElement (profile : RealizedStarProfileLabelG G H) :
    LeftRootAlgebra G H Ctxt :=
  ⟨(leftFrame G H Ctxt).projectorAtom profile,
    (leftFrame G H Ctxt).projectorAtom_mem_rootSpace profile⟩

/-- The transported right profile projector. -/
def rightProjectorElement (profile : RealizedStarProfileLabelG G H) :
    RightRootAlgebra G H Ctxt :=
  ⟨(rightFrame G H Ctxt).projectorAtom profile,
    (rightFrame G H Ctxt).projectorAtom_mem_rootSpace profile⟩

/-- Sum all outer profile blocks of an unsigned incidence sandwich. -/
def leftSandwich (M : (leftFrame G H Ctxt).lineAlgebra) :
    LeftRootAlgebra G H Ctxt :=
  ∑ C : RealizedStarProfileLabelG G H,
    ∑ D : RealizedStarProfileLabelG G H,
      ⟨(leftFrame G H Ctxt).normalAtom C D none none M,
        (leftFrame G H Ctxt).normalAtom_mem_rootSpace C D none none M⟩

/-- The corresponding transported unblocked sandwich. -/
def rightSandwich (M : (rightFrame G H Ctxt).lineAlgebra) :
    RightRootAlgebra G H Ctxt :=
  ∑ C : RealizedStarProfileLabelG G H,
    ∑ D : RealizedStarProfileLabelG G H,
      ⟨(rightFrame G H Ctxt).normalAtom C D none none M,
        (rightFrame G H Ctxt).normalAtom_mem_rootSpace C D none none M⟩

/-- Summing all profile blocks removes the two outer projectors. -/
theorem sum_normalAtom_all_profiles
    {Vertex Edge Profile IncidenceLabel : Type*}
    [Fintype Vertex] [Fintype Edge] [Fintype Profile]
    [DecidableEq Vertex] [DecidableEq Edge] [DecidableEq Profile]
    (F : ProfileOrientedRootFrame Vertex Edge Profile IncidenceLabel)
    (S T : IncidenceLabel) (M : F.lineAlgebra) :
    (∑ C, ∑ D, F.normalAtom C D S T M) =
      F.incidence S * (M : Matrix Edge Edge Real) *
        Matrix.transpose (F.incidence T) := by
  classical
  unfold ProfileOrientedRootFrame.normalAtom
  calc
    (∑ C, ∑ D,
        F.projector C * F.incidence S * (M : Matrix Edge Edge Real) *
          Matrix.transpose (F.incidence T) * F.projector D) =
        ∑ C, F.projector C * F.incidence S *
          (M : Matrix Edge Edge Real) * Matrix.transpose (F.incidence T) *
            (∑ D, F.projector D) := by
      apply Finset.sum_congr rfl
      intro C _
      rw [Matrix.mul_sum]
    _ = ∑ C, F.projector C * F.incidence S *
          (M : Matrix Edge Edge Real) * Matrix.transpose (F.incidence T) := by
      rw [F.projector_sum]
      simp only [Matrix.mul_one]
    _ = (∑ C, F.projector C) * F.incidence S *
          (M : Matrix Edge Edge Real) * Matrix.transpose (F.incidence T) := by
      rw [Matrix.sum_mul, Matrix.sum_mul, Matrix.sum_mul]
    _ = F.incidence S * (M : Matrix Edge Edge Real) *
          Matrix.transpose (F.incidence T) := by
      rw [F.projector_sum]
      simp only [Matrix.one_mul]

/-- The unblocked incidence sandwich with arbitrary synchronized incidence
labels.  This general form is reused by the signed-fiber constructions. -/
def leftUnblockedSandwich
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    LeftRootAlgebra G H Ctxt :=
  ∑ C : RealizedStarProfileLabelG G H,
    ∑ D : RealizedStarProfileLabelG G H,
      ⟨(leftFrame G H Ctxt).normalAtom C D S T M,
        (leftFrame G H Ctxt).normalAtom_mem_rootSpace C D S T M⟩

/-- The corresponding right unblocked sandwich. -/
def rightUnblockedSandwich
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (rightFrame G H Ctxt).lineAlgebra) :
    RightRootAlgebra G H Ctxt :=
  ∑ C : RealizedStarProfileLabelG G H,
    ∑ D : RealizedStarProfileLabelG G H,
      ⟨(rightFrame G H Ctxt).normalAtom C D S T M,
        (rightFrame G H Ctxt).normalAtom_mem_rootSpace C D S T M⟩

theorem leftUnblockedSandwich_coe
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    (leftUnblockedSandwich G H Ctxt S T M : Matrix X X Real) =
      (leftFrame G H Ctxt).incidence S *
        (M : Matrix G.edgeSet G.edgeSet Real) *
          Matrix.transpose ((leftFrame G H Ctxt).incidence T) := by
  rw [show (leftUnblockedSandwich G H Ctxt S T M : Matrix X X Real) =
      ∑ C, ∑ D, (leftFrame G H Ctxt).normalAtom C D S T M by
    simp [leftUnblockedSandwich]]
  exact sum_normalAtom_all_profiles (leftFrame G H Ctxt) S T M

theorem rightUnblockedSandwich_coe
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (rightFrame G H Ctxt).lineAlgebra) :
    (rightUnblockedSandwich G H Ctxt S T M : Matrix Y Y Real) =
      (rightFrame G H Ctxt).incidence S *
        (M : Matrix H.edgeSet H.edgeSet Real) *
          Matrix.transpose ((rightFrame G H Ctxt).incidence T) := by
  rw [show (rightUnblockedSandwich G H Ctxt S T M : Matrix Y Y Real) =
      ∑ C, ∑ D, (rightFrame G H Ctxt).normalAtom C D S T M by
    simp [rightUnblockedSandwich]]
  exact sum_normalAtom_all_profiles (rightFrame G H Ctxt) S T M

/-- `Omega` transports every unblocked synchronized incidence sandwich. -/
theorem Omega_leftUnblockedSandwich
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    Omega G H Ctxt (leftUnblockedSandwich G H Ctxt S T M) =
      rightUnblockedSandwich G H Ctxt S T (lineEquiv G H Ctxt M) := by
  unfold leftUnblockedSandwich rightUnblockedSandwich
  simp only [map_sum]
  apply Finset.sum_congr rfl
  intro C _
  apply Finset.sum_congr rfl
  intro D _
  exact ProfileRootAtomIndex.rootAlgebraEquiv_normalAtom
    (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
      (lineBasis G H Ctxt) C D S T M

theorem leftSandwich_coe (M : (leftFrame G H Ctxt).lineAlgebra) :
    (leftSandwich G H Ctxt M : Matrix X X Real) =
      unsignedIncidenceMatrix G * (M : Matrix G.edgeSet G.edgeSet Real) *
        Matrix.transpose (unsignedIncidenceMatrix G) := by
  rw [show (leftSandwich G H Ctxt M : Matrix X X Real) =
      ∑ C, ∑ D, (leftFrame G H Ctxt).normalAtom C D none none M by
    simp [leftSandwich]]
  rw [sum_normalAtom_all_profiles (leftFrame G H Ctxt) none none M]
  rfl

theorem rightSandwich_coe (M : (rightFrame G H Ctxt).lineAlgebra) :
    (rightSandwich G H Ctxt M : Matrix Y Y Real) =
      unsignedIncidenceMatrix H * (M : Matrix H.edgeSet H.edgeSet Real) *
        Matrix.transpose (unsignedIncidenceMatrix H) := by
  rw [show (rightSandwich G H Ctxt M : Matrix Y Y Real) =
      ∑ C, ∑ D, (rightFrame G H Ctxt).normalAtom C D none none M by
    simp [rightSandwich]]
  rw [sum_normalAtom_all_profiles (rightFrame G H Ctxt) none none M]
  rfl

/-- `Omega` transports every unblocked unsigned incidence sandwich. -/
theorem Omega_leftSandwich (M : (leftFrame G H Ctxt).lineAlgebra) :
    Omega G H Ctxt (leftSandwich G H Ctxt M) =
      rightSandwich G H Ctxt (lineEquiv G H Ctxt M) := by
  unfold leftSandwich rightSandwich
  simp only [map_sum]
  apply Finset.sum_congr rfl
  intro C _
  apply Finset.sum_congr rfl
  intro D _
  exact ProfileRootAtomIndex.rootAlgebraEquiv_normalAtom
    (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
      (lineBasis G H Ctxt) C D none none M

/-- Degree attached to one realized star-profile label. -/
def profileDegree (profile : RealizedStarProfileLabelG G H) : Real :=
  ∑ alpha : FiberColor (LinePartitionG G H), (profile.1 alpha : Real)

include Ctxt

/-- A vertex's realized label has coefficient equal to its degree. -/
theorem profileDegree_ofVertex (u : X) :
    profileDegree G H (RealizedStarProfileLabel.ofVertex G
      (LinePartitionG G H) u) = (G.degree u : Real) := by
  unfold profileDegree
  norm_cast
  exact sum_starProfile_eq_degree G (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP u

/-- The same coefficient is the degree of a right vertex with that
normalized profile. -/
theorem profileDegree_eq_degree_of_normalized
    (profile : RealizedStarProfileLabelG G H) {y : Y}
    (hy : normalizedStarProfileH G H Ctxt.lineEquivalent y = profile.1) :
    profileDegree G H profile = (H.degree y : Real) := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  unfold profileDegree
  norm_cast
  calc
    (∑ alpha : FiberColor (LinePartitionG G H), profile.1 alpha) =
        ∑ alpha : FiberColor (LinePartitionG G H),
          starProfile H (LinePartitionH G H) y (B.fiberColorEquiv alpha) := by
      apply Finset.sum_congr rfl
      intro alpha _
      exact congrFun hy alpha |>.symm
    _ = ∑ beta : FiberColor (LinePartitionH G H),
          starProfile H (LinePartitionH G H) y beta :=
      B.fiberColorEquiv.sum_comp
        (fun beta => starProfile H (LinePartitionH G H) y beta)
    _ = H.degree y :=
      sum_starProfile_eq_degree H (LinePartitionH G H)
        B.equalityCompatibleQ y

/-- The concrete left frame uses the realized-profile projectors. -/
theorem leftFrame_projector_eq
    (profile : RealizedStarProfileLabelG G H) :
    (leftFrame G H Ctxt).projector profile =
      RealizedStarProfileLabel.projector G (LinePartitionG G H) profile := by
  change starProfileProjectorG G H profile.1 = _
  exact ConcreteProfileOrientedRootFrames.leftProjector_eq_realized G H profile

/-- The concrete right frame uses the normalized transported projectors. -/
theorem rightFrame_projector_eq
    (profile : RealizedStarProfileLabelG G H) :
    (rightFrame G H Ctxt).projector profile =
      normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile.1 := by
  rfl

/-- A normalized profile projector vanishes off the diagonal. -/
theorem normalizedStarProfileProjectorH_apply_of_ne
    (profile : StarProfile G (LinePartitionG G H))
    {y z : Y} (hyz : y ≠ z) :
    normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile y z = 0 := by
  unfold normalizedStarProfileProjectorH
  exact vertexClassProjector_apply_of_ne _ hyz

/-- Weighted projector sums evaluate at the unique realized profile of a
left vertex. -/
theorem weighted_leftProjector_sum_apply
    (weight : RealizedStarProfileLabelG G H → Real) (u w : X) :
    (∑ profile, weight profile •
      (leftFrame G H Ctxt).projector profile) u w =
      if u = w then weight
        (RealizedStarProfileLabel.ofVertex G (LinePartitionG G H) u)
      else 0 := by
  classical
  by_cases huw : u = w
  · subst w
    simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, if_pos]
    simp_rw [leftFrame_projector_eq G H Ctxt]
    let selected := RealizedStarProfileLabel.ofVertex G
      (LinePartitionG G H) u
    rw [Finset.sum_eq_single selected]
    · rw [RealizedStarProfileLabel.projector_apply_same]
      simp [selected,
        RealizedStarProfileLabel.mem_vertexClass_ofVertex G
          (LinePartitionG G H) u]
    · intro profile _ hne
      have hnot : u ∉ RealizedStarProfileLabel.vertexClass G
          (LinePartitionG G H) profile := by
        intro hu
        apply hne
        exact (RealizedStarProfileLabel.existsUnique_mem_vertexClass G
          (LinePartitionG G H) u).unique hu
            (RealizedStarProfileLabel.mem_vertexClass_ofVertex G
              (LinePartitionG G H) u)
      rw [RealizedStarProfileLabel.projector_apply_same]
      simp [hnot]
    · simp
  · simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
      if_neg huw]
    simp_rw [leftFrame_projector_eq G H Ctxt]
    apply Finset.sum_eq_zero
    intro profile _
    rw [RealizedStarProfileLabel.projector_apply_of_ne G
        (LinePartitionG G H) profile huw]
    simp

/-- Right weighted projector sums select the unique normalized profile. -/
theorem weighted_rightProjector_sum_apply
    (weight : RealizedStarProfileLabelG G H → Real) (y z : Y) :
    (∑ profile, weight profile •
      (rightFrame G H Ctxt).projector profile) y z =
      if y = z then
        weight ⟨normalizedStarProfileH G H Ctxt.lineEquivalent y,
          Ctxt.exists_starProfileG_eq_normalizedStarProfileH G H y⟩
      else 0 := by
  classical
  let selected : RealizedStarProfileLabelG G H :=
    ⟨normalizedStarProfileH G H Ctxt.lineEquivalent y,
      Ctxt.exists_starProfileG_eq_normalizedStarProfileH G H y⟩
  by_cases hyz : y = z
  · subst z
    simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, if_pos]
    simp_rw [rightFrame_projector_eq G H Ctxt]
    rw [Finset.sum_eq_single selected]
    · rw [normalizedStarProfileProjectorH_apply_same]
      simp [selected]
    · intro profile _ hne
      have hprofile : normalizedStarProfileH G H Ctxt.lineEquivalent y ≠
          profile.1 := by
        intro h
        apply hne
        exact Subtype.ext h.symm
      rw [normalizedStarProfileProjectorH_apply_same]
      simp [hprofile]
    · simp
  · simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
      if_neg hyz]
    simp_rw [rightFrame_projector_eq G H Ctxt]
    apply Finset.sum_eq_zero
    intro profile _
    rw [normalizedStarProfileProjectorH_apply_of_ne G H Ctxt profile.1 hyz]
    simp

/-- Degree diagonal in the left root algebra. -/
def leftDegree : LeftRootAlgebra G H Ctxt :=
  ∑ profile, profileDegree G H profile • leftProjectorElement G H Ctxt profile

/-- Transported degree diagonal in the right root algebra. -/
def rightDegree : RightRootAlgebra G H Ctxt :=
  ∑ profile, profileDegree G H profile • rightProjectorElement G H Ctxt profile

theorem leftDegree_coe :
    (leftDegree G H Ctxt : Matrix X X Real) = G.degMatrix Real := by
  ext u w
  rw [show (leftDegree G H Ctxt : Matrix X X Real) u w =
      (∑ profile, profileDegree G H profile •
        (leftFrame G H Ctxt).projector profile) u w by
          simp [leftDegree, leftProjectorElement,
            ProfileOrientedRootFrame.projectorAtom],
    weighted_leftProjector_sum_apply G H Ctxt]
  by_cases huw : u = w
  · subst w
    rw [if_pos rfl, profileDegree_ofVertex G H Ctxt]
    simp [SimpleGraph.degMatrix]
  · rw [if_neg huw]
    simp [SimpleGraph.degMatrix, Matrix.diagonal_apply_ne _ huw]

theorem rightDegree_coe :
    (rightDegree G H Ctxt : Matrix Y Y Real) = H.degMatrix Real := by
  ext y z
  rw [show (rightDegree G H Ctxt : Matrix Y Y Real) y z =
      (∑ profile, profileDegree G H profile •
        (rightFrame G H Ctxt).projector profile) y z by
          simp [rightDegree, rightProjectorElement,
            ProfileOrientedRootFrame.projectorAtom],
    weighted_rightProjector_sum_apply G H Ctxt]
  by_cases hyz : y = z
  · subst z
    rw [if_pos rfl]
    let selected : RealizedStarProfileLabelG G H :=
      ⟨normalizedStarProfileH G H Ctxt.lineEquivalent y,
        Ctxt.exists_starProfileG_eq_normalizedStarProfileH G H y⟩
    have hdegree : profileDegree G H selected = (H.degree y : Real) :=
      profileDegree_eq_degree_of_normalized G H Ctxt selected (y := y) rfl
    change profileDegree G H selected = _
    rw [hdegree]
    simp [SimpleGraph.degMatrix]
  · rw [if_neg hyz]
    simp [SimpleGraph.degMatrix, Matrix.diagonal_apply_ne _ hyz]

theorem Omega_leftDegree :
    Omega G H Ctxt (leftDegree G H Ctxt) = rightDegree G H Ctxt := by
  unfold leftDegree rightDegree
  simp only [map_sum, map_smul]
  apply Finset.sum_congr rfl
  intro profile _
  exact congrArg (profileDegree G H profile • ·)
    (ProfileRootAtomIndex.rootAlgebraEquiv_projectorAtom
      (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
        (lineBasis G H Ctxt) profile)

/-! ## Reciprocal degree and adjacency -/

/-- Reciprocal-degree diagonal in the left root algebra. -/
def leftReciprocalDegree : LeftRootAlgebra G H Ctxt :=
  ∑ profile, (profileDegree G H profile)⁻¹ •
    leftProjectorElement G H Ctxt profile

/-- Transported reciprocal-degree diagonal in the right root algebra. -/
def rightReciprocalDegree : RightRootAlgebra G H Ctxt :=
  ∑ profile, (profileDegree G H profile)⁻¹ •
    rightProjectorElement G H Ctxt profile

theorem leftReciprocalDegree_coe :
    (leftReciprocalDegree G H Ctxt : Matrix X X Real) =
      reciprocalDegreeMatrix G := by
  ext u w
  rw [show (leftReciprocalDegree G H Ctxt : Matrix X X Real) u w =
      (∑ profile, (profileDegree G H profile)⁻¹ •
        (leftFrame G H Ctxt).projector profile) u w by
          simp [leftReciprocalDegree, leftProjectorElement,
            ProfileOrientedRootFrame.projectorAtom],
    weighted_leftProjector_sum_apply G H Ctxt]
  by_cases huw : u = w
  · subst w
    rw [if_pos rfl, profileDegree_ofVertex G H Ctxt]
    simp [reciprocalDegreeMatrix]
  · rw [if_neg huw]
    simp [reciprocalDegreeMatrix, Matrix.diagonal_apply_ne _ huw]

theorem rightReciprocalDegree_coe :
    (rightReciprocalDegree G H Ctxt : Matrix Y Y Real) =
      reciprocalDegreeMatrix H := by
  ext y z
  rw [show (rightReciprocalDegree G H Ctxt : Matrix Y Y Real) y z =
      (∑ profile, (profileDegree G H profile)⁻¹ •
        (rightFrame G H Ctxt).projector profile) y z by
          simp [rightReciprocalDegree, rightProjectorElement,
            ProfileOrientedRootFrame.projectorAtom],
    weighted_rightProjector_sum_apply G H Ctxt]
  by_cases hyz : y = z
  · subst z
    rw [if_pos rfl]
    let selected : RealizedStarProfileLabelG G H :=
      ⟨normalizedStarProfileH G H Ctxt.lineEquivalent y,
        Ctxt.exists_starProfileG_eq_normalizedStarProfileH G H y⟩
    have hdegree : profileDegree G H selected = (H.degree y : Real) :=
      profileDegree_eq_degree_of_normalized G H Ctxt selected (y := y) rfl
    change (profileDegree G H selected)⁻¹ = _
    rw [hdegree]
    simp [reciprocalDegreeMatrix]
  · rw [if_neg hyz]
    simp [reciprocalDegreeMatrix, Matrix.diagonal_apply_ne _ hyz]

theorem Omega_leftReciprocalDegree :
    Omega G H Ctxt (leftReciprocalDegree G H Ctxt) =
      rightReciprocalDegree G H Ctxt := by
  unfold leftReciprocalDegree rightReciprocalDegree
  simp only [map_sum, map_smul]
  apply Finset.sum_congr rfl
  intro profile _
  exact congrArg ((profileDegree G H profile)⁻¹ • ·)
    (ProfileRootAtomIndex.rootAlgebraEquiv_projectorAtom
      (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
        (lineBasis G H Ctxt) profile)

/-- The unsigned incidence Gram matrix in the left root algebra. -/
def leftIncidenceGram : LeftRootAlgebra G H Ctxt :=
  leftSandwich G H Ctxt (1 : (leftFrame G H Ctxt).lineAlgebra)

/-- The unsigned incidence Gram matrix in the right root algebra. -/
def rightIncidenceGram : RightRootAlgebra G H Ctxt :=
  rightSandwich G H Ctxt (1 : (rightFrame G H Ctxt).lineAlgebra)

theorem leftIncidenceGram_coe :
    (leftIncidenceGram G H Ctxt : Matrix X X Real) =
      G.degMatrix Real + G.adjMatrix Real := by
  calc
    (leftIncidenceGram G H Ctxt : Matrix X X Real) =
        unsignedIncidenceMatrix G *
          ((1 : (leftFrame G H Ctxt).lineAlgebra) :
            Matrix G.edgeSet G.edgeSet Real) *
          Matrix.transpose (unsignedIncidenceMatrix G) :=
      leftSandwich_coe G H Ctxt _
    _ = unsignedIncidenceMatrix G *
          Matrix.transpose (unsignedIncidenceMatrix G) := by
      simp only [Subalgebra.coe_one, Matrix.mul_one]
    _ = G.degMatrix Real + G.adjMatrix Real :=
      unsignedIncidenceMatrix_mul_transpose G

theorem rightIncidenceGram_coe :
    (rightIncidenceGram G H Ctxt : Matrix Y Y Real) =
      H.degMatrix Real + H.adjMatrix Real := by
  calc
    (rightIncidenceGram G H Ctxt : Matrix Y Y Real) =
        unsignedIncidenceMatrix H *
          ((1 : (rightFrame G H Ctxt).lineAlgebra) :
            Matrix H.edgeSet H.edgeSet Real) *
          Matrix.transpose (unsignedIncidenceMatrix H) :=
      rightSandwich_coe G H Ctxt _
    _ = unsignedIncidenceMatrix H *
          Matrix.transpose (unsignedIncidenceMatrix H) := by
      simp only [Subalgebra.coe_one, Matrix.mul_one]
    _ = H.degMatrix Real + H.adjMatrix Real :=
      unsignedIncidenceMatrix_mul_transpose H

theorem Omega_leftIncidenceGram :
    Omega G H Ctxt (leftIncidenceGram G H Ctxt) =
      rightIncidenceGram G H Ctxt := by
  unfold leftIncidenceGram rightIncidenceGram
  rw [Omega_leftSandwich]
  simp only [map_one]

/-- Root adjacency, obtained by subtracting the recovered degree diagonal
from the unsigned incidence Gram. -/
def leftAdjacency : LeftRootAlgebra G H Ctxt :=
  leftIncidenceGram G H Ctxt - leftDegree G H Ctxt

/-- The transported right root adjacency matrix. -/
def rightAdjacency : RightRootAlgebra G H Ctxt :=
  rightIncidenceGram G H Ctxt - rightDegree G H Ctxt

theorem leftAdjacency_coe :
    (leftAdjacency G H Ctxt : Matrix X X Real) = G.adjMatrix Real := by
  rw [show (leftAdjacency G H Ctxt : Matrix X X Real) =
      (leftIncidenceGram G H Ctxt : Matrix X X Real) -
        (leftDegree G H Ctxt : Matrix X X Real) by rfl,
    leftIncidenceGram_coe G H Ctxt, leftDegree_coe G H Ctxt]
  abel

theorem rightAdjacency_coe :
    (rightAdjacency G H Ctxt : Matrix Y Y Real) = H.adjMatrix Real := by
  rw [show (rightAdjacency G H Ctxt : Matrix Y Y Real) =
      (rightIncidenceGram G H Ctxt : Matrix Y Y Real) -
        (rightDegree G H Ctxt : Matrix Y Y Real) by rfl,
    rightIncidenceGram_coe G H Ctxt, rightDegree_coe G H Ctxt]
  abel

theorem Omega_leftAdjacency :
    Omega G H Ctxt (leftAdjacency G H Ctxt) =
      rightAdjacency G H Ctxt := by
  unfold leftAdjacency rightAdjacency
  rw [map_sub, Omega_leftIncidenceGram G H Ctxt, Omega_leftDegree G H Ctxt]

/-- The root identity, present because the recovered root algebra is unital. -/
def leftIdentity : LeftRootAlgebra G H Ctxt := 1

/-- The transported root identity. -/
def rightIdentity : RightRootAlgebra G H Ctxt := 1

@[simp]
theorem leftIdentity_coe :
    (leftIdentity G H Ctxt : Matrix X X Real) = 1 := rfl

@[simp]
theorem rightIdentity_coe :
    (rightIdentity G H Ctxt : Matrix Y Y Real) = 1 := rfl

theorem Omega_leftIdentity :
    Omega G H Ctxt (leftIdentity G H Ctxt) = rightIdentity G H Ctxt := by
  exact map_one (Omega G H Ctxt)

/-! ## Root all-ones matrix -/

/-- The canonical all-ones element of the left stable line algebra. -/
def leftLineAllOnes : (leftFrame G H Ctxt).lineAlgebra :=
  ⟨((LinePartitionG G H).coherentAllOnes :
      Matrix G.edgeSet G.edgeSet Real),
    (LinePartitionG G H).coherentAllOnes.property⟩

/-- The canonical all-ones element of the right stable line algebra. -/
def rightLineAllOnes : (rightFrame G H Ctxt).lineAlgebra :=
  ⟨((LinePartitionH G H).coherentAllOnes :
      Matrix H.edgeSet H.edgeSet Real),
    (LinePartitionH G H).coherentAllOnes.property⟩

theorem leftLineAllOnes_coe :
    (leftLineAllOnes G H Ctxt : Matrix G.edgeSet G.edgeSet Real) =
      squareAllOnes G.edgeSet := by
  change (((LinePartitionG G H).coherentAllOnes :
    (LinePartitionG G H).coherentAlgebra) :
      Matrix G.edgeSet G.edgeSet Real) = _
  rw [(LinePartitionG G H).coherentAllOnes_coe]
  rfl

theorem rightLineAllOnes_coe :
    (rightLineAllOnes G H Ctxt : Matrix H.edgeSet H.edgeSet Real) =
      squareAllOnes H.edgeSet := by
  change (((LinePartitionH G H).coherentAllOnes :
    (LinePartitionH G H).coherentAlgebra) :
      Matrix H.edgeSet H.edgeSet Real) = _
  rw [(LinePartitionH G H).coherentAllOnes_coe]
  rfl

theorem lineEquiv_leftLineAllOnes :
    lineEquiv G H Ctxt (leftLineAllOnes G H Ctxt) =
      rightLineAllOnes G H Ctxt := by
  apply Subtype.ext
  change
    ((basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (LinePartitionG G H).coherentAllOnes :
      (LinePartitionH G H).coherentAlgebra) :
        Matrix H.edgeSet H.edgeSet Real) =
      ((LinePartitionH G H).coherentAllOnes :
        Matrix H.edgeSet H.edgeSet Real)
  exact congrArg Subtype.val
    (lineBasisBridge G H Ctxt.lineEquivalent).map_allOnes

/-- The incidence sandwich `D J D` in the left root algebra. -/
def leftDegreeAllOnes : LeftRootAlgebra G H Ctxt :=
  leftSandwich G H Ctxt (leftLineAllOnes G H Ctxt)

/-- The transported incidence sandwich `D J D`. -/
def rightDegreeAllOnes : RightRootAlgebra G H Ctxt :=
  rightSandwich G H Ctxt (rightLineAllOnes G H Ctxt)

theorem leftDegreeAllOnes_coe :
    (leftDegreeAllOnes G H Ctxt : Matrix X X Real) =
      G.degMatrix Real * squareAllOnes X * G.degMatrix Real := by
  calc
    (leftDegreeAllOnes G H Ctxt : Matrix X X Real) =
        unsignedIncidenceMatrix G *
          (leftLineAllOnes G H Ctxt : Matrix G.edgeSet G.edgeSet Real) *
          Matrix.transpose (unsignedIncidenceMatrix G) :=
      leftSandwich_coe G H Ctxt _
    _ = unsignedIncidenceMatrix G * squareAllOnes G.edgeSet *
          Matrix.transpose (unsignedIncidenceMatrix G) := by
      rw [leftLineAllOnes_coe G H Ctxt]
    _ = G.degMatrix Real * squareAllOnes X * G.degMatrix Real :=
      unsignedIncidence_mul_allOnes_mul_transpose G

theorem rightDegreeAllOnes_coe :
    (rightDegreeAllOnes G H Ctxt : Matrix Y Y Real) =
      H.degMatrix Real * squareAllOnes Y * H.degMatrix Real := by
  calc
    (rightDegreeAllOnes G H Ctxt : Matrix Y Y Real) =
        unsignedIncidenceMatrix H *
          (rightLineAllOnes G H Ctxt : Matrix H.edgeSet H.edgeSet Real) *
          Matrix.transpose (unsignedIncidenceMatrix H) :=
      rightSandwich_coe G H Ctxt _
    _ = unsignedIncidenceMatrix H * squareAllOnes H.edgeSet *
          Matrix.transpose (unsignedIncidenceMatrix H) := by
      rw [rightLineAllOnes_coe G H Ctxt]
    _ = H.degMatrix Real * squareAllOnes Y * H.degMatrix Real :=
      unsignedIncidence_mul_allOnes_mul_transpose H

theorem Omega_leftDegreeAllOnes :
    Omega G H Ctxt (leftDegreeAllOnes G H Ctxt) =
      rightDegreeAllOnes G H Ctxt := by
  unfold leftDegreeAllOnes rightDegreeAllOnes
  rw [Omega_leftSandwich, lineEquiv_leftLineAllOnes G H Ctxt]

/-- The root all-ones matrix recovered by reciprocal-degree normalization. -/
def leftAllOnes : LeftRootAlgebra G H Ctxt :=
  leftReciprocalDegree G H Ctxt * leftDegreeAllOnes G H Ctxt *
    leftReciprocalDegree G H Ctxt

/-- The transported right root all-ones matrix. -/
def rightAllOnes : RightRootAlgebra G H Ctxt :=
  rightReciprocalDegree G H Ctxt * rightDegreeAllOnes G H Ctxt *
    rightReciprocalDegree G H Ctxt

theorem leftAllOnes_coe :
    (leftAllOnes G H Ctxt : Matrix X X Real) = squareAllOnes X := by
  change
    (leftReciprocalDegree G H Ctxt : Matrix X X Real) *
        (leftDegreeAllOnes G H Ctxt : Matrix X X Real) *
        (leftReciprocalDegree G H Ctxt : Matrix X X Real) = _
  rw [leftReciprocalDegree_coe G H Ctxt,
    leftDegreeAllOnes_coe G H Ctxt]
  exact reciprocal_normalizes_degree_allOnes G Ctxt.degree_pos_G

theorem rightAllOnes_coe :
    (rightAllOnes G H Ctxt : Matrix Y Y Real) = squareAllOnes Y := by
  change
    (rightReciprocalDegree G H Ctxt : Matrix Y Y Real) *
        (rightDegreeAllOnes G H Ctxt : Matrix Y Y Real) *
        (rightReciprocalDegree G H Ctxt : Matrix Y Y Real) = _
  rw [rightReciprocalDegree_coe G H Ctxt,
    rightDegreeAllOnes_coe G H Ctxt]
  exact reciprocal_normalizes_degree_allOnes H Ctxt.degree_pos_H

theorem Omega_leftAllOnes :
    Omega G H Ctxt (leftAllOnes G H Ctxt) = rightAllOnes G H Ctxt := by
  unfold leftAllOnes rightAllOnes
  rw [map_mul, map_mul, Omega_leftReciprocalDegree G H Ctxt,
    Omega_leftDegreeAllOnes G H Ctxt]

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
