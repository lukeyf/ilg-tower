import ILGProof.BackwardTransfer.RootProfileCarrierSelector

/-!
# Common profile evaluation of transported root-algebra elements

Every recovered-root element admits a finite synthesis in the canonical atom
family.  Choosing one such coefficient vector gives a common scalar-valued
function on complete profiles; the same vector evaluates the `Omega` image on
the right root.  No linear independence of the atom family is required.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix
open ILGProof.Matrix

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- Evaluate a canonical atom coefficient vector on one complete profile. -/
def rootAtomProfileValue
    (a : ConcreteRootAtomIndex G H Ctxt → Real)
    (lambda : ConcreteRootProfile G H Ctxt) : Real :=
  ∑ i, a i * lambda i

theorem finiteSynthesis_left_apply_eq_profileValue
    (a : ConcreteRootAtomIndex G H Ctxt → Real) (u v : X) :
    finiteSynthesis (leftFiniteRootAtom G H Ctxt) a u v =
      rootAtomProfileValue G H Ctxt a
        (leftRootPairProfile G H Ctxt u v) := by
  rw [finiteSynthesis_apply]
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
    rootAtomProfileValue, leftRootPairProfile]

theorem finiteSynthesis_right_apply_eq_profileValue
    (a : ConcreteRootAtomIndex G H Ctxt → Real) (u v : Y) :
    finiteSynthesis (rightFiniteRootAtom G H Ctxt) a u v =
      rootAtomProfileValue G H Ctxt a
        (rightRootPairProfile G H Ctxt u v) := by
  rw [finiteSynthesis_apply]
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
    rootAtomProfileValue, rightRootPairProfile]

/-- Every bundled left root-algebra element has a canonical-atom synthesis. -/
theorem exists_leftRootAtomCoefficients
    (Z : LeftRootAlgebra G H Ctxt) :
    ∃ a : ConcreteRootAtomIndex G H Ctxt → Real,
      finiteSynthesis (leftFiniteRootAtom G H Ctxt) a =
        (Z : Matrix X X Real) := by
  have hmem : (Z : Matrix X X Real) ∈
      ProfileRootAtomIndex.finiteRootAlgebraLeft
        (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
        (lineBasis G H Ctxt) := by
    rw [ProfileRootAtomIndex.finiteRootAlgebraLeft_eq_rootAlgebra]
    exact Z.property
  change (Z : Matrix X X Real) ∈
      finiteSynthesisRange (leftFiniteRootAtom G H Ctxt) at hmem
  rcases hmem with ⟨a, ha⟩
  exact ⟨a, ha⟩

/-- One fixed synthesis coefficient vector for `Z`. -/
def leftRootAtomCoefficients
    (Z : LeftRootAlgebra G H Ctxt) :
    ConcreteRootAtomIndex G H Ctxt → Real :=
  Classical.choose (exists_leftRootAtomCoefficients G H Ctxt Z)

theorem finiteSynthesis_leftRootAtomCoefficients
    (Z : LeftRootAlgebra G H Ctxt) :
    finiteSynthesis (leftFiniteRootAtom G H Ctxt)
        (leftRootAtomCoefficients G H Ctxt Z) =
      (Z : Matrix X X Real) :=
  Classical.choose_spec (exists_leftRootAtomCoefficients G H Ctxt Z)

/-- `Omega Z` is synthesized by the identical coefficient vector in the
transported right atom family. -/
theorem Omega_eq_finiteSynthesis_rightRootAtoms
    (Z : LeftRootAlgebra G H Ctxt) :
    (Omega G H Ctxt Z : Matrix Y Y Real) =
      finiteSynthesis (rightFiniteRootAtom G H Ctxt)
        (leftRootAtomCoefficients G H Ctxt Z) := by
  let a := leftRootAtomCoefficients G H Ctxt Z
  have hsynth := finiteSynthesis_leftRootAtomCoefficients G H Ctxt Z
  have hmem : finiteSynthesis (leftFiniteRootAtom G H Ctxt) a ∈
      (leftFrame G H Ctxt).rootSpace := by
    rw [hsynth]
    exact Z.property
  let source : LeftRootAlgebra G H Ctxt :=
    ⟨finiteSynthesis (leftFiniteRootAtom G H Ctxt) a, hmem⟩
  have hsource : source = Z := by
    apply Subtype.ext
    exact hsynth
  have htransport := ProfileRootAtomIndex.rootAlgebraEquiv_finiteSynthesis
    (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
    (lineBasis G H Ctxt) a
  change Omega G H Ctxt source =
      ⟨finiteSynthesis (rightFiniteRootAtom G H Ctxt) a, _⟩ at htransport
  rw [hsource] at htransport
  exact congrArg Subtype.val htransport

/-- A left root-algebra entry is the common coefficient evaluation of its
complete profile. -/
theorem leftRootAlgebra_apply_eq_profileValue
    (Z : LeftRootAlgebra G H Ctxt) (u v : X) :
    (Z : Matrix X X Real) u v =
      rootAtomProfileValue G H Ctxt
        (leftRootAtomCoefficients G H Ctxt Z)
        (leftRootPairProfile G H Ctxt u v) := by
  rw [← finiteSynthesis_leftRootAtomCoefficients G H Ctxt Z]
  exact finiteSynthesis_left_apply_eq_profileValue G H Ctxt _ u v

/-- The transported right entry uses the literally same profile-value
function. -/
theorem Omega_apply_eq_profileValue
    (Z : LeftRootAlgebra G H Ctxt) (u v : Y) :
    (Omega G H Ctxt Z : Matrix Y Y Real) u v =
      rootAtomProfileValue G H Ctxt
        (leftRootAtomCoefficients G H Ctxt Z)
        (rightRootPairProfile G H Ctxt u v) := by
  rw [Omega_eq_finiteSynthesis_rightRootAtoms]
  exact finiteSynthesis_right_apply_eq_profileValue G H Ctxt _ u v

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
