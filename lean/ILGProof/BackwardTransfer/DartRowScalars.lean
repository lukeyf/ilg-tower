import ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
import ILGProof.BackwardTransfer.SignedIncidenceTransport

/-!
# Stable line values and incidence scalars for dart rows

This file records the scalar bookkeeping used in the normal-atom diagonal
calculation in the diagonal-extraction lemma.  A coherent line matrix is determined, entry by
entry, by its value on the chosen representative of the corresponding
stable relation.  Likewise, every member of the canonical incidence family
has an entry on an incident dart determined only by the diagonal edge fiber
and the recovered dart profile.

The definitions below use the `G`-side stable colors as the common label
space.  The final transport lemmas therefore compare literal real numbers,
with no residual reindexing hidden in their statements.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v w c

/-! ## Representative values of coherent line matrices -/

variable {Z : Type w} {C : Type c}
variable [Fintype Z] [Fintype C] [DecidableEq C]

/-- The scalar carried by a stable relation is the value of the matrix on
the partition's fixed representative of that relation. -/
def lineRepresentativeValue
    (P : StablePairPartition Z C) (M : Matrix Z Z Real) (rho : C) : Real :=
  M (P.representative rho).1 (P.representative rho).2

/-- A coherent matrix evaluates at an arbitrary ordered pair by looking up
the representative value of that pair's stable relation. -/
theorem lineRepresentativeValue_color
    (P : StablePairPartition Z C) (M : Matrix Z Z Real)
    (hM : M ∈ P.coherentAlgebra) (z z' : Z) :
    lineRepresentativeValue P M (P.color z z') = M z z' := by
  exact P.coherentAlgebra_entry_eq_of_color_eq hM
    (P.color_representative (P.color z z'))

variable {W : Type v} {D : Type u}
variable [Fintype W] [Fintype D] [DecidableEq D]

/-- A stable-color basis transport preserves every representative scalar. -/
theorem lineRepresentativeValue_basisLinearEquiv
    (P : StablePairPartition Z C) (Q : StablePairPartition W D)
    (e : C ≃ D) (M : P.coherentAlgebra) (rho : C) :
    lineRepresentativeValue Q
        (basisLinearEquiv P Q e M : Matrix W W Real) (e rho) =
      lineRepresentativeValue P (M : Matrix Z Z Real) rho := by
  exact P.basisLinearEquiv_representative_value Q e M rho

/-- Pairwise form of representative-scalar transport.  Corresponding
stable colors force corresponding entries to be equal. -/
theorem lineRepresentativeValue_entry_transport
    (P : StablePairPartition Z C) (Q : StablePairPartition W D)
    (e : C ≃ D) (M : P.coherentAlgebra)
    {z z' : Z} {w w' : W}
    (hcolor : Q.color w w' = e (P.color z z')) :
    ((basisLinearEquiv P Q e M : Q.coherentAlgebra) : Matrix W W Real)
        w w' =
      (M : Matrix Z Z Real) z z' := by
  exact P.basisLinearEquiv_entry_eq_of_color_eq Q e M hcolor

/-! ## Scalars of the canonical incidence family -/

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

private abbrev CanonicalChoice :=
  (incidenceSystem G H Ctxt).Choice

/-- The entry of a canonical incidence choice on a dart of the displayed
edge fiber and dart profile.  Unsigned incidence has value `1`.  A signed
choice is zero outside its selected fiber and, inside that fiber, is `+1`
on its selected positive dart profile and `-1` on the other endpoint
profile. -/
def incidenceScalar
    (choice : CanonicalChoice G H Ctxt)
    (fiber : FiberColor (LinePartitionG G H))
    (profile : DartProfile (C := LineColorG G H)) : Real :=
  match choice with
  | none => 1
  | some index =>
      if fiber = index.1 then
        if profile =
            (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).positiveProfile then 1 else -1
      else 0

/-- On every incident `G`-dart, the concrete incidence-matrix entry is the
canonical scalar attached to its edge fiber and recovered dart profile. -/
theorem leftIncidence_eq_incidenceScalar
    (choice : CanonicalChoice G H Ctxt)
    {u : X} {edge : G.edgeSet} (hu : u ∈ edge.1) :
    (leftFrame G H Ctxt).incidence choice u edge =
      incidenceScalar G H Ctxt choice
        ((LinePartitionG G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
          edge)
        (dartProfile G (LinePartitionG G H) u edge) := by
  let PG := LinePartitionG G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  cases choice with
  | none =>
      simp [leftFrame, ConcreteProfileOrientedRootFrames.leftFrame,
        incidenceSystem, ProfileIncidenceSystem.leftMatrix,
        incidenceScalar, unsignedIncidenceMatrix_apply, hu]
  | some index =>
      let O := RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      let fiber := PG.diagonalFiberColor B.equalityCompatibleP edge
      by_cases hfiber : fiber = index.1
      · have hedge : edge ∈ edgeFiber G PG index.1 := by
          rw [mem_edgeFiber_iff_diagonalFiberColor G PG
            B.equalityCompatibleP index.1 edge]
          exact hfiber
        change O.leftSignedIncidence u edge =
          incidenceScalar G H Ctxt (some index) fiber
            (dartProfile G (LinePartitionG G H) u edge)
        rw [O.leftSignedIncidence_apply hedge hu]
        simp [incidenceScalar, hfiber, O]
      · have hedge : edge ∉ edgeFiber G PG index.1 := by
          rw [mem_edgeFiber_iff_diagonalFiberColor G PG
            B.equalityCompatibleP index.1 edge]
          exact hfiber
        change O.leftSignedIncidence u edge =
          incidenceScalar G H Ctxt (some index) fiber
            (dartProfile G (LinePartitionG G H) u edge)
        unfold TransportedDartFiberOrientation.leftSignedIncidence
        rw [O.leftOrientedEdgeFiber.signedIncidenceMatrix_apply_of_not_mem
          hedge]
        simp [incidenceScalar, hfiber]

/-- The `H` edge fiber pulled back to the common `G`-side fiber labels. -/
def normalizedEdgeFiberH (edge : H.edgeSet) :
    FiberColor (LinePartitionG G H) :=
  (lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv.symm
    ((LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ edge)

/-- On every incident `H`-dart, the synchronized incidence entry is given
by the same canonical scalar, after pulling the edge fiber and dart profile
back to the `G` labels. -/
theorem rightIncidence_eq_incidenceScalar
    (choice : CanonicalChoice G H Ctxt)
    {y : Y} {edge : H.edgeSet} (hy : y ∈ edge.1) :
    (rightFrame G H Ctxt).incidence choice y edge =
      incidenceScalar G H Ctxt choice
        (normalizedEdgeFiberH G H Ctxt edge)
        (normalizedDartProfileH G H Ctxt.lineEquivalent y edge) := by
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  cases choice with
  | none =>
      simp [rightFrame, ConcreteProfileOrientedRootFrames.rightFrame,
        incidenceSystem, ProfileIncidenceSystem.rightMatrix,
        incidenceScalar, unsignedIncidenceMatrix_apply, hy]
  | some index =>
      let O := RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      let fiber := normalizedEdgeFiberH G H Ctxt edge
      by_cases hfiber : fiber = index.1
      · have hedge : edge ∈ edgeFiber H PH (B.fiberColorEquiv index.1) := by
          rw [mem_edgeFiber_iff_diagonalFiberColor H PH
            B.equalityCompatibleQ (B.fiberColorEquiv index.1) edge]
          simpa only [fiber, normalizedEdgeFiberH,
            Equiv.apply_symm_apply] using congrArg B.fiberColorEquiv hfiber
        change O.rightSignedIncidence y edge =
          incidenceScalar G H Ctxt (some index) fiber
            (normalizedDartProfileH G H Ctxt.lineEquivalent y edge)
        rw [O.rightSignedIncidence_apply hedge hy]
        simp [incidenceScalar, hfiber, O]
      · have hedge : edge ∉ edgeFiber H PH (B.fiberColorEquiv index.1) := by
          rw [mem_edgeFiber_iff_diagonalFiberColor H PH
            B.equalityCompatibleQ (B.fiberColorEquiv index.1) edge]
          intro heq
          apply hfiber
          change B.fiberColorEquiv.symm
            (PH.diagonalFiberColor B.equalityCompatibleQ edge) = index.1
          rw [heq, Equiv.symm_apply_apply]
        change O.rightSignedIncidence y edge =
          incidenceScalar G H Ctxt (some index) fiber
            (normalizedDartProfileH G H Ctxt.lineEquivalent y edge)
        unfold TransportedDartFiberOrientation.rightSignedIncidence
        rw [O.rightOrientedEdgeFiber.signedIncidenceMatrix_apply_of_not_mem
          hedge]
        simp [incidenceScalar, hfiber]

/-- Corresponding diagonal line colors give the same normalized edge-fiber
label. -/
theorem normalizedEdgeFiberH_eq_of_vertexColor_transport
    {edge : G.edgeSet} {edge' : H.edgeSet}
    (hcolor : lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor edge') :
    normalizedEdgeFiberH G H Ctxt edge' =
      (LinePartitionG G H).diagonalFiberColor
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP edge := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  apply B.fiberColorEquiv.injective
  simp only [normalizedEdgeFiberH, Equiv.apply_symm_apply]
  apply Subtype.ext
  exact hcolor.symm

/-- The scalar description itself is compatible across the two roots for
corresponding incident darts. -/
theorem incidenceScalar_transport
    (choice : CanonicalChoice G H Ctxt)
    {edge : G.edgeSet} {edge' : H.edgeSet} {u : X} {y : Y}
    (hcolor : lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor edge')
    (hdart : dartProfile G (LinePartitionG G H) u edge =
      normalizedDartProfileH G H Ctxt.lineEquivalent y edge') :
    incidenceScalar G H Ctxt choice
        (normalizedEdgeFiberH G H Ctxt edge')
        (normalizedDartProfileH G H Ctxt.lineEquivalent y edge') =
      incidenceScalar G H Ctxt choice
        ((LinePartitionG G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP edge)
        (dartProfile G (LinePartitionG G H) u edge) := by
  rw [normalizedEdgeFiberH_eq_of_vertexColor_transport G H Ctxt hcolor,
    hdart]

/-- Combining the two realization formulas with scalar compatibility gives
entry transport for every canonical incidence choice. -/
theorem canonicalIncidence_entry_transport
    (choice : CanonicalChoice G H Ctxt)
    {edge : G.edgeSet} {edge' : H.edgeSet} {u : X} {y : Y}
    (hu : u ∈ edge.1) (hy : y ∈ edge'.1)
    (hcolor : lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor edge')
    (hdart : dartProfile G (LinePartitionG G H) u edge =
      normalizedDartProfileH G H Ctxt.lineEquivalent y edge') :
    (rightFrame G H Ctxt).incidence choice y edge' =
      (leftFrame G H Ctxt).incidence choice u edge := by
  rw [rightIncidence_eq_incidenceScalar G H Ctxt choice hy,
    leftIncidence_eq_incidenceScalar G H Ctxt choice hu]
  exact incidenceScalar_transport G H Ctxt choice hcolor hdart

/-! ## Concrete line-algebra transport -/

/-- `lineEquiv` preserves the representative scalar of every stable line
relation. -/
theorem lineRepresentativeValue_lineEquiv
    (M : (leftFrame G H Ctxt).lineAlgebra) (rho : LineColorG G H) :
    lineRepresentativeValue (LinePartitionH G H)
        (lineEquiv G H Ctxt M : Matrix H.edgeSet H.edgeSet Real)
        (lineColorEquiv G H Ctxt.lineEquivalent rho) =
      lineRepresentativeValue (LinePartitionG G H)
        (M : Matrix G.edgeSet G.edgeSet Real) rho := by
  change lineRepresentativeValue (LinePartitionH G H)
      (basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (⟨M, M.property⟩ : (LinePartitionG G H).coherentAlgebra) :
          Matrix H.edgeSet H.edgeSet Real)
      (lineColorEquiv G H Ctxt.lineEquivalent rho) = _
  exact lineRepresentativeValue_basisLinearEquiv
    (LinePartitionG G H) (LinePartitionH G H)
    (lineColorEquiv G H Ctxt.lineEquivalent)
    (⟨M, M.property⟩ : (LinePartitionG G H).coherentAlgebra) rho

/-- Arbitrary corresponding entries of a transported concrete line element
are equal. -/
theorem lineEquiv_entry_transport
    (M : (leftFrame G H Ctxt).lineAlgebra)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    (lineEquiv G H Ctxt M : Matrix H.edgeSet H.edgeSet Real) edge' other' =
      (M : Matrix G.edgeSet G.edgeSet Real) edge other := by
  change
    ((basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        (⟨M, M.property⟩ : (LinePartitionG G H).coherentAlgebra) :
          (LinePartitionH G H).coherentAlgebra) :
      Matrix H.edgeSet H.edgeSet Real) edge' other' = _
  exact lineRepresentativeValue_entry_transport
    (LinePartitionG G H) (LinePartitionH G H)
    (lineColorEquiv G H Ctxt.lineEquivalent)
    (⟨M, M.property⟩ : (LinePartitionG G H).coherentAlgebra) hcolor

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
