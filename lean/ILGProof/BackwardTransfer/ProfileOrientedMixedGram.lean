import ILGProof.BackwardTransfer.StarProfileClassTransport
import ILGProof.BackwardTransfer.ClosedDartProfileRecovery
import ILGProof.BackwardTransfer.SignedIncidence
import ILGProof.PairRefinement.LevelSetTransport

/-!
# Profile-oriented incidence and mixed Grams

This file formalizes the mixed-Gram layer of Appendix A.3.

* `starProfileProjectorG` and `normalizedStarProfileProjectorH` are the
  transported profile-cell projectors used by the mixed-Gram construction.
* `TransportedDartFiberOrientation` records one synchronized ordering of an
  unequal endpoint-dart pair on corresponding diagonal edge fibers.  It
  produces the two signed incidence matrices used in that construction.
* `ProfileIncidenceSystem` fixes whichever synchronized oriented fibers have
  been recovered, together with the always-present unsigned incidence.
* `profileMixedGramG_apply` and `profileMixedGramH_apply` give the exact
  mixed-Gram entry formula.

The final passage to the stable line algebra is separated into a general
matrix bridge.  Unsigned/unsigned mixed Grams are discharged from the
recovered endpoint-star bridge and a supplied central-star bridge.  For a
mixed Gram containing a signed factor, the only remaining local information
is isolated as `SignedMixedGramLocalBridgeData`: transported signs on
adjacent pairs and the signed endpoint sum on diagonal pairs.  These are
precisely the conclusions supplied by the completed dart-profile bridge;
they are not assumed silently here.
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
variable {Ctxt : ResidualContext G H}

/-! ## Transported star-profile projectors -/

/-- The diagonal projector onto one recovered star-profile class of `G`. -/
def starProfileProjectorG
    (profile : StarProfile G (LinePartitionG G H)) : Matrix X X Real :=
  vertexClassProjector
    (starProfileClass G (LinePartitionG G H) profile)

/-- The matching diagonal projector on `H`, using star-profile coordinates
pulled back to the diagonal-fiber labels of `L(G)`. -/
def normalizedStarProfileProjectorH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H)) : Matrix Y Y Real :=
  vertexClassProjector
    (normalizedStarProfileClassH G H hLine profile)

@[simp]
theorem starProfileProjectorG_apply_same
    (profile : StarProfile G (LinePartitionG G H)) (u : X) :
    starProfileProjectorG G H profile u u =
      if starProfile G (LinePartitionG G H) u = profile then 1 else 0 := by
  simp [starProfileProjectorG]

@[simp]
theorem normalizedStarProfileProjectorH_apply_same
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H)) (y : Y) :
    normalizedStarProfileProjectorH G H hLine profile y y =
      if normalizedStarProfileH G H hLine y = profile then 1 else 0 := by
  simp [normalizedStarProfileProjectorH]

/-- Corresponding profile projectors have equal trace, equivalently equal
rank as diagonal `0`--`1` projectors. -/
theorem ResidualContext.trace_starProfileProjector_transport
    (Ctxt : ResidualContext G H)
    (profile : StarProfile G (LinePartitionG G H)) :
    Matrix.trace (starProfileProjectorG G H profile) =
      Matrix.trace
        (normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile) := by
  classical
  simp only [Matrix.trace, Matrix.diag, starProfileProjectorG_apply_same,
    normalizedStarProfileProjectorH_apply_same]
  rw [← Finset.sum_filter, ← Finset.sum_filter]
  simp only [Finset.sum_const, nsmul_eq_mul, mul_one]
  norm_cast
  exact Ctxt.starProfileClass_card_eq_normalizedStarProfileClassH_card
    G H profile

/-! ## Synchronized profile-oriented incidence matrices -/

/-- A synchronized ordering of one unequal endpoint-dart pair on
corresponding diagonal edge fibers.

The profiles are written in the `L(G)` relation coordinates.  The right
endpoint profiles are therefore normalized by `lineColorEquiv`.  The two
fiber-wide pair fields are the exact diagonal part of dart-profile recovery
needed to orient the fiber; keeping them in this structure prevents the
unfinished closed-dart argument from being treated as proved. -/
structure TransportedDartFiberOrientation
    (Ctxt : ResidualContext G H) where
  fiber : FiberColor (LinePartitionG G H)
  positiveProfile : DartProfile (C := LineColorG G H)
  negativeProfile : DartProfile (C := LineColorG G H)
  profiles_ne : positiveProfile ≠ negativeProfile
  left_endpoint_pair : ∀ {edge : G.edgeSet},
    edge ∈ edgeFiber G (LinePartitionG G H) fiber →
    endpointDartProfiles G (LinePartitionG G H) edge =
      s(positiveProfile, negativeProfile)
  right_endpoint_pair : ∀ {edge : H.edgeSet},
    edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber) →
    transportedEndpointDartProfiles H (LinePartitionH G H)
      (lineColorEquiv G H Ctxt.lineEquivalent) edge =
        s(positiveProfile, negativeProfile)

namespace TransportedDartFiberOrientation

variable {G H}

/-- The left oriented fiber, using a Boolean endpoint label whose `true`
value is the selected positive dart profile. -/
def leftOrientedEdgeFiber
    (O : TransportedDartFiberOrientation G H Ctxt) :
    OrientedEdgeFiber G (Label := Bool) where
  edges := edgeFiber G (LinePartitionG G H) O.fiber
  endpointLabel := fun edge u =>
    decide (dartProfile G (LinePartitionG G H) u edge = O.positiveProfile)
  endpointLabel_ne := by
    intro edge hedge u w hu hw huw
    have hedgeValue : edge.1 = s(u, w) :=
      (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
    have hpair := O.left_endpoint_pair hedge
    unfold endpointDartProfiles at hpair
    rw [hedgeValue, Sym2.map_mk] at hpair
    rcases Sym2.eq_iff.mp hpair with hp | hp
    · have hne : O.negativeProfile ≠ O.positiveProfile := O.profiles_ne.symm
      simp [hp.1, hp.2, hne]
    · have hne : O.negativeProfile ≠ O.positiveProfile := O.profiles_ne.symm
      simp [hp.1, hp.2, hne]

/-- The corresponding right oriented fiber, using the same Boolean labels
after dart-profile coordinates are pulled back to `L(G)`. -/
def rightOrientedEdgeFiber
    (O : TransportedDartFiberOrientation G H Ctxt) :
    OrientedEdgeFiber H (Label := Bool) where
  edges := edgeFiber H (LinePartitionH G H)
    ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv O.fiber)
  endpointLabel := fun edge y =>
    decide (normalizedDartProfileH G H Ctxt.lineEquivalent y edge =
      O.positiveProfile)
  endpointLabel_ne := by
    intro edge hedge y z hy hz hyz
    have hedgeValue : edge.1 = s(y, z) :=
      (Sym2.mem_and_mem_iff hyz).mp ⟨hy, hz⟩
    have hpair := O.right_endpoint_pair hedge
    unfold transportedEndpointDartProfiles at hpair
    rw [hedgeValue, Sym2.map_mk] at hpair
    change s(normalizedDartProfileH G H Ctxt.lineEquivalent y edge,
      normalizedDartProfileH G H Ctxt.lineEquivalent z edge) =
        s(O.positiveProfile, O.negativeProfile) at hpair
    rcases Sym2.eq_iff.mp hpair with hp | hp
    · have hne : O.negativeProfile ≠ O.positiveProfile := O.profiles_ne.symm
      simp [hp.1, hp.2, hne]
    · have hne : O.negativeProfile ≠ O.positiveProfile := O.profiles_ne.symm
      simp [hp.1, hp.2, hne]

/-- The signed incidence matrix on the left root. -/
def leftSignedIncidence
    (O : TransportedDartFiberOrientation G H Ctxt) :
    Matrix X G.edgeSet Real :=
  O.leftOrientedEdgeFiber.signedIncidenceMatrix

/-- The synchronized signed incidence matrix on the right root. -/
def rightSignedIncidence
    (O : TransportedDartFiberOrientation G H Ctxt) :
    Matrix Y H.edgeSet Real :=
  O.rightOrientedEdgeFiber.signedIncidenceMatrix

theorem incidenceSupported_leftSignedIncidence
    (O : TransportedDartFiberOrientation G H Ctxt) :
    IncidenceSupported G O.leftSignedIncidence :=
  O.leftOrientedEdgeFiber.incidenceSupported_signedIncidenceMatrix

theorem incidenceSupported_rightSignedIncidence
    (O : TransportedDartFiberOrientation G H Ctxt) :
    IncidenceSupported H O.rightSignedIncidence :=
  O.rightOrientedEdgeFiber.incidenceSupported_signedIncidenceMatrix

end TransportedDartFiberOrientation

/-- A fixed synchronized selection of the orientable unequal-dart fibers.
The index type is deliberately abstract: the completed dart recovery will
instantiate it with exactly the diagonal fibers whose endpoint dart profiles
differ. -/
structure ProfileIncidenceSystem (Ctxt : ResidualContext G H) where
  Index : Type*
  orientation : Index → TransportedDartFiberOrientation G H Ctxt

namespace ProfileIncidenceSystem

variable {G H}

/-- `none` denotes unsigned incidence; `some i` denotes the signed incidence
of the synchronized oriented fiber indexed by `i`. -/
abbrev Choice (Sys : ProfileIncidenceSystem G H Ctxt) := Option Sys.Index

/-- The `G`-side member of the synchronized incidence family. -/
def leftMatrix (Sys : ProfileIncidenceSystem G H Ctxt)
    (choice : Sys.Choice) : Matrix X G.edgeSet Real :=
  match choice with
  | none => unsignedIncidenceMatrix G
  | some i => (Sys.orientation i).leftSignedIncidence

/-- The corresponding `H`-side member with the same transported label. -/
def rightMatrix (Sys : ProfileIncidenceSystem G H Ctxt)
    (choice : Sys.Choice) : Matrix Y H.edgeSet Real :=
  match choice with
  | none => unsignedIncidenceMatrix H
  | some i => (Sys.orientation i).rightSignedIncidence

/-- Every selected left incidence matrix is supported on root incidence. -/
theorem incidenceSupported_leftMatrix
    (Sys : ProfileIncidenceSystem G H Ctxt) (choice : Sys.Choice) :
    IncidenceSupported G (Sys.leftMatrix choice) := by
  cases choice with
  | none => exact incidenceSupported_unsignedIncidenceMatrix G
  | some i => exact (Sys.orientation i).incidenceSupported_leftSignedIncidence

/-- Every corresponding right incidence matrix has the same support
property. -/
theorem incidenceSupported_rightMatrix
    (Sys : ProfileIncidenceSystem G H Ctxt) (choice : Sys.Choice) :
    IncidenceSupported H (Sys.rightMatrix choice) := by
  cases choice with
  | none => exact incidenceSupported_unsignedIncidenceMatrix H
  | some i => exact (Sys.orientation i).incidenceSupported_rightSignedIncidence

/-- The concrete left incidence family. -/
def leftFamily (Sys : ProfileIncidenceSystem G H Ctxt) :
    Set (Matrix X G.edgeSet Real) := Set.range Sys.leftMatrix

/-- The synchronized right incidence family. -/
def rightFamily (Sys : ProfileIncidenceSystem G H Ctxt) :
    Set (Matrix Y H.edgeSet Real) := Set.range Sys.rightMatrix

/-! ## Mixed Grams and their exact entries -/

/-- The left mixed Gram `Sᵀ P_C T`. -/
def profileMixedGramG (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H))
    (S T : Sys.Choice) : Matrix G.edgeSet G.edgeSet Real :=
  Matrix.transpose (Sys.leftMatrix S) * starProfileProjectorG G H profile *
    Sys.leftMatrix T

/-- The corresponding right mixed Gram with normalized profile label. -/
def profileMixedGramH (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H))
    (S T : Sys.Choice) : Matrix H.edgeSet H.edgeSet Real :=
  Matrix.transpose (Sys.rightMatrix S) *
    normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile *
      Sys.rightMatrix T

/-- Exact left mixed-Gram entry formula. -/
theorem profileMixedGramG_apply
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H))
    (S T : Sys.Choice) (edge other : G.edgeSet) :
    Sys.profileMixedGramG profile S T edge other =
      ∑ u ∈ commonEndpointsIn G
          (starProfileClass G (LinePartitionG G H) profile) edge other,
        Sys.leftMatrix S u edge * Sys.leftMatrix T u other := by
  exact transpose_mul_vertexClassProjector_mul_apply G
    (Sys.leftMatrix S) (Sys.leftMatrix T)
    (Sys.incidenceSupported_leftMatrix S)
    (Sys.incidenceSupported_leftMatrix T)
    (starProfileClass G (LinePartitionG G H) profile) edge other

/-- Exact transported right mixed-Gram entry formula. -/
theorem profileMixedGramH_apply
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H))
    (S T : Sys.Choice) (edge other : H.edgeSet) :
    Sys.profileMixedGramH profile S T edge other =
      ∑ y ∈ commonEndpointsIn H
          (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
          edge other,
        Sys.rightMatrix S y edge * Sys.rightMatrix T y other := by
  exact transpose_mul_vertexClassProjector_mul_apply H
    (Sys.rightMatrix S) (Sys.rightMatrix T)
    (Sys.incidenceSupported_rightMatrix S)
    (Sys.incidenceSupported_rightMatrix T)
    (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile) edge other

end ProfileIncidenceSystem

/-! ## From transported entries to coherent-algebra transport -/

/-- Exact entry transport for two matrices indexed by corresponding line
graphs.  A single cross-root clause implies constancy on stable relations on
both sides. -/
structure CorrespondingLineMatrixEntries
    (Ctxt : ResidualContext G H)
    (left : Matrix G.edgeSet G.edgeSet Real)
    (right : Matrix H.edgeSet H.edgeSet Real) : Prop where
  transport : ∀ {edge other : G.edgeSet} {edge' other' : H.edgeSet},
    (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other) →
    right edge' other' = left edge other

namespace CorrespondingLineMatrixEntries

variable {G H}

/-- Cross-root entry transport forces the left matrix to be constant on
each stable relation. -/
theorem left_const
    {left : Matrix G.edgeSet G.edgeSet Real}
    {right : Matrix H.edgeSet H.edgeSet Real}
    (D : CorrespondingLineMatrixEntries G H Ctxt left right)
    {edge other edge' other' : G.edgeSet}
    (hcolor : (LinePartitionG G H).color edge other =
      (LinePartitionG G H).color edge' other') :
    left edge other = left edge' other' := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  let gamma := PG.color edge other
  let pairH := QH.representative (e gamma)
  have hfirst : QH.color pairH.1 pairH.2 = e (PG.color edge other) := by
    exact QH.color_representative (e gamma)
  have hsecond : QH.color pairH.1 pairH.2 = e (PG.color edge' other') := by
    exact hfirst.trans (congrArg e hcolor)
  exact (D.transport hfirst).symm.trans (D.transport hsecond)

/-- Cross-root entry transport likewise forces the right matrix to be
constant on every right stable relation. -/
theorem right_const
    {left : Matrix G.edgeSet G.edgeSet Real}
    {right : Matrix H.edgeSet H.edgeSet Real}
    (D : CorrespondingLineMatrixEntries G H Ctxt left right)
    {edge other edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge other =
      (LinePartitionH G H).color edge' other') :
    right edge other = right edge' other' := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  let gamma := e.symm (QH.color edge other)
  let pairG := PG.representative gamma
  have hfirst : QH.color edge other = e (PG.color pairG.1 pairG.2) := by
    rw [PG.color_representative]
    simp only [gamma, Equiv.apply_symm_apply]
  have hsecond : QH.color edge' other' =
      e (PG.color pairG.1 pairG.2) := by
    exact hcolor.symm.trans hfirst
  exact (D.transport hfirst).trans (D.transport hsecond).symm

/-- A matrix equipped with stable-relation constancy, packaged as an element
of the stable coherent algebra. -/
noncomputable def coherentElementOfConst
    (P : StablePairPartition G.edgeSet (LineColorG G H))
    (M : Matrix G.edgeSet G.edgeSet Real)
    (hconst : ∀ {edge other edge' other' : G.edgeSet},
      P.color edge other = P.color edge' other' →
      M edge other = M edge' other') : P.coherentAlgebra := by
  refine ⟨M, ?_⟩
  rw [← P.coefficientSpace_eq_coherentAlgebra]
  refine ⟨(fun rho => M (P.representative rho).1
    (P.representative rho).2), ?_⟩
  ext edge other
  change M (P.representative (P.color edge other)).1
      (P.representative (P.color edge other)).2 = M edge other
  exact hconst (P.color_representative (P.color edge other))

/-- The left matrix as a coherent line-algebra element. -/
noncomputable def leftCoherent
    {left : Matrix G.edgeSet G.edgeSet Real}
    {right : Matrix H.edgeSet H.edgeSet Real}
    (D : CorrespondingLineMatrixEntries G H Ctxt left right) :
    (LinePartitionG G H).coherentAlgebra :=
  coherentElementOfConst (G := G) (H := H)
    (LinePartitionG G H) left D.left_const

/-- The right matrix as a coherent line-algebra element. -/
noncomputable def rightCoherent
    {left : Matrix G.edgeSet G.edgeSet Real}
    {right : Matrix H.edgeSet H.edgeSet Real}
    (D : CorrespondingLineMatrixEntries G H Ctxt left right) :
    (LinePartitionH G H).coherentAlgebra := by
  let QH := LinePartitionH G H
  refine ⟨right, ?_⟩
  rw [← QH.coefficientSpace_eq_coherentAlgebra]
  refine ⟨(fun rho => right (QH.representative rho).1
    (QH.representative rho).2), ?_⟩
  ext edge other
  change right (QH.representative (QH.color edge other)).1
      (QH.representative (QH.color edge other)).2 = right edge other
  exact D.right_const (QH.color_representative (QH.color edge other))

/-- The basis-preserving stable line-algebra map carries the left matrix to
the right matrix. -/
theorem map_leftCoherent
    {left : Matrix G.edgeSet G.edgeSet Real}
    {right : Matrix H.edgeSet H.edgeSet Real}
    (D : CorrespondingLineMatrixEntries G H Ctxt left right) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent) D.leftCoherent =
      D.rightCoherent := by
  apply Subtype.ext
  ext edge other
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  let gamma := e.symm (QH.color edge other)
  let pairG := PG.representative gamma
  have hcolor : QH.color edge other = e (PG.color pairG.1 pairG.2) := by
    rw [PG.color_representative]
    simp only [gamma, Equiv.apply_symm_apply]
  have hentry := PG.basisLinearEquiv_entry_eq_of_color_eq QH e
    D.leftCoherent hcolor
  change
    ((basisLinearEquiv PG QH e D.leftCoherent : QH.coherentAlgebra) :
      Matrix H.edgeSet H.edgeSet Real) edge other = right edge other
  exact hentry.trans (D.transport hcolor).symm

end CorrespondingLineMatrixEntries

/-! ## The only local premises needed for signed mixed Grams -/

/-- Local data sufficient for a mixed Gram to transport.  Diagonal pairs
are governed by endpoint profile/dart data; adjacent pairs are governed by
the central star profile and the source/target dart signs.  All remaining
pairs are disjoint, where incidence support makes both entries zero.

For unsigned/unsigned incidence these fields are theorems below.  If at
least one factor is signed, this structure is the exact later premise to be
discharged by the complete dart-profile bridge. -/
structure SignedMixedGramLocalBridgeData
    (Ctxt : ResidualContext G H)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H))
    (S T : Sys.Choice) : Prop where
  diagonal : ∀ {edge : G.edgeSet} {edge' : H.edgeSet},
    (LinePartitionH G H).color edge' edge' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge edge) →
    Sys.profileMixedGramH profile S T edge' edge' =
      Sys.profileMixedGramG profile S T edge edge
  adjacent : ∀ {edge other : G.edgeSet} {edge' other' : H.edgeSet},
    G.lineGraph.Adj edge other → H.lineGraph.Adj edge' other' →
    (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other) →
    Sys.profileMixedGramH profile S T edge' other' =
      Sys.profileMixedGramG profile S T edge other

omit [Fintype X] [Fintype Y] in
/-- Distinct, nonadjacent root edges have no common endpoint. -/
theorem commonEndpointsIn_eq_empty_of_not_lineGraph_adj
    {Z : Type*} [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (vertices : Finset Z) {edge other : K.edgeSet}
    (hne : edge ≠ other) (hnadj : ¬K.lineGraph.Adj edge other) :
    commonEndpointsIn K vertices edge other = ∅ := by
  apply Finset.eq_empty_of_forall_notMem
  intro z hz
  have hdata := (mem_commonEndpointsIn_iff K vertices edge other z).mp hz
  exact hnadj (SimpleGraph.lineGraph_adj_iff_exists.mpr
    ⟨hne, ⟨z, hdata.1, hdata.2.1⟩⟩)

/-- The local diagonal/adjacent clauses extend to exact entry transport on
all ordered edge pairs. -/
theorem SignedMixedGramLocalBridgeData.toCorrespondingLineMatrixEntries
    {Sys : ProfileIncidenceSystem G H Ctxt}
    {profile : StarProfile G (LinePartitionG G H)}
    {S T : Sys.Choice}
    (D : SignedMixedGramLocalBridgeData G H Ctxt Sys profile S T) :
    CorrespondingLineMatrixEntries G H Ctxt
      (Sys.profileMixedGramG profile S T)
      (Sys.profileMixedGramH profile S T) := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  refine ⟨?_⟩
  intro edge other edge' other' hcolor
  have heq_iff : edge = other ↔ edge' = other' := by
    calc
      edge = other ↔
          (PG.representative (PG.color edge other)).1 =
            (PG.representative (PG.color edge other)).2 :=
        (B.equalityCompatibleP.iff_of_color_eq
          (PG.color_representative (PG.color edge other)).symm)
      _ ↔ (QH.representative (e (PG.color edge other))).1 =
          (QH.representative (e (PG.color edge other))).2 :=
        B.equalityRepresentative_iff (PG.color edge other)
      _ ↔ edge' = other' :=
        (B.equalityCompatibleQ.iff_of_color_eq
          ((QH.color_representative (e (PG.color edge other))).trans
            hcolor.symm))
  have hadj_iff : G.lineGraph.Adj edge other ↔
      H.lineGraph.Adj edge' other' := by
    calc
      G.lineGraph.Adj edge other ↔
          G.lineGraph.Adj
            (PG.representative (PG.color edge other)).1
            (PG.representative (PG.color edge other)).2 :=
        (B.adjacencyCompatibleP.iff_of_color_eq
          (PG.color_representative (PG.color edge other)).symm)
      _ ↔ H.lineGraph.Adj
          (QH.representative (e (PG.color edge other))).1
          (QH.representative (e (PG.color edge other))).2 :=
        B.adjacencyRepresentative_iff (PG.color edge other)
      _ ↔ H.lineGraph.Adj edge' other' :=
        (B.adjacencyCompatibleQ.iff_of_color_eq
          ((QH.color_representative (e (PG.color edge other))).trans
            hcolor.symm))
  by_cases heq : edge = other
  · subst other
    have heq' := heq_iff.mp rfl
    subst other'
    exact D.diagonal hcolor
  · by_cases hadj : G.lineGraph.Adj edge other
    · exact D.adjacent hadj (hadj_iff.mp hadj) hcolor
    · have heq' : edge' ≠ other' := fun h => heq (heq_iff.mpr h)
      have hadj' : ¬H.lineGraph.Adj edge' other' :=
        fun h => hadj (hadj_iff.mpr h)
      rw [Sys.profileMixedGramG_apply, Sys.profileMixedGramH_apply,
        commonEndpointsIn_eq_empty_of_not_lineGraph_adj G _ heq hadj,
        commonEndpointsIn_eq_empty_of_not_lineGraph_adj H _ heq' hadj']
      simp

/-! ## The unsigned/unsigned case from the star-profile interfaces -/

namespace ProfileIncidenceSystem

variable {G H}

/-- With two unsigned factors, the entry is simply the number of common
endpoints belonging to the selected profile class. -/
theorem profileMixedGramG_unsigned_apply
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H))
    (edge other : G.edgeSet) :
    Sys.profileMixedGramG profile none none edge other =
      ((commonEndpointsIn G
        (starProfileClass G (LinePartitionG G H) profile)
        edge other).card : Real) := by
  rw [Sys.profileMixedGramG_apply]
  calc
    ∑ u ∈ commonEndpointsIn G
          (starProfileClass G (LinePartitionG G H) profile) edge other,
        Sys.leftMatrix none u edge * Sys.leftMatrix none u other =
        ∑ _u ∈ commonEndpointsIn G
          (starProfileClass G (LinePartitionG G H) profile) edge other,
          (1 : Real) := by
      apply Finset.sum_congr rfl
      intro u hu
      have hdata := (mem_commonEndpointsIn_iff G
        (starProfileClass G (LinePartitionG G H) profile)
        edge other u).mp hu
      simp [leftMatrix, unsignedIncidenceMatrix_apply,
        hdata.1, hdata.2.1]
    _ = ((commonEndpointsIn G
        (starProfileClass G (LinePartitionG G H) profile)
        edge other).card : Real) := by simp

/-- The corresponding normalized formula on `H`. -/
theorem profileMixedGramH_unsigned_apply
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H))
    (edge other : H.edgeSet) :
    Sys.profileMixedGramH profile none none edge other =
      ((commonEndpointsIn H
        (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
        edge other).card : Real) := by
  rw [Sys.profileMixedGramH_apply]
  calc
    ∑ y ∈ commonEndpointsIn H
          (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
          edge other,
        Sys.rightMatrix none y edge * Sys.rightMatrix none y other =
        ∑ _y ∈ commonEndpointsIn H
          (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
          edge other, (1 : Real) := by
      apply Finset.sum_congr rfl
      intro y hy
      have hdata := (mem_commonEndpointsIn_iff H
        (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
        edge other y).mp hy
      simp [rightMatrix, unsignedIncidenceMatrix_apply,
        hdata.1, hdata.2.1]
    _ = ((commonEndpointsIn H
        (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
        edge other).card : Real) := by simp

end ProfileIncidenceSystem

omit [Fintype X] [Fintype Y] in
/-- Two adjacent root edges have exactly their wedge center as common
endpoint, so restricting to a vertex class gives either a singleton or the
empty set. -/
theorem RootWedge.commonEndpointsIn_source_target
    {Z : Type*} [DecidableEq Z]
    {K : SimpleGraph Z} [DecidableRel K.Adj]
    (w : RootWedge K) (vertices : Finset Z) :
    commonEndpointsIn K vertices w.source w.target =
      if w.center ∈ vertices then {w.center} else ∅ := by
  ext z
  by_cases hcenter : w.center ∈ vertices
  · simp only [hcenter, if_pos, Finset.mem_singleton,
      mem_commonEndpointsIn_iff]
    constructor
    · intro h
      exact w.center_eq_of_mem_source_of_mem_target h.1 h.2.1
    · intro h
      subst z
      exact ⟨w.center_mem_source, w.center_mem_target, hcenter⟩
  · rw [if_neg hcenter]
    constructor
    · intro hz
      have h := (mem_commonEndpointsIn_iff K vertices
        w.source w.target z).mp hz
      exfalso
      apply hcenter
      rw [← w.center_eq_of_mem_source_of_mem_target h.1 h.2.1]
      exact h.2.2
    · intro hz
      simp at hz

omit [Fintype X] [Fintype Y] in
/-- Cardinal form of the preceding adjacent-edge identity. -/
theorem RootWedge.card_commonEndpointsIn_source_target
    {Z : Type*} [DecidableEq Z]
    {K : SimpleGraph Z} [DecidableRel K.Adj]
    (w : RootWedge K) (vertices : Finset Z) :
    (commonEndpointsIn K vertices w.source w.target).card =
      if w.center ∈ vertices then 1 else 0 := by
  rw [w.commonEndpointsIn_source_target vertices]
  split <;> simp_all

omit [Fintype X] [Fintype Y] in
/-- Cardinality of the endpoints of an explicit edge satisfying one vertex
label.  The two endpoints are distinct because they form a simple-graph
edge. -/
theorem card_commonEndpointsIn_same_mk_labelClass
    {Z A : Type*} [Fintype Z] [DecidableEq Z] [DecidableEq A]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (label : Z → A) (a : A) {u v : Z} (huv : K.Adj u v) :
    (commonEndpointsIn K
      (Finset.univ.filter fun z => label z = a)
      (⟨s(u, v), huv⟩ : K.edgeSet)
      (⟨s(u, v), huv⟩ : K.edgeSet)).card =
      (if label u = a then 1 else 0) +
        (if label v = a then 1 else 0) := by
  rw [commonEndpointsIn_same]
  by_cases hu : label u = a
  · by_cases hv : label v = a
    · have hinter :
          s(u, v).toFinset ∩ (Finset.univ.filter fun z => label z = a) =
            s(u, v).toFinset := by
        apply Finset.inter_eq_left.mpr
        intro z hz
        have hz' := Sym2.mem_toFinset.mp hz
        rcases Sym2.mem_iff.mp hz' with rfl | rfl <;> simp [hu, hv]
      rw [hinter, Sym2.card_toFinset_of_not_isDiag]
      · simp [hu, hv]
      · exact K.not_isDiag_of_mem_edgeSet huv
    · have hinter :
          s(u, v).toFinset ∩ (Finset.univ.filter fun z => label z = a) =
            {u} := by
        ext z
        simp only [Finset.mem_inter, Sym2.mem_toFinset, Sym2.mem_iff,
          Finset.mem_filter, Finset.mem_univ, true_and,
          Finset.mem_singleton]
        constructor
        · rintro ⟨rfl | rfl, hz⟩
          · rfl
          · exact (hv hz).elim
        · rintro rfl
          exact ⟨Or.inl rfl, hu⟩
      rw [hinter]
      simp [hu, hv]
  · by_cases hv : label v = a
    · have hinter :
          s(u, v).toFinset ∩ (Finset.univ.filter fun z => label z = a) =
            {v} := by
        ext z
        simp only [Finset.mem_inter, Sym2.mem_toFinset, Sym2.mem_iff,
          Finset.mem_filter, Finset.mem_univ, true_and,
          Finset.mem_singleton]
        constructor
        · rintro ⟨rfl | rfl, hz⟩
          · exact (hu hz).elim
          · rfl
        · rintro rfl
          exact ⟨Or.inr rfl, hv⟩
      rw [hinter]
      simp [hu, hv]
    · have hinter :
          s(u, v).toFinset ∩ (Finset.univ.filter fun z => label z = a) =
            ∅ := by
        apply Finset.eq_empty_of_forall_notMem
        intro z hz
        have hz' := Finset.mem_inter.mp hz
        have hzMem := Sym2.mem_toFinset.mp hz'.1
        have hzLabel := (Finset.mem_filter.mp hz'.2).2
        rcases Sym2.mem_iff.mp hzMem with rfl | rfl
        · exact hu hzLabel
        · exact hv hzLabel
      rw [hinter]
      simp [hu, hv]

/-- On a diagonal line pair, transport of the unordered endpoint star
profiles preserves the number of endpoints in every corresponding profile
class. -/
theorem commonEndpointsIn_profileClass_card_transport_of_endpoint_pair
    (Ctxt : ResidualContext G H)
    (profile : StarProfile G (LinePartitionG G H))
    (edge : G.edgeSet) (edge' : H.edgeSet)
    (hpair : endpointStarProfiles G (LinePartitionG G H) edge =
      transportedEndpointStarProfilesQ G H
        (LinePartitionG G H) (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent) edge') :
    (commonEndpointsIn G
      (starProfileClass G (LinePartitionG G H) profile) edge edge).card =
    (commonEndpointsIn H
      (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
      edge' edge').card := by
  obtain ⟨u, v, hvalue⟩ : ∃ u v : X, edge.1 = s(u, v) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  obtain ⟨x, y, hvalue'⟩ : ∃ x y : Y, edge'.1 = s(x, y) := by
    rw [← Sym2.exists]
    exact ⟨edge'.1, rfl⟩
  have huv : G.Adj u v := by
    rw [← G.mem_edgeSet, ← hvalue]
    exact edge.2
  have hxy : H.Adj x y := by
    rw [← H.mem_edgeSet, ← hvalue']
    exact edge'.2
  have hedge : edge = (⟨s(u, v), huv⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact hvalue
  have hedge' : edge' = (⟨s(x, y), hxy⟩ : H.edgeSet) := by
    apply Subtype.ext
    exact hvalue'
  have hpair' :
      s(starProfile G (LinePartitionG G H) u,
          starProfile G (LinePartitionG G H) v) =
        s(normalizedStarProfileH G H Ctxt.lineEquivalent x,
          normalizedStarProfileH G H Ctxt.lineEquivalent y) := by
    rw [hedge, hedge'] at hpair
    change
      s(starProfile G (LinePartitionG G H) u,
          starProfile G (LinePartitionG G H) v) =
        s(normalizedStarProfileH G H Ctxt.lineEquivalent x,
          normalizedStarProfileH G H Ctxt.lineEquivalent y) at hpair
    exact hpair
  rw [hedge, hedge']
  have hcardG := card_commonEndpointsIn_same_mk_labelClass G
    (starProfile G (LinePartitionG G H)) profile huv
  have hcardH := card_commonEndpointsIn_same_mk_labelClass H
    (normalizedStarProfileH G H Ctxt.lineEquivalent) profile hxy
  change
    (commonEndpointsIn G
      (starProfileClass G (LinePartitionG G H) profile)
      (⟨s(u, v), huv⟩ : G.edgeSet)
      (⟨s(u, v), huv⟩ : G.edgeSet)).card = _ at hcardG
  change
    (commonEndpointsIn H
      (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)
      (⟨s(x, y), hxy⟩ : H.edgeSet)
      (⟨s(x, y), hxy⟩ : H.edgeSet)).card = _ at hcardH
  rw [hcardG, hcardH]
  rcases Sym2.eq_iff.mp hpair' with hp | hp
  · rw [hp.1, hp.2]
  · rw [hp.1, hp.2, Nat.add_comm]

/-- Cross-root equality and adjacency type of a line pair are determined by
its transported stable color. -/
private theorem transported_linePair_types
    (Ctxt : ResidualContext G H)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    (edge = other ↔ edge' = other') ∧
      (G.lineGraph.Adj edge other ↔ H.lineGraph.Adj edge' other') := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  constructor
  · calc
      edge = other ↔
          (PG.representative (PG.color edge other)).1 =
            (PG.representative (PG.color edge other)).2 :=
        (B.equalityCompatibleP.iff_of_color_eq
          (PG.color_representative (PG.color edge other)).symm)
      _ ↔ (QH.representative (e (PG.color edge other))).1 =
          (QH.representative (e (PG.color edge other))).2 :=
        B.equalityRepresentative_iff (PG.color edge other)
      _ ↔ edge' = other' :=
        (B.equalityCompatibleQ.iff_of_color_eq
          ((QH.color_representative (e (PG.color edge other))).trans
            hcolor.symm))
  · calc
      G.lineGraph.Adj edge other ↔
          G.lineGraph.Adj
            (PG.representative (PG.color edge other)).1
            (PG.representative (PG.color edge other)).2 :=
        (B.adjacencyCompatibleP.iff_of_color_eq
          (PG.color_representative (PG.color edge other)).symm)
      _ ↔ H.lineGraph.Adj
          (QH.representative (e (PG.color edge other))).1
          (QH.representative (e (PG.color edge other))).2 :=
        B.adjacencyRepresentative_iff (PG.color edge other)
      _ ↔ H.lineGraph.Adj edge' other' :=
        (B.adjacencyCompatibleQ.iff_of_color_eq
          ((QH.color_representative (e (PG.color edge other))).trans
            hcolor.symm))

/-- Endpoint-star and central-star transport discharge the two local clauses
for an unsigned/unsigned mixed Gram. -/
theorem unsignedMixedGramLocalBridgeData
    (Ctxt : ResidualContext G H)
    (central : CentralStarProfileBridgeData G H Ctxt)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H)) :
    SignedMixedGramLocalBridgeData G H Ctxt Sys profile none none := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let starBridge := Ctxt.recoveredEndpointStarProfiles G H
  refine
    { diagonal := ?_
      adjacent := ?_ }
  · intro edge edge' hcolor
    rw [Sys.profileMixedGramG_unsigned_apply,
      Sys.profileMixedGramH_unsigned_apply]
    norm_cast
    exact (commonEndpointsIn_profileClass_card_transport_of_endpoint_pair
      G H Ctxt profile edge edge' (starBridge.transport hcolor.symm)).symm
  · intro edge other edge' other' hadj hadj' hcolor
    let wG : RootWedge G := ⟨edge, other, hadj⟩
    let wH : RootWedge H := ⟨edge', other', hadj'⟩
    have hcenter := central.transport wG wH hcolor
    rw [Sys.profileMixedGramG_unsigned_apply,
      Sys.profileMixedGramH_unsigned_apply,
      wG.card_commonEndpointsIn_source_target
        (starProfileClass G PG profile),
      wH.card_commonEndpointsIn_source_target
        (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile)]
    have hmem : wG.center ∈ starProfileClass G PG profile ↔
        wH.center ∈ normalizedStarProfileClassH G H
          Ctxt.lineEquivalent profile := by
      rw [mem_starProfileClass_iff,
        mem_normalizedStarProfileClassH_iff, hcenter]
      rfl
    by_cases hGmem : wG.center ∈ starProfileClass G PG profile
    · have hHmem := hmem.mp hGmem
      simp [hGmem, hHmem]
    · have hHmem : wH.center ∉ normalizedStarProfileClassH G H
          Ctxt.lineEquivalent profile := fun h => hGmem (hmem.mpr h)
      simp [hGmem, hHmem]

/-- Hence the complete unsigned/unsigned mixed Gram is constant on stable
relations and transports through the line-algebra bridge. -/
theorem unsignedMixedGramCorrespondingEntries
    (Ctxt : ResidualContext G H)
    (central : CentralStarProfileBridgeData G H Ctxt)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H)) :
    CorrespondingLineMatrixEntries G H Ctxt
      (Sys.profileMixedGramG profile none none)
      (Sys.profileMixedGramH profile none none) :=
  (unsignedMixedGramLocalBridgeData G H Ctxt central Sys profile).toCorrespondingLineMatrixEntries

/-- Stable-line-algebra membership for the unsigned/unsigned mixed Gram. -/
theorem unsignedMixedGram_mem_coherentAlgebra
    (Ctxt : ResidualContext G H)
    (central : CentralStarProfileBridgeData G H Ctxt)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H)) :
    Sys.profileMixedGramG profile none none ∈
      (LinePartitionG G H).coherentAlgebra :=
  (unsignedMixedGramCorrespondingEntries G H Ctxt central Sys profile).leftCoherent.property

/-- The exact basis-map identity for unsigned/unsigned incidence. -/
theorem map_unsignedMixedGram
    (Ctxt : ResidualContext G H)
    (central : CentralStarProfileBridgeData G H Ctxt)
    (Sys : ProfileIncidenceSystem G H Ctxt)
    (profile : StarProfile G (LinePartitionG G H)) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
      (lineColorEquiv G H Ctxt.lineEquivalent)
      (unsignedMixedGramCorrespondingEntries G H Ctxt central Sys profile).leftCoherent =
      (unsignedMixedGramCorrespondingEntries G H Ctxt central Sys profile).rightCoherent :=
  (unsignedMixedGramCorrespondingEntries G H Ctxt central Sys profile).map_leftCoherent

/-- Mixed-Gram transport for choices whose local diagonal and adjacent sign data have
been supplied.  This is the generic signed version used once dart recovery
discharges `SignedMixedGramLocalBridgeData`. -/
theorem profileMixedGram_mem_coherentAlgebra
    {Sys : ProfileIncidenceSystem G H Ctxt}
    {profile : StarProfile G (LinePartitionG G H)}
    {S T : Sys.Choice}
    (D : SignedMixedGramLocalBridgeData G H Ctxt Sys profile S T) :
    Sys.profileMixedGramG profile S T ∈
      (LinePartitionG G H).coherentAlgebra :=
  D.toCorrespondingLineMatrixEntries.leftCoherent.property

/-- Exact transport of a general profile-oriented mixed Gram. -/
theorem map_profileMixedGram
    {Sys : ProfileIncidenceSystem G H Ctxt}
    {profile : StarProfile G (LinePartitionG G H)}
    {S T : Sys.Choice}
    (D : SignedMixedGramLocalBridgeData G H Ctxt Sys profile S T) :
    basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
      (lineColorEquiv G H Ctxt.lineEquivalent)
      D.toCorrespondingLineMatrixEntries.leftCoherent =
      D.toCorrespondingLineMatrixEntries.rightCoherent :=
  D.toCorrespondingLineMatrixEntries.map_leftCoherent

end ILGProof.BackwardTransfer
