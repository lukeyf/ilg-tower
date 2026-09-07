import ILGTower.Algebra.OptionMatrixProduct
import ILGTower.WL.PhysicalFullWidthExtraction

/-!
# Isomorphism extraction directly from shared partial coordinate frames

The frame itself supplies the diagonal domain, the intrinsic common-root
normalizer, and every equality/adjacency cylinder. Only one source tuple
representing an enumeration is required. No further coherent relation,
quotient transport, or target tuple-surjectivity hypothesis is introduced.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.PartialFrameExtraction

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.PartialCoordinateFrame
open ILGTower.Algebra.OptionMatrixProduct
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.TupleBlockInflation

universe u v w z

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (G : FiniteSimpleGraph) :
    DecidableEq G.Vertex := Classical.decEq _
local instance adjDecidable (G : FiniteSimpleGraph) :
    DecidableRel G.graph.Adj := Classical.decRel _

/-- The domain is obtained from the frame's existing tuple equality term. -/
def domainTerm {m : Nat} (terms : FrameTerms m) : CoherentTerm :=
  .hadamard .identity terms.tupleEq

/-- No supplied class sizes are used: the frame computes its own normalizer. -/
def normalizerTerm {m : Nat} (terms : FrameTerms m) : CoherentTerm :=
  .reciprocalWithZero (.hadamard .identity (.mul terms.rootEq terms.rootEq))

/-- One common-root coordinate cylinder. -/
def cylinderTerm {m : Nat} (terms : FrameTerms m) (qM : CoherentTerm)
    (i j : Fin m) : CoherentTerm :=
  .mul (.mul (.mul (.mul (terms.coordinate i) (normalizerTerm terms)) qM)
    (normalizerTerm terms)) (.transpose (terms.coordinate j))

variable {root : FiniteSimpleGraph.{u}} {ambient : FiniteSimpleGraph.{v}}
variable {m : Nat} {terms : FrameTerms m}

/-- The selected partial tuple domain. -/
def TupleSelected (F : Frame root ambient m terms) (p : ambient.Vertex) : Prop :=
  ∃ t, F.tupleLabel p = some t

/-- The actual tuple of a selected physical representative. -/
def tupleClass (F : Frame root ambient m terms)
    (p : {p // TupleSelected F p}) : Fin m → root.Vertex :=
  Classical.choose p.2

theorem tupleClass_spec (F : Frame root ambient m terms)
    (p : {p // TupleSelected F p}) :
    F.tupleLabel p.1 = some (tupleClass F p) := Classical.choose_spec p.2

theorem domainTerm_apply (F : Frame root ambient m terms) (p q : ambient.Vertex) :
    matrixEval ambient.graph.Adj (domainTerm terms) p q =
      if p = q ∧ TupleSelected F p then 1 else 0 := by
  unfold domainTerm
  simp only [matrixEval, Matrix.hadamard_apply]
  rw [F.tupleEq_spec]
  by_cases hpq : p = q
  · subst q
    cases ht : F.tupleLabel p <;>
      simp [predicateMatrix, optionMatrix, TupleSelected, ht]
  · simp [predicateMatrix, hpq]

/-- The normalizer term evaluates to the intrinsic selected-root normalizer. -/
theorem normalizerTerm_matrix [Nonempty root.Vertex]
    (F : Frame root ambient m terms) :
    matrixEval ambient.graph.Adj (normalizerTerm terms) =
      optionNormalizer F.rootLabel := by
  rw [optionNormalizer_eq_intrinsic]
  have hE : matrixEval ambient.graph.Adj terms.rootEq = equalityMatrix F.rootLabel :=
    F.rootEq_spec
  ext p q
  unfold normalizerTerm
  simp only [CoherentTerm.reciprocalWithZero, matrixEval, Matrix.hadamard_apply,
    hE, reciprocalWithZeroValue]
  by_cases hpq : p = q
  · subst q
    simp [predicateMatrix]
  · simp [predicateMatrix, hpq]

/-- The frame's own terms give the correct cylinder at every selected point. -/
theorem cylinderTerm_apply [Nonempty root.Vertex]
    (F : Frame root ambient m terms) (qM : CoherentTerm)
    (M : Matrix root.Vertex root.Vertex ℝ)
    (hM : matrixEval ambient.graph.Adj qM = optionMatrix F.rootLabel F.rootLabel M)
    (i j : Fin m) (p q : {p // TupleSelected F p}) :
    matrixEval ambient.graph.Adj (cylinderTerm terms qM i j) p.1 q.1 =
      M (tupleClass F p i) (tupleClass F q j) := by
  have hCi : matrixEval ambient.graph.Adj (terms.coordinate i) =
      optionMatrix F.tupleLabel F.rootLabel (coordinateIncidence (V := root.Vertex) i) :=
    F.coordinate_spec i
  have hCj : matrixEval ambient.graph.Adj (terms.coordinate j) =
      optionMatrix F.tupleLabel F.rootLabel (coordinateIncidence (V := root.Vertex) j) :=
    F.coordinate_spec j
  change (matrixEval ambient.graph.Adj (terms.coordinate i) *
    matrixEval ambient.graph.Adj (normalizerTerm terms) * matrixEval ambient.graph.Adj qM *
    matrixEval ambient.graph.Adj (normalizerTerm terms) *
    (matrixEval ambient.graph.Adj (terms.coordinate j)).transpose) p.1 q.1 = _
  rw [hCi, hCj, hM, normalizerTerm_matrix F,
    optionMatrix_sandwich F.tupleLabel F.rootLabel F.tupleLabel F.root_surjective]
  simp only [optionMatrix, tupleClass_spec F p, tupleClass_spec F q,
    coordinateIncidence_mul_transpose_apply]

/-- Equality cylinders are constructed rather than assumed. -/
theorem equalityCylinder_apply [Nonempty root.Vertex]
    (F : Frame root ambient m terms)
    (i j : Fin m) (p q : {p // TupleSelected F p}) :
    matrixEval ambient.graph.Adj (cylinderTerm terms terms.rootEq i j) p.1 q.1 =
      if tupleClass F p i = tupleClass F q j then 1 else 0 :=
  cylinderTerm_apply F terms.rootEq _ F.rootEq_spec i j p q

/-- Adjacency cylinders are constructed rather than assumed. -/
theorem adjacencyCylinder_apply [Nonempty root.Vertex]
    (F : Frame root ambient m terms)
    (i j : Fin m) (p q : {p // TupleSelected F p}) :
    matrixEval ambient.graph.Adj (cylinderTerm terms terms.rootAdj i j) p.1 q.1 =
      if root.graph.Adj (tupleClass F p i) (tupleClass F q j) then 1 else 0 :=
  cylinderTerm_apply F terms.rootAdj _ F.rootAdj_spec i j p q

/-- The actual source frame witness supplies the selected extraction witness. -/
theorem represents_selected (F : Frame root ambient m terms) (t : Fin m → root.Vertex)
    (ht : F.Represents t) : ∃ p : {p // TupleSelected F p}, tupleClass F p = t := by
  obtain ⟨p, hp⟩ := ht
  let a : {p // TupleSelected F p} := ⟨p, ⟨t, hp⟩⟩
  refine ⟨a, ?_⟩
  exact Option.some.inj ((tupleClass_spec F a).symm.trans hp)

/-- **Direct endpoint from actual partial frames.** Shared frame terms on
pair-equivalent finite ambient graphs transport one source enumeration to
an isomorphic target graph. The tuple labels may be arbitrarily partial. -/
theorem isomorphic_of_sharedFrames
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    [Nonempty G.Vertex] [Nonempty H.Vertex]
    (X : FiniteSimpleGraph.{w}) (Y : FiniteSimpleGraph.{z})
    (hcard : Fintype.card G.Vertex = Fintype.card H.Vertex)
    (hPair : ExactGraphPairRefinementEquivalent X.graph Y.graph)
    (terms : FrameTerms (Fintype.card G.Vertex))
    (FG : Frame G X (Fintype.card G.Vertex) terms)
    (FH : Frame H Y (Fintype.card G.Vertex) terms)
    (enumeration : Fin (Fintype.card G.Vertex) ≃ G.Vertex)
    (hRepresentative : FG.Represents enumeration) :
    Nonempty (G.graph ≃g H.graph) := by
  exact PhysicalFullWidthExtraction.isomorphic_of_selectedPhysicalCylinderTerms
    G.graph H.graph hcard X.graph Y.graph hPair
    (TupleSelected FG) (TupleSelected FH) (tupleClass FG) (tupleClass FH)
    enumeration (represents_selected FG enumeration hRepresentative)
    (domainTerm terms) (cylinderTerm terms terms.rootEq) (cylinderTerm terms terms.rootAdj)
    (domainTerm_apply FG) (domainTerm_apply FH)
    (equalityCylinder_apply FG) (equalityCylinder_apply FH)
    (adjacencyCylinder_apply FG) (adjacencyCylinder_apply FH)

end ILGTower.PartialFrameExtraction
