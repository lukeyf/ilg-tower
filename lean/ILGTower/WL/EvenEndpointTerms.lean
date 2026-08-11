import ILGTower.Algebra.CenterArmTransfer

/-!
# Recursive coherent terms for even-distance endpoint rows

The all-distance endpoint construction has two boundary states.  At virtual
depth zero their stencils are `u₀ = 2` and `v₀ = 1`.  One two-line step
uses the normalized arm transfer

`L(t) = (2I + P D) · ι(t)`,

where `P` is the coherent two-arm relation, `D` is the reciprocal centre-
fibre normalizer, and `ι` is the quotient-normalized term compiler.  The
states then satisfy

`u' = L(v) - ι(u)` and `v' = u' - ι(v)`.

This file realizes that recurrence entirely inside the finite coherent-term
language.  It therefore gives, for every fixed depth, one ordinary unmarked
term transported by every basis-algebra bridge.  The separate graph-history
modules establish which rows are shortest-path carriers; this module does
not assume or assert that semantic identification.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.EvenEndpointTerms

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CenterArmTransfer
open ILGTower.Algebra.CenterTermInflation
open ILGTower.Algebra.CoherentTerm
open ILGTower.CenterArmRelation

/-! ## Syntactic two-state recurrence -/

/-- The endpoint and alternating-boundary terms at one even depth. -/
structure State where
  endpoint : CoherentTerm
  alternating : CoherentTerm

/-- Virtual depth-zero state: `u₀ = 2I`, `v₀ = I`.  Applying one
two-line transition cancels the two centre copies and recovers the ordinary
two-arm base relation. -/
def initialState : State where
  endpoint := .scalar 2 .identity
  alternating := .identity

/-- Normalized two-line arm transfer on a coherent term. -/
def armTransferTerm (t : CoherentTerm) : CoherentTerm :=
  centerArmTransferTerm t

universe w

variable {X₀ : Type w} [Fintype X₀] [DecidableEq X₀]
variable (G₀ : SimpleGraph X₀) [DecidableRel G₀.Adj]

local instance evenEndpointRootEdgeFintype : Fintype G₀.edgeSet :=
  G₀.fintypeEdgeSet

local instance evenEndpointRootLineAdjDecidable :
    DecidableRel G₀.lineGraph.Adj :=
  Classical.decRel _

local instance evenEndpointLineEdgeFintype : Fintype G₀.lineGraph.edgeSet :=
  G₀.lineGraph.fintypeEdgeSet

local instance evenEndpointLineTwoAdjDecidable :
    DecidableRel G₀.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-- The recurrence's syntactic arm transfer has the checked exact irregular
matrix semantics on every high-degree root. -/
theorem armTransferTerm_matrix
    (hdegree : ∀ u : X₀, 5 ≤ G₀.degree u)
    (t : CoherentTerm) :
    CoherentTerm.matrixEval G₀.lineGraph.lineGraph.Adj
        (armTransferTerm t) =
      centerArmTransferMatrix G₀
        (CoherentTerm.matrixEval G₀.Adj t) :=
  centerArmTransferTerm_matrix G₀ hdegree t

/-- One transition of the endpoint/alternating two-state machine. -/
def step (s : State) : State :=
  let liftedEndpoint := centerInflateTerm s.endpoint
  let liftedAlternating := centerInflateTerm s.alternating
  let nextEndpoint := .sub (armTransferTerm s.alternating) liftedEndpoint
  { endpoint := nextEndpoint
    alternating := .sub nextEndpoint liftedAlternating }

/-- The coherent endpoint state after `m` two-line transitions, corresponding
to graph distance `2m`. -/
def state : Nat → State
  | 0 => initialState
  | m + 1 => step (state m)

@[simp]
theorem state_zero : state 0 = initialState := rfl

@[simp]
theorem state_succ (m : Nat) : state (m + 1) = step (state m) := rfl

@[simp]
theorem endpoint_zero : (state 0).endpoint = .scalar 2 .identity := rfl

@[simp]
theorem alternating_zero : (state 0).alternating = .identity := rfl

/-- Endpoint-term recurrence in literal coherent syntax. -/
theorem endpoint_succ (m : Nat) :
    (state (m + 1)).endpoint =
      .sub (armTransferTerm (state m).alternating)
        (centerInflateTerm (state m).endpoint) :=
  rfl

/-- Alternating-term recurrence in literal coherent syntax. -/
theorem alternating_succ (m : Nat) :
    (state (m + 1)).alternating =
      .sub (state (m + 1)).endpoint
        (centerInflateTerm (state m).alternating) :=
  rfl

/-! ## Base cancellation at the first actual two-line level -/

/-- A normalizer bracket makes the inflated identity act as the identity on
all block-constant matrices.  This semantic hypothesis is exactly what is
needed for the virtual base to simplify to the two-arm relation. -/
theorem endpoint_one_matrix_of_normalized_identity
    {X : Type*} [Fintype X] [DecidableEq X]
    (adj : X → X → Prop)
    (hNormalized :
      CoherentTerm.matrixEval adj centerArmTerm *
          CoherentTerm.matrixEval adj centerNormalizerTerm *
          CoherentTerm.matrixEval adj
            (centerInflateTerm (.identity)) =
        CoherentTerm.matrixEval adj centerArmTerm)
    (hInflatedTwoIdentity :
      CoherentTerm.matrixEval adj
          (centerInflateTerm (.scalar 2 .identity)) =
        2 • CoherentTerm.matrixEval adj
          (centerInflateTerm (.identity))) :
    CoherentTerm.matrixEval adj (state 1).endpoint =
      CoherentTerm.matrixEval adj centerArmTerm := by
  have hIdentity :
      predicateMatrix (fun x y : X ↦ x = y) =
        (1 : Matrix X X ℝ) :=
    CoherentTerm.matrixEval_identity_eq_one (adjX := adj)
  simp only [state, step, initialState, armTransferTerm,
    centerArmTransferTerm,
    CoherentTerm.matrixEval]
  rw [Matrix.add_mul, Matrix.smul_mul, hIdentity, one_mul]
  rw [hNormalized, hInflatedTwoIdentity]
  simp only [two_smul]
  abel

/-! ## Uniform basis-algebra transport -/

universe u v

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition V C} {Q : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Every endpoint term at every fixed even depth is transported by the
same basis-algebra bridge. -/
theorem BasisAlgebraBridge.map_evenEndpointTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) (m : Nat) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (state m).endpoint) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (state m).endpoint :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (state m).endpoint

/-- Every alternating-boundary term at every fixed even depth is transported
by the same basis-algebra bridge. -/
theorem BasisAlgebraBridge.map_evenAlternatingTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) (m : Nat) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (state m).alternating) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (state m).alternating :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (state m).alternating

end ILGTower.EvenEndpointTerms
