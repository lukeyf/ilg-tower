import ILGTower.Graph.IteratedLineGraph
import ILGTower.Algebra.CenterBlockInflation

/-!
# Nested centre blocks at even line-graph depths

For a packaged finite simple graph `G`, the even levels are

`G, L²(G), L⁴(G), ...`.

Every successor even level has the canonical two-step centre map to the
previous one.  Composing these maps gives a canonical projection from
`L^(2m)(G)` back to the root carrier.  This file packages that dependent
family, proves surjectivity under explicit per-level minimum-degree
hypotheses, and identifies the resulting nested same-root parabolics as
iterated block inflations.

The API is graph- and matrix-theoretic.  It is designed to be the dependent
carrier layer beneath repeated uses of `CenterBlockInflation`; no coherent
definability or endpoint-row assertion is made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.NestedCenterBlocks

open ILGTower.Algebra
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CenterBlockInflation
open ILGTower.LineTwoCenter
open ILGProof.PairRefinement.StablePairPartition

universe u

/- The packaged graph stores finiteness but intentionally does not store
decision procedures.  This module is noncomputable, so install one coherent
classical choice for every dependent packaged carrier. -/
local instance packagedVertexDecidableEq (K : FiniteSimpleGraph.{u}) :
    DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable (K : FiniteSimpleGraph.{u}) :
    DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## The dependent family of even levels -/

/-- The recursively typed even line-graph levels.  The recursive spelling
makes the carrier equality at a two-step transition definitional. -/
noncomputable def evenLevel (G : FiniteSimpleGraph.{u}) :
    Nat → FiniteSimpleGraph.{u}
  | 0 => G
  | m + 1 => (evenLevel G m).lineGraph.lineGraph

@[simp]
theorem evenLevel_zero (G : FiniteSimpleGraph.{u}) :
    evenLevel G 0 = G := rfl

@[simp]
theorem evenLevel_succ (G : FiniteSimpleGraph.{u}) (m : Nat) :
    evenLevel G (m + 1) = (evenLevel G m).lineGraph.lineGraph := rfl

/-- The recursively typed level is the packaged `2m`-fold line graph. -/
theorem evenLevel_eq_iteratedLineGraph
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    evenLevel G m = G.iteratedLineGraph (2 * m) := by
  induction m with
  | zero => rfl
  | succ m ih =>
      rw [evenLevel_succ, ih, Nat.mul_succ]
      rw [FiniteSimpleGraph.iteratedLineGraph_add]
      rfl

/-- Vertex carrier of the `m`th even level. -/
abbrev EvenVertex (G : FiniteSimpleGraph.{u}) (m : Nat) :=
  (evenLevel G m).Vertex

/-- Graph at the `m`th even level. -/
abbrev evenGraph (G : FiniteSimpleGraph.{u}) (m : Nat) :=
  (evenLevel G m).graph

/-! ## Two-step centre maps and their composites -/

/-- The canonical centre map from `L²(K)` to `K`, for a packaged graph
`K`. -/
noncomputable def twoStepCenter (K : FiniteSimpleGraph.{u}) :
    (K.lineGraph.lineGraph).Vertex → K.Vertex :=
  center K.graph

/-- The centre map from even level `m+1` to even level `m`. -/
noncomputable def evenCenterStep
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    EvenVertex G (m + 1) → EvenVertex G m :=
  twoStepCenter (evenLevel G m)

/-- Recursive composite of the two-step centre maps from even level `m`
back to the root carrier. -/
noncomputable def rootCenter
    (G : FiniteSimpleGraph.{u}) :
    (m : Nat) → EvenVertex G m → G.Vertex
  | 0 => id
  | m + 1 => fun x ↦ rootCenter G m (evenCenterStep G m x)

@[simp]
theorem rootCenter_zero (G : FiniteSimpleGraph.{u}) (x : EvenVertex G 0) :
    rootCenter G 0 x = x := rfl

@[simp]
theorem rootCenter_succ
    (G : FiniteSimpleGraph.{u}) (m : Nat) (x : EvenVertex G (m + 1)) :
    rootCenter G (m + 1) x =
      rootCenter G m (evenCenterStep G m x) := rfl

/-- The root projection factors through every last two-step centre map. -/
theorem rootCenter_factor_step
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    rootCenter G (m + 1) = rootCenter G m ∘ evenCenterStep G m :=
  rfl

/-! ## Explicit degree hypotheses and surjectivity -/

/-- Minimum degree at least `d` in one packaged graph. -/
def MinDegreeAtLeast (K : FiniteSimpleGraph.{u}) (d : Nat) : Prop :=
  ∀ x : K.Vertex, d ≤ K.graph.degree x

/-- Minimum degree at least `d` at one even level. -/
def EvenMinDegreeAtLeast
    (G : FiniteSimpleGraph.{u}) (m d : Nat) : Prop :=
  MinDegreeAtLeast (evenLevel G m) d

/-- Per-level degree hypothesis for every centre step below level `n`. -/
def EvenMinDegreeAtLeastBelow
    (G : FiniteSimpleGraph.{u}) (n d : Nat) : Prop :=
  ∀ m, m < n → EvenMinDegreeAtLeast G m d

/-- A single two-step centre map is surjective at minimum degree two. -/
theorem twoStepCenter_surjective_of_minDegree_two
    (K : FiniteSimpleGraph.{u})
    (hdegree : MinDegreeAtLeast K 2) :
    Function.Surjective (twoStepCenter K) := by
  exact center_surjective_of_minDegree_two K.graph (by
    intro x
    exact hdegree x)

/-- One even-level centre step is surjective under its local degree
hypothesis. -/
theorem evenCenterStep_surjective_of_minDegree_two
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 2) :
    Function.Surjective (evenCenterStep G m) :=
  twoStepCenter_surjective_of_minDegree_two (evenLevel G m) hdegree

/-- The composite projection from even level `n` to the root is surjective
when every intervening even level has minimum degree at least two. -/
theorem rootCenter_surjective_of_minDegree_two
    (G : FiniteSimpleGraph.{u}) (n : Nat)
    (hdegree : EvenMinDegreeAtLeastBelow G n 2) :
    Function.Surjective (rootCenter G n) := by
  induction n with
  | zero => exact Function.surjective_id
  | succ n ih =>
      have hbelow : EvenMinDegreeAtLeastBelow G n 2 := by
        intro m hm
        exact hdegree m (Nat.lt_succ_of_lt hm)
      have hstep : EvenMinDegreeAtLeast G n 2 :=
        hdegree n (Nat.lt_succ_self n)
      exact (ih hbelow).comp
        (evenCenterStep_surjective_of_minDegree_two G n hstep)

/-- Degree five at all intervening even levels implies the degree-two
surjectivity hypotheses used by block inflation. -/
theorem rootCenter_surjective_of_minDegree_five
    (G : FiniteSimpleGraph.{u}) (n : Nat)
    (hdegree : EvenMinDegreeAtLeastBelow G n 5) :
    Function.Surjective (rootCenter G n) := by
  apply rootCenter_surjective_of_minDegree_two G n
  intro m hm x
  exact le_trans (by omega) (hdegree m hm x)

/-! ## One-step and root block inflation -/

/-- Inflate a matrix from even level `m` to level `m+1` along the canonical
two-step centre map. -/
noncomputable def stepInflate
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) :
    Matrix (EvenVertex G (m + 1)) (EvenVertex G (m + 1)) ℝ :=
  inflate (evenCenterStep G m) M

/-- The normalizer for one even-level centre step. -/
noncomputable def stepNormalizer
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G (m + 1)) (EvenVertex G (m + 1)) ℝ :=
  normalizer (evenCenterStep G m)

/-- Direct inflation of a root matrix to even level `m` along the composite
root-centre projection. -/
noncomputable def rootInflate
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  inflate (rootCenter G m) M

/-- The intrinsic normalizer for the composite root projection. -/
noncomputable def rootNormalizer
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  normalizer (rootCenter G m)

@[simp]
theorem stepInflate_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix (EvenVertex G m) (EvenVertex G m) ℝ)
    (x y : EvenVertex G (m + 1)) :
    stepInflate G m M x y =
      M (evenCenterStep G m x) (evenCenterStep G m y) := rfl

@[simp]
theorem rootInflate_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ) (x y : EvenVertex G m) :
    rootInflate G m M x y = M (rootCenter G m x) (rootCenter G m y) :=
  rfl

/-- Iterating one-step inflation agrees definitionally with direct inflation
along the composite root-centre map. -/
theorem rootInflate_succ
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    rootInflate G (m + 1) M =
      stepInflate G m (rootInflate G m M) :=
  rfl

/-- The packaged one-step inflation is the concrete `centerInflate` for the
graph at even level `m`. -/
theorem stepInflate_eq_centerInflate
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) :
    stepInflate G m M = centerInflate (evenGraph G m) M :=
  rfl

/-! ## Nested same-root parabolics -/

/-- Two vertices at the same even level belong to the same nested root block
when their recursive centre composites agree in the root graph. -/
def SameRoot
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (x y : EvenVertex G m) : Prop :=
  rootCenter G m x = rootCenter G m y

/-- The `0`--`1` parabolic of nested same-root blocks. -/
def sameRootParabolic
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  predicateMatrix (SameRoot G m)

/-- Same-root equivalence at a successor level is the pullback of same-root
equivalence at the preceding even level. -/
theorem sameRoot_succ_iff
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (x y : EvenVertex G (m + 1)) :
    SameRoot G (m + 1) x y ↔
      SameRoot G m (evenCenterStep G m x) (evenCenterStep G m y) :=
  Iff.rfl

/-- The same-root parabolic is exactly the inflated root identity. -/
theorem sameRootParabolic_eq_rootInflate_one
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    sameRootParabolic G m = rootInflate G m (1 : Matrix G.Vertex G.Vertex ℝ) := by
  classical
  ext x y
  simp [sameRootParabolic, SameRoot, rootInflate,
    predicateMatrix, Matrix.one_apply]

/-- Nested parabolics are obtained by one more centre-block inflation. -/
theorem sameRootParabolic_succ
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    sameRootParabolic G (m + 1) =
      stepInflate G m (sameRootParabolic G m) := by
  rw [sameRootParabolic_eq_rootInflate_one,
    sameRootParabolic_eq_rootInflate_one, rootInflate_succ]

/-! ## Normalized multiplication and injectivity at every depth -/

/-- One centre step preserves multiplication after inserting its intrinsic
block normalizer. -/
theorem stepInflate_mul_normalized
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 2)
    (M N : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) :
    stepInflate G m (M * N) =
      stepInflate G m M * stepNormalizer G m * stepInflate G m N := by
  classical
  simpa only [stepInflate, stepNormalizer] using
    inflate_mul_normalized (evenCenterStep G m)
      (evenCenterStep_surjective_of_minDegree_two G m hdegree) M N

/-- One-step centre inflation is injective in the surjective regime. -/
theorem stepInflate_injective
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 2) :
    Function.Injective (stepInflate G m) := by
  classical
  exact inflate_injective (evenCenterStep G m)
    (evenCenterStep_surjective_of_minDegree_two G m hdegree)

/-- Direct root inflation preserves multiplication with its composite-fibre
normalizer. -/
theorem rootInflate_mul_normalized
    (G : FiniteSimpleGraph.{u}) (n : Nat)
    (hdegree : EvenMinDegreeAtLeastBelow G n 2)
    (M N : Matrix G.Vertex G.Vertex ℝ) :
    rootInflate G n (M * N) =
      rootInflate G n M * rootNormalizer G n * rootInflate G n N := by
  classical
  simpa only [rootInflate, rootNormalizer] using
    inflate_mul_normalized (rootCenter G n)
      (rootCenter_surjective_of_minDegree_two G n hdegree) M N

/-- Direct root inflation loses no root-matrix information. -/
theorem rootInflate_injective
    (G : FiniteSimpleGraph.{u}) (n : Nat)
    (hdegree : EvenMinDegreeAtLeastBelow G n 2) :
    Function.Injective (rootInflate G n) := by
  classical
  exact inflate_injective (rootCenter G n)
    (rootCenter_surjective_of_minDegree_two G n hdegree)

/-! ## A bundled finite prefix for downstream dependent iteration -/

/-- Data certifying a finite high-degree even-level prefix.  Downstream
modules can use its methods without repeatedly threading dependent carrier
casts or surjectivity proofs. -/
structure Prefix (G : FiniteSimpleGraph.{u}) (depth degree : Nat) : Prop where
  minDegree : EvenMinDegreeAtLeastBelow G depth degree

namespace Prefix

/-- Extract a local degree bound from a certified prefix. -/
theorem levelDegree
    {G : FiniteSimpleGraph.{u}} {depth degree : Nat}
    (P : Prefix G depth degree) {m : Nat} (hm : m < depth) :
    EvenMinDegreeAtLeast G m degree :=
  P.minDegree m hm

/-- A degree-two prefix supplies the composite root surjection. -/
theorem rootSurjective
    {G : FiniteSimpleGraph.{u}} {depth : Nat}
    (P : Prefix G depth 2) :
    Function.Surjective (rootCenter G depth) :=
  rootCenter_surjective_of_minDegree_two G depth P.minDegree

/-- A degree-five prefix supplies the same root surjection. -/
theorem rootSurjectiveOfFive
    {G : FiniteSimpleGraph.{u}} {depth : Nat}
    (P : Prefix G depth 5) :
    Function.Surjective (rootCenter G depth) :=
  rootCenter_surjective_of_minDegree_five G depth P.minDegree

end Prefix

end ILGTower.NestedCenterBlocks
