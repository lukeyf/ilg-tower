import ILGTower.Algebra.BlockQuotient
import ILGTower.Graph.CenterQuotientMediator

/-!
# Block inflation along the second-line centre map

For a finite simple graph `G`, the vertices of `L²(G)` carry the canonical
centre map

`center : V(L²(G)) → V(G)`.

This file specializes the finite block-inflation algebra to that map.  Under
minimum root degree two, every root vertex is the centre of a two-edge wedge,
so the centre map is surjective.  The centre-equivalence matrix is precisely
the inflated identity, while the graph-theoretically checked root-adjacency
mediator is the inflated root adjacency matrix.  The intrinsic block
normalizer has reciprocal `choose(degree(u), 2)` on the fibre over `u`, and
therefore gives the exact normalized multiplication law for centre-block
matrices.

Everything here is at the level of finite graphs and real matrices.  No
coherent-algebra or Weisfeiler--Leman definability assertion is made.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.CenterBlockInflation

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.CenterQuotientMediator
open ILGTower.KneserCenterRelation
open ILGTower.LineTwoCenter

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance rootLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-! ## Surjectivity and exact fibre cardinality -/

/-- Minimum degree two is exactly enough to realize every root vertex as the
centre of a second-line vertex: choose two distinct incident root edges and
form their wedge. -/
theorem center_surjective_of_minDegree_two
    (hdegree : ∀ x : X, 2 ≤ G.degree x) :
    Function.Surjective (center G) := by
  intro x
  have hcard : 1 < Fintype.card (IncidentEdge G x) := by
    rw [card_incidentEdge G x]
    have hx := hdegree x
    omega
  obtain ⟨e, f, hef⟩ := Fintype.one_lt_card_iff.mp hcard
  have hval : e.1 ≠ f.1 := by
    intro h
    exact hef (Subtype.ext h)
  have hadj : G.lineGraph.Adj e.1 f.1 :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hval, ⟨x, e.2, f.2⟩⟩
  refine ⟨lineTwoVertexOfAdjacentEdges G hadj, ?_⟩
  exact center_lineTwoVertexOfAdjacentEdges G hadj e.2 f.2

/-- The degree-five centre-recovery regime in particular makes the centre
map surjective. -/
theorem center_surjective_of_minDegree_five
    (hdegree : ∀ x : X, 5 ≤ G.degree x) :
    Function.Surjective (center G) :=
  center_surjective_of_minDegree_two G
    (fun x ↦ le_trans (by omega) (hdegree x))

/-- The abstract block fibre of `center` is the concrete centre fibre. -/
noncomputable def centerBlockFiberEquivCenterFiber (x : X) :
    ILGTower.Algebra.BlockQuotient.Fiber (center G) x ≃
      centerFiber G x where
  toFun y := ⟨y.1, y.2⟩
  invFun y := ⟨y.1, y.2⟩
  left_inv _ := Subtype.ext rfl
  right_inv _ := Subtype.ext rfl

/-- A centre block is canonically the set of two-subsets of root edges
incident to its root label. -/
noncomputable def centerBlockFiberEquivKneserPair (x : X) :
    ILGTower.Algebra.BlockQuotient.Fiber (center G) x ≃
      KneserPairs.Pair (IncidentEdge G x) :=
  (centerBlockFiberEquivCenterFiber G x).trans
    (Equiv.ofBijective (centerFiberKneserPair G x)
      ⟨centerFiberKneserPair_injective G x,
        centerFiberKneserPair_surjective G x⟩)

/-- The centre block over `x` has exactly `choose(degree(x), 2)` vertices. -/
theorem centerFiberSize_eq_choose (x : X) :
    ILGTower.Algebra.BlockQuotient.fiberSize (center G) x =
      (G.degree x).choose 2 := by
  calc
    ILGTower.Algebra.BlockQuotient.fiberSize (center G) x =
        Fintype.card (KneserPairs.Pair (IncidentEdge G x)) :=
      Fintype.card_congr (centerBlockFiberEquivKneserPair G x)
    _ = (Fintype.card (IncidentEdge G x)).choose 2 :=
      card_kneserPairs (IncidentEdge G x)
    _ = (G.degree x).choose 2 := by
      rw [card_incidentEdge G x]

/-! ## Concrete centre-block matrices -/

/-- Inflate a matrix on root vertices to a matrix constant on pairs of
centre fibres in `L²(G)`. -/
def centerInflate (M : Matrix X X ℝ) :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  ILGTower.Algebra.BlockQuotient.inflate (center G) M

/-- The intrinsic centre-block normalizer. -/
noncomputable def centerNormalizer :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  ILGTower.Algebra.BlockQuotient.normalizer (center G)

@[simp]
theorem centerInflate_apply (M : Matrix X X ℝ)
    (y z : LineTwoVertex G) :
    centerInflate G M y z = M (center G y) (center G z) :=
  rfl

/-- The centre-equivalence matrix is exactly the inflated root identity. -/
theorem sameCenterMatrix_eq_centerInflate_one :
    sameCenterMatrix G = centerInflate G (1 : Matrix X X ℝ) := by
  ext y z
  classical
  simp [sameCenterMatrix, centerInflate, predicateMatrix, Matrix.one_apply]

/-- Under minimum degree two, the checked lifted root-adjacency relation is
the inflation of the root adjacency matrix. -/
theorem rootAdjacencyLiftMatrix_eq_centerInflate
    (hdegree : ∀ x : X, 2 ≤ G.degree x) :
    predicateMatrix (RootAdjacencyLift G) =
      centerInflate G (predicateMatrix G.Adj) := by
  ext y z
  classical
  simp only [predicateMatrix, centerInflate_apply]
  rw [rootAdjacencyLift_iff_root_adj G hdegree y z]

/-- Equivalently, the masked positive support of `E * A * E` verified in
`CenterQuotientMediator` is the inflation of root adjacency. -/
theorem centerBlockSpreadSupportMatrix_eq_centerInflate
    (hdegree : ∀ x : X, 2 ≤ G.degree x) :
    predicateMatrix (CenterBlockSpreadSupport G) =
      centerInflate G (predicateMatrix G.Adj) := by
  ext y z
  classical
  simp only [predicateMatrix, centerInflate_apply]
  rw [centerBlockSpreadSupport_iff_root_adj G hdegree y z]

/-- The normalizer is diagonal, with reciprocal centre-fibre cardinality on
its diagonal.  The fibre size is written intrinsically as
`choose(degree(center(y)), 2)`. -/
@[simp]
theorem centerNormalizer_apply (y z : LineTwoVertex G) :
    centerNormalizer G y z =
      if y = z then
        (((G.degree (center G y)).choose 2 : ℕ) : ℝ)⁻¹
      else 0 := by
  rw [centerNormalizer,
    ILGTower.Algebra.BlockQuotient.normalizer_apply,
    centerFiberSize_eq_choose G (center G y)]

/-! ## Normalized centre-block multiplication -/

/-- Exact multiplication after centre-block inflation.  The middle
normalizer cancels the number of second-line vertices in each centre fibre. -/
theorem centerInflate_mul_normalized
    (hdegree : ∀ x : X, 2 ≤ G.degree x)
    (M N : Matrix X X ℝ) :
    centerInflate G (M * N) =
      centerInflate G M * centerNormalizer G * centerInflate G N := by
  simpa only [centerInflate, centerNormalizer] using
    ILGTower.Algebra.BlockQuotient.inflate_mul_normalized (center G)
      (center_surjective_of_minDegree_two G hdegree) M N

/-- The inflated identity is a left identity for normalized multiplication
on centre-block matrices. -/
theorem centerInflate_one_mul_normalized
    (hdegree : ∀ x : X, 2 ≤ G.degree x)
    (M : Matrix X X ℝ) :
    centerInflate G (1 : Matrix X X ℝ) * centerNormalizer G *
        centerInflate G M = centerInflate G M := by
  simpa only [centerInflate, centerNormalizer] using
    ILGTower.Algebra.BlockQuotient.inflate_one_mul_normalized (center G)
      (center_surjective_of_minDegree_two G hdegree) M

/-- The inflated identity is a right identity for normalized multiplication
on centre-block matrices. -/
theorem centerInflate_mul_one_normalized
    (hdegree : ∀ x : X, 2 ≤ G.degree x)
    (M : Matrix X X ℝ) :
    centerInflate G M * centerNormalizer G *
        centerInflate G (1 : Matrix X X ℝ) = centerInflate G M := by
  simpa only [centerInflate, centerNormalizer] using
    ILGTower.Algebra.BlockQuotient.inflate_mul_one_normalized (center G)
      (center_surjective_of_minDegree_two G hdegree) M

/-- Under minimum degree two, centre-block inflation loses no root-matrix
information. -/
theorem centerInflate_injective
    (hdegree : ∀ x : X, 2 ≤ G.degree x) :
    Function.Injective (centerInflate G) := by
  intro M N hMN
  apply ILGTower.Algebra.BlockQuotient.inflate_injective (center G)
    (center_surjective_of_minDegree_two G hdegree)
  exact hMN

end ILGTower.Algebra.CenterBlockInflation
