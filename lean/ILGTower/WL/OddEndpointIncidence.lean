import ILGTower.WL.OddEndpointParabolic

/-!
# Saturated odd endpoint/root incidence

The checked odd endpoint row is rectangular: rows are genuine depth-`2m+1`
histories and columns are recursive even histories lying above root vertices.
On an odd-saturated row it is exactly the two root-endpoint indicators.  This
module masks nonsaturated rows semantically and proves the row and column
constancy needed for honest quotient descent.

Unlike the completed odd parabolic, this rectangular matrix is not asserted
to be a square coherent term.  The degree-five prefix remains explicit, and
no rectangular transport or orientation is claimed.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.OddEndpointIncidence

open scoped BigOperators Sym2

open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.EvenEndpointGeodesicSemantics
open ILGTower.EvenEndpointGram
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointGram
open ILGTower.OddEndpointParabolic
open ILGTower.OddShortestPathSelector

universe u

local instance oddIncidenceVertexDecidableEq
    (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _

local instance oddIncidenceAdjDecidable
    (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

local instance oddIncidencePropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- The odd endpoint row with every nonsaturated row deleted.  Its column
carrier is the recursive even carrier on which `rootCenter` is defined. -/
noncomputable def oddEndpointIncidenceMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (OddVertex G m) (EvenVertex G m) ℝ :=
  fun h z ↦
    if IsOddSaturated G m h then oddEndpointRowMatrix G m h z else 0

@[simp]
theorem oddEndpointIncidenceMatrix_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : OddVertex G m) (z : EvenVertex G m) :
    oddEndpointIncidenceMatrix G m h z =
      if IsOddSaturated G m h then oddEndpointRowMatrix G m h z else 0 :=
  rfl

/-- On a saturated odd history the incidence row is exactly its two root
endpoints. -/
theorem oddEndpointIncidenceMatrix_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (z : EvenVertex G m) :
    oddEndpointIncidenceMatrix G m h z =
      endpointIndicator x y (rootCenter G m z) := by
  have hSat : IsOddSaturated G m h :=
    (hasOddGeodesicDiameterPair_iff_isOddSaturated G m h).1
      ⟨x, hx, y, hy, hDist⟩
  rw [oddEndpointIncidenceMatrix_apply, if_pos hSat]
  exact oddEndpointRowMatrix_apply_of_geodesic
    G m P h hx hy hDist z

/-- Every nonsaturated odd row is zero. -/
theorem oddEndpointIncidenceMatrix_apply_of_not_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : OddVertex G m) (hNotSat : ¬ IsOddSaturated G m h)
    (z : EvenVertex G m) :
    oddEndpointIncidenceMatrix G m h z = 0 := by
  rw [oddEndpointIncidenceMatrix_apply, if_neg hNotSat]

/-- Equality of unordered endpoint pairs preserves the corresponding two
indicator rows. -/
private theorem endpointIndicator_eq_of_sym2_eq
    {X : Type*} [DecidableEq X] {x y x' y' v : X}
    (hPair : s(x, y) = s(x', y')) :
    endpointIndicator x y v = endpointIndicator x' y' v := by
  rw [Sym2.eq_iff] at hPair
  rcases hPair with hPair | hPair
  · rcases hPair with ⟨rfl, rfl⟩
    rfl
  · rcases hPair with ⟨rfl, rfl⟩
    simp only [endpointIndicator, add_comm]

/-- Histories in one saturated odd endpoint class have equal incidence
rows, without choosing an ordering of their endpoints. -/
theorem oddEndpointIncidenceMatrix_row_eq_of_sameOddSaturatedEndpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    {h k : OddVertex G m}
    (hSame : SameOddSaturatedEndpoints G m h k)
    (z : EvenVertex G m) :
    oddEndpointIncidenceMatrix G m h z =
      oddEndpointIncidenceMatrix G m k z := by
  obtain ⟨pair,
      ⟨x, y, hx, hy, hDist, hPair⟩,
      ⟨x', y', hx', hy', hDist', hPair'⟩⟩ := hSame
  rw [oddEndpointIncidenceMatrix_apply_of_geodesic
      G m P h hx hy hDist z,
    oddEndpointIncidenceMatrix_apply_of_geodesic
      G m P k hx' hy' hDist' z]
  exact endpointIndicator_eq_of_sym2_eq (hPair.symm.trans hPair')

/-- The masked odd incidence is constant on every completed endpoint class;
nonsaturated classes are singletons. -/
theorem oddEndpointIncidenceMatrix_row_const
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    {h k : OddVertex G m}
    (hSame : CompletedOddSameEndpoints G m h k)
    (z : EvenVertex G m) :
    oddEndpointIncidenceMatrix G m h z =
      oddEndpointIncidenceMatrix G m k z := by
  rcases hSame with hEndpoints | ⟨rfl, _hNotSat⟩
  · exact oddEndpointIncidenceMatrix_row_eq_of_sameOddSaturatedEndpoints
      G m P hEndpoints z
  · rfl

/-- The masked odd incidence is constant on the same-root classes of its
even-history column carrier. -/
theorem oddEndpointIncidenceMatrix_column_const
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) {z w : EvenVertex G m}
    (hSameRoot : rootCenter G m z = rootCenter G m w) :
    oddEndpointIncidenceMatrix G m h z =
      oddEndpointIncidenceMatrix G m h w := by
  by_cases hSat : IsOddSaturated G m h
  · obtain ⟨pair, x, y, hx, hy, hDist, _hPair⟩ :=
      (exists_isOddEndpointPair_iff_isOddSaturated G m h).2 hSat
    rw [oddEndpointIncidenceMatrix_apply_of_geodesic
        G m P h hx hy hDist z,
      oddEndpointIncidenceMatrix_apply_of_geodesic
        G m P h hx hy hDist w,
      hSameRoot]
  · rw [oddEndpointIncidenceMatrix_apply_of_not_isOddSaturated
        G m h hSat z,
      oddEndpointIncidenceMatrix_apply_of_not_isOddSaturated
        G m h hSat w]

/-- Reciprocal same-root normalization counts exactly two root endpoints on
a saturated odd row. -/
theorem oddEndpointIncidenceMatrix_normalized_rowSum_of_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) (hSat : IsOddSaturated G m h) :
    (∑ z : EvenVertex G m,
        (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
          oddEndpointIncidenceMatrix G m h z) = 2 := by
  obtain ⟨pair, x, y, hx, hy, hDist, _hPair⟩ :=
    (exists_isOddEndpointPair_iff_isOddSaturated G m h).2 hSat
  have hEntry (z : EvenVertex G m) :
      oddEndpointIncidenceMatrix G m h z =
        endpointIndicator x y (rootCenter G m z) :=
    oddEndpointIncidenceMatrix_apply_of_geodesic
      G m P h hx hy hDist z
  simp_rw [hEntry]
  calc
    (∑ z : EvenVertex G m,
        (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
          endpointIndicator x y (rootCenter G m z)) =
        ∑ v : G.Vertex, endpointIndicator x y v := by
      exact sum_normalized_pullback (rootCenter G m)
        P.rootSurjectiveOfFive (endpointIndicator x y)
    _ = 2 := by
      simp only [endpointIndicator, Finset.sum_add_distrib]
      norm_num

/-- Globally, the normalized root-column mass is two on saturated odd rows
and zero on nonsaturated rows. -/
theorem oddEndpointIncidenceMatrix_normalized_rowSum
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) :
    (∑ z : EvenVertex G m,
        (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
          oddEndpointIncidenceMatrix G m h z) =
      if IsOddSaturated G m h then 2 else 0 := by
  by_cases hSat : IsOddSaturated G m h
  · rw [if_pos hSat]
    exact oddEndpointIncidenceMatrix_normalized_rowSum_of_isOddSaturated
      G m P h hSat
  · rw [if_neg hSat]
    simp_rw [oddEndpointIncidenceMatrix_apply_of_not_isOddSaturated
      G m h hSat]
    simp

end ILGTower.OddEndpointIncidence
