import ILGTower.Algebra.RootTermInflation
import ILGTower.WL.EvenEndpointGeodesicSemantics

/-!
# The normalized Gram matrix of even endpoint rows

The endpoint term at depth `m` is a matrix on the `m`th even line level.
To compare two of its rows without counting every composite root-centre
fibre repeatedly, we insert the checked reciprocal root normalizer.  This
gives the coherent term

`U_m · D_m · U_mᵀ`.

On two saturated histories, its entry is the overlap multiplicity of their
two selected root endpoints.  At positive depth the endpoints in each pair
are distinct, so the value is `0`, `1`, or `2`, and value `2` means equality
of the unordered endpoint pairs.  Virtual depth zero is kept separate: its
endpoint row has multiplicity two at one vertex, hence diagonal Gram value
`4`.

No global parabolic or global saturated selector is asserted here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenEndpointGram

open scoped BigOperators Sym2

open ILGTower.Algebra
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.RootTermInflation
open ILGTower.EvenEndpointGeodesicSemantics
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.EvenEndpointTerms
open ILGTower.EvenHistoryWindows
open ILGTower.NestedCenterBlocks
open ILGTower.SaturatedWindowAlignment

universe u

local instance endpointGramVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance endpointGramAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Coherent term and concrete matrix -/

/-- The coherent normalized Gram term `U_m · D_m · U_mᵀ`. -/
def endpointGramTerm (m : Nat) : CoherentTerm :=
  .mul (.mul (state m).endpoint (rootNormalizerTerm m))
    (.transpose (state m).endpoint)

/-- Concrete normalized endpoint Gram matrix on the actual even carrier. -/
noncomputable def endpointGramMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  endpointMatrix G m * rootNormalizer G m *
    (endpointMatrix G m).transpose

/-- The coherent Gram term has exactly the concrete normalized matrix
semantics under the same degree-five prefix as the endpoint construction. -/
theorem endpointGramTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (P : Prefix G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj (endpointGramTerm m) =
      endpointGramMatrix G m := by
  unfold endpointGramTerm endpointGramMatrix endpointMatrix
  simp only [CoherentTerm.matrixEval]
  rw [rootNormalizerTerm_matrix G m P.minDegree]

/-! ## Root endpoint rows and their ordinary inner product -/

/-- The four possible ordered endpoint matches between two endpoint pairs. -/
def endpointPairOverlap
    {X : Type*} [DecidableEq X] (x y x' y' : X) : ℝ :=
  (if x = x' then 1 else 0) +
    (if x = y' then 1 else 0) +
    (if y = x' then 1 else 0) +
    (if y = y' then 1 else 0)

/-- Inner product of two equality indicators is their equality indicator. -/
theorem sum_equalityIndicator_mul_equalityIndicator
    {X : Type*} [Fintype X] [DecidableEq X] (a b : X) :
    (∑ v : X,
        (if v = a then (1 : ℝ) else 0) *
          (if v = b then (1 : ℝ) else 0)) =
      if a = b then 1 else 0 := by
  by_cases hab : a = b
  · subst b
    simp
  · have hba : b ≠ a := Ne.symm hab
    simp [hab, hba]

/-- The root inner product of two endpoint rows is the four-match overlap. -/
theorem sum_endpointIndicator_mul_endpointIndicator
    {X : Type*} [Fintype X] [DecidableEq X]
    (x y x' y' : X) :
    (∑ v : X, endpointIndicator x y v * endpointIndicator x' y' v) =
      endpointPairOverlap x y x' y' := by
  simp only [endpointIndicator, add_mul, mul_add,
    Finset.sum_add_distrib]
  rw [sum_equalityIndicator_mul_equalityIndicator x x',
    sum_equalityIndicator_mul_equalityIndicator x y',
    sum_equalityIndicator_mul_equalityIndicator y x',
    sum_equalityIndicator_mul_equalityIndicator y y']
  unfold endpointPairOverlap
  ring

/-! ## Saturated-history Gram semantics -/

/-- On two saturated histories, normalized multiplication reduces the
ambient fibre sum to the root inner product of their endpoint indicators. -/
theorem endpointGramMatrix_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h k : EvenVertex G m)
    {x y x' y' : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (hx' : x' ∈ evenRootSupport G m k)
    (hy' : y' ∈ evenRootSupport G m k)
    (hDist' : G.graph.dist x' y' = 2 * m) :
    endpointGramMatrix G m h k = endpointPairOverlap x y x' y' := by
  have hsurj : Function.Surjective (rootCenter G m) :=
    P.rootSurjectiveOfFive
  have hMulNormalizer (q : EvenVertex G m) :
      (endpointMatrix G m * rootNormalizer G m) h q =
        endpointMatrix G m h q *
          (fiberSize (rootCenter G m) (rootCenter G m q) : ℝ)⁻¹ := by
    classical
    simp [Matrix.mul_apply, rootNormalizer, normalizer]
  calc
    endpointGramMatrix G m h k =
        ∑ q : EvenVertex G m,
          (fiberSize (rootCenter G m) (rootCenter G m q) : ℝ)⁻¹ *
            (endpointIndicator x y (rootCenter G m q) *
              endpointIndicator x' y' (rootCenter G m q)) := by
      rw [endpointGramMatrix, Matrix.mul_apply]
      apply Finset.sum_congr rfl
      intro q _hq
      rw [hMulNormalizer, Matrix.transpose_apply,
        endpointMatrix_apply_of_geodesic G m P h hx hy hDist q,
        endpointMatrix_apply_of_geodesic G m P k hx' hy' hDist' q]
      unfold endpointIndicator
      ring
    _ = ∑ v : G.Vertex,
          endpointIndicator x y v * endpointIndicator x' y' v := by
      exact sum_normalized_pullback (rootCenter G m) hsurj
        (fun v ↦ endpointIndicator x y v * endpointIndicator x' y' v)
    _ = endpointPairOverlap x y x' y' :=
      sum_endpointIndicator_mul_endpointIndicator x y x' y'

/-! ## Positive-depth overlap and unordered-pair equality -/

/-- Four endpoint matches between two pairs of distinct endpoints can total
only `0`, `1`, or `2`. -/
theorem endpointPairOverlap_eq_zero_or_one_or_two
    {X : Type*} [DecidableEq X]
    {x y x' y' : X} (hxy : x ≠ y) (hxy' : x' ≠ y') :
    endpointPairOverlap x y x' y' = 0 ∨
      endpointPairOverlap x y x' y' = 1 ∨
      endpointPairOverlap x y x' y' = 2 := by
  by_cases hxx : x = x' <;>
    by_cases hxyCross : x = y' <;>
    by_cases hyx : y = x' <;>
    by_cases hyy : y = y' <;>
    simp_all [endpointPairOverlap] <;> norm_num

/-- For two pairs with distinct endpoints, overlap two is exactly equality
of the corresponding unordered pairs. -/
theorem endpointPairOverlap_eq_two_iff
    {X : Type*} [DecidableEq X]
    {x y x' y' : X} (hxy : x ≠ y) (hxy' : x' ≠ y') :
    endpointPairOverlap x y x' y' = 2 ↔
      (x = x' ∧ y = y') ∨ (x = y' ∧ y = x') := by
  by_cases hxx : x = x' <;>
    by_cases hxyCross : x = y' <;>
    by_cases hyx : y = x' <;>
    by_cases hyy : y = y' <;>
    simp_all [endpointPairOverlap] <;> norm_num

/-- The same criterion written canonically as equality in `Sym2`. -/
theorem endpointPairOverlap_eq_two_iff_sym2
    {X : Type*} [DecidableEq X]
    {x y x' y' : X} (hxy : x ≠ y) (hxy' : x' ≠ y') :
    endpointPairOverlap x y x' y' = 2 ↔
      s(x, y) = s(x', y') := by
  rw [Sym2.eq_iff]
  exact endpointPairOverlap_eq_two_iff hxy hxy'

/-- At positive depth, the normalized Gram entry is one of `0`, `1`, `2`. -/
theorem endpointGramMatrix_eq_zero_or_one_or_two_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (hm : 0 < m)
    (P : Prefix G m 5) (h k : EvenVertex G m)
    {x y x' y' : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (hx' : x' ∈ evenRootSupport G m k)
    (hy' : y' ∈ evenRootSupport G m k)
    (hDist' : G.graph.dist x' y' = 2 * m) :
    endpointGramMatrix G m h k = 0 ∨
      endpointGramMatrix G m h k = 1 ∨
      endpointGramMatrix G m h k = 2 := by
  have hxy : x ≠ y := by
    intro hEq
    subst y
    simp at hDist
    omega
  have hxy' : x' ≠ y' := by
    intro hEq
    subst y'
    simp at hDist'
    omega
  rw [endpointGramMatrix_apply_of_geodesic
    G m P h k hx hy hDist hx' hy' hDist']
  exact endpointPairOverlap_eq_zero_or_one_or_two hxy hxy'

/-- At positive depth, normalized Gram value two is equivalent to equality
of the two unordered selected endpoint pairs. -/
theorem endpointGramMatrix_eq_two_iff_unordered_endpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat) (hm : 0 < m)
    (P : Prefix G m 5) (h k : EvenVertex G m)
    {x y x' y' : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (hx' : x' ∈ evenRootSupport G m k)
    (hy' : y' ∈ evenRootSupport G m k)
    (hDist' : G.graph.dist x' y' = 2 * m) :
    endpointGramMatrix G m h k = 2 ↔
      s(x, y) = s(x', y') := by
  have hxy : x ≠ y := by
    intro hEq
    subst y
    simp at hDist
    omega
  have hxy' : x' ≠ y' := by
    intro hEq
    subst y'
    simp at hDist'
    omega
  rw [endpointGramMatrix_apply_of_geodesic
    G m P h k hx hy hDist hx' hy' hDist']
  exact endpointPairOverlap_eq_two_iff_sym2 hxy hxy'

/-! ## The separate virtual-depth value -/

/-- At virtual depth zero, the doubled singleton endpoint rows have Gram
entry four on the diagonal and zero off the diagonal. -/
theorem endpointGramMatrix_zero_apply
    (G : FiniteSimpleGraph.{u}) (h k : EvenVertex G 0) :
    endpointGramMatrix G 0 h k = if h = k then 4 else 0 := by
  let P : Prefix G 0 5 := ⟨by
    intro i hi
    omega⟩
  have hh : h ∈ evenRootSupport G 0 h :=
    (mem_evenRootSupport_zero_iff G h h).mpr rfl
  have hk : k ∈ evenRootSupport G 0 k :=
    (mem_evenRootSupport_zero_iff G k k).mpr rfl
  have hGram := endpointGramMatrix_apply_of_geodesic
    G 0 P h k hh hh (by simp) hk hk (by simp)
  rw [hGram]
  by_cases hEq : h = k
  · subst k
    norm_num [endpointPairOverlap]
  · rw [if_neg hEq]
    have hEqRoot :
        (show G.Vertex from h) ≠ (show G.Vertex from k) := hEq
    change endpointPairOverlap
      (show G.Vertex from h) (show G.Vertex from h)
      (show G.Vertex from k) (show G.Vertex from k) = 0
    simp [endpointPairOverlap, hEqRoot]

/-- In particular, every virtual-depth diagonal Gram entry is `4`. -/
@[simp]
theorem endpointGramMatrix_zero_diag
    (G : FiniteSimpleGraph.{u}) (h : EvenVertex G 0) :
    endpointGramMatrix G 0 h h = 4 := by
  rw [endpointGramMatrix_zero_apply]
  simp

/-- Matrix form of the virtual-depth boundary: the Gram matrix is `4I`. -/
theorem endpointGramMatrix_zero
    (G : FiniteSimpleGraph.{u}) :
    endpointGramMatrix G 0 =
      (4 : ℝ) • (1 : Matrix (EvenVertex G 0) (EvenVertex G 0) ℝ) := by
  ext h k
  rw [endpointGramMatrix_zero_apply]
  by_cases hEq : h = k <;> simp [hEq]

end ILGTower.EvenEndpointGram
