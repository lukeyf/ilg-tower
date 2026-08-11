import ILGProof.BackwardTransfer.Incidence

/-!
# Canonically oriented edge-fiber incidence matrices

An edge fiber whose two endpoint labels are unequal has a canonical
orientation: the endpoint with the larger label is positive.  This file
packages that hypothesis, defines the corresponding signed incidence
matrix, and proves the projected mixed-Gram entry formula independently of
the later profile-recovery instantiation.
-/

set_option autoImplicit false
set_option linter.unusedFintypeInType false

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe u v

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable {Label : Type v} [LinearOrder Label]

/-- A finite edge fiber equipped with an endpoint label that separates the
two endpoints of every edge in the fiber.  This is exactly the validity
hypothesis needed to orient the fiber by its labels. -/
structure OrientedEdgeFiber where
  edges : Finset G.edgeSet
  endpointLabel : G.edgeSet → X → Label
  endpointLabel_ne : ∀ (edge : G.edgeSet), edge ∈ edges →
    ∀ {u w : X}, u ∈ edge.1 → w ∈ edge.1 → u ≠ w →
      endpointLabel edge u ≠ endpointLabel edge w

namespace OrientedEdgeFiber

variable {G : SimpleGraph X} [DecidableRel G.Adj]
variable (F : OrientedEdgeFiber G (Label := Label))

/-- The canonical positive endpoint predicate: `u` is incident with `edge`
and its label is larger than the label of every other endpoint. -/
def IsPositiveEndpoint (u : X) (edge : G.edgeSet) : Prop :=
  u ∈ edge.1 ∧ ∀ w : X, w ∈ edge.1 → w ≠ u →
    F.endpointLabel edge w < F.endpointLabel edge u

noncomputable instance isPositiveEndpointDecidable
    (u : X) (edge : G.edgeSet) : Decidable (F.IsPositiveEndpoint u edge) :=
  Classical.propDecidable _

omit [Fintype X] [DecidableEq X] [DecidableRel G.Adj] in
/-- On an edge with distinct endpoints `u,w`, positivity of `u` is exactly
the strict comparison saying that the label at `u` is larger. -/
theorem isPositiveEndpoint_iff_of_endpoints
    {edge : G.edgeSet} {u w : X} (huw : u ≠ w)
    (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    F.IsPositiveEndpoint u edge ↔
      F.endpointLabel edge w < F.endpointLabel edge u := by
  constructor
  · intro hpos
    exact hpos.2 w hw huw.symm
  · intro hlt
    refine ⟨hu, ?_⟩
    intro z hz hzu
    have hedge : edge.1 = s(u, w) :=
      (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
    rw [hedge] at hz
    rcases Sym2.mem_iff.mp hz with hzu' | hzw
    · exact (hzu hzu').elim
    · simpa only [hzw] using hlt

omit [Fintype X] [DecidableEq X] [DecidableRel G.Adj] in
/-- The two endpoints of a fiber edge cannot both be positive. -/
theorem not_both_positive_of_endpoints
    {edge : G.edgeSet} {u w : X} (huw : u ≠ w)
    (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    ¬(F.IsPositiveEndpoint u edge ∧ F.IsPositiveEndpoint w edge) := by
  rw [F.isPositiveEndpoint_iff_of_endpoints huw hu hw,
    F.isPositiveEndpoint_iff_of_endpoints huw.symm hw hu]
  exact fun h => (asymm h.1 h.2)

omit [Fintype X] [DecidableEq X] [DecidableRel G.Adj] in
/-- Unequal labels ensure that exactly one of two distinct endpoints of a
fiber edge is positive. -/
theorem exactly_one_positive_of_mem
    {edge : G.edgeSet} (hedge : edge ∈ F.edges)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    (F.IsPositiveEndpoint u edge ∧ ¬F.IsPositiveEndpoint w edge) ∨
      (F.IsPositiveEndpoint w edge ∧ ¬F.IsPositiveEndpoint u edge) := by
  have hne := F.endpointLabel_ne edge hedge hu hw huw
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · right
    constructor
    · exact (F.isPositiveEndpoint_iff_of_endpoints huw.symm hw hu).mpr hlt
    · rw [F.isPositiveEndpoint_iff_of_endpoints huw hu hw]
      exact not_lt_of_ge hlt.le
  · left
    constructor
    · exact (F.isPositiveEndpoint_iff_of_endpoints huw hu hw).mpr hgt
    · rw [F.isPositiveEndpoint_iff_of_endpoints huw.symm hw hu]
      exact not_lt_of_ge hgt.le

/-- Signed incidence of an oriented edge fiber.  Columns outside the fiber
are zero; on a fiber edge the positive endpoint has value `+1` and the other
endpoint has value `-1`. -/
noncomputable def signedIncidenceMatrix : Matrix X G.edgeSet Real := by
  classical
  exact fun vertex edge =>
    if edge ∈ F.edges then
      if vertex ∈ edge.1 then
        if F.IsPositiveEndpoint vertex edge then 1 else -1
      else 0
    else 0

omit [Fintype X] [DecidableRel G.Adj] in
@[simp]
theorem signedIncidenceMatrix_apply (vertex : X) (edge : G.edgeSet) :
    F.signedIncidenceMatrix vertex edge =
      if edge ∈ F.edges then
        if vertex ∈ edge.1 then
          if F.IsPositiveEndpoint vertex edge then 1 else -1
        else 0
      else 0 := by
  classical
  rfl

omit [Fintype X] [DecidableRel G.Adj] in
/-- Off the selected fiber every signed-incidence entry is zero. -/
theorem signedIncidenceMatrix_apply_of_not_mem
    {vertex : X} {edge : G.edgeSet} (hedge : edge ∉ F.edges) :
    F.signedIncidenceMatrix vertex edge = 0 := by
  rw [F.signedIncidenceMatrix_apply]
  simp [hedge]

omit [Fintype X] [DecidableRel G.Adj] in
/-- Off the endpoint support every signed-incidence entry is zero. -/
theorem signedIncidenceMatrix_apply_of_not_incident
    {vertex : X} {edge : G.edgeSet} (hvertex : vertex ∉ edge.1) :
    F.signedIncidenceMatrix vertex edge = 0 := by
  rw [F.signedIncidenceMatrix_apply]
  simp [hvertex]

omit [Fintype X] [DecidableRel G.Adj] in
/-- The positive endpoint of a fiber edge has entry `+1`. -/
theorem signedIncidenceMatrix_apply_of_positive
    {vertex : X} {edge : G.edgeSet} (hedge : edge ∈ F.edges)
    (hpositive : F.IsPositiveEndpoint vertex edge) :
    F.signedIncidenceMatrix vertex edge = 1 := by
  rw [F.signedIncidenceMatrix_apply]
  simp [hedge, hpositive, hpositive.1]

omit [Fintype X] [DecidableRel G.Adj] in
/-- A nonpositive incident endpoint of a fiber edge has entry `-1`. -/
theorem signedIncidenceMatrix_apply_of_negative
    {vertex : X} {edge : G.edgeSet} (hedge : edge ∈ F.edges)
    (hvertex : vertex ∈ edge.1)
    (hnegative : ¬F.IsPositiveEndpoint vertex edge) :
    F.signedIncidenceMatrix vertex edge = -1 := by
  rw [F.signedIncidenceMatrix_apply]
  simp [hedge, hvertex, hnegative]

omit [Fintype X] [DecidableRel G.Adj] in
/-- The support of signed incidence is exactly the selected incident
vertex-edge pairs. -/
@[simp]
theorem signedIncidenceMatrix_ne_zero_iff
    (vertex : X) (edge : G.edgeSet) :
    F.signedIncidenceMatrix vertex edge ≠ 0 ↔
      edge ∈ F.edges ∧ vertex ∈ edge.1 := by
  classical
  constructor
  · intro hne
    constructor
    · by_contra hedge
      rw [F.signedIncidenceMatrix_apply_of_not_mem hedge] at hne
      exact hne rfl
    · by_contra hvertex
      rw [F.signedIncidenceMatrix_apply_of_not_incident hvertex] at hne
      exact hne rfl
  · rintro ⟨hedge, hvertex⟩
    rw [F.signedIncidenceMatrix_apply, if_pos hedge, if_pos hvertex]
    split <;> norm_num

omit [Fintype X] [DecidableRel G.Adj] in
@[simp]
theorem signedIncidenceMatrix_eq_zero_iff
    (vertex : X) (edge : G.edgeSet) :
    F.signedIncidenceMatrix vertex edge = 0 ↔
      edge ∉ F.edges ∨ vertex ∉ edge.1 := by
  rw [← not_iff_not]
  simpa only [not_or, not_not] using
    F.signedIncidenceMatrix_ne_zero_iff vertex edge

omit [Fintype X] [DecidableRel G.Adj] in
/-- Entry `+1` is characterized by the canonical positive endpoint. -/
@[simp]
theorem signedIncidenceMatrix_eq_one_iff
    (vertex : X) (edge : G.edgeSet) :
    F.signedIncidenceMatrix vertex edge = 1 ↔
      edge ∈ F.edges ∧ F.IsPositiveEndpoint vertex edge := by
  rw [F.signedIncidenceMatrix_apply]
  by_cases hedge : edge ∈ F.edges
  · by_cases hpositive : F.IsPositiveEndpoint vertex edge
    · simp [hedge, hpositive, hpositive.1]
    · by_cases hvertex : vertex ∈ edge.1 <;>
        norm_num [hedge, hvertex, hpositive]
  · simp [hedge]

omit [Fintype X] [DecidableRel G.Adj] in
/-- Entry `-1` is characterized by the other incident endpoint. -/
@[simp]
theorem signedIncidenceMatrix_eq_neg_one_iff
    (vertex : X) (edge : G.edgeSet) :
    F.signedIncidenceMatrix vertex edge = -1 ↔
      edge ∈ F.edges ∧ vertex ∈ edge.1 ∧
        ¬F.IsPositiveEndpoint vertex edge := by
  rw [F.signedIncidenceMatrix_apply]
  by_cases hedge : edge ∈ F.edges
  · by_cases hvertex : vertex ∈ edge.1
    · by_cases hpositive : F.IsPositiveEndpoint vertex edge <;>
        norm_num [hedge, hvertex, hpositive]
    · simp [hedge, hvertex]
  · simp [hedge]

omit [Fintype X] [DecidableRel G.Adj] in
/-- The signed-incidence transpose has the expected edge-vertex entry. -/
@[simp]
theorem signedIncidenceMatrix_transpose_apply
    (edge : G.edgeSet) (vertex : X) :
    F.signedIncidenceMatrixᵀ edge vertex =
      F.signedIncidenceMatrix vertex edge :=
  rfl

omit [Fintype X] [DecidableRel G.Adj] in
/-- Distinct endpoints of a fiber edge receive opposite signs. -/
theorem signedIncidenceMatrix_opposite_of_endpoints
    {edge : G.edgeSet} (hedge : edge ∈ F.edges)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    F.signedIncidenceMatrix u edge = -F.signedIncidenceMatrix w edge := by
  rcases F.exactly_one_positive_of_mem hedge huw hu hw with hpos | hpos
  · rw [F.signedIncidenceMatrix_apply_of_positive hedge hpos.1,
      F.signedIncidenceMatrix_apply_of_negative hedge hw hpos.2]
    norm_num
  · rw [F.signedIncidenceMatrix_apply_of_negative hedge hu hpos.2,
      F.signedIncidenceMatrix_apply_of_positive hedge hpos.1]

end OrientedEdgeFiber

variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- A vertex-edge matrix is incidence-supported if it vanishes away from
the endpoints of every edge. -/
def IncidenceSupported (M : Matrix X G.edgeSet Real) : Prop :=
  ∀ vertex edge, vertex ∉ edge.1 → M vertex edge = 0

/-- Unsigned incidence is incidence-supported. -/
theorem incidenceSupported_unsignedIncidenceMatrix :
    IncidenceSupported G (unsignedIncidenceMatrix G) := by
  intro vertex edge hvertex
  simp [unsignedIncidenceMatrix_apply, hvertex]

omit [Fintype X] [DecidableRel G.Adj] in
/-- Every oriented-fiber signed incidence matrix is incidence-supported. -/
theorem OrientedEdgeFiber.incidenceSupported_signedIncidenceMatrix
    (F : OrientedEdgeFiber G (Label := Label)) :
    IncidenceSupported G F.signedIncidenceMatrix := by
  intro vertex edge hvertex
  exact F.signedIncidenceMatrix_apply_of_not_incident hvertex

/-- The diagonal projector onto a finite vertex class. -/
def vertexClassProjector (vertices : Finset X) : Matrix X X Real :=
  Matrix.diagonal fun vertex => if vertex ∈ vertices then 1 else 0

omit [Fintype X] in
@[simp]
theorem vertexClassProjector_apply_same
    (vertices : Finset X) (vertex : X) :
    vertexClassProjector vertices vertex vertex =
      if vertex ∈ vertices then 1 else 0 := by
  simp [vertexClassProjector]

omit [Fintype X] in
theorem vertexClassProjector_apply_of_ne
    (vertices : Finset X) {u w : X} (huw : u ≠ w) :
    vertexClassProjector vertices u w = 0 := by
  simp [vertexClassProjector, Matrix.diagonal_apply_ne _ huw]

omit [Fintype X] in
@[simp]
theorem vertexClassProjector_transpose (vertices : Finset X) :
    (vertexClassProjector vertices)ᵀ = vertexClassProjector vertices := by
  exact Matrix.diagonal_transpose _

/-- The common endpoints of two root edges that lie in a prescribed vertex
class. -/
def commonEndpointsIn
    (vertices : Finset X) (edge other : G.edgeSet) : Finset X :=
  (edge.1.toFinset ∩ other.1.toFinset) ∩ vertices

omit [Fintype X] [DecidableRel G.Adj] in
@[simp]
theorem mem_commonEndpointsIn_iff
    (vertices : Finset X) (edge other : G.edgeSet) (vertex : X) :
    vertex ∈ commonEndpointsIn G vertices edge other ↔
      vertex ∈ edge.1 ∧ vertex ∈ other.1 ∧ vertex ∈ vertices := by
  simp [commonEndpointsIn]

omit [Fintype X] [DecidableRel G.Adj] in
@[simp]
theorem commonEndpointsIn_same
    (vertices : Finset X) (edge : G.edgeSet) :
    commonEndpointsIn G vertices edge edge = edge.1.toFinset ∩ vertices := by
  simp [commonEndpointsIn]

omit [DecidableRel G.Adj] in
/-- **Projected mixed-Gram entry formula.**

For any two incidence-supported vertex-edge matrices, the `(edge,other)`
entry of `Sᵀ P T` is the sum of the two incidence weights over precisely
the common endpoints lying in the selected vertex class. -/
theorem transpose_mul_vertexClassProjector_mul_apply
    (S T : Matrix X G.edgeSet Real)
    (hS : IncidenceSupported G S) (hT : IncidenceSupported G T)
    (vertices : Finset X) (edge other : G.edgeSet) :
    (Sᵀ * vertexClassProjector vertices * T) edge other =
      ∑ vertex ∈ commonEndpointsIn G vertices edge other,
        S vertex edge * T vertex other := by
  classical
  calc
    (Sᵀ * vertexClassProjector vertices * T) edge other =
        ∑ vertex : X,
          (S vertex edge * (if vertex ∈ vertices then 1 else 0)) *
            T vertex other := by
      rw [Matrix.mul_apply]
      apply Finset.sum_congr rfl
      intro vertex _
      simp [vertexClassProjector, Matrix.mul_diagonal]
    _ = ∑ vertex : X,
          if vertex ∈ edge.1 ∧ vertex ∈ other.1 ∧
              vertex ∈ vertices then
            S vertex edge * T vertex other
          else 0 := by
      apply Finset.sum_congr rfl
      intro vertex _
      by_cases hedge : vertex ∈ edge.1
      · by_cases hother : vertex ∈ other.1
        · by_cases hvertices : vertex ∈ vertices <;>
            simp [hedge, hother, hvertices]
        · rw [hT vertex other hother]
          simp [hother]
      · rw [hS vertex edge hedge]
        simp [hedge]
    _ = ∑ vertex ∈ commonEndpointsIn G vertices edge other,
          S vertex edge * T vertex other := by
      have hcommon : commonEndpointsIn G vertices edge other =
          Finset.univ.filter fun vertex : X =>
            vertex ∈ edge.1 ∧ vertex ∈ other.1 ∧ vertex ∈ vertices := by
        ext vertex
        simp [commonEndpointsIn]
      rw [hcommon]
      rw [Finset.sum_filter]

end ILGProof.BackwardTransfer
