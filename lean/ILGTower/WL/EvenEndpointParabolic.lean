import ILGTower.WL.EvenEndpointGram
import ILGTower.WL.EvenShortestPathSelector

/-!
# The completed even endpoint parabolic

At positive virtual depth, the normalized endpoint Gram matrix identifies two
saturated histories by the value `2` precisely when their unordered endpoint
pairs agree.  This statement is not globally true before saturation: rows of
an arbitrary line history need not have endpoint-indicator semantics.

This file therefore first masks the Gram matrix on both sides by the checked
diagonal saturation selector.  It then selects value `2` and adds `I - S`.
The second summand completes every nonsaturated history as a singleton class;
it does not identify a nonsaturated history with any other history.  At
virtual depth zero the endpoint Gram has exceptional diagonal value `4`, so
the construction deliberately uses identity instead.

The resulting relation is an equivalence relation, and its matrix term is
transported by the ordinary square coherent-term bridge.  No coverage,
orientation, quotient-block correspondence, or tuple-extraction assertion is
made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenEndpointParabolic

open scoped BigOperators Matrix Sym2

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentTerm
open ILGTower.EvenEndpointGram
open ILGTower.EvenHistoryWindows
open ILGTower.EvenShortestPathSelector
open ILGTower.NestedCenterBlocks

universe u

local instance endpointParabolicVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance endpointParabolicAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

local instance endpointParabolicPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-! ## Honest semantic endpoint relations -/

/-- An unordered pair is realized by two vertices in a history's root support
whose distance attains the literal even depth.  Its existence is exactly
saturation, while at positive depth its value is unique. -/
def IsEndpointPair
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : EvenVertex G m)
    (p : Sym2 G.Vertex) : Prop :=
  ∃ x y : G.Vertex,
    x ∈ evenRootSupport G m h ∧
      y ∈ evenRootSupport G m h ∧
      G.graph.dist x y = 2 * m ∧
      p = s(x, y)

/-- Two saturated histories have the same unordered pair of root endpoints.
The shared pair is exhibited explicitly, so this definition itself makes no
choice of an orientation. -/
def SameSaturatedEndpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h k : EvenVertex G m) : Prop :=
  ∃ p : Sym2 G.Vertex,
    IsEndpointPair G m h p ∧ IsEndpointPair G m k p

/-- The global completed relation.  Positive-depth saturated histories are
grouped by unordered endpoint pair, while every nonsaturated history is a
singleton.  Depth zero is equality, matching its exceptional Gram value. -/
def CompletedSameEndpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h k : EvenVertex G m) : Prop :=
  if m = 0 then h = k
  else
    SameSaturatedEndpoints G m h k ∨
      (h = k ∧ ¬ IsSaturated G m h)

theorem exists_isEndpointPair_iff_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : EvenVertex G m) :
    (∃ p : Sym2 G.Vertex, IsEndpointPair G m h p) ↔
      IsSaturated G m h := by
  rw [← hasGeodesicDiameterPair_iff_isSaturated]
  constructor
  · rintro ⟨p, x, y, hx, hy, hDist, hp⟩
    exact ⟨x, hx, y, hy, hDist⟩
  · rintro ⟨x, hx, y, hy, hDist⟩
    exact ⟨s(x, y), x, y, hx, hy, hDist, rfl⟩

theorem sameSaturatedEndpoints_left_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h k : EvenVertex G m}
    (hsame : SameSaturatedEndpoints G m h k) :
    IsSaturated G m h := by
  obtain ⟨p, hp, _⟩ := hsame
  exact (exists_isEndpointPair_iff_isSaturated G m h).1 ⟨p, hp⟩

theorem sameSaturatedEndpoints_right_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h k : EvenVertex G m}
    (hsame : SameSaturatedEndpoints G m h k) :
    IsSaturated G m k := by
  obtain ⟨p, _, hp⟩ := hsame
  exact (exists_isEndpointPair_iff_isSaturated G m k).1 ⟨p, hp⟩

theorem sameSaturatedEndpoints_refl_of_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h : EvenVertex G m}
    (hSat : IsSaturated G m h) :
    SameSaturatedEndpoints G m h h := by
  obtain ⟨p, hp⟩ :=
    (exists_isEndpointPair_iff_isSaturated G m h).2 hSat
  exact ⟨p, hp, hp⟩

theorem sameSaturatedEndpoints_symm
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h k : EvenVertex G m} :
    SameSaturatedEndpoints G m h k →
      SameSaturatedEndpoints G m k h := by
  rintro ⟨p, hp, hq⟩
  exact ⟨p, hq, hp⟩

/-- At positive depth a saturated history has one unordered endpoint pair.
The proof deliberately reuses the normalized Gram value-two theorem: one
copy of the first pair shows that the diagonal value is two, and the second
copy then identifies any other pair. -/
theorem isEndpointPair_unique
    (G : FiniteSimpleGraph.{u}) (m : Nat) (hm : 0 < m)
    (P : Prefix G m 5) (h : EvenVertex G m)
    {p q : Sym2 G.Vertex}
    (hp : IsEndpointPair G m h p)
    (hq : IsEndpointPair G m h q) :
    p = q := by
  obtain ⟨x, y, hx, hy, hDist, rfl⟩ := hp
  obtain ⟨x', y', hx', hy', hDist', rfl⟩ := hq
  have hDiag : endpointGramMatrix G m h h = 2 :=
    (endpointGramMatrix_eq_two_iff_unordered_endpoints
      G m hm P h h hx hy hDist hx hy hDist).2 rfl
  exact
    (endpointGramMatrix_eq_two_iff_unordered_endpoints
      G m hm P h h hx hy hDist hx' hy' hDist').1 hDiag

theorem sameSaturatedEndpoints_trans
    (G : FiniteSimpleGraph.{u}) (m : Nat) (hm : 0 < m)
    (P : Prefix G m 5) {h k l : EvenVertex G m} :
    SameSaturatedEndpoints G m h k →
      SameSaturatedEndpoints G m k l →
      SameSaturatedEndpoints G m h l := by
  rintro ⟨p, hp, hkp⟩ ⟨q, hkq, hlq⟩
  have hpq : p = q := isEndpointPair_unique G m hm P k hkp hkq
  subst q
  exact ⟨p, hp, hlq⟩

/-! ## Square coherent construction -/

/-- The normalized endpoint Gram, masked on both sides by the diagonal
saturation selector. -/
def maskedEndpointGramTerm (m : Nat) : CoherentTerm :=
  .mul
    (.mul (evenSaturationSelectorTerm m) (endpointGramTerm m))
    (evenSaturationSelectorTerm m)

/-- Positive-depth endpoint partition: select masked Gram value two and add
the diagonal complement of the saturation selector. -/
def positiveEndpointParabolicTerm (m : Nat) : CoherentTerm :=
  .add
    (CoherentTerm.valueSelector 2 (maskedEndpointGramTerm m))
    (.sub .identity (evenSaturationSelectorTerm m))

/-- Fully global even endpoint partition term.  The depth-zero branch is
identity because its endpoint Gram diagonal is four rather than two. -/
def endpointParabolicTerm : Nat → CoherentTerm
  | 0 => .identity
  | m + 1 => positiveEndpointParabolicTerm (m + 1)

/-! ## Exact masked-Gram semantics -/

theorem maskedEndpointGramTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (maskedEndpointGramTerm m) =
      CoherentTerm.matrixEval (evenGraph G m).Adj
          (evenSaturationSelectorTerm m) *
        endpointGramMatrix G m *
        CoherentTerm.matrixEval (evenGraph G m).Adj
          (evenSaturationSelectorTerm m) := by
  unfold maskedEndpointGramTerm
  simp only [CoherentTerm.matrixEval]
  rw [endpointGramTerm_matrix G m P]

/-- The two diagonal masks erase an entry unless both histories are
saturated. -/
theorem maskedEndpointGramTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (maskedEndpointGramTerm m) h k =
      if IsSaturated G m h ∧ IsSaturated G m k
      then endpointGramMatrix G m h k
      else 0 := by
  classical
  rw [maskedEndpointGramTerm_matrix G m P]
  simp only [Matrix.mul_apply,
    evenSaturationSelectorTerm_apply G m P]
  by_cases hh : IsSaturated G m h
  · by_cases hk : IsSaturated G m k
    · have hcond (x : EvenVertex G m) :
          (x = k ∧ IsSaturated G m x) ↔ x = k := by
        constructor
        · exact And.left
        · intro hx
          exact ⟨hx, by simpa [hx] using hk⟩
      simp_rw [hcond]
      simp [hh, hk]
    · have hcond (x : EvenVertex G m) :
          ¬(x = k ∧ IsSaturated G m x) := by
        rintro ⟨hx, hxSat⟩
        exact hk (by simpa [hx] using hxSat)
      simp [hcond, hh, hk]
  · simp [hh]

/-- At positive depth, masked value two is exactly equality of the honest
unordered endpoint pairs of two saturated histories. -/
theorem maskedEndpointGramTerm_eq_two_iff_sameSaturatedEndpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat) (hm : 0 < m)
    (P : Prefix G m 5) (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (maskedEndpointGramTerm m) h k = 2 ↔
      SameSaturatedEndpoints G m h k := by
  rw [maskedEndpointGramTerm_apply G m P]
  constructor
  · intro hTwo
    by_cases hh : IsSaturated G m h
    · by_cases hk : IsSaturated G m k
      · simp only [hh, hk, and_self, if_true] at hTwo
        obtain ⟨p, hp⟩ :=
          (exists_isEndpointPair_iff_isSaturated G m h).2 hh
        obtain ⟨q, hq⟩ :=
          (exists_isEndpointPair_iff_isSaturated G m k).2 hk
        obtain ⟨x, y, hx, hy, hDist, hpEq⟩ := hp
        obtain ⟨x', y', hx', hy', hDist', hqEq⟩ := hq
        have hPair :=
          (endpointGramMatrix_eq_two_iff_unordered_endpoints
            G m hm P h k hx hy hDist hx' hy' hDist').1 hTwo
        refine ⟨s(x, y), ?_, ?_⟩
        · exact ⟨x, y, hx, hy, hDist, rfl⟩
        · exact ⟨x', y', hx', hy', hDist', hPair⟩
      · simp [hh, hk] at hTwo
    · simp [hh] at hTwo
  · rintro ⟨p, hp, hq⟩
    obtain ⟨x, y, hx, hy, hDist, hpEq⟩ := hp
    obtain ⟨x', y', hx', hy', hDist', hqEq⟩ := hq
    have hh : IsSaturated G m h :=
      (exists_isEndpointPair_iff_isSaturated G m h).1
        ⟨p, x, y, hx, hy, hDist, hpEq⟩
    have hk : IsSaturated G m k :=
      (exists_isEndpointPair_iff_isSaturated G m k).1
        ⟨p, x', y', hx', hy', hDist', hqEq⟩
    simp only [hh, hk, and_self, if_true]
    exact
      (endpointGramMatrix_eq_two_iff_unordered_endpoints
        G m hm P h k hx hy hDist hx' hy' hDist').2
          (hpEq.symm.trans hqEq)

/-! ## Positive-depth and global matrix semantics -/

theorem positiveEndpointParabolicTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (hm : 0 < m)
    (P : Prefix G m 5) (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (positiveEndpointParabolicTerm m) h k =
      if SameSaturatedEndpoints G m h k ∨
          (h = k ∧ ¬ IsSaturated G m h)
      then 1 else 0 := by
  classical
  unfold positiveEndpointParabolicTerm CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval, Matrix.add_apply, Matrix.sub_apply]
  rw [evenSaturationSelectorTerm_apply G m P]
  have hValue :=
    maskedEndpointGramTerm_eq_two_iff_sameSaturatedEndpoints
      G m hm P h k
  by_cases hsame : SameSaturatedEndpoints G m h k
  · have hTwo := hValue.2 hsame
    rw [if_pos hTwo]
    have hh := sameSaturatedEndpoints_left_isSaturated G m hsame
    by_cases heq : h = k
    · subst k
      simp [hh, hsame, predicateMatrix]
    · simp [heq, hsame, predicateMatrix]
  · have hNotTwo :
        CoherentTerm.matrixEval (evenGraph G m).Adj
            (maskedEndpointGramTerm m) h k ≠ 2 := by
      exact fun hTwo ↦ hsame (hValue.1 hTwo)
    rw [if_neg hNotTwo]
    by_cases heq : h = k
    · subst k
      by_cases hh : IsSaturated G m h
      · simp [hh, hsame, predicateMatrix]
      · simp [hh, hsame, predicateMatrix]
    · simp [heq, hsame, predicateMatrix]

theorem positiveEndpointParabolicTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (hm : 0 < m)
    (P : Prefix G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (positiveEndpointParabolicTerm m) =
      predicateMatrix
        (fun h k : EvenVertex G m ↦
          SameSaturatedEndpoints G m h k ∨
            (h = k ∧ ¬ IsSaturated G m h)) := by
  ext h k
  rw [positiveEndpointParabolicTerm_apply G m hm P]
  simp [predicateMatrix]

/-- Exact pointwise semantics of the global term, including depth zero. -/
theorem endpointParabolicTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (endpointParabolicTerm m) h k =
      if CompletedSameEndpoints G m h k then 1 else 0 := by
  cases m with
  | zero =>
      change predicateMatrix
          (fun x y : EvenVertex G 0 ↦ x = y) h k =
        if CompletedSameEndpoints G 0 h k then 1 else 0
      rw [show CompletedSameEndpoints G 0 h k ↔ h = k by
        simp [CompletedSameEndpoints]]
      rfl
  | succ m =>
      have hm : 0 < m + 1 := by omega
      rw [endpointParabolicTerm,
        positiveEndpointParabolicTerm_apply G (m + 1) hm P]
      simp [CompletedSameEndpoints]

/-- Matrix-level semantics of the completed endpoint equivalence. -/
theorem endpointParabolicTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (endpointParabolicTerm m) =
      predicateMatrix (CompletedSameEndpoints G m) := by
  ext h k
  rw [endpointParabolicTerm_apply G m P]
  simp [predicateMatrix]

/-! ## Equivalence-relation audit -/

/-- At positive depth, equality of saturated endpoint pairs is transitive;
the singleton completion cannot interact with it because its middle history
is explicitly nonsaturated. -/
theorem completedSameEndpoints_equivalence
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    Equivalence (CompletedSameEndpoints G m) := by
  cases m with
  | zero =>
      constructor
      · intro h
        simp [CompletedSameEndpoints]
      · intro h k hEq
        simpa [CompletedSameEndpoints] using hEq.symm
      · intro h k l hhk hkl
        simpa [CompletedSameEndpoints] using hhk.trans hkl
  | succ m =>
      have hm : 0 < m + 1 := by omega
      have hRel (h k : EvenVertex G (m + 1)) :
          CompletedSameEndpoints G (m + 1) h k ↔
            SameSaturatedEndpoints G (m + 1) h k ∨
              (h = k ∧ ¬ IsSaturated G (m + 1) h) := by
        simp [CompletedSameEndpoints]
      constructor
      · intro h
        rw [hRel]
        by_cases hSat : IsSaturated G (m + 1) h
        · exact Or.inl
            (sameSaturatedEndpoints_refl_of_isSaturated
              G (m + 1) hSat)
        · exact Or.inr ⟨rfl, hSat⟩
      · intro h k hhk
        rw [hRel] at hhk ⊢
        rcases hhk with hsame | ⟨rfl, hNotSat⟩
        · exact Or.inl
            (sameSaturatedEndpoints_symm G (m + 1) hsame)
        · exact Or.inr ⟨rfl, hNotSat⟩
      · intro h k l hhk hkl
        rw [hRel] at hhk hkl ⊢
        rcases hhk with hsameHK | hsingleHK
        · rcases hkl with hsameKL | hsingleKL
          · exact Or.inl
              (sameSaturatedEndpoints_trans
                G (m + 1) hm P hsameHK hsameKL)
          · rcases hsingleKL with ⟨rfl, hkNotSat⟩
            exact False.elim
              (hkNotSat
                (sameSaturatedEndpoints_right_isSaturated
                  G (m + 1) hsameHK))
        · rcases hsingleHK with ⟨rfl, hkNotSat⟩
          rcases hkl with hsameKL | ⟨rfl, _⟩
          · exact False.elim
              (hkNotSat
                (sameSaturatedEndpoints_left_isSaturated
                  G (m + 1) hsameKL))
          · exact Or.inr ⟨rfl, hkNotSat⟩

/-! ## Structural bridge transport -/

universe v w

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {S : StablePairPartition V C} {T : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Every fixed completed endpoint parabolic is transported structurally as
an ordinary square coherent term. -/
theorem BasisAlgebraBridge.map_endpointParabolicTerm
    (B : BasisAlgebraBridge S T adjV adjY e) (m : Nat) :
    basisLinearEquiv S T e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (endpointParabolicTerm m)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (endpointParabolicTerm m) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (endpointParabolicTerm m)

end ILGTower.EvenEndpointParabolic
