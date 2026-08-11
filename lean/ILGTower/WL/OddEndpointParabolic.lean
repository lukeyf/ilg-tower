import ILGTower.WL.OddEndpointGram

/-!
# Supplied-term endpoint parabolic for odd histories

This file combines two explicitly supplied coherent matrices on the odd
carrier:

* a reachable-exact-distance forward-lift term, whose checked diagonal
  selector detects odd-saturated histories; and
* a normalized odd endpoint Gram term with its exact concrete matrix
  equation.

Writing `S` for the supplied saturation selector and `Q` for the supplied
Gram term, the completed endpoint relation is represented by

`valueSelector 2 (S Q S) + (I - S)`.

The first summand groups saturated histories precisely by their common
unordered endpoint pair.  The second makes every nonsaturated history a
singleton.  There is no depth-zero branch: odd depth `2m+1` is always
positive, and at `m=0` every actual root edge is saturated and has normalized
Gram diagonal value two.

Both supplied matrix equations and both finite degree-five prefixes remain
explicit hypotheses.  No existence, current-level provenance, bridge
transport, or global parabolic claim beyond those inputs is made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.OddEndpointParabolic

open scoped Matrix Sym2

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.DistanceTerm
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointGram
open ILGTower.OddShortestPathSelector
open ILGTower.ShortestPathCover

universe u

local instance oddParabolicVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance oddParabolicAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

local instance oddParabolicPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-! ## Honest semantic endpoint relations -/

/-- Two saturated odd histories realize the same unordered root-endpoint
pair.  The common pair is exhibited explicitly, so no orientation or choice
is built into the relation. -/
def SameOddSaturatedEndpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h k : OddVertex G m) : Prop :=
  ∃ pair : Sym2 G.Vertex,
    IsOddEndpointPair G m h pair ∧ IsOddEndpointPair G m k pair

/-- Completed odd endpoint relation: saturated histories are grouped by
their common endpoint pair, while each nonsaturated history is a singleton.
This definition is uniform at `m=0`. -/
def CompletedOddSameEndpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h k : OddVertex G m) : Prop :=
  SameOddSaturatedEndpoints G m h k ∨
    (h = k ∧ ¬ IsOddSaturated G m h)

theorem sameOddSaturatedEndpoints_left_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h k : OddVertex G m}
    (hsame : SameOddSaturatedEndpoints G m h k) :
    IsOddSaturated G m h := by
  obtain ⟨pair, hpair, _⟩ := hsame
  exact (exists_isOddEndpointPair_iff_isOddSaturated G m h).1
    ⟨pair, hpair⟩

theorem sameOddSaturatedEndpoints_right_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h k : OddVertex G m}
    (hsame : SameOddSaturatedEndpoints G m h k) :
    IsOddSaturated G m k := by
  obtain ⟨pair, _, hpair⟩ := hsame
  exact (exists_isOddEndpointPair_iff_isOddSaturated G m k).1
    ⟨pair, hpair⟩

theorem sameOddSaturatedEndpoints_refl_of_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h : OddVertex G m}
    (hSat : IsOddSaturated G m h) :
    SameOddSaturatedEndpoints G m h h := by
  obtain ⟨pair, hpair⟩ :=
    (exists_isOddEndpointPair_iff_isOddSaturated G m h).2 hSat
  exact ⟨pair, hpair, hpair⟩

theorem sameOddSaturatedEndpoints_symm
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h k : OddVertex G m} :
    SameOddSaturatedEndpoints G m h k →
      SameOddSaturatedEndpoints G m k h := by
  rintro ⟨pair, hp, hq⟩
  exact ⟨pair, hq, hp⟩

/-- Equality of the unique odd endpoint pair makes the saturated relation
transitive at every `m`, without a degree or positivity hypothesis. -/
theorem sameOddSaturatedEndpoints_trans
    (G : FiniteSimpleGraph.{u}) (m : Nat) {h k l : OddVertex G m} :
    SameOddSaturatedEndpoints G m h k →
      SameOddSaturatedEndpoints G m k l →
        SameOddSaturatedEndpoints G m h l := by
  rintro ⟨pair, hp, hkp⟩ ⟨other, hkq, hq⟩
  have hpq : pair = other :=
    isOddEndpointPair_unique G m k hkp hkq
  subst other
  exact ⟨pair, hp, hq⟩

/-! ## Supplied coherent construction -/

/-- The supplied odd endpoint Gram, masked on both sides by the supplied
diagonal odd-saturation selector. -/
def maskedOddEndpointGramTerm
    (m : Nat) (qDist qGram : CoherentTerm) : CoherentTerm :=
  .mul
    (.mul (oddSaturationSelectorTerm m qDist) qGram)
    (oddSaturationSelectorTerm m qDist)

/-- Completed supplied odd endpoint partition term. -/
def oddEndpointParabolicTerm
    (m : Nat) (qDist qGram : CoherentTerm) : CoherentTerm :=
  .add
    (CoherentTerm.valueSelector 2
      (maskedOddEndpointGramTerm m qDist qGram))
    (.sub .identity (oddSaturationSelectorTerm m qDist))

/-! ## Exact masked-Gram semantics -/

/-- Exact matrix factorization of the two-sided mask.  Only the supplied
Gram equation is needed at this stage. -/
theorem maskedOddEndpointGramTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (qDist qGram : CoherentTerm)
    (hqGram : CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
      oddEndpointGramMatrix G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (maskedOddEndpointGramTerm m qDist qGram) =
      CoherentTerm.matrixEval (oddGraph G m).Adj
          (oddSaturationSelectorTerm m qDist) *
        oddEndpointGramMatrix G m *
        CoherentTerm.matrixEval (oddGraph G m).Adj
          (oddSaturationSelectorTerm m qDist) := by
  unfold maskedOddEndpointGramTerm
  simp only [CoherentTerm.matrixEval]
  rw [hqGram]

/-- The two diagonal masks erase an entry unless both odd histories are
saturated. -/
theorem maskedOddEndpointGramTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5)
    (qDist qGram : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (hqGram : CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
      oddEndpointGramMatrix G m)
    (h k : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (maskedOddEndpointGramTerm m qDist qGram) h k =
      if IsOddSaturated G m h ∧ IsOddSaturated G m k
      then oddEndpointGramMatrix G m h k
      else 0 := by
  classical
  rw [maskedOddEndpointGramTerm_matrix G m qDist qGram hqGram]
  simp only [Matrix.mul_apply,
    oddSaturationSelectorTerm_apply G m Pline qDist hqDist]
  by_cases hh : IsOddSaturated G m h
  · by_cases hk : IsOddSaturated G m k
    · have hcond (x : OddVertex G m) :
          (x = k ∧ IsOddSaturated G m x) ↔ x = k := by
        constructor
        · exact And.left
        · intro hx
          exact ⟨hx, by simpa [hx] using hk⟩
      simp_rw [hcond]
      simp [hh, hk]
    · have hcond (x : OddVertex G m) :
          ¬(x = k ∧ IsOddSaturated G m x) := by
        rintro ⟨hx, hxSat⟩
        exact hk (by simpa [hx] using hxSat)
      simp [hcond, hh, hk]
  · simp [hh]

/-- Masked Gram value two is exactly equality of the honest unordered
endpoint pairs of two saturated odd histories.  There is no `m>0` premise. -/
theorem maskedOddEndpointGramTerm_eq_two_iff_sameOddSaturatedEndpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5) (Peven : Prefix G m 5)
    (qDist qGram : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (hqGram : CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
      oddEndpointGramMatrix G m)
    (h k : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (maskedOddEndpointGramTerm m qDist qGram) h k = 2 ↔
      SameOddSaturatedEndpoints G m h k := by
  rw [maskedOddEndpointGramTerm_apply
    G m Pline qDist qGram hqDist hqGram]
  constructor
  · intro hTwo
    by_cases hh : IsOddSaturated G m h
    · by_cases hk : IsOddSaturated G m k
      · simp only [hh, hk, and_self, if_true] at hTwo
        obtain ⟨pair, hpair⟩ :=
          (exists_isOddEndpointPair_iff_isOddSaturated G m h).2 hh
        obtain ⟨other, hother⟩ :=
          (exists_isOddEndpointPair_iff_isOddSaturated G m k).2 hk
        obtain ⟨x, y, hx, hy, hDist, hpEq⟩ := hpair
        obtain ⟨x', y', hx', hy', hDist', hqEq⟩ := hother
        have hPair :=
          (oddEndpointGramMatrix_eq_two_iff_unordered_endpoints
            G m Peven h k hx hy hDist hx' hy' hDist').1 hTwo
        refine ⟨s(x, y), ?_, ?_⟩
        · exact ⟨x, y, hx, hy, hDist, rfl⟩
        · exact ⟨x', y', hx', hy', hDist', hPair⟩
      · simp [hh, hk] at hTwo
    · simp [hh] at hTwo
  · rintro ⟨pair, hpair, hother⟩
    obtain ⟨x, y, hx, hy, hDist, hpEq⟩ := hpair
    obtain ⟨x', y', hx', hy', hDist', hqEq⟩ := hother
    have hh : IsOddSaturated G m h :=
      (exists_isOddEndpointPair_iff_isOddSaturated G m h).1
        ⟨pair, x, y, hx, hy, hDist, hpEq⟩
    have hk : IsOddSaturated G m k :=
      (exists_isOddEndpointPair_iff_isOddSaturated G m k).1
        ⟨pair, x', y', hx', hy', hDist', hqEq⟩
    simp only [hh, hk, and_self, if_true]
    exact
      (oddEndpointGramMatrix_eq_two_iff_unordered_endpoints
        G m Peven h k hx hy hDist hx' hy' hDist').2
          (hpEq.symm.trans hqEq)

/-! ## Completed term semantics -/

/-- Exact pointwise semantics of the completed supplied odd endpoint term,
uniformly including `m=0`. -/
theorem oddEndpointParabolicTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5) (Peven : Prefix G m 5)
    (qDist qGram : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (hqGram : CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
      oddEndpointGramMatrix G m)
    (h k : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddEndpointParabolicTerm m qDist qGram) h k =
      if CompletedOddSameEndpoints G m h k then 1 else 0 := by
  classical
  unfold oddEndpointParabolicTerm CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval, Matrix.add_apply, Matrix.sub_apply]
  rw [oddSaturationSelectorTerm_apply G m Pline qDist hqDist]
  have hValue :=
    maskedOddEndpointGramTerm_eq_two_iff_sameOddSaturatedEndpoints
      G m Pline Peven qDist qGram hqDist hqGram h k
  by_cases hsame : SameOddSaturatedEndpoints G m h k
  · have hTwo := hValue.2 hsame
    rw [if_pos hTwo]
    have hh :=
      sameOddSaturatedEndpoints_left_isOddSaturated G m hsame
    by_cases heq : h = k
    · subst k
      simp [hh, hsame, CompletedOddSameEndpoints, predicateMatrix]
    · simp [heq, hsame, CompletedOddSameEndpoints, predicateMatrix]
  · have hNotTwo :
        CoherentTerm.matrixEval (oddGraph G m).Adj
            (maskedOddEndpointGramTerm m qDist qGram) h k ≠ 2 := by
      exact fun hTwo ↦ hsame (hValue.1 hTwo)
    rw [if_neg hNotTwo]
    by_cases heq : h = k
    · subst k
      by_cases hh : IsOddSaturated G m h
      · simp [hh, hsame, CompletedOddSameEndpoints, predicateMatrix]
      · simp [hh, hsame, CompletedOddSameEndpoints, predicateMatrix]
    · simp [heq, hsame, CompletedOddSameEndpoints, predicateMatrix]

/-- Matrix-level semantics of the completed odd endpoint equivalence. -/
theorem oddEndpointParabolicTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5) (Peven : Prefix G m 5)
    (qDist qGram : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (hqGram : CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
      oddEndpointGramMatrix G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddEndpointParabolicTerm m qDist qGram) =
      predicateMatrix (CompletedOddSameEndpoints G m) := by
  ext h k
  rw [oddEndpointParabolicTerm_apply
    G m Pline Peven qDist qGram hqDist hqGram]
  simp [predicateMatrix]

/-! ## Equivalence-relation audit -/

/-- The completed semantic relation is an equivalence at every odd depth.
This is graph-only: no supplied term or degree prefix is required. -/
theorem completedOddSameEndpoints_equivalence
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Equivalence (CompletedOddSameEndpoints G m) := by
  constructor
  · intro h
    by_cases hSat : IsOddSaturated G m h
    · exact Or.inl
        (sameOddSaturatedEndpoints_refl_of_isOddSaturated G m hSat)
    · exact Or.inr ⟨rfl, hSat⟩
  · intro h k hhk
    rcases hhk with hsame | ⟨rfl, hNotSat⟩
    · exact Or.inl (sameOddSaturatedEndpoints_symm G m hsame)
    · exact Or.inr ⟨rfl, hNotSat⟩
  · intro h k l hhk hkl
    rcases hhk with hsameHK | hsingleHK
    · rcases hkl with hsameKL | hsingleKL
      · exact Or.inl
          (sameOddSaturatedEndpoints_trans G m hsameHK hsameKL)
      · rcases hsingleKL with ⟨rfl, hkNotSat⟩
        exact False.elim
          (hkNotSat
            (sameOddSaturatedEndpoints_right_isOddSaturated
              G m hsameHK))
    · rcases hsingleHK with ⟨rfl, hkNotSat⟩
      rcases hkl with hsameKL | ⟨rfl, _⟩
      · exact False.elim
          (hkNotSat
            (sameOddSaturatedEndpoints_left_isOddSaturated
              G m hsameKL))
      · exact Or.inr ⟨rfl, hkNotSat⟩

end ILGTower.OddEndpointParabolic
