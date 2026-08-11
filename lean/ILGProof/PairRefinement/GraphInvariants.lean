import ILGProof.PairRefinement.BridgeForward
import Mathlib.Combinatorics.SimpleGraph.Finite
import Mathlib.Data.Fintype.EquivFin

/-!
# Graph invariants visible to exact pair refinement

The directly-resolved-root argument at the end of Appendix A.1 uses that
pair refinement preserves graph order and the multiplicity of every vertex
degree.  This file derives both statements from the literal all-round
histogram definition; neither invariant is added to refinement equivalence as
an assumption.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v w

variable {X : Type u} {Y : Type v} {K : Type w}
variable [Fintype X] [Fintype Y]

/-- The multiplicity of a color is the cardinality of its fiber. -/
theorem pairColorMultiplicity_eq_card_fiber
    [DecidableEq K] (color : X -> X -> K) (gamma : K) :
    pairColorMultiplicity color gamma =
      Fintype.card {p : X × X // color p.1 p.2 = gamma} := by
  classical
  rw [pairColorMultiplicity, Fintype.card_subtype]

/-- Equality of every color multiplicity canonically gives an equivalence of
the two ordered-pair domains that preserves the literal color. -/
noncomputable def pairEquivOfColorMultiplicities
    [DecidableEq K]
    (colorX : X -> X -> K) (colorY : Y -> Y -> K)
    (h : forall gamma : K,
      pairColorMultiplicity colorX gamma =
        pairColorMultiplicity colorY gamma) :
    X × X ≃ Y × Y := by
  let f : X × X -> K := fun p => colorX p.1 p.2
  let g : Y × Y -> K := fun p => colorY p.1 p.2
  let fiberEquiv : forall gamma : K,
      {p : X × X // f p = gamma} ≃ {p : Y × Y // g p = gamma} :=
    fun gamma => Fintype.equivOfCardEq (by
      simpa [f, g, pairColorMultiplicity_eq_card_fiber] using h gamma)
  exact (Equiv.sigmaFiberEquiv f).symm |>.trans
    ((Equiv.sigmaCongrRight fiberEquiv).trans
      (Equiv.sigmaFiberEquiv g))

/-- The preceding ordered-pair equivalence preserves its literal color. -/
theorem pairEquivOfColorMultiplicities_color_eq
    [DecidableEq K]
    (colorX : X -> X -> K) (colorY : Y -> Y -> K)
    (h : forall gamma : K,
      pairColorMultiplicity colorX gamma =
        pairColorMultiplicity colorY gamma)
    (p : X × X) :
    colorY (pairEquivOfColorMultiplicities colorX colorY h p).1
        (pairEquivOfColorMultiplicities colorX colorY h p).2 =
      colorX p.1 p.2 := by
  let f : X × X -> K := fun q => colorX q.1 q.2
  let g : Y × Y -> K := fun q => colorY q.1 q.2
  let fiberEquiv : forall gamma : K,
      {q : X × X // f q = gamma} ≃ {q : Y × Y // g q = gamma} :=
    fun gamma => Fintype.equivOfCardEq (by
      simpa [f, g, pairColorMultiplicity_eq_card_fiber] using h gamma)
  change g (fiberEquiv (f p) ⟨p, rfl⟩) = f p
  exact (fiberEquiv (f p) ⟨p, rfl⟩).property

/-- At any exact-refinement round, equal histograms yield a color-preserving
equivalence of all ordered pairs. -/
noncomputable def exactRoundPairEquiv
    [DecidableEq K]
    {initialX : X -> X -> K} {initialY : Y -> Y -> K}
    (hWL : PairFWLEquivalent initialX initialY) (s : Nat) :
    X × X ≃ Y × Y :=
  pairEquivOfColorMultiplicities
    (iteratedExactRefinement initialX s)
    (iteratedExactRefinement initialY s) (hWL s)

@[simp]
theorem exactRoundPairEquiv_color_eq
    [DecidableEq K]
    {initialX : X -> X -> K} {initialY : Y -> Y -> K}
    (hWL : PairFWLEquivalent initialX initialY) (s : Nat)
    (p : X × X) :
    iteratedExactRefinement initialY s
        (exactRoundPairEquiv hWL s p).1
        (exactRoundPairEquiv hWL s p).2 =
      iteratedExactRefinement initialX s p.1 p.2 :=
  pairEquivOfColorMultiplicities_color_eq _ _ (hWL s) p

/-- A vertex is canonically equivalent to an ordered diagonal pair. -/
def diagonalPairEquiv (Z : Type*) :
    Z ≃ {p : Z × Z // p.1 = p.2} where
  toFun z := ⟨(z, z), rfl⟩
  invFun p := p.1.1
  left_inv _ := rfl
  right_inv p := by
    apply Subtype.ext
    exact Prod.ext rfl p.2

/-- The round-one signature records a diagonal vertex's degree as the
multiplicity of the token `(adjacent, adjacent)`. -/
def roundOneAdjacentTokenCount
    (gamma : IteratedExactColor GraphInitialColor 1) : Nat :=
  gamma.2.count (.adjacent, .adjacent)

theorem roundOneAdjacentTokenCount_diagonal
    (G : SimpleGraph X) [DecidableRel G.Adj] (x : X) :
    roundOneAdjacentTokenCount
        (iteratedExactRefinement (graphInitialColor G) 1 x x) =
      G.degree x := by
  classical
  simp only [roundOneAdjacentTokenCount, iteratedExactRefinement,
    exactJointRefinement]
  rw [replacementTokenMultiset_count]
  simp only [IteratedExactColor]
  unfold tokenMultiplicity
  simpa only [graphInitialColor_eq_adjacent_iff, G.adj_comm,
    and_self, ← G.neighborFinset_eq_filter] using
    G.card_neighborFinset_eq_degree x

/-- The color-preserving round equivalence carries diagonal ordered pairs
exactly to diagonal ordered pairs. -/
theorem exactGraphRoundPairEquiv_diagonal_iff
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hWL : ExactGraphPairRefinementEquivalent G H)
    (s : Nat) (p : X × X) :
    (exactRoundPairEquiv hWL s p).1 =
        (exactRoundPairEquiv hWL s p).2 ↔
      p.1 = p.2 := by
  have hround := exactRoundPairEquiv_color_eq hWL s p
  have hinitial := congrArg (initialComponent s) hround
  have hcolor : graphInitialColor H
        (exactRoundPairEquiv hWL s p).1
        (exactRoundPairEquiv hWL s p).2 =
      graphInitialColor G p.1 p.2 := by
    simpa only [initialComponent_iteratedExactRefinement] using hinitial
  calc
    (exactRoundPairEquiv hWL s p).1 =
          (exactRoundPairEquiv hWL s p).2 ↔
        graphInitialColor H (exactRoundPairEquiv hWL s p).1
            (exactRoundPairEquiv hWL s p).2 = .diagonal :=
      (graphInitialColor_eq_diagonal_iff H _ _).symm
    _ ↔ graphInitialColor G p.1 p.2 = .diagonal := by rw [hcolor]
    _ ↔ p.1 = p.2 := graphInitialColor_eq_diagonal_iff G _ _

/-- Exact pair-refinement equivalence canonically restricts at round one to
an equivalence of the two vertex sets. -/
noncomputable def graphVertexEquiv
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hWL : ExactGraphPairRefinementEquivalent G H) : X ≃ Y :=
  (diagonalPairEquiv X).trans <|
    ((exactRoundPairEquiv hWL 1).subtypeEquiv fun p =>
      (exactGraphRoundPairEquiv_diagonal_iff G H hWL 1 p).symm) |>.trans
        (diagonalPairEquiv Y).symm

/-- On a diagonal pair, the round-one pair equivalence is the diagonal pair
of the induced vertex equivalence. -/
theorem exactRoundPairEquiv_diagonal_eq
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hWL : ExactGraphPairRefinementEquivalent G H) (x : X) :
    exactRoundPairEquiv hWL 1 (x, x) =
      (graphVertexEquiv G H hWL x, graphVertexEquiv G H hWL x) := by
  apply Prod.ext
  · rfl
  · exact
      ((exactGraphRoundPairEquiv_diagonal_iff G H hWL 1 (x, x)).mpr rfl).symm

/-- The induced vertex equivalence preserves every vertex degree. -/
theorem graphVertexEquiv_degree_eq
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hWL : ExactGraphPairRefinementEquivalent G H) (x : X) :
    H.degree (graphVertexEquiv G H hWL x) = G.degree x := by
  have hcolor := exactRoundPairEquiv_color_eq hWL 1 (x, x)
  rw [exactRoundPairEquiv_diagonal_eq G H hWL x] at hcolor
  calc
    H.degree (graphVertexEquiv G H hWL x) =
        roundOneAdjacentTokenCount
          (iteratedExactRefinement (graphInitialColor H) 1
            (graphVertexEquiv G H hWL x)
            (graphVertexEquiv G H hWL x)) :=
      (roundOneAdjacentTokenCount_diagonal H
        (graphVertexEquiv G H hWL x)).symm
    _ = roundOneAdjacentTokenCount
          (iteratedExactRefinement (graphInitialColor G) 1 x x) :=
      congrArg roundOneAdjacentTokenCount hcolor
    _ = G.degree x := roundOneAdjacentTokenCount_diagonal G x

/-- Multiplicity of vertices having degree `d`. -/
def degreeMultiplicity (G : SimpleGraph X) [DecidableRel G.Adj]
    (d : Nat) : Nat :=
  ((Finset.univ : Finset X).filter fun x => G.degree x = d).card

/-- Graph isomorphisms preserve the multiplicity of every vertex degree. -/
theorem degreeMultiplicity_eq_of_iso
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (e : G ≃g H) (d : Nat) :
    degreeMultiplicity G d = degreeMultiplicity H d := by
  classical
  let f : {x : X // G.degree x = d} ≃ {y : Y // H.degree y = d} :=
    e.toEquiv.subtypeEquiv fun x => by
      change G.degree x = d ↔ H.degree (e x) = d
      rw [e.degree_eq x]
  unfold degreeMultiplicity
  rw [← Fintype.card_subtype, ← Fintype.card_subtype]
  exact Fintype.card_congr f

/-- Pair refinement preserves graph order. -/
theorem card_eq_of_exactGraphPairRefinementEquivalent
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hWL : ExactGraphPairRefinementEquivalent G H) :
    Fintype.card X = Fintype.card Y :=
  Fintype.card_congr (graphVertexEquiv G H hWL)

/-- Pair refinement preserves the multiplicity of every vertex degree. -/
theorem degreeMultiplicity_eq_of_exactGraphPairRefinementEquivalent
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hWL : ExactGraphPairRefinementEquivalent G H) (d : Nat) :
    degreeMultiplicity G d = degreeMultiplicity H d := by
  classical
  let e : {x : X // G.degree x = d} ≃ {y : Y // H.degree y = d} :=
    (graphVertexEquiv G H hWL).subtypeEquiv fun x => by
      rw [graphVertexEquiv_degree_eq G H hWL x]
  unfold degreeMultiplicity
  rw [← Fintype.card_subtype, ← Fintype.card_subtype]
  exact Fintype.card_congr e

end ILGProof.PairRefinement
