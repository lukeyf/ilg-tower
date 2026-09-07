import ILGTower.Algebra.ForwardIncidence
import ILGTower.Algebra.CoherentTerm

/-!
# Internal-edge selection and exact four-parent transport

This is the general internal-edge operation used on the two odd-anchor
sorts.  It proves the value-four selector from an arbitrary supported
parabolic, the value-two selector for a selected collection of its classes,
and cancellation of the four ordinary endpoint pairs for any constant
rectangular block.  No class-size regularity is needed.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.InternalClassLift

open scoped BigOperators
open ILGProof.PairRefinement.StablePairPartition
open ILGProof.BackwardTransfer
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.ForwardIncidence

universe u v
variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable {C : Type v} [DecidableEq C]

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance lineAdjDecidable : DecidableRel G.lineGraph.Adj := Classical.decRel _

def ClassRelation (Selected : X → Prop) (classOf : X → C) (x y : X) : Prop :=
  Selected x ∧ Selected y ∧ classOf x = classOf y

def InternalAt (Selected : X → Prop) (classOf : X → C)
    (c : C) (e : G.edgeSet) : Prop :=
  ∀ x ∈ e.1, Selected x ∧ classOf x = c

def Internal (Selected : X → Prop) (classOf : X → C) (e : G.edgeSet) : Prop :=
  ∃ c, InternalAt G Selected classOf c e

theorem gram_diag_eq_four_iff
    (Selected : X → Prop) (classOf : X → C) (e : G.edgeSet) :
    forwardIncidenceLift G (predicateMatrix (ClassRelation Selected classOf)) e e = 4 ↔
      Internal G Selected classOf e := by
  rw [forwardIncidenceLift_predicateMatrix_eq_four_iff]
  constructor
  · intro hall
    refine ⟨classOf e.1.out.1, ?_⟩
    intro x hx
    exact ⟨(hall x hx x hx).1, (hall x hx _ (Sym2.out_fst_mem e.1)).2.2⟩
  · rintro ⟨c, hc⟩ x hx y hy
    exact ⟨(hc x hx).1, (hc y hy).1, (hc x hx).2.trans (hc y hy).2.symm⟩

/-- Every simple-graph edge contributes four ordered endpoint pairs. -/
theorem quarter_forward_apply_of_constant
    (M : Matrix X X ℝ) (e f : G.edgeSet) (a : ℝ)
    (hM : ∀ x ∈ e.1, ∀ y ∈ f.1, M x y = a) :
    (4 : ℝ)⁻¹ * forwardIncidenceLift G M e f = a := by
  rw [forwardIncidenceLift_apply_eq_endpointPairSum]
  have hsum : (∑ p ∈ endpointPairs G e f, M p.1 p.2) =
      ∑ _p ∈ endpointPairs G e f, a := by
    apply Finset.sum_congr rfl
    intro p hp
    have hmem := (mem_endpointPairs_iff G e f p.1 p.2).mp hp
    exact hM _ hmem.1 _ hmem.2
  rw [hsum]
  simp [card_endpointPairs]

/-- A diagonal selector counts the two parents of an internal edge. -/
theorem forward_diagonal_apply_of_internal
    (Selected : X → Prop) (classOf : X → C) (Chosen : C → Prop)
    (c : C) (e : G.edgeSet) (he : InternalAt G Selected classOf c e) :
    forwardIncidenceLift G
      (fun x y ↦ if x = y ∧ Selected x ∧ Chosen (classOf x) then 1 else 0) e e =
        if Chosen c then 2 else 0 := by
  rw [forwardIncidenceLift_apply_eq_endpointPairSum]
  unfold endpointPairs edgeEndpointPairs
  rw [Finset.sum_product]
  have hrow (x : X) (hx : x ∈ e.1.toFinset) :
      (∑ y ∈ e.1.toFinset,
        if x = y ∧ Selected x ∧ Chosen (classOf x) then (1 : ℝ) else 0) =
        if Chosen c then 1 else 0 := by
    have hxe : x ∈ e.1 := Sym2.mem_toFinset.mp hx
    have hclass := (he x hxe).2
    by_cases hc : Chosen c
    · simp only [hclass, (he x hxe).1, hc, and_true,
        Finset.sum_ite_eq, hx, if_pos]
    · simp [hclass, hc]
  have hsum : (∑ x ∈ e.1.toFinset, ∑ y ∈ e.1.toFinset,
      if x = y ∧ Selected x ∧ Chosen (classOf x) then (1 : ℝ) else 0) =
      ∑ _x ∈ e.1.toFinset, if Chosen c then (1 : ℝ) else 0 := by
    apply Finset.sum_congr rfl
    exact hrow
  rw [hsum]
  have hcard : e.1.toFinset.card = 2 :=
    Sym2.card_toFinset_of_not_isDiag _ (G.not_isDiag_of_mem_edgeSet e.2)
  by_cases hc : Chosen c <;> simp [hc, hcard]

def internalSelectorTerm (qGram : CoherentTerm) : CoherentTerm :=
  .hadamard .identity (CoherentTerm.valueSelector 4 qGram)

/-- Explicit coherent provenance of the internal-edge domain from a shared
forward-Gram term. -/
theorem internalSelectorTerm_apply
    (Selected : X → Prop) (classOf : X → C)
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.lineGraph.Adj qGram =
      forwardIncidenceLift G (predicateMatrix (ClassRelation Selected classOf)))
    (e f : G.edgeSet) :
    CoherentTerm.matrixEval G.lineGraph.Adj (internalSelectorTerm qGram) e f =
      if e = f ∧ Internal G Selected classOf e then 1 else 0 := by
  unfold internalSelectorTerm CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply, hq, predicateMatrix]
  by_cases hef : e = f
  · subst f
    simp [gram_diag_eq_four_iff]
  · simp [hef]

def quarterLiftTerm (qLeft qGram qRight : CoherentTerm) : CoherentTerm :=
  .scalar ((4 : ℝ)⁻¹) (.mul (.mul qLeft qGram) qRight)

/-- The actual supported four-parent lift has the unchanged old block value.
The source and target selectors can be any diagonal domains. -/
theorem quarterLiftTerm_apply
    (Left Right : G.edgeSet → Prop) (M : Matrix X X ℝ)
    (qLeft qGram qRight : CoherentTerm)
    (hqLeft : ∀ e f, CoherentTerm.matrixEval G.lineGraph.Adj qLeft e f =
      if e = f ∧ Left e then 1 else 0)
    (hqRight : ∀ e f, CoherentTerm.matrixEval G.lineGraph.Adj qRight e f =
      if e = f ∧ Right e then 1 else 0)
    (hqGram : CoherentTerm.matrixEval G.lineGraph.Adj qGram = forwardIncidenceLift G M)
    (e f : G.edgeSet) (a : ℝ)
    (hM : ∀ x ∈ e.1, ∀ y ∈ f.1, M x y = a) :
    CoherentTerm.matrixEval G.lineGraph.Adj (quarterLiftTerm qLeft qGram qRight) e f =
      if Left e ∧ Right f then a else 0 := by
  unfold quarterLiftTerm
  simp only [CoherentTerm.matrixEval, Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply]
  simp_rw [hqLeft, hqRight]
  have hRightCond (x : G.edgeSet) :
      (x = f ∧ Right x) ↔ (x = f ∧ Right f) := by aesop
  simp_rw [hRightCond]
  by_cases hLeft : Left e
  · by_cases hRight : Right f
    · simp [hLeft, hRight, hqGram,
        quarter_forward_apply_of_constant G M e f a hM]
    · simp [hLeft, hRight]
  · simp [hLeft]

def internalClass (classOf : X → C) (e : G.edgeSet) : C :=
  classOf e.1.out.1

theorem internalAt_internalClass
    (Selected : X → Prop) (classOf : X → C) (e : G.edgeSet)
    (he : Internal G Selected classOf e) :
    InternalAt G Selected classOf (internalClass G classOf e) e := by
  obtain ⟨c, hc⟩ := he
  have hclass := (hc e.1.out.1 (Sym2.out_fst_mem e.1)).2
  simpa only [internalClass, hclass] using hc

def internalParabolicTerm (qGram : CoherentTerm) : CoherentTerm :=
  quarterLiftTerm (internalSelectorTerm qGram) qGram (internalSelectorTerm qGram)

/-- The same explicit Gram also constructs the entire internal-class
parabolic, including zero entries outside the selected domain. -/
theorem internalParabolicTerm_apply
    (Selected : X → Prop) (classOf : X → C)
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.lineGraph.Adj qGram =
      forwardIncidenceLift G (predicateMatrix (ClassRelation Selected classOf)))
    (e f : G.edgeSet) :
    CoherentTerm.matrixEval G.lineGraph.Adj (internalParabolicTerm qGram) e f =
      if Internal G Selected classOf e ∧ Internal G Selected classOf f ∧
        internalClass G classOf e = internalClass G classOf f then 1 else 0 := by
  unfold internalParabolicTerm
  by_cases he : Internal G Selected classOf e
  · by_cases hf : Internal G Selected classOf f
    · have hAtE := internalAt_internalClass G Selected classOf e he
      have hAtF := internalAt_internalClass G Selected classOf f hf
      have hM : ∀ x ∈ e.1, ∀ y ∈ f.1,
          predicateMatrix (ClassRelation Selected classOf) x y =
            if internalClass G classOf e = internalClass G classOf f then (1 : ℝ) else 0 := by
        intro x hx y hy
        simp [predicateMatrix, ClassRelation, (hAtE x hx).1, (hAtF y hy).1,
          (hAtE x hx).2, (hAtF y hy).2]
      rw [quarterLiftTerm_apply G (Internal G Selected classOf) (Internal G Selected classOf)
        _ _ _ _ (internalSelectorTerm_apply G Selected classOf qGram hq)
        (internalSelectorTerm_apply G Selected classOf qGram hq) hq e f _ hM]
      simp [he, hf]
    · unfold quarterLiftTerm
      simp only [CoherentTerm.matrixEval, Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply]
      simp_rw [internalSelectorTerm_apply G Selected classOf qGram hq]
      have hfCond (z : G.edgeSet) : ¬ (z = f ∧ Internal G Selected classOf z) := by
        rintro ⟨rfl, h⟩
        exact hf h
      simp [hfCond, hf]
  · unfold quarterLiftTerm
    simp only [CoherentTerm.matrixEval, Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply]
    simp_rw [internalSelectorTerm_apply G Selected classOf qGram hq]
    simp [he]

def selectedInternalTerm (qInternal qChosenGram : CoherentTerm) : CoherentTerm :=
  .hadamard qInternal (.hadamard .identity (CoherentTerm.valueSelector 2 qChosenGram))

/-- The value-two diagonal keeps exactly the internal edges of chosen
classes.  This is the odd input-domain lift used after deleting padding. -/
theorem selectedInternalTerm_apply
    (Selected : X → Prop) (classOf : X → C) (Chosen : C → Prop)
    (qInternal qChosenGram : CoherentTerm)
    (hqInternal : ∀ e f, CoherentTerm.matrixEval G.lineGraph.Adj qInternal e f =
      if e = f ∧ Internal G Selected classOf e then 1 else 0)
    (hqChosen : CoherentTerm.matrixEval G.lineGraph.Adj qChosenGram =
      forwardIncidenceLift G
        (fun x y ↦ if x = y ∧ Selected x ∧ Chosen (classOf x) then 1 else 0))
    (e f : G.edgeSet) :
    CoherentTerm.matrixEval G.lineGraph.Adj (selectedInternalTerm qInternal qChosenGram) e f =
      if e = f ∧ Internal G Selected classOf e ∧ Chosen (internalClass G classOf e)
      then 1 else 0 := by
  unfold selectedInternalTerm CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply, hqInternal, hqChosen, predicateMatrix]
  by_cases hef : e = f
  · subst f
    by_cases he : Internal G Selected classOf e
    · rw [forward_diagonal_apply_of_internal G Selected classOf Chosen
        (internalClass G classOf e) e (internalAt_internalClass G Selected classOf e he)]
      by_cases hc : Chosen (internalClass G classOf e) <;> simp [he, hc]
    · simp [he]
  · simp [hef]

end ILGTower.Algebra.InternalClassLift
