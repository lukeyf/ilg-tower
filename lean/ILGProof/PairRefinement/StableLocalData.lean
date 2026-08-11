import ILGProof.PairRefinement.FiberTransport
import ILGProof.PairRefinement.LevelSetTransport
import Mathlib.Data.Multiset.Fintype

/-!
# Local common-neighbor data carried by stable relations

For an adjacency predicate compatible with a stable pair partition, the
number of common neighbors of `(x,y)` is constant on every stable relation:
it is the `(x,y)` entry of the square of the adjacency matrix.  This module
records that fact and proves that a basis-algebra bridge transports the
resulting integer attached to each relation color.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

namespace ILGProof.PairRefinement

/-- Number of intermediate points adjacent from `x` and into `y`. -/
def pairCommonNeighborCount
    {X : Type*} [Fintype X]
    (adj : X → X → Prop) [DecidableRel adj] (x y : X) : Nat :=
  (Finset.univ.filter fun z => adj x z ∧ adj z y).card

namespace StablePairPartition

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- Whether the representative of a stable relation satisfies a prescribed
compatible pair predicate. -/
def IsPredicateColor
    (P : StablePairPartition X C) (q : X → X → Prop) (rho : C) : Prop :=
  q (P.representative rho).1 (P.representative rho).2

/-- A compatible predicate holds at a pair exactly when it holds at the
representative of the pair's stable color. -/
theorem predicate_iff_isPredicateColor
    (P : StablePairPartition X C) (q : X → X → Prop)
    (hq : PairPredicateCompatible P q) (x y : X) :
    q x y ↔ P.IsPredicateColor q (P.color x y) := by
  unfold IsPredicateColor
  exact hq.iff_of_color_eq
    (P.color_representative (P.color x y)).symm

/-- The number of common neighbors attached to a stable relation color. -/
noncomputable def relationCommonNeighborCount
    (P : StablePairPartition X C) (adj : X → X → Prop)
    [DecidableRel adj] (rho : C) : Nat :=
  pairCommonNeighborCount adj
    (P.representative rho).1 (P.representative rho).2

/-- Squaring the `0`--`1` predicate matrix counts common neighbors. -/
theorem predicateMatrix_mul_self_apply
    (adj : X → X → Prop) [DecidableRel adj] (x y : X) :
    (predicateMatrix adj * predicateMatrix adj) x y =
      (pairCommonNeighborCount adj x y : Real) := by
  classical
  rw [Matrix.mul_apply]
  unfold pairCommonNeighborCount predicateMatrix
  trans ∑ z : X, if adj x z ∧ adj z y then (1 : Real) else 0
  · apply Finset.sum_congr rfl
    intro z _
    by_cases hxz : adj x z <;> by_cases hzy : adj z y <;>
      simp [hxz, hzy]
  · exact Finset.sum_boole (R := Real)
      (fun z : X => adj x z ∧ adj z y) Finset.univ

/-- Common-neighbor counts are constant on each stable relation. -/
theorem commonNeighborCount_eq_relationCommonNeighborCount
    (P : StablePairPartition X C) (adj : X → X → Prop)
    [DecidableRel adj] (hAdj : AdjacencyCompatible P adj)
    {x y : X} (rho : C) (hxy : P.color x y = rho) :
    pairCommonNeighborCount adj x y =
      P.relationCommonNeighborCount adj rho := by
  classical
  let A : Matrix X X Real := predicateMatrix adj
  have hA : A ∈ P.coherentAlgebra :=
    P.adjacencyMatrix_mem_coherentAlgebra adj hAdj
  have hAA : A * A ∈ P.coherentAlgebra :=
    P.coherentAlgebra_mul_mem hA hA
  have hentry :
      (A * A) x y =
        (A * A) (P.representative rho).1 (P.representative rho).2 :=
    P.coherentAlgebra_entry_eq_of_color_eq hAA
      (hxy.trans (P.color_representative rho).symm)
  rw [predicateMatrix_mul_self_apply,
    predicateMatrix_mul_self_apply] at hentry
  exact_mod_cast hentry

variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {adjX : X → X → Prop} {adjY : Y → Y → Prop}
variable [DecidableRel adjX] [DecidableRel adjY]
variable {e : C ≃ D}

/-- The operation-preserving basis bridge transports the common-neighbor
integer attached to every stable relation. -/
theorem BasisAlgebraBridge.map_relationCommonNeighborCount
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    Q.relationCommonNeighborCount adjY (e rho) =
      P.relationCommonNeighborCount adjX rho := by
  classical
  let AP : P.coherentAlgebra :=
    P.coherentPredicate adjX
  let AQ : Q.coherentAlgebra :=
    Q.coherentPredicate adjY
  let SP : P.coherentAlgebra := P.coherentMultiplication AP AP
  let SQ : Q.coherentAlgebra := Q.coherentMultiplication AQ AQ
  have hA : basisLinearEquiv P Q e AP = AQ := by
    simpa [AP, AQ] using B.map_adjacency
  have hS : basisLinearEquiv P Q e SP = SQ := by
    calc
      basisLinearEquiv P Q e SP =
          Q.coherentMultiplication (basisLinearEquiv P Q e AP)
            (basisLinearEquiv P Q e AP) := B.map_mul AP AP
      _ = SQ := by rw [hA]
  have hvalue := P.basisLinearEquiv_representative_value Q e SP rho
  rw [hS] at hvalue
  change
    ((AQ : Matrix Y Y Real) * (AQ : Matrix Y Y Real))
        (Q.representative (e rho)).1 (Q.representative (e rho)).2 =
      ((AP : Matrix X X Real) * (AP : Matrix X X Real))
        (P.representative rho).1 (P.representative rho).2 at hvalue
  rw [show (AQ : Matrix Y Y Real) = predicateMatrix adjY by
      exact Q.coherentPredicate_coe adjY B.adjacencyCompatibleQ,
    show (AP : Matrix X X Real) = predicateMatrix adjX by
      exact P.coherentPredicate_coe adjX B.adjacencyCompatibleP] at hvalue
  rw [predicateMatrix_mul_self_apply,
    predicateMatrix_mul_self_apply] at hvalue
  exact_mod_cast hvalue

/-- Compatibility and the bridge transport whether a relation is supported
on the named predicate. -/
theorem BasisAlgebraBridge.isPredicateColor_iff
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    P.IsPredicateColor adjX rho ↔ Q.IsPredicateColor adjY (e rho) :=
  B.adjacencyRepresentative_iff rho

section LocalMultiset

variable {Z E : Type*} [Fintype Z] [Fintype E] [DecidableEq E]

/-- A finite multiset can be decomposed into the fibers of any finite
labeling map. -/
theorem finset_map_eq_sum_replicate_fibers
    (s : Finset Z) (f : Z → E) :
    s.1.map f =
      ∑ a : E, Multiset.replicate ((s.filter fun z => f z = a).card) a := by
  classical
  ext a
  rw [Multiset.count_map]
  have hcountSum :
      Multiset.count a
          (∑ b : E,
            Multiset.replicate ((s.filter fun z => f z = b).card) b) =
        ∑ b : E,
          Multiset.count a
            (Multiset.replicate ((s.filter fun z => f z = b).card) b) := by
    exact map_sum (Multiset.countAddMonoidHom a) _ Finset.univ
  rw [hcountSum]
  simp only [Multiset.count_replicate]
  rw [Fintype.sum_ite_eq']
  congr 1
  rw [← Finset.filter_val]
  apply Multiset.filter_congr
  intro z _
  exact eq_comm

/-- Mapping a value that is constant on each label fiber produces the sum
of the corresponding replicated fiber values. -/
theorem finset_map_eq_sum_replicate_of_fiber_constant
    (s : Finset Z) (f : Z → E) (v : Z → Nat) (r : E → Nat)
    (hv : ∀ z ∈ s, v z = r (f z)) :
    s.1.map v =
      ∑ a : E,
        Multiset.replicate ((s.filter fun z => f z = a).card) (r a) := by
  classical
  calc
    s.1.map v = s.1.map (fun z => r (f z)) := by
      apply Multiset.map_congr rfl
      intro z hz
      exact hv z (by simpa using hz)
    _ = (s.1.map f).map r := by simp [Multiset.map_map]
    _ = (∑ a : E,
          Multiset.replicate ((s.filter fun z => f z = a).card) a).map r := by
      rw [finset_map_eq_sum_replicate_fibers]
    _ = ∑ a : E,
          Multiset.replicate ((s.filter fun z => f z = a).card) (r a) := by
      have hmapSum : ∀ t : Finset E,
          (∑ a ∈ t,
              Multiset.replicate ((s.filter fun z => f z = a).card) a).map r =
            ∑ a ∈ t,
              Multiset.replicate ((s.filter fun z => f z = a).card) (r a) := by
        intro t
        induction t using Finset.induction_on with
        | empty => simp
        | @insert a t ha ih =>
            simp [ha, ih, Multiset.map_add, Multiset.map_replicate]
      simpa using hmapSum Finset.univ

end LocalMultiset

variable {X C : Type*} [Fintype X] [Fintype C] [DecidableEq C]

/-- The multiset of common-neighbor counts seen from all `adj`-neighbors of
`x`. -/
def localCommonNeighborMultiset
    (adj : X → X → Prop) [DecidableRel adj] (x : X) : Multiset Nat :=
  ((Finset.univ.filter fun y => adj x y).1.map fun y =>
    pairCommonNeighborCount adj x y)

/-- The same local multiset reconstructed only from stable-relation data at
a prescribed diagonal color. -/
noncomputable def stableLocalMultiset
    (P : StablePairPartition X C) (adj : X → X → Prop)
    [DecidableRel adj] (alpha : C) : Multiset Nat :=
  ∑ rho : C,
    (@ite (Multiset Nat)
      (P.IsPredicateColor adj rho ∧ P.sourceColor rho = alpha)
      (Classical.propDecidable _)
      (Multiset.replicate (P.outValency rho)
        (P.relationCommonNeighborCount adj rho))
      0)

/-- The number of neighbors of `x` carrying color `rho` is the relation's
out-valency exactly for adjacent relations leaving the diagonal fiber of
`x`, and is zero otherwise. -/
theorem neighbor_colorFiber_card
    (P : StablePairPartition X C) (adj : X → X → Prop)
    [DecidableRel adj]
    (hEq : EqualityCompatible P) (hAdj : AdjacencyCompatible P adj)
    (hSwap : SwapCompatible P) (x : X) (rho : C) :
    (((Finset.univ.filter fun y => adj x y).filter fun y =>
      P.color x y = rho).card) =
      (@ite Nat
        (P.IsPredicateColor adj rho ∧
          P.sourceColor rho = P.vertexColor x)
        (Classical.propDecidable _)
        (P.outValency rho)
        0) := by
  classical
  by_cases hgood : P.IsPredicateColor adj rho ∧
      P.sourceColor rho = P.vertexColor x
  · rw [if_pos hgood]
    have hfinset :
        (Finset.univ.filter fun y => adj x y).filter
            (fun y => P.color x y = rho) =
          Finset.univ.filter fun y => P.color x y = rho := by
      ext y
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      constructor
      · exact fun h => h.2
      · intro hcolor
        refine ⟨?_, hcolor⟩
        apply (P.predicate_iff_isPredicateColor adj hAdj x y).mpr
        simpa only [hcolor] using hgood.1
    rw [hfinset]
    symm
    apply P.outValency_eq_card hSwap rho x
    exact hgood.2.symm
  · rw [if_neg hgood]
    apply Finset.card_eq_zero.mpr
    apply Finset.eq_empty_of_forall_notMem
    intro y hy
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy
    apply hgood
    refine ⟨?_, ?_⟩
    · have hp := (P.predicate_iff_isPredicateColor adj hAdj x y).mp hy.1
      simpa only [hy.2] using hp
    · have hsource := P.sourceColor_color hEq x y
      simpa only [hy.2, vertexColor] using hsource

/-- The local common-neighbor multiset is completely reconstructed from the
stable diagonal color, adjacent relation labels, their out-valencies, and
the common-neighbor integer on each relation. -/
theorem localCommonNeighborMultiset_eq_stableLocalMultiset
    (P : StablePairPartition X C) (adj : X → X → Prop)
    [DecidableRel adj]
    (hEq : EqualityCompatible P) (hAdj : AdjacencyCompatible P adj)
    (hSwap : SwapCompatible P) (x : X) :
    localCommonNeighborMultiset adj x =
      P.stableLocalMultiset adj (P.vertexColor x) := by
  classical
  let s := Finset.univ.filter fun y => adj x y
  let f : X → C := fun y => P.color x y
  let v : X → Nat := fun y => pairCommonNeighborCount adj x y
  let r : C → Nat := fun rho => P.relationCommonNeighborCount adj rho
  have hv : ∀ y ∈ s, v y = r (f y) := by
    intro y _
    exact P.commonNeighborCount_eq_relationCommonNeighborCount
      adj hAdj (f y) rfl
  rw [show localCommonNeighborMultiset adj x = s.1.map v by rfl]
  rw [finset_map_eq_sum_replicate_of_fiber_constant s f v r hv]
  unfold stableLocalMultiset
  apply Finset.sum_congr rfl
  intro rho _
  rw [neighbor_colorFiber_card P adj hEq hAdj hSwap x rho]
  by_cases hgood : P.IsPredicateColor adj rho ∧
    P.sourceColor rho = P.vertexColor x <;> simp [hgood, r]

/-- Vertices in one diagonal stable fiber have the same local
common-neighbor multiset. -/
theorem localCommonNeighborMultiset_eq_of_vertexColor_eq
    (P : StablePairPartition X C) (adj : X → X → Prop)
    [DecidableRel adj]
    (hEq : EqualityCompatible P) (hAdj : AdjacencyCompatible P adj)
    (hSwap : SwapCompatible P) {x y : X}
    (hcolor : P.vertexColor x = P.vertexColor y) :
    localCommonNeighborMultiset adj x =
      localCommonNeighborMultiset adj y := by
  rw [P.localCommonNeighborMultiset_eq_stableLocalMultiset
      adj hEq hAdj hSwap x,
    P.localCommonNeighborMultiset_eq_stableLocalMultiset
      adj hEq hAdj hSwap y,
    hcolor]

variable {adj : X → X → Prop} [DecidableRel adj]
variable {Y D : Type*} [Fintype Y] [Fintype D] [DecidableEq D]
variable {P : StablePairPartition X C}
variable {Q : StablePairPartition Y D}
variable {adjY : Y → Y → Prop} [DecidableRel adjY]
variable {e : C ≃ D}

/-- The stable reconstruction of the local common-neighbor multiset is
transported fiber by fiber by the basis-algebra bridge. -/
theorem BasisAlgebraBridge.map_stableLocalMultiset
    (B : BasisAlgebraBridge P Q adj adjY e) (alpha : C) :
    Q.stableLocalMultiset adjY (e alpha) =
      P.stableLocalMultiset adj alpha := by
  classical
  unfold stableLocalMultiset
  symm
  apply Fintype.sum_equiv e
  intro rho
  have hpred := B.isPredicateColor_iff rho
  have hsource := B.map_sourceColor rho
  have hout := B.map_outValency rho
  have hcommon := B.map_relationCommonNeighborCount rho
  by_cases hgood : P.IsPredicateColor adj rho ∧
      P.sourceColor rho = alpha
  · have hgoodQ : Q.IsPredicateColor adjY (e rho) ∧
        Q.sourceColor (e rho) = e alpha := by
      exact ⟨hpred.mp hgood.1, hsource ▸ congrArg e hgood.2⟩
    simp [hgood, hgoodQ, hout, hcommon]
  · have hgoodQ : ¬(Q.IsPredicateColor adjY (e rho) ∧
        Q.sourceColor (e rho) = e alpha) := by
      rintro ⟨hq, hs⟩
      apply hgood
      refine ⟨hpred.mpr hq, ?_⟩
      apply e.injective
      rw [hsource]
      exact hs
    simp [hgood, hgoodQ]

/-- Consequently, vertices in corresponding diagonal fibers have identical
local common-neighbor multisets. -/
theorem BasisAlgebraBridge.localCommonNeighborMultiset_eq
    (B : BasisAlgebraBridge P Q adj adjY e)
    (x : X) (y : Y)
    (hfiber : e (P.vertexColor x) = Q.vertexColor y) :
    localCommonNeighborMultiset adj x =
      localCommonNeighborMultiset adjY y := by
  calc
    localCommonNeighborMultiset adj x =
        P.stableLocalMultiset adj (P.vertexColor x) :=
      P.localCommonNeighborMultiset_eq_stableLocalMultiset adj
        B.equalityCompatibleP B.adjacencyCompatibleP
        B.swapCompatibleP x
    _ = Q.stableLocalMultiset adjY (e (P.vertexColor x)) :=
      (B.map_stableLocalMultiset (P.vertexColor x)).symm
    _ = Q.stableLocalMultiset adjY (Q.vertexColor y) := by rw [hfiber]
    _ = localCommonNeighborMultiset adjY y :=
      (Q.localCommonNeighborMultiset_eq_stableLocalMultiset adjY
        B.equalityCompatibleQ B.adjacencyCompatibleQ
        B.swapCompatibleQ y).symm

end StablePairPartition
end ILGProof.PairRefinement
