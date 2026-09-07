import ILGTower.Algebra.DistanceTerm
import ILGTower.Graph.ShortestPathCover

/-!
# One distance shell between two coherent domains

A partial tuple successor does not need to choose a stable basis atom.
Intersect the two domains with the exact distance of the requested source
pair.  The resulting single shared coherent term is typed, concentrated at
one positive distance, and still contains that pair.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.TypedDistanceRelation

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentTerm

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p

def crossDistanceTerm (r : Nat) (qLeft qRight : CoherentTerm) : CoherentTerm :=
  .mul qLeft (.mul (DistanceTerm.exactTerm r) qRight)

def Relation {X : Type*} (G : SimpleGraph X) (r : Nat)
    (Left Right : X → Prop) (x y : X) : Prop :=
  Left x ∧ G.dist x y = r ∧ Right y

theorem crossDistanceTerm_apply
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hConnected : G.Connected) (r : Nat) (Left Right : X → Prop)
    (qLeft qRight : CoherentTerm)
    (hqLeft : ∀ x y, matrixEval G.Adj qLeft x y = if x = y ∧ Left x then 1 else 0)
    (hqRight : ∀ x y, matrixEval G.Adj qRight x y = if x = y ∧ Right x then 1 else 0)
    (x y : X) :
    matrixEval G.Adj (crossDistanceTerm r qLeft qRight) x y =
      if Relation G r Left Right x y then 1 else 0 := by
  unfold crossDistanceTerm
  simp only [matrixEval, Matrix.mul_apply]
  simp_rw [hqLeft, hqRight]
  have hRight (z : X) : (z = y ∧ Right z) ↔ (z = y ∧ Right y) := by aesop
  simp_rw [hRight]
  have hDist := DistanceTerm.exactTerm_matrix_eq_rootDistanceMatrix G hConnected r
  by_cases hL : Left x
  · by_cases hR : Right y
    · simp only [hL, hR, and_true, ite_mul, mul_ite,
        one_mul, mul_one, zero_mul, mul_zero, Finset.sum_ite_eq,
        Finset.sum_ite_eq', Finset.mem_univ, if_pos]
      simp [hDist, ILGProof.BackwardTransfer.rootDistanceMatrix, Relation, hL, hR]
    · simp [hL, hR, Relation]
  · simp [hL, Relation]

theorem relation_typed
    {X : Type*} (G : SimpleGraph X) (r : Nat) (Left Right : X → Prop)
    {x y : X} (h : Relation G r Left Right x y) : Left x ∧ Right y :=
  ⟨h.1, h.2.2⟩

theorem relation_distance
    {X : Type*} (G : SimpleGraph X) (r : Nat) (Left Right : X → Prop)
    {x y : X} (h : Relation G r Left Right x y) : G.dist x y = r :=
  h.2.1

/-- The source representatives determine one positive distance and already
belong to the corresponding coherent shell. -/
theorem chosen_source_pair
    {X : Type*} (G : SimpleGraph X) (hConnected : G.Connected)
    (Left Right : X → Prop) (hDisjoint : ∀ x, ¬ (Left x ∧ Right x))
    (x y : X) (hx : Left x) (hy : Right y) :
    0 < G.dist x y ∧ Relation G (G.dist x y) Left Right x y := by
  refine ⟨?_, hx, rfl, hy⟩
  apply Nat.pos_of_ne_zero
  intro hzero
  have hxy := (hConnected x y).dist_eq_zero_iff.mp hzero
  subst y
  exact hDisjoint x ⟨hx, hy⟩

end ILGTower.Algebra.TypedDistanceRelation
