import ILGTower.Algebra.CenterBlockInflation
import ILGTower.Graph.CenterQuotientMediator
import ILGTower.Graph.HighDegreeTail

/-!
# Unconditional inverse-line reconstruction at minimum degree five

The high-degree centre relation on `L²(G)` is intrinsic: it is the reflexive
square of the relation consisting of distinct nonadjacent pairs with exactly
four common neighbours.  Consequently every graph isomorphism
`L²(G) ≃ L²(H)` carries centre fibres to centre fibres.  The quotient
adjacency theorem then reconstructs an isomorphism `G ≃ H`.

This proves an inverse-line theorem in the exact degree regime used by the
tower compiler.  It uses neither Whitney's theorem nor an assumed inverse-line
dichotomy.  It does not claim the unrestricted Whitney theorem for low-degree
roots.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower
namespace HighDegreeLineRoot

open ILGTower.Algebra.CenterBlockInflation
open ILGTower.CenterQuotientMediator
open ILGTower.KneserCenterRelation
open ILGTower.LineTwoCenter

universe u v

private noncomputable def commonNeighborsEquiv
    {A : Type u} {B : Type v} {K : SimpleGraph A} {L : SimpleGraph B}
    (e : K ≃g L) (x y : A) :
    K.commonNeighbors x y ≃ L.commonNeighbors (e x) (e y) where
  toFun z := ⟨e z.1, by
    apply (SimpleGraph.mem_commonNeighbors L).mpr
    exact ⟨e.map_rel_iff.mpr
        ((SimpleGraph.mem_commonNeighbors K).mp z.2).1,
      e.map_rel_iff.mpr
        ((SimpleGraph.mem_commonNeighbors K).mp z.2).2⟩⟩
  invFun z := ⟨e.symm z.1, by
    apply (SimpleGraph.mem_commonNeighbors K).mpr
    simpa using And.intro (e.symm.map_rel_iff.mpr
        ((SimpleGraph.mem_commonNeighbors L).mp z.2).1)
      (e.symm.map_rel_iff.mpr
        ((SimpleGraph.mem_commonNeighbors L).mp z.2).2)⟩
  left_inv z := Subtype.ext (e.symm_apply_apply z.1)
  right_inv z := Subtype.ext (e.apply_symm_apply z.1)

private theorem card_eq_of_fintypes
    (T : Type*) (i j : Fintype T) :
    @Fintype.card T i = @Fintype.card T j :=
  @Fintype.card_congr T T i j (Equiv.refl T)

private theorem commonNeighborCount_map
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (H : SimpleGraph B) [DecidableRel H.Adj]
    (e : G.lineGraph.lineGraph ≃g H.lineGraph.lineGraph)
    (y z : LineTwoVertex G) :
    commonNeighborCount H (e y) (e z) = commonNeighborCount G y z := by
  classical
  letI : DecidableRel G.lineGraph.Adj := Classical.decRel _
  letI : DecidableRel H.lineGraph.Adj := Classical.decRel _
  let iG : Fintype (G.lineGraph.lineGraph.commonNeighbors y z) :=
    inferInstance
  let iH : Fintype (H.lineGraph.lineGraph.commonNeighbors (e y) (e z)) :=
    inferInstance
  calc
    commonNeighborCount H (e y) (e z) =
        @Fintype.card _ iH := by
          unfold commonNeighborCount
          apply card_eq_of_fintypes
    _ = @Fintype.card _ iG :=
      (@Fintype.card_congr _ _ iG iH
        (commonNeighborsEquiv e y z)).symm
    _ = commonNeighborCount G y z := by
      unfold commonNeighborCount
      apply card_eq_of_fintypes

/-- The four-common-neighbour relation is invariant under an isomorphism of
second line graphs. -/
theorem fourCommonNeighbor_map_iff
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (H : SimpleGraph B) [DecidableRel H.Adj]
    (e : G.lineGraph.lineGraph ≃g H.lineGraph.lineGraph)
    (y z : LineTwoVertex G) :
    FourCommonNeighbor H (e y) (e z) ↔ FourCommonNeighbor G y z := by
  unfold FourCommonNeighbor
  rw [commonNeighborCount_map G H e y z]
  constructor
  · rintro ⟨hne, hnadj, hcount⟩
    exact ⟨fun hyz ↦ hne (congrArg e hyz),
      fun hadj ↦ hnadj (e.map_rel_iff.mpr hadj), hcount⟩
  · rintro ⟨hne, hnadj, hcount⟩
    exact ⟨fun heyz ↦ hne (e.injective heyz),
      fun hadj ↦ hnadj (e.map_rel_iff.mp hadj), hcount⟩

/-- The intrinsic reflexive-square relation used to recover centre fibres is
invariant under an isomorphism of second line graphs. -/
theorem reflexiveSquare_map_iff
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (H : SimpleGraph B) [DecidableRel H.Adj]
    (e : G.lineGraph.lineGraph ≃g H.lineGraph.lineGraph)
    (y z : LineTwoVertex G) :
    ReflexiveSquare H (e y) (e z) ↔ ReflexiveSquare G y z := by
  constructor
  · rintro (hyz | hyz | ⟨w, hyw, hwz⟩)
    · exact Or.inl (e.injective hyz)
    · exact Or.inr (Or.inl ((fourCommonNeighbor_map_iff G H e y z).mp hyz))
    · refine Or.inr (Or.inr ⟨e.symm w, ?_, ?_⟩)
      · apply (fourCommonNeighbor_map_iff G H e y (e.symm w)).mp
        simpa using hyw
      · apply (fourCommonNeighbor_map_iff G H e (e.symm w) z).mp
        simpa using hwz
  · rintro (hyz | hyz | ⟨w, hyw, hwz⟩)
    · exact Or.inl (congrArg e hyz)
    · exact Or.inr (Or.inl ((fourCommonNeighbor_map_iff G H e y z).mpr hyz))
    · exact Or.inr (Or.inr ⟨e w,
        (fourCommonNeighbor_map_iff G H e y w).mpr hyw,
        (fourCommonNeighbor_map_iff G H e w z).mpr hwz⟩)

/-- At minimum degree five, an isomorphism of second line graphs preserves
equality of the recovered root centres, in both directions. -/
theorem center_eq_map_iff
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (H : SimpleGraph B) [DecidableRel H.Adj]
    (hG : ∀ x, 5 ≤ G.degree x) (hH : ∀ x, 5 ≤ H.degree x)
    (e : G.lineGraph.lineGraph ≃g H.lineGraph.lineGraph)
    (y z : LineTwoVertex G) :
    center H (e y) = center H (e z) ↔ center G y = center G z := by
  rw [← reflexiveSquare_iff_same_center H hH (e y) (e z),
    reflexiveSquare_map_iff G H e y z,
    reflexiveSquare_iff_same_center G hG y z]

private theorem rootAdjacencyLift_map_iff
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (H : SimpleGraph B) [DecidableRel H.Adj]
    (hG : ∀ x, 5 ≤ G.degree x) (hH : ∀ x, 5 ≤ H.degree x)
    (e : G.lineGraph.lineGraph ≃g H.lineGraph.lineGraph)
    (y z : LineTwoVertex G) :
    RootAdjacencyLift H (e y) (e z) ↔ RootAdjacencyLift G y z := by
  unfold RootAdjacencyLift CenterFiberAdjacency
  constructor
  · rintro ⟨hne, p, q, hp, hq, hpq⟩
    refine ⟨?_, e.symm p, e.symm q, ?_, ?_, ?_⟩
    · intro hyz
      exact hne ((center_eq_map_iff G H hG hH e y z).mpr hyz)
    · apply (center_eq_map_iff G H hG hH e (e.symm p) y).mp
      simpa using hp
    · apply (center_eq_map_iff G H hG hH e (e.symm q) z).mp
      simpa using hq
    · exact e.symm.map_rel_iff.mpr hpq
  · rintro ⟨hne, p, q, hp, hq, hpq⟩
    refine ⟨?_, e p, e q, ?_, ?_, ?_⟩
    · intro hyz
      exact hne ((center_eq_map_iff G H hG hH e y z).mp hyz)
    · exact (center_eq_map_iff G H hG hH e p y).mpr hp
    · exact (center_eq_map_iff G H hG hH e q z).mpr hq
    · exact e.map_rel_iff.mpr hpq

private noncomputable def centerRepresentative
    {A : Type u} [Fintype A] [DecidableEq A]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (hG : ∀ x, 5 ≤ G.degree x) (x : A) : LineTwoVertex G :=
  Classical.choose (center_surjective_of_minDegree_five G hG x)

private theorem center_centerRepresentative
    {A : Type u} [Fintype A] [DecidableEq A]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (hG : ∀ x, 5 ≤ G.degree x) (x : A) :
    center G (centerRepresentative G hG x) = x :=
  Classical.choose_spec (center_surjective_of_minDegree_five G hG x)

private noncomputable def rootMap
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (H : SimpleGraph B) [DecidableRel H.Adj]
    (hG : ∀ x, 5 ≤ G.degree x)
    (e : G.lineGraph.lineGraph ≃g H.lineGraph.lineGraph) : A → B :=
  fun x ↦ center H (e (centerRepresentative G hG x))

private theorem rootMap_center
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (H : SimpleGraph B) [DecidableRel H.Adj]
    (hG : ∀ x, 5 ≤ G.degree x) (hH : ∀ x, 5 ≤ H.degree x)
    (e : G.lineGraph.lineGraph ≃g H.lineGraph.lineGraph)
    (y : LineTwoVertex G) :
    rootMap G H hG e (center G y) = center H (e y) := by
  unfold rootMap
  apply (center_eq_map_iff G H hG hH e
    (centerRepresentative G hG (center G y)) y).mpr
  exact center_centerRepresentative G hG (center G y)

/-- **High-degree inverse-line theorem.**  Finite simple graphs of pointwise
minimum degree at least five are determined, up to isomorphism, by their line
graphs.  No connectedness assumption is needed. -/
theorem isomorphic_of_lineGraph_iso
    {A : Type u} {B : Type v} [Fintype A] [Fintype B]
    [DecidableEq A] [DecidableEq B]
    (G : SimpleGraph A) [DecidableRel G.Adj]
    (H : SimpleGraph B) [DecidableRel H.Adj]
    (hG : ∀ x, 5 ≤ G.degree x) (hH : ∀ x, 5 ≤ H.degree x)
    (eLine : G.lineGraph ≃g H.lineGraph) : Nonempty (G ≃g H) := by
  let e : G.lineGraph.lineGraph ≃g H.lineGraph.lineGraph := eLine.lineGraph
  let f : A → B := rootMap G H hG e
  have hfInjective : Function.Injective f := by
    intro x y hxy
    let px := centerRepresentative G hG x
    let py := centerRepresentative G hG y
    have hcenterTarget : center H (e px) = center H (e py) := hxy
    have hcenterSource : center G px = center G py :=
      (center_eq_map_iff G H hG hH e px py).mp hcenterTarget
    simpa only [px, py, center_centerRepresentative G hG] using hcenterSource
  have hfSurjective : Function.Surjective f := by
    intro y
    obtain ⟨q, hq⟩ := center_surjective_of_minDegree_five H hH y
    refine ⟨center G (e.symm q), ?_⟩
    change rootMap G H hG e (center G (e.symm q)) = y
    rw [rootMap_center G H hG hH e (e.symm q), e.apply_symm_apply, hq]
  let fEquiv : A ≃ B := Equiv.ofBijective f ⟨hfInjective, hfSurjective⟩
  refine ⟨⟨fEquiv, ?_⟩⟩
  intro x y
  let px := centerRepresentative G hG x
  let py := centerRepresentative G hG y
  have hx : center G px = x := center_centerRepresentative G hG x
  have hy : center G py = y := center_centerRepresentative G hG y
  calc
    H.Adj (fEquiv x) (fEquiv y) ↔
        RootAdjacencyLift H (e px) (e py) := by
          rw [rootAdjacencyLift_iff_root_adj H
            (fun z ↦ le_trans (by omega) (hH z))]
          rfl
    _ ↔ RootAdjacencyLift G px py :=
      rootAdjacencyLift_map_iff G H hG hH e px py
    _ ↔ G.Adj x y := by
      rw [rootAdjacencyLift_iff_root_adj G
        (fun z ↦ le_trans (by omega) (hG z)), hx, hy]

/-- Packaged form of `isomorphic_of_lineGraph_iso`. -/
theorem FiniteSimpleGraph.isomorphic_of_lineGraph_isomorphic
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : NestedCenterBlocks.MinDegreeAtLeast G 5)
    (hH : NestedCenterBlocks.MinDegreeAtLeast H 5)
    (hLine : G.lineGraph.Isomorphic H.lineGraph) : G.Isomorphic H := by
  classical
  rcases hLine with ⟨eLine⟩
  exact isomorphic_of_lineGraph_iso G.graph H.graph hG hH eLine

/-- **Unconditional high-degree tower descent.**  If both roots already have
minimum degree at least five, an isomorphism at any common line depth descends
to an isomorphism of the roots.  The degree hypothesis persists by the
elementary line-degree recurrence, so no Whitney dichotomy is used at any
step. -/
theorem FiniteSimpleGraph.isomorphic_of_iteratedLineGraph_isomorphic
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : NestedCenterBlocks.MinDegreeAtLeast G 5)
    (hH : NestedCenterBlocks.MinDegreeAtLeast H 5) :
    ∀ R,
      (G.iteratedLineGraph R).Isomorphic (H.iteratedLineGraph R) →
        G.Isomorphic H := by
  intro R
  induction R with
  | zero => simp
  | succ R ih =>
      intro hTail
      apply ih
      apply FiniteSimpleGraph.isomorphic_of_lineGraph_isomorphic
        (G.iteratedLineGraph R) (H.iteratedLineGraph R)
      · exact HighDegreeTail.minDegree_five_iteratedLineGraph G hG R
      · exact HighDegreeTail.minDegree_five_iteratedLineGraph H hH R
      · simpa only [FiniteSimpleGraph.iteratedLineGraph_succ] using hTail

end HighDegreeLineRoot
end ILGTower
