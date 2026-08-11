import ILGProof.Framework.StableTupleEquivalence
import Mathlib.Data.Fintype.EquivFin

/-!
# Completeness of full-width exact tuple refinement

For finite graphs of the same order, the round-zero atomic signature at tuple
arity equal to that order already determines the graph up to isomorphism.
Indeed, enumerate every vertex of the first graph in one tuple.  Equality of
the two multisets of atomic tuple colors supplies a tuple in the second graph
with exactly the same equality and adjacency matrix.  Its equality matrix
makes it injective; equal finite cardinalities make it bijective.

This argument is uniform for empty graphs and allows the two graphs to have
different carrier types (and even carrier universes).  No stabilization or
later refinement round is needed.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.WL

open ILGProof.Framework
open ILGProof.PairRefinement

universe u v

/-- Equality of round-zero full-width tuple signatures extracts a graph
isomorphism.  "Full width" means arity `Fintype.card X`; the explicit card
hypothesis identifies that arity with the order of `Y` as well.

The proof also covers the zero-vertex case: the unique empty tuple is
extracted, and its map is bijective because both finite carriers have card
zero. -/
theorem nonempty_graphIso_of_fullWidth_roundZero_signature_eq
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hcard : Fintype.card X = Fintype.card Y)
    (hsig :
      exactGraphTupleSignature (k := Fintype.card X) G 0 =
        exactGraphTupleSignature (k := Fintype.card X) H 0) :
    Nonempty (G ≃g H) := by
  classical
  let enumerateX : Fin (Fintype.card X) ≃ X :=
    (Fintype.equivFin X).symm
  let tupleX : Tuple (Fintype.card X) X := fun i => enumerateX i
  have hmemG :
      graphTupleAtomicColor G tupleX ∈
        exactGraphTupleSignature (k := Fintype.card X) G 0 := by
    change graphTupleAtomicColor G tupleX ∈
      (Finset.univ : Finset (Tuple (Fintype.card X) X)).val.map
        (graphTupleAtomicColor G)
    exact Multiset.mem_map.mpr ⟨tupleX, by simp, rfl⟩
  have hmemH :
      graphTupleAtomicColor G tupleX ∈
        exactGraphTupleSignature (k := Fintype.card X) H 0 := by
    rw [← hsig]
    exact hmemG
  change graphTupleAtomicColor G tupleX ∈
    (Finset.univ : Finset (Tuple (Fintype.card X) Y)).val.map
      (graphTupleAtomicColor H) at hmemH
  obtain ⟨tupleY, -, hatomic⟩ := Multiset.mem_map.mp hmemH
  have hatomicAt (i j : Fin (Fintype.card X)) :
      graphInitialColor H (tupleY i) (tupleY j) =
        graphInitialColor G (enumerateX i) (enumerateX j) := by
    simpa [graphTupleAtomicColor, tupleX] using
      congrFun (congrFun hatomic i) j
  have htupleYInjective : Function.Injective tupleY := by
    intro i j hij
    apply enumerateX.injective
    apply (graphInitialColor_eq_diagonal_iff G _ _).mp
    rw [← hatomicAt i j]
    exact (graphInitialColor_eq_diagonal_iff H _ _).mpr hij
  have htupleYBijective : Function.Bijective tupleY :=
    (Fintype.bijective_iff_injective_and_card tupleY).2
      ⟨htupleYInjective, by simpa using hcard⟩
  let enumerateY : Fin (Fintype.card X) ≃ Y :=
    Equiv.ofBijective tupleY htupleYBijective
  let vertexEquiv : X ≃ Y := enumerateX.symm.trans enumerateY
  refine ⟨{
    toEquiv := vertexEquiv
    map_rel_iff' := ?_
  }⟩
  intro x y
  let i : Fin (Fintype.card X) := enumerateX.symm x
  let j : Fin (Fintype.card X) := enumerateX.symm y
  have hxy :
      G.Adj (enumerateX i) (enumerateX j) ↔
        H.Adj (tupleY i) (tupleY j) := by
    calc
      G.Adj (enumerateX i) (enumerateX j) ↔
          graphInitialColor G (enumerateX i) (enumerateX j) = .adjacent :=
        (graphInitialColor_eq_adjacent_iff G _ _).symm
      _ ↔ graphInitialColor H (tupleY i) (tupleY j) = .adjacent := by
        rw [hatomicAt i j]
      _ ↔ H.Adj (tupleY i) (tupleY j) :=
        graphInitialColor_eq_adjacent_iff H _ _
  simpa [vertexEquiv, enumerateY, i, j] using hxy.symm

/-- Equality of one exact full-width signature at *any* refinement round
already implies graph isomorphism.  Nested exact colors project to their
round-zero atomic colors, after which the enumeration-extraction theorem
applies. -/
theorem nonempty_graphIso_of_fullWidth_signature_eq
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hcard : Fintype.card X = Fintype.card Y)
    (t : Nat)
    (hsig :
      exactGraphTupleSignature (k := Fintype.card X) G t =
        exactGraphTupleSignature (k := Fintype.card X) H t) :
    Nonempty (G ≃g H) := by
  apply nonempty_graphIso_of_fullWidth_roundZero_signature_eq G H hcard
  have hlate :
      exactGraphTupleSignature (k := Fintype.card X) G (0 + t) =
        exactGraphTupleSignature (k := Fintype.card X) H (0 + t) := by
    rw [Nat.zero_add]
    exact hsig
  exact exactGraphTupleSignature_eq_of_add_eq G H 0 t hlate

/-- All-round exact tuple-refinement equivalence at full width implies graph
isomorphism.  Only its round-zero component is used. -/
theorem nonempty_graphIso_of_fullWidth_exact_equivalent
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hcard : Fintype.card X = Fintype.card Y)
    (hequiv :
      ExactGraphTupleRefinementEquivalent (k := Fintype.card X) G H) :
    Nonempty (G ≃g H) :=
  nonempty_graphIso_of_fullWidth_roundZero_signature_eq G H hcard (hequiv 0)

/-- Order-parameter form of the result.  It explicitly states the common
order `n`, matching the usual finite-graph formulation of `n`-WL
completeness. -/
theorem nonempty_graphIso_of_order_roundZero_signature_eq
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) (n : Nat)
    (hcardX : Fintype.card X = n)
    (hcardY : Fintype.card Y = n)
    (hsig :
      exactGraphTupleSignature (k := n) G 0 =
        exactGraphTupleSignature (k := n) H 0) :
    Nonempty (G ≃g H) := by
  subst n
  exact nonempty_graphIso_of_fullWidth_roundZero_signature_eq G H
    hcardY.symm hsig

/-- Order-parameter, arbitrary-round form of full-width completeness. -/
theorem nonempty_graphIso_of_order_signature_eq
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) (n t : Nat)
    (hcardX : Fintype.card X = n)
    (hcardY : Fintype.card Y = n)
    (hsig :
      exactGraphTupleSignature (k := n) G t =
        exactGraphTupleSignature (k := n) H t) :
    Nonempty (G ≃g H) := by
  subst n
  exact nonempty_graphIso_of_fullWidth_signature_eq G H hcardY.symm t hsig

/-- Order-parameter, all-round form of full-width completeness. -/
theorem nonempty_graphIso_of_order_exact_equivalent
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) (n : Nat)
    (hcardX : Fintype.card X = n)
    (hcardY : Fintype.card Y = n)
    (hequiv : ExactGraphTupleRefinementEquivalent (k := n) G H) :
    Nonempty (G ≃g H) := by
  subst n
  exact nonempty_graphIso_of_fullWidth_exact_equivalent G H hcardY.symm hequiv

end ILGTower.WL
