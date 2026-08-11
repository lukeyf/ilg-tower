import ILGProof.PairRefinement.NamedRoots
import Mathlib.Combinatorics.SimpleGraph.Acyclic
import Mathlib.Data.Sym.Sym2.Order

/-!
# Finite encodings for the directly resolved roots

This module contains the common, non-computational infrastructure used by the
bounded paw and diamond classifications.  A graph on `Fin n` is encoded by the
finite set of its increasing endpoint pairs.  Its line graph can then be
represented directly on those encoded edges, avoiding the redundant symmetric
and loop entries of an adjacency matrix.
-/

open scoped Sym2

set_option autoImplicit false

namespace ILGProof.PairRefinement

/-- An unordered edge represented by its increasing pair of endpoints. -/
abbrev UpperEdge (n : Nat) := {p : Fin n × Fin n // p.1 < p.2}

/-- Decode a finite set of increasing endpoint pairs as a simple graph. -/
def graphOfUpperEdgeSet {n : Nat} (s : Finset (UpperEdge n)) :
    SimpleGraph (Fin n) :=
  SimpleGraph.fromRel fun i j =>
    if h : i < j then (⟨(i, j), h⟩ : UpperEdge n) ∈ s else False

instance graphOfUpperEdgeSetAdjDecidable {n : Nat}
    (s : Finset (UpperEdge n)) :
    DecidableRel (graphOfUpperEdgeSet s).Adj := by
  intro i j
  change Decidable (i ≠ j ∧
    ((if h : i < j then
        (⟨(i, j), h⟩ : UpperEdge n) ∈ s else False) ∨
      if h : j < i then
        (⟨(j, i), h⟩ : UpperEdge n) ∈ s else False))
  infer_instance

/-- Encode a decidable graph by its increasing endpoint pairs. -/
def upperEdgeSet {n : Nat} (G : SimpleGraph (Fin n))
    [DecidableRel G.Adj] : Finset (UpperEdge n) :=
  Finset.univ.filter fun p => G.Adj p.1.1 p.1.2

/-- Decoding the upper-edge encoding recovers the original graph. -/
theorem graphOfUpperEdgeSet_upperEdgeSet {n : Nat}
    (G : SimpleGraph (Fin n)) [DecidableRel G.Adj] :
    graphOfUpperEdgeSet (upperEdgeSet G) = G := by
  ext i j
  simp only [graphOfUpperEdgeSet, SimpleGraph.fromRel_adj, upperEdgeSet,
    Finset.mem_filter, Finset.mem_univ, true_and]
  by_cases hij : i = j
  · subst j
    simp
  rcases lt_or_gt_of_ne hij with hlt | hgt
  · simp only [hlt, ↓reduceDIte, ne_eq, not_lt_of_ge hlt.le, or_false]
    exact and_iff_right hij
  · simp only [not_lt_of_ge hgt.le, ↓reduceDIte, hgt]
    rw [false_or, and_iff_right hij, G.adj_comm]

/-- The numerical line-graph signature used to recognize the paw. -/
def HasPawLineProfile {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] : Prop :=
  Fintype.card G.edgeSet = 4 ∧
    degreeMultiplicity G.lineGraph 2 = 2 ∧
    degreeMultiplicity G.lineGraph 3 = 2

instance hasPawLineProfileDecidable
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] :
    Decidable (HasPawLineProfile G) := by
  unfold HasPawLineProfile
  infer_instance

/-- The numerical line-graph signature used to recognize the diamond. -/
def HasDiamondLineProfile {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] : Prop :=
  Fintype.card G.edgeSet = 5 ∧
    degreeMultiplicity G.lineGraph 3 = 4 ∧
    degreeMultiplicity G.lineGraph 4 = 1

instance hasDiamondLineProfileDecidable
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] :
    Decidable (HasDiamondLineProfile G) := by
  unfold HasDiamondLineProfile
  infer_instance

/-- A computation-friendly witness that two finite graphs are isomorphic. -/
def GraphIsoWitness {n m : Nat}
    (G : SimpleGraph (Fin n)) (H : SimpleGraph (Fin m))
    [DecidableRel G.Adj] [DecidableRel H.Adj] : Prop :=
  ∃ f : Fin n → Fin m, Function.Bijective f ∧
    ∀ i j, G.Adj i j ↔ H.Adj (f i) (f j)

instance graphIsoWitnessDecidable {n m : Nat}
    (G : SimpleGraph (Fin n)) (H : SimpleGraph (Fin m))
    [DecidableRel G.Adj] [DecidableRel H.Adj] :
    Decidable (GraphIsoWitness G H) := by
  unfold GraphIsoWitness
  infer_instance

/-- Turn a finite witness into an ordinary simple-graph isomorphism. -/
theorem nonempty_iso_of_graphIsoWitness {n m : Nat}
    {G : SimpleGraph (Fin n)} {H : SimpleGraph (Fin m)}
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (h : GraphIsoWitness G H) : Nonempty (G ≃g H) := by
  rcases h with ⟨f, hf, hrel⟩
  let e : Fin n ≃ Fin m := Equiv.ofBijective f hf
  exact ⟨⟨e, fun {i j} => (hrel i j).symm⟩⟩

/-- Turn an encoded upper edge into an edge of the decoded graph. -/
def codedEdge {n : Nat} (s : Finset (UpperEdge n))
    (e : {e : UpperEdge n // e ∈ s}) :
    (graphOfUpperEdgeSet s).edgeSet := by
  refine ⟨s(e.1.1.1, e.1.1.2), ?_⟩
  change (graphOfUpperEdgeSet s).Adj e.1.1.1 e.1.1.2
  simp [graphOfUpperEdgeSet, e.1.2, e.2, ne_of_lt]

theorem codedEdge_injective {n : Nat} (s : Finset (UpperEdge n)) :
    Function.Injective (codedEdge s) := by
  intro e f hef
  apply Subtype.ext
  apply Subtype.ext
  have hsym : s(e.1.1.1, e.1.1.2) = s(f.1.1.1, f.1.1.2) :=
    congrArg Subtype.val hef
  rcases Sym2.eq_iff.mp hsym with h | h
  · exact Prod.ext h.1 h.2
  · have := e.1.2
    have := f.1.2
    omega

theorem codedEdge_surjective {n : Nat} (s : Finset (UpperEdge n)) :
    Function.Surjective (codedEdge s) := by
  rintro ⟨e, he⟩
  induction e using Sym2.inductionOn with
  | _ a b =>
    change (graphOfUpperEdgeSet s).Adj a b at he
    simp only [graphOfUpperEdgeSet, SimpleGraph.fromRel_adj] at he
    rcases he.2 with hab | hba
    · split at hab
      next hlt =>
        refine ⟨⟨⟨(a, b), hlt⟩, hab⟩, ?_⟩
        apply Subtype.ext
        rfl
      next hnot => contradiction
    · split at hba
      next hlt =>
        refine ⟨⟨⟨(b, a), hlt⟩, hba⟩, ?_⟩
        apply Subtype.ext
        exact Sym2.eq_iff.mpr <| Or.inr ⟨rfl, rfl⟩
      next hnot => contradiction

/-- The encoded edges are equivalent to the decoded graph's edge set. -/
noncomputable def codedEdgeEquiv {n : Nat} (s : Finset (UpperEdge n)) :
    {e : UpperEdge n // e ∈ s} ≃ (graphOfUpperEdgeSet s).edgeSet :=
  Equiv.ofBijective (codedEdge s) ⟨codedEdge_injective s, codedEdge_surjective s⟩

theorem card_edgeSet_graphOfUpperEdgeSet {n : Nat}
    (s : Finset (UpperEdge n)) :
    Fintype.card (graphOfUpperEdgeSet s).edgeSet = s.card := by
  rw [← Fintype.card_coe]
  exact Fintype.card_congr (codedEdgeEquiv s).symm

/-- Whether two increasing endpoint pairs share an endpoint. -/
def upperEdgesMeet {n : Nat} (e f : UpperEdge n) : Prop :=
  e.1.1 = f.1.1 ∨ e.1.1 = f.1.2 ∨
    e.1.2 = f.1.1 ∨ e.1.2 = f.1.2

instance upperEdgesMeetDecidable {n : Nat} (e f : UpperEdge n) :
    Decidable (upperEdgesMeet e f) := by
  unfold upperEdgesMeet
  infer_instance

/-- The line graph represented directly on a finite set of encoded edges. -/
def encodedLineGraph {n : Nat} (s : Finset (UpperEdge n)) :
    SimpleGraph {e : UpperEdge n // e ∈ s} where
  Adj e f := e ≠ f ∧ upperEdgesMeet e.1 f.1
  symm.symm e f h := by
    refine ⟨h.1.symm, ?_⟩
    rcases h.2 with h | h | h | h
    · exact Or.inl h.symm
    · exact Or.inr <| Or.inr <| Or.inl h.symm
    · exact Or.inr <| Or.inl h.symm
    · exact Or.inr <| Or.inr <| Or.inr h.symm
  loopless.irrefl e h := h.1 rfl

instance encodedLineGraphAdjDecidable {n : Nat}
    (s : Finset (UpperEdge n)) :
    DecidableRel (encodedLineGraph s).Adj := by
  intro e f
  change Decidable (e ≠ f ∧ upperEdgesMeet e.1 f.1)
  infer_instance

/-- The direct encoded line graph is the line graph of the decoded graph. -/
noncomputable def encodedLineGraphIso {n : Nat} (s : Finset (UpperEdge n)) :
    encodedLineGraph s ≃g (graphOfUpperEdgeSet s).lineGraph where
  toEquiv := codedEdgeEquiv s
  map_rel_iff' := by
    intro e f
    simp only [SimpleGraph.lineGraph_adj_iff_exists, codedEdgeEquiv,
      Equiv.coe_ofBijective, codedEdge, encodedLineGraph]
    constructor
    · rintro ⟨hne, v, hvE, hvF⟩
      refine ⟨?_, ?_⟩
      · exact fun hef => hne <| congrArg (codedEdge s) hef
      · simp only [Sym2.mem_iff] at hvE hvF
        rcases hvE with (rfl | rfl) <;> rcases hvF with (h | h)
        · exact Or.inl h
        · exact Or.inr <| Or.inl h
        · exact Or.inr <| Or.inr <| Or.inl h
        · exact Or.inr <| Or.inr <| Or.inr h
    · rintro ⟨hne, hmeet⟩
      refine ⟨fun hef => hne <| codedEdge_injective s hef, ?_⟩
      rcases hmeet with h | h | h | h
      · exact ⟨e.1.1.1, by simp, by simp [h]⟩
      · exact ⟨e.1.1.1, by simp, by simp [h]⟩
      · exact ⟨e.1.1.2, by simp, by simp [h]⟩
      · exact ⟨e.1.1.2, by simp, by simp [h]⟩

/-- The compact form of the diamond line-degree profile. -/
def CompactDiamondLineProfile {n : Nat} (s : Finset (UpperEdge n)) : Prop :=
  s.card = 5 ∧
    degreeMultiplicity (encodedLineGraph s) 3 = 4 ∧
    degreeMultiplicity (encodedLineGraph s) 4 = 1

instance compactDiamondLineProfileDecidable {n : Nat}
    (s : Finset (UpperEdge n)) :
    Decidable (CompactDiamondLineProfile s) := by
  unfold CompactDiamondLineProfile
  infer_instance

/-- The original and compact formulations of the diamond profile agree. -/
theorem diamond_profile_iff_compact {n : Nat} (s : Finset (UpperEdge n)) :
    HasDiamondLineProfile (graphOfUpperEdgeSet s) ↔
      CompactDiamondLineProfile s := by
  unfold HasDiamondLineProfile CompactDiamondLineProfile
  have hcard := card_edgeSet_graphOfUpperEdgeSet s
  have hthree := degreeMultiplicity_eq_of_iso
    (encodedLineGraph s) (graphOfUpperEdgeSet s).lineGraph
    (encodedLineGraphIso s) 3
  have hfour := degreeMultiplicity_eq_of_iso
    (encodedLineGraph s) (graphOfUpperEdgeSet s).lineGraph
    (encodedLineGraphIso s) 4
  omega

/-- Every vertex is incident to at least one encoded edge. -/
def CoversVertices {n : Nat} (s : Finset (UpperEdge n)) : Prop :=
  ∀ v : Fin n, ∃ e ∈ s, v = e.1.1 ∨ v = e.1.2

instance coversVerticesDecidable {n : Nat} (s : Finset (UpperEdge n)) :
    Decidable (CoversVertices s) := by
  unfold CoversVertices
  infer_instance

/-- A connected nonempty encoded graph has no isolated vertices. -/
theorem coversVertices_of_connected {n : Nat} (s : Finset (UpperEdge n))
    (hnonempty : s.Nonempty) (hconnected : (graphOfUpperEdgeSet s).Connected) :
    CoversVertices s := by
  obtain ⟨e, he⟩ := hnonempty
  letI : Nontrivial (Fin n) := ⟨e.1.1, e.1.2, ne_of_lt e.2⟩
  intro v
  have hv : v ∈ (graphOfUpperEdgeSet s).support := by
    rw [hconnected.preconnected.support_eq_univ]
    trivial
  obtain ⟨w, hvw⟩ := (graphOfUpperEdgeSet s).mem_support.mp hv
  simp only [graphOfUpperEdgeSet, SimpleGraph.fromRel_adj] at hvw
  rcases hvw.2 with hvw | hwv
  · split at hvw
    next hlt => exact ⟨⟨(v, w), hlt⟩, hvw, Or.inl rfl⟩
    next hnot => contradiction
  · split at hwv
    next hlt => exact ⟨⟨(w, v), hlt⟩, hwv, Or.inr rfl⟩
    next hnot => contradiction

/-- A five-element set of encoded edges. -/
abbrev FiveEdgeSet (n : Nat) :=
  {s : Finset (UpperEdge n) //
    s ∈ (Finset.univ : Finset (UpperEdge n)).powersetCard 5}

theorem fiveEdgeSet_card {n : Nat} (s : FiveEdgeSet n) : s.1.card = 5 := by
  exact (Finset.mem_powersetCard.mp s.2).2

/-- The degree-only part of the compact diamond profile. -/
def CompactDiamondDegreeProfile {n : Nat} (s : Finset (UpperEdge n)) : Prop :=
  degreeMultiplicity (encodedLineGraph s) 3 = 4 ∧
    degreeMultiplicity (encodedLineGraph s) 4 = 1

instance compactDiamondDegreeProfileDecidable {n : Nat}
    (s : Finset (UpperEdge n)) :
    Decidable (CompactDiamondDegreeProfile s) := by
  unfold CompactDiamondDegreeProfile
  infer_instance

/-- The encoded edge `0-1` on six vertices. -/
def sixEdge01 : UpperEdge 6 := ⟨(0, 1), by decide⟩

/-- The encoded edge `0-2` on six vertices. -/
def sixEdge02 : UpperEdge 6 := ⟨(0, 2), by decide⟩

/-- The encoded edge `0-3` on six vertices. -/
def sixEdge03 : UpperEdge 6 := ⟨(0, 3), by decide⟩

/-- Select a chunk of the five-edge sets on six vertices by fixing membership
of `0-1`, `0-2`, and `0-3`. -/
def SixEdgeChunkMembership (b1 b2 b3 : Bool) (s : FiveEdgeSet 6) : Prop :=
  (sixEdge01 ∈ s.1 ↔ b1 = true) ∧
    (sixEdge02 ∈ s.1 ↔ b2 = true) ∧
    (sixEdge03 ∈ s.1 ↔ b3 = true)

instance sixEdgeChunkMembershipDecidable (b1 b2 b3 : Bool)
    (s : FiveEdgeSet 6) : Decidable (SixEdgeChunkMembership b1 b2 b3 s) := by
  unfold SixEdgeChunkMembership
  infer_instance

/-- One of the eight chunks of five-edge sets on six vertices. -/
abbrev SixEdgeChunk (b1 b2 b3 : Bool) :=
  {s : FiveEdgeSet 6 // SixEdgeChunkMembership b1 b2 b3 s}

end ILGProof.PairRefinement
