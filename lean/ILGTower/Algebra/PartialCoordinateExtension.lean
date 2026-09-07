import ILGTower.Algebra.PartialCoordinateSuccessor
import ILGTower.Algebra.TypedDistanceRelation
import ILGTower.Algebra.HighDegreePhysicalEndpointFrame

/-!
# Extending one chosen tuple through a shared physical distance shell

The diagonal supports of the old tuple and root parabolics are coherent
domain selectors.  Their exact distance shell contains the chosen source
pair and has positive distance because the two domains are disjoint.  The
same expression defines the target-side shell.  This avoids any requirement
to cover all tuples or to choose an entire family of stable pair colours.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PartialCoordinateExtension

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.PartialCoordinateFrame
open ILGTower.Algebra.PartialCoordinateSuccessor
open ILGTower.Algebra.TypedDistanceRelation
open ILGTower.NestedCenterBlocks

universe u v w z

local instance extensionPropDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance extensionVertexDecidableEq (G : FiniteSimpleGraph) :
    DecidableEq G.Vertex := Classical.decEq _
local instance extensionAdjDecidable (G : FiniteSimpleGraph) :
    DecidableRel G.graph.Adj := Classical.decRel _

variable {root : FiniteSimpleGraph.{u}} {G : FiniteSimpleGraph.{v}}
variable {m : Nat} {old : FrameTerms m}
variable (F : Frame root G m old)

def tupleDomainTerm (old : FrameTerms m) : CoherentTerm :=
  .hadamard .identity old.tupleEq

def rootDomainTerm (old : FrameTerms m) : CoherentTerm :=
  .hadamard .identity old.rootEq

theorem tupleDomainTerm_apply (p q : G.Vertex) :
    CoherentTerm.matrixEval G.graph.Adj (tupleDomainTerm old) p q =
      if p = q ∧ TupleDomain F p then 1 else 0 := by
  simp only [tupleDomainTerm, CoherentTerm.matrixEval, Matrix.hadamard_apply]
  rw [F.tupleEq_spec]
  by_cases hpq : p = q
  · subst q
    cases ht : F.tupleLabel p <;>
      simp [optionMatrix, TupleDomain, predicateMatrix, ht]
  · simp [predicateMatrix, hpq]

theorem rootDomainTerm_apply (p q : G.Vertex) :
    CoherentTerm.matrixEval G.graph.Adj (rootDomainTerm old) p q =
      if p = q ∧ RootDomain F p then 1 else 0 := by
  simp only [rootDomainTerm, CoherentTerm.matrixEval, Matrix.hadamard_apply]
  rw [F.rootEq_spec]
  by_cases hpq : p = q
  · subst q
    cases ht : F.rootLabel p <;>
      simp [optionMatrix, RootDomain, predicateMatrix, ht]
  · simp [predicateMatrix, hpq]

def distanceRelation (d : Nat) : G.Vertex → G.Vertex → Prop :=
  Relation G.graph d (TupleDomain F) (RootDomain F)

def distanceRelationTerm (old : FrameTerms m) (d : Nat) : CoherentTerm :=
  crossDistanceTerm d (tupleDomainTerm old) (rootDomainTerm old)

theorem distanceRelationTerm_apply (hConnected : G.graph.Connected)
    (d : Nat) (p q : G.Vertex) :
    CoherentTerm.matrixEval G.graph.Adj (distanceRelationTerm old d) p q =
      if distanceRelation F d p q then 1 else 0 :=
  crossDistanceTerm_apply G.graph hConnected d (TupleDomain F) (RootDomain F)
    (tupleDomainTerm old) (rootDomainTerm old)
    (tupleDomainTerm_apply F) (rootDomainTerm_apply F) p q

theorem distanceRelation_compatible (d : Nat) : Compatible F (distanceRelation F d) :=
  fun _ _ h ↦ ⟨h.1, h.2.2⟩

/-- The source tuple and next root already provide a positive-distance pair
inside one coherent shell. -/
theorem chosen_extension_pair (hConnected : G.graph.Connected)
    (t : Fin (m + 1) → root.Vertex) (ht : F.Represents (Fin.init t)) :
    ∃ (a b : G.Vertex) (d : Nat), 0 < d ∧
      F.tupleLabel a = some (Fin.init t) ∧
      F.rootLabel b = some (t (Fin.last m)) ∧ distanceRelation F d a b := by
  obtain ⟨a, ha⟩ := ht
  obtain ⟨b, hb⟩ := F.root_surjective (t (Fin.last m))
  have hA : TupleDomain F a := by simp [TupleDomain, ha]
  have hB : RootDomain F b := by simp [RootDomain, hb]
  obtain ⟨hPositive, hRelation⟩ := chosen_source_pair G.graph hConnected
    (TupleDomain F) (RootDomain F) (input_domains_disjoint F) a b hA hB
  exact ⟨a, b, G.graph.dist a b, hPositive, ha, hb, hRelation⟩

/-- One actual finite tower step extends the prescribed source tuple on
both jointly constructed frames.  All future graph invariants are retained
on the same even level, ready for the disjoint binary copy and induction. -/
theorem exists_jointPreFrames
    {rootG : FiniteSimpleGraph.{u}} {rootH : FiniteSimpleGraph.{v}}
    (G : FiniteSimpleGraph.{w}) (H : FiniteSimpleGraph.{z})
    {m : Nat} {old : FrameTerms m}
    (FG : Frame rootG G m old) (FH : Frame rootH H m old)
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H)
    (t : Fin (m + 1) → rootG.Vertex) (ht : FG.Represents (Fin.init t)) :
    ∃ (k : Nat) (newTerms : FrameTerms (m + 1))
      (PG : PreFrame rootG (evenLevel G k) (m + 1) newTerms)
      (_PH : PreFrame rootH (evenLevel H k) (m + 1) newTerms),
      PG.Represents t ∧
      (evenLevel G k).graph.Connected ∧ (evenLevel H k).graph.Connected ∧
      MinDegreeAtLeast (evenLevel G k) 5 ∧ MinDegreeAtLeast (evenLevel H k) 5 ∧
      AllDepthThreeWLEquivalent (evenLevel G k) (evenLevel H k) := by
  obtain ⟨a, b, d, _hPositive, ha, hb, hRelation⟩ :=
    chosen_extension_pair FG hConnectedG t ht
  obtain ⟨k, ep, ⟨EG⟩, ⟨EH⟩, hConnG, hConnH, hDegG, hDegH, hTower⟩ :=
    HighDegreePhysicalEndpointFrame.exists_jointFrames G H hConnectedG hConnectedH
      hDegreeG hDegreeH hAll d (distanceRelation FG d) (distanceRelation FH d)
      (TupleDomain FG) (RootDomain FG) (TupleDomain FH) (RootDomain FH)
      (fun {_ _} h ↦ h.2.1) (fun {_ _} h ↦ h.2.1)
      (fun {_ _} h ↦ ⟨h.1, h.2.2⟩) (fun {_ _} h ↦ ⟨h.1, h.2.2⟩)
      (input_domains_disjoint FG) (input_domains_disjoint FH)
      (distanceRelationTerm old d)
      (distanceRelationTerm_apply FG hConnectedG d)
      (distanceRelationTerm_apply FH hConnectedH d)
  exact ⟨k, successorTerms old ep,
    successorPreFrame FG EG (distanceRelation_compatible FG d),
    successorPreFrame FH EH (distanceRelation_compatible FH d),
    successorPreFrame_represents_extension FG EG (distanceRelation_compatible FG d)
      t a b ha hb hRelation,
    hConnG, hConnH, hDegG, hDegH, hTower⟩

end ILGTower.Algebra.PartialCoordinateExtension
