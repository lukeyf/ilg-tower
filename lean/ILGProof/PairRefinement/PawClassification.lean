import ILGProof.PairRefinement.FiniteRootEncoding
import Lean.Elab.Tactic.Decide

/-!
# Finite classification for the paw root

This file kernel-checks the exhaustive finite classification used for the paw
case of the directly resolved roots lemma.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

/-- The compact encoded-line-graph form of the paw profile. -/
def CompactPawLineProfile {n : Nat} (s : Finset (UpperEdge n)) : Prop :=
  s.card = 4 ∧
    degreeMultiplicity (encodedLineGraph s) 2 = 2 ∧
    degreeMultiplicity (encodedLineGraph s) 3 = 2

instance compactPawLineProfileDecidable {n : Nat}
    (s : Finset (UpperEdge n)) :
    Decidable (CompactPawLineProfile s) := by
  unfold CompactPawLineProfile
  infer_instance

/-- The ordinary and compact paw profiles agree. -/
theorem paw_profile_iff_compact {n : Nat} (s : Finset (UpperEdge n)) :
    HasPawLineProfile (graphOfUpperEdgeSet s) ↔
      CompactPawLineProfile s := by
  unfold HasPawLineProfile CompactPawLineProfile
  have hcard := card_edgeSet_graphOfUpperEdgeSet s
  have htwo := degreeMultiplicity_eq_of_iso
    (encodedLineGraph s) (graphOfUpperEdgeSet s).lineGraph
    (encodedLineGraphIso s) 2
  have hthree := degreeMultiplicity_eq_of_iso
    (encodedLineGraph s) (graphOfUpperEdgeSet s).lineGraph
    (encodedLineGraphIso s) 3
  omega

/-- The compact exhaustive computation underlying
`paw_code_classification`. -/
private theorem paw_compact_classification :
    ∀ n : Fin 6, ∀ s : Finset (UpperEdge n),
      CompactPawLineProfile s →
      (graphOfUpperEdgeSet s).Connected →
      GraphIsoWitness (graphOfUpperEdgeSet s) pawGraph := by
  unfold CompactPawLineProfile degreeMultiplicity GraphIsoWitness
  set_option maxRecDepth 100000 in
    decide +kernel

/-- Exhaustive upper-edge classification for every possible paw-sized
connected root.  `decide +kernel` constructs a proof term checked by Lean's
kernel; unlike `native_decide`, it introduces no compiler-trust axiom. -/
theorem paw_code_classification :
    ∀ n : Fin 6, ∀ s : Finset (UpperEdge n),
      HasPawLineProfile (graphOfUpperEdgeSet s) →
      (graphOfUpperEdgeSet s).Connected →
      GraphIsoWitness (graphOfUpperEdgeSet s) pawGraph := by
  intro n s hprofile hconnected
  exact paw_compact_classification n s
    ((paw_profile_iff_compact s).mp hprofile) hconnected

/-- Every connected graph with fewer than six vertices and the paw line
profile is a paw. -/
theorem paw_fin_classification {n : Nat} (hn : n < 6)
    (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
    (hprofile : HasPawLineProfile G) (hconnected : G.Connected) :
    Nonempty (G ≃g pawGraph) := by
  let s := upperEdgeSet G
  have heq : graphOfUpperEdgeSet s = G :=
    graphOfUpperEdgeSet_upperEdgeSet G
  have hcode := paw_code_classification ⟨n, hn⟩ s
  have hprofile' : HasPawLineProfile (graphOfUpperEdgeSet s) := by
    simpa only [heq] using hprofile
  have hconnected' : (graphOfUpperEdgeSet s).Connected := by
    simpa only [heq] using hconnected
  have hiso := nonempty_iso_of_graphIsoWitness
    (hcode hprofile' hconnected')
  simpa only [heq] using hiso

end ILGProof.PairRefinement
