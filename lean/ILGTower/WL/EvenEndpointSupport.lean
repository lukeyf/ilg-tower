import ILGTower.Graph.EvenHistoryWindows
import ILGTower.WL.EvenEndpointRowRecurrence

/-!
# Support containment for even endpoint rows

The endpoint and alternating matrices are defined on an even iterated-line
carrier, while their intended root support is read through the composite
centre map.  This file proves the one-sided support statement needed for a
later square saturation mask: a nonzero entry in either row can occur only
above a root vertex in the history's transported ancestry support.

The proof is simultaneous in the two rows.  At a successor, the checked row
recurrences only inspect the source, centre, and target child histories, and
`evenRootSupport_succ_window` identifies the new support with the union of
exactly those three child supports.  No saturation hypothesis is used.  In
particular, nothing here asserts a converse or identifies the coefficients
of a nonsaturated row.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenEndpointSupport

open ILGTower.CenterArmGeometry
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.EvenHistoryWindows
open ILGTower.LineHistorySupport
open ILGTower.NestedCenterBlocks

universe u

local instance endpointSupportVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance endpointSupportAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- **Simultaneous row-support containment.**  At every certified even
depth, a nonzero endpoint or alternating entry projects to a root vertex in
the ancestry support of its row history. -/
theorem endpoint_alternatingMatrix_ne_zero_imp_mem_evenRootSupport
    (G : FiniteSimpleGraph.{u}) :
    ∀ (m : Nat) (_P : Prefix G m 5) (h z : EvenVertex G m),
      (endpointMatrix G m h z ≠ 0 →
          rootCenter G m z ∈ evenRootSupport G m h) ∧
        (alternatingMatrix G m h z ≠ 0 →
          rootCenter G m z ∈ evenRootSupport G m h) := by
  intro m
  induction m with
  | zero =>
      intro _P h z
      have hSelf :
          rootCenter G 0 h ∈ evenRootSupport G 0 h := by
        rw [rootCenter_zero]
        unfold evenRootSupport
        rw [mem_rootSupport_zero_iff, evenHistoryEquiv_zero_apply]
      constructor
      · intro hne
        have hzh : z = h := by
          by_contra hz
          have hhz : h ≠ z := Ne.symm hz
          apply hne
          rw [endpointMatrix_zero_apply]
          simp [hhz]
        subst z
        exact hSelf
      · intro hne
        have hzh : z = h := by
          by_contra hz
          have hhz : h ≠ z := Ne.symm hz
          apply hne
          rw [alternatingMatrix_zero_apply]
          simp [hhz]
        subst z
        exact hSelf
  | succ m ih =>
      intro P h z
      have Pprev : Prefix G m 5 := by
        constructor
        intro k hk
        exact P.minDegree k (Nat.lt_succ_of_lt hk)
      have hdegree : EvenMinDegreeAtLeast G m 5 :=
        P.levelDegree (Nat.lt_succ_self m)
      have hzero_of_not_mem
          (hnot : rootCenter G (m + 1) z ∉
            evenRootSupport G (m + 1) h) :
          endpointMatrix G (m + 1) h z = 0 ∧
            alternatingMatrix G (m + 1) h z = 0 := by
        have hSourceNot :
            rootCenter G m (evenCenterStep G m z) ∉
              evenRootSupport G m
                (sourceOuterEndpoint (evenGraph G m) h) := by
          intro hmem
          apply hnot
          rw [rootCenter_succ, evenRootSupport_succ_window,
            Finset.mem_union, Finset.mem_union]
          exact Or.inl (Or.inl hmem)
        have hCenterNot :
            rootCenter G m (evenCenterStep G m z) ∉
              evenRootSupport G m (evenCenterStep G m h) := by
          intro hmem
          apply hnot
          rw [rootCenter_succ, evenRootSupport_succ_window,
            Finset.mem_union, Finset.mem_union]
          exact Or.inl (Or.inr hmem)
        have hTargetNot :
            rootCenter G m (evenCenterStep G m z) ∉
              evenRootSupport G m
                (targetOuterEndpoint (evenGraph G m) h) := by
          intro hmem
          apply hnot
          rw [rootCenter_succ, evenRootSupport_succ_window,
            Finset.mem_union, Finset.mem_union]
          exact Or.inr hmem
        have hSourceRows := ih Pprev
          (sourceOuterEndpoint (evenGraph G m) h)
          (evenCenterStep G m z)
        have hCenterRows := ih Pprev
          (evenCenterStep G m h) (evenCenterStep G m z)
        have hTargetRows := ih Pprev
          (targetOuterEndpoint (evenGraph G m) h)
          (evenCenterStep G m z)
        have hSourceAlternatingZero :
            alternatingMatrix G m
                (sourceOuterEndpoint (evenGraph G m) h)
                (evenCenterStep G m z) = 0 := by
          by_contra hne
          exact hSourceNot (hSourceRows.2 hne)
        have hCenterAlternatingZero :
            alternatingMatrix G m
                (evenCenterStep G m h) (evenCenterStep G m z) = 0 := by
          by_contra hne
          exact hCenterNot (hCenterRows.2 hne)
        have hTargetAlternatingZero :
            alternatingMatrix G m
                (targetOuterEndpoint (evenGraph G m) h)
                (evenCenterStep G m z) = 0 := by
          by_contra hne
          exact hTargetNot (hTargetRows.2 hne)
        have hCenterEndpointZero :
            endpointMatrix G m
                (evenCenterStep G m h) (evenCenterStep G m z) = 0 := by
          by_contra hne
          exact hCenterNot (hCenterRows.1 hne)
        have hEndpointZero :
            endpointMatrix G (m + 1) h z = 0 := by
          rw [endpointMatrix_succ_apply G m hdegree]
          simp [hSourceAlternatingZero, hCenterAlternatingZero,
            hTargetAlternatingZero, hCenterEndpointZero]
        have hAlternatingZero :
            alternatingMatrix G (m + 1) h z = 0 := by
          rw [alternatingMatrix_succ_apply G m hdegree]
          simp [hEndpointZero, hCenterAlternatingZero]
        exact ⟨hEndpointZero, hAlternatingZero⟩
      constructor
      · intro hne
        by_contra hnot
        exact hne (hzero_of_not_mem hnot).1
      · intro hne
        by_contra hnot
        exact hne (hzero_of_not_mem hnot).2

/-- A nonzero endpoint entry lies over the transported root support. -/
theorem rootCenter_mem_evenRootSupport_of_endpointMatrix_ne_zero
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h z : EvenVertex G m) (hne : endpointMatrix G m h z ≠ 0) :
    rootCenter G m z ∈ evenRootSupport G m h :=
  (endpoint_alternatingMatrix_ne_zero_imp_mem_evenRootSupport
    G m P h z).1 hne

/-- A nonzero alternating entry lies over the transported root support. -/
theorem rootCenter_mem_evenRootSupport_of_alternatingMatrix_ne_zero
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h z : EvenVertex G m) (hne : alternatingMatrix G m h z ≠ 0) :
    rootCenter G m z ∈ evenRootSupport G m h :=
  (endpoint_alternatingMatrix_ne_zero_imp_mem_evenRootSupport
    G m P h z).2 hne

end ILGTower.EvenEndpointSupport
