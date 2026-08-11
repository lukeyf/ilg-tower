import ILGTower.Combinatorics.PathStencilEvaluator
import ILGTower.Graph.SaturatedWindowAlignment
import ILGTower.WL.EvenEndpointRowRecurrence

/-!
# Endpoint rows on saturated even histories

This file attaches the checked endpoint-row recurrence to the graph-only
window alignment theorem.  On a depth-`m` history containing two root
vertices at distance `2m`, the endpoint row is supported exactly at those
two endpoints.  Simultaneously, the alternating row is the signed path row:
on the saturated support its sign is parity of distance from either chosen
endpoint, and it vanishes off that support.

The proof never chooses an orientation of the line-history carrier and does
not use a provenance object.  The only temporary orientation is that of the
shortest root walk supplied by saturated window alignment; reversal
invariance removes it from the theorem statements.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenEndpointGeodesicSemantics

open ILGTower.CenterArmGeometry
open ILGTower.EndpointStencil
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.EvenHistoryWindows
open ILGTower.NestedCenterBlocks
open ILGTower.PathStencilEvaluator
open ILGTower.SaturatedWindowAlignment

universe u

local instance geodesicSemanticsVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance geodesicSemanticsAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- Restrict a certified even-level prefix by one level. -/
theorem previousPrefix
    {G : FiniteSimpleGraph.{u}} {m d : Nat}
    (P : Prefix G (m + 1) d) : Prefix G m d := by
  constructor
  intro k hk
  exact P.minDegree k (Nat.lt_succ_of_lt hk)

/-! ## Orientation-free row values -/

/-- The sum of the two endpoint indicators.  When the endpoints coincide
(the virtual depth-zero case), its value there is automatically `2`. -/
def endpointIndicator {X : Type*} [DecidableEq X] (x y v : X) : ℝ :=
  (if v = x then 1 else 0) + (if v = y then 1 else 0)

/-- The alternating signed row selected by one endpoint of a saturated
history.  A later theorem shows that selecting the other endpoint gives the
same row because the total geodesic length is even. -/
noncomputable def alternatingGeodesicValue
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) (x : G.Vertex) (v : G.Vertex) : ℝ :=
  if v ∈ evenRootSupport G m h then
    (-1 : ℝ) ^ G.graph.dist x v
  else 0

/-- Endpoint indicators are exactly the real endpoint-stencil evaluator on
the corresponding path window. -/
theorem endpointIndicator_eq_realWindowRow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (start width : Nat) :
    endpointIndicator (p.getVert start) (p.getVert (start + width)) v =
      realWindowRowEvaluator p start width (1 + z ^ width) v := by
  symm
  simpa only [endpointIndicator, eq_comm] using
    real_windowRow_endpointPolynomial (v := v) p start width

/-- A support equality with a bounded shortest-path window converts the
orientation-free alternating semantic value to the real stencil row. -/
theorem alternatingGeodesicValue_eq_realWindowRow
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : EvenVertex G m)
    {x y : G.Vertex} (p : G.graph.Walk x y)
    (hpShortest : p.length = G.graph.dist x y)
    (start width : Nat) (hBound : start + width ≤ p.length)
    (hSupport : evenRootSupport G m h =
      SaturatedWindowAlignment.pathWindow p start (start + width))
    (v : G.Vertex) :
    alternatingGeodesicValue G m h (p.getVert start) v =
      realWindowRowEvaluator p start width
        (alternatingStencil width) v := by
  unfold alternatingGeodesicValue
  rw [hSupport]
  symm
  exact real_windowRow_alternatingStencil
    p hpShortest start width hBound

/-! ## Metric coordinates inside a shortest walk -/

/-- Every interval of a shortest walk is again geodesic: the distance
between vertices at indices `i ≤ j` is exactly `j-i`. -/
theorem dist_getVert_getVert_of_shortest
    {X : Type*} {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    {i j : Nat} (hij : i ≤ j) (hj : j ≤ p.length) :
    K.dist (p.getVert i) (p.getVert j) = j - i := by
  have hdropShortest :
      (p.drop i).length = K.dist (p.getVert i) y :=
    SimpleGraph.length_eq_dist_of_subwalk hpShortest
      (p.isSubwalk_drop i)
  have hindex : j - i ≤ (p.drop i).length := by
    simp only [SimpleGraph.Walk.drop_length]
    omega
  have hdist :=
    dist_start_getVert_of_length_eq_dist
      (p.drop i) hdropShortest hindex
  simpa only [SimpleGraph.Walk.drop_getVert,
    Nat.add_sub_of_le hij] using hdist

/-! ## The genuine virtual-depth base case -/

/-- Both row semantics at virtual depth zero.  Membership in the singleton
root support identifies both selected endpoints with the history vertex. -/
theorem endpoint_alternating_apply_of_geodesic_zero
    (G : FiniteSimpleGraph.{u}) (h : EvenVertex G 0)
    {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G 0 h)
    (hy : y ∈ evenRootSupport G 0 h)
    (_hDist : G.graph.dist x y = 0)
    (z : EvenVertex G 0) :
    endpointMatrix G 0 h z =
        endpointIndicator x y (rootCenter G 0 z) ∧
      alternatingMatrix G 0 h z =
        alternatingGeodesicValue G 0 h x (rootCenter G 0 z) := by
  have hxEq : x = h :=
    (mem_evenRootSupport_zero_iff G h x).mp hx
  have hyEq : y = h :=
    (mem_evenRootSupport_zero_iff G h y).mp hy
  subst x
  subst y
  constructor
  · rw [endpointMatrix_zero_apply]
    change (if h = z then 2 else 0) = endpointIndicator h h z
    by_cases hz : z = h
    · subst z
      norm_num [endpointIndicator]
    · have hhz : h ≠ z := Ne.symm hz
      rw [if_neg hhz]
      simp only [endpointIndicator, if_neg hz, zero_add]
  · rw [alternatingMatrix_zero_apply]
    change (if h = z then 1 else 0) =
      alternatingGeodesicValue G 0 h h z
    by_cases hz : z = h
    · subst z
      rw [if_pos rfl]
      unfold alternatingGeodesicValue
      rw [if_pos ((mem_evenRootSupport_zero_iff G h h).mpr rfl)]
      simp
    · have hzNot : z ∉ evenRootSupport G 0 h := by
        intro hzMem
        exact hz ((mem_evenRootSupport_zero_iff G h z).mp hzMem)
      rw [if_neg (Ne.symm hz)]
      unfold alternatingGeodesicValue
      split
      · rename_i hzMem
        exact (hzNot hzMem).elim
      · rfl

/-! ## Simultaneous geodesic row semantics -/

/-- **Simultaneous endpoint/alternating semantics.**  The degree-five
prefix is used only to justify the checked row recurrence at each earlier
even level.  Saturation is expressed solely by the existence of two support
vertices at the full distance `2m`. -/
theorem endpoint_alternatingMatrix_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) :
    ∀ (m : Nat) (_P : Prefix G m 5)
      (h : EvenVertex G m) {x y : G.Vertex},
      x ∈ evenRootSupport G m h →
      y ∈ evenRootSupport G m h →
      G.graph.dist x y = 2 * m →
      ∀ z : EvenVertex G m,
        endpointMatrix G m h z =
            endpointIndicator x y (rootCenter G m z) ∧
          alternatingMatrix G m h z =
            alternatingGeodesicValue G m h x (rootCenter G m z) := by
  intro m
  induction m with
  | zero =>
      intro _P h x y hx hy hDist z
      exact endpoint_alternating_apply_of_geodesic_zero
        G h hx hy (by simpa only [Nat.mul_zero] using hDist) z
  | succ m ih =>
      intro P h x y hx hy hDist z
      obtain ⟨p, _hpPath, hpLength, hpSupport,
          hCenterWindow, hOuterWindows⟩ :=
        exists_shortestPath_window_alignment G m h hx hy (by
          simpa only [Nat.succ_eq_add_one] using hDist)
      have hpShortest : p.length = G.graph.dist x y := by
        omega
      have hpEnd : p.getVert (2 * m + 2) = y := by
        rw [← hpLength]
        exact p.getVert_length
      have hdegree : EvenMinDegreeAtLeast G m 5 :=
        P.levelDegree (Nat.lt_succ_self m)
      have hTopWindow :
          evenRootSupport G (m + 1) h =
            SaturatedWindowAlignment.pathWindow
              p 0 (0 + (2 * m + 2)) := by
        calc
          evenRootSupport G (m + 1) h = p.support.toFinset :=
            hpSupport.symm
          _ = SaturatedWindowAlignment.pathWindow p 0 p.length :=
            (pathWindow_zero_length p).symm
          _ = SaturatedWindowAlignment.pathWindow
                p 0 (0 + (2 * m + 2)) := by
            rw [Nat.zero_add, hpLength]
      have childRows
          (q : EvenVertex G m) (start : Nat)
          (hBound : start + 2 * m ≤ p.length)
          (hSupport : evenRootSupport G m q =
            SaturatedWindowAlignment.pathWindow
              p start (start + 2 * m)) :
          endpointMatrix G m q (evenCenterStep G m z) =
              realWindowRowEvaluator p start (2 * m)
                (1 + EndpointStencil.z ^ (2 * m))
                (rootCenter G m (evenCenterStep G m z)) ∧
            alternatingMatrix G m q (evenCenterStep G m z) =
              realWindowRowEvaluator p start (2 * m)
                (alternatingStencil (2 * m))
                (rootCenter G m (evenCenterStep G m z)) := by
        have hStartMem :
            p.getVert start ∈ evenRootSupport G m q := by
          rw [hSupport, mem_pathWindow]
          exact ⟨start, le_rfl, by omega, rfl⟩
        have hEndMem :
            p.getVert (start + 2 * m) ∈
              evenRootSupport G m q := by
          rw [hSupport, mem_pathWindow]
          exact ⟨start + 2 * m, by omega, le_rfl, rfl⟩
        have hChildDist :
            G.graph.dist (p.getVert start)
                (p.getVert (start + 2 * m)) = 2 * m := by
          have hdist := dist_getVert_getVert_of_shortest
            p hpShortest (show start ≤ start + 2 * m by omega) hBound
          omega
        have hRows := ih (previousPrefix P) q
          hStartMem hEndMem hChildDist (evenCenterStep G m z)
        constructor
        · exact hRows.1.trans
            (endpointIndicator_eq_realWindowRow
              p start (2 * m))
        · exact hRows.2.trans
            (alternatingGeodesicValue_eq_realWindowRow
              G m q p hpShortest start (2 * m) hBound hSupport
              (rootCenter G m (evenCenterStep G m z)))
      have hCenterSupport :
          evenRootSupport G m (evenCenterStep G m h) =
            SaturatedWindowAlignment.pathWindow
              p 1 (1 + 2 * m) := by
        simpa only [centerSupport, Nat.add_comm] using hCenterWindow
      have hCenterRows := childRows
        (evenCenterStep G m h) 1 (by omega) hCenterSupport
      have hOuterAlternating :
          alternatingMatrix G m
                (sourceOuterEndpoint (evenGraph G m) h)
                (evenCenterStep G m z) +
              alternatingMatrix G m
                (targetOuterEndpoint (evenGraph G m) h)
                (evenCenterStep G m z) =
            realWindowRowEvaluator p 0 (2 * m)
                (alternatingStencil (2 * m))
                (rootCenter G m (evenCenterStep G m z)) +
              realWindowRowEvaluator p 2 (2 * m)
                (alternatingStencil (2 * m))
                (rootCenter G m (evenCenterStep G m z)) := by
        rcases hOuterWindows with hOuter | hOuter
        · have hSourceSupport :
              evenRootSupport G m
                  (sourceOuterEndpoint (evenGraph G m) h) =
                SaturatedWindowAlignment.pathWindow
                  p 0 (0 + 2 * m) := by
            simpa only [sourceSupport, Nat.zero_add] using hOuter.1
          have hTargetSupport :
              evenRootSupport G m
                  (targetOuterEndpoint (evenGraph G m) h) =
                SaturatedWindowAlignment.pathWindow
                  p 2 (2 + 2 * m) := by
            simpa only [targetSupport, Nat.add_comm] using hOuter.2
          have hSourceRows := childRows
            (sourceOuterEndpoint (evenGraph G m) h)
            0 (by omega) hSourceSupport
          have hTargetRows := childRows
            (targetOuterEndpoint (evenGraph G m) h)
            2 (by omega) hTargetSupport
          rw [hSourceRows.2, hTargetRows.2]
        · have hSourceSupport :
              evenRootSupport G m
                  (sourceOuterEndpoint (evenGraph G m) h) =
                SaturatedWindowAlignment.pathWindow
                  p 2 (2 + 2 * m) := by
            simpa only [sourceSupport, Nat.add_comm] using hOuter.1
          have hTargetSupport :
              evenRootSupport G m
                  (targetOuterEndpoint (evenGraph G m) h) =
                SaturatedWindowAlignment.pathWindow
                  p 0 (0 + 2 * m) := by
            simpa only [targetSupport, Nat.zero_add] using hOuter.2
          have hSourceRows := childRows
            (sourceOuterEndpoint (evenGraph G m) h)
            2 (by omega) hSourceSupport
          have hTargetRows := childRows
            (targetOuterEndpoint (evenGraph G m) h)
            0 (by omega) hTargetSupport
          rw [hSourceRows.2, hTargetRows.2]
          ring
      have hEndpointEvaluator :
          endpointMatrix G (m + 1) h z =
            realWindowRowEvaluator p 0 (2 * m + 2)
              (1 + EndpointStencil.z ^ (2 * m + 2))
              (rootCenter G m (evenCenterStep G m z)) := by
        calc
          endpointMatrix G (m + 1) h z =
              alternatingMatrix G m
                  (sourceOuterEndpoint (evenGraph G m) h)
                  (evenCenterStep G m z) +
                2 * alternatingMatrix G m
                  (evenCenterStep G m h) (evenCenterStep G m z) +
                alternatingMatrix G m
                  (targetOuterEndpoint (evenGraph G m) h)
                  (evenCenterStep G m z) -
                endpointMatrix G m
                  (evenCenterStep G m h) (evenCenterStep G m z) :=
            endpointMatrix_succ_apply G m hdegree h z
          _ =
              (alternatingMatrix G m
                    (sourceOuterEndpoint (evenGraph G m) h)
                    (evenCenterStep G m z) +
                alternatingMatrix G m
                    (targetOuterEndpoint (evenGraph G m) h)
                    (evenCenterStep G m z)) +
                2 * alternatingMatrix G m
                  (evenCenterStep G m h) (evenCenterStep G m z) -
                endpointMatrix G m
                  (evenCenterStep G m h) (evenCenterStep G m z) := by
            ring
          _ =
              (realWindowRowEvaluator p 0 (2 * m)
                    (alternatingStencil (2 * m))
                    (rootCenter G m (evenCenterStep G m z)) +
                realWindowRowEvaluator p 2 (2 * m)
                    (alternatingStencil (2 * m))
                    (rootCenter G m (evenCenterStep G m z))) +
                2 * realWindowRowEvaluator p 1 (2 * m)
                  (alternatingStencil (2 * m))
                  (rootCenter G m (evenCenterStep G m z)) -
                realWindowRowEvaluator p 1 (2 * m)
                  (1 + EndpointStencil.z ^ (2 * m))
                  (rootCenter G m (evenCenterStep G m z)) := by
            rw [hOuterAlternating, hCenterRows.2, hCenterRows.1]
          _ =
              realWindowRowEvaluator p 0 (2 * m)
                    (alternatingStencil (2 * m))
                    (rootCenter G m (evenCenterStep G m z)) +
                2 * realWindowRowEvaluator p 1 (2 * m)
                  (alternatingStencil (2 * m))
                  (rootCenter G m (evenCenterStep G m z)) +
                realWindowRowEvaluator p 2 (2 * m)
                  (alternatingStencil (2 * m))
                  (rootCenter G m (evenCenterStep G m z)) -
                realWindowRowEvaluator p 1 (2 * m)
                  (1 + EndpointStencil.z ^ (2 * m))
                  (rootCenter G m (evenCenterStep G m z)) := by
            ring
          _ = realWindowRowEvaluator p 0 (2 * m + 2)
                (1 + EndpointStencil.z ^ (2 * m + 2))
                (rootCenter G m (evenCenterStep G m z)) := by
            simpa only [Nat.zero_add] using
              real_windowRow_endpointStep_oneTwoOne
                (v := rootCenter G m (evenCenterStep G m z))
                p hpShortest 0 m (by omega)
      have hEndpoint :
          endpointMatrix G (m + 1) h z =
            endpointIndicator x y (rootCenter G (m + 1) z) := by
        calc
          endpointMatrix G (m + 1) h z =
              realWindowRowEvaluator p 0 (2 * m + 2)
                (1 + EndpointStencil.z ^ (2 * m + 2))
                (rootCenter G m (evenCenterStep G m z)) :=
            hEndpointEvaluator
          _ = endpointIndicator (p.getVert 0)
                (p.getVert (0 + (2 * m + 2)))
                (rootCenter G m (evenCenterStep G m z)) :=
            (endpointIndicator_eq_realWindowRow
              p 0 (2 * m + 2)).symm
          _ = endpointIndicator x y (rootCenter G (m + 1) z) := by
            simp only [p.getVert_zero, Nat.zero_add, hpEnd,
              rootCenter_succ]
      have hTopAlternating :
          alternatingGeodesicValue G (m + 1) h x
              (rootCenter G (m + 1) z) =
            realWindowRowEvaluator p 0 (2 * m + 2)
              (alternatingStencil (2 * m + 2))
              (rootCenter G m (evenCenterStep G m z)) := by
        calc
          alternatingGeodesicValue G (m + 1) h x
                (rootCenter G (m + 1) z) =
              alternatingGeodesicValue G (m + 1) h (p.getVert 0)
                (rootCenter G m (evenCenterStep G m z)) := by
            simp only [p.getVert_zero, rootCenter_succ]
          _ = realWindowRowEvaluator p 0 (2 * m + 2)
                (alternatingStencil (2 * m + 2))
                (rootCenter G m (evenCenterStep G m z)) :=
            alternatingGeodesicValue_eq_realWindowRow
              G (m + 1) h p hpShortest 0 (2 * m + 2)
                (by omega) hTopWindow
                (rootCenter G m (evenCenterStep G m z))
      constructor
      · exact hEndpoint
      · calc
          alternatingMatrix G (m + 1) h z =
              endpointMatrix G (m + 1) h z -
                alternatingMatrix G m
                  (evenCenterStep G m h) (evenCenterStep G m z) :=
            alternatingMatrix_succ_apply G m hdegree h z
          _ = realWindowRowEvaluator p 0 (2 * m + 2)
                  (1 + EndpointStencil.z ^ (2 * m + 2))
                  (rootCenter G m (evenCenterStep G m z)) -
                realWindowRowEvaluator p 1 (2 * m)
                  (alternatingStencil (2 * m))
                  (rootCenter G m (evenCenterStep G m z)) := by
            rw [hEndpointEvaluator, hCenterRows.2]
          _ = realWindowRowEvaluator p 0 (2 * m + 2)
                (alternatingStencil (2 * m + 2))
                (rootCenter G m (evenCenterStep G m z)) := by
            simpa only [Nat.zero_add] using
              real_windowRow_alternatingStep
                (v := rootCenter G m (evenCenterStep G m z))
                p hpShortest 0 m (by omega)
          _ = alternatingGeodesicValue G (m + 1) h x
                (rootCenter G (m + 1) z) :=
            hTopAlternating.symm

/-! ## Headline endpoint selector and orientation invariance -/

/-- **Geodesic endpoint selector.**  On every saturated depth-`m` history,
the checked endpoint matrix returns precisely the two root-centre endpoint
indicators.  At `m=0` the endpoints coincide, so the value there is `2`. -/
theorem endpointMatrix_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (z : EvenVertex G m) :
    endpointMatrix G m h z =
      (if rootCenter G m z = x then 1 else 0) +
        (if rootCenter G m z = y then 1 else 0) := by
  simpa only [endpointIndicator] using
    (endpoint_alternatingMatrix_apply_of_geodesic
      G m P h hx hy hDist z).1

/-- The simultaneously proved alternating-row semantics. -/
theorem alternatingMatrix_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (z : EvenVertex G m) :
    alternatingMatrix G m h z =
      alternatingGeodesicValue G m h x (rootCenter G m z) :=
  (endpoint_alternatingMatrix_apply_of_geodesic
    G m P h hx hy hDist z).2

/-- Selecting the other endpoint reverses an even geodesic and leaves the
alternating row unchanged.  Surjectivity of the root-centre map upgrades
the row equality to every root vertex. -/
theorem alternatingGeodesicValue_swap
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (v : G.Vertex) :
    alternatingGeodesicValue G m h x v =
      alternatingGeodesicValue G m h y v := by
  obtain ⟨z, rfl⟩ := P.rootSurjectiveOfFive v
  have hDist' : G.graph.dist y x = 2 * m := by
    rw [G.graph.dist_comm]
    exact hDist
  exact
    (alternatingMatrix_apply_of_geodesic
      G m P h hx hy hDist z).symm.trans
      (alternatingMatrix_apply_of_geodesic
        G m P h hy hx hDist' z)

end ILGTower.EvenEndpointGeodesicSemantics
