import ILGProof.VertexRefinement.StableBridge
import ILGProof.VertexRefinement.SupportedEquitableCells
import Mathlib.Combinatorics.SimpleGraph.DegreeSum
import Mathlib.Combinatorics.SimpleGraph.LineGraph

/-!
# Endpoint-color cells on line graphs

An equitable root coloring induces a coloring of root edges by the unordered
pair of endpoint colors.  This file develops the finite incidence identities
needed to show that matched equitable root colorings induce matched equitable
line-graph colorings.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false

open scoped Sym2 BigOperators

namespace ILGProof.VertexRefinement

universe u v w q

variable {X : Type u} {Y : Type q} {C : Type v} {D : Type w}

/-- The unordered pair of endpoint colors carried by a root edge. -/
def edgeEndpointColor {G : SimpleGraph X} (color : X -> C) (edge : G.edgeSet) :
    Sym2 C :=
  Sym2.map color edge.1

/-- The endpoint-color pair carried by an oriented root edge. -/
def dartEndpointColor {G : SimpleGraph X} (color : X -> C) (dart : G.Dart) :
    Sym2 C :=
  s(color dart.fst, color dart.snd)

/-- The endpoint-color multiset of all oriented edges leaving `u`. -/
def incidentEndpointColorMultiset
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (u : X) : Multiset (Sym2 C) :=
  (G.neighborFinset u).val.map fun v => s(color u, color v)

/-- Root neighbor-profile equality transports the complete multiset of
endpoint-colored incident edges. -/
theorem incidentEndpointColorMultiset_eq_of_profiles
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (colorG : X -> C) (colorH : Y -> C)
    {u : X} {x : Y} (hcolor : colorG u = colorH x)
    (hprofile : neighborColorMultiset G colorG u =
      neighborColorMultiset H colorH x) :
    incidentEndpointColorMultiset G colorG u =
      incidentEndpointColorMultiset H colorH x := by
  unfold incidentEndpointColorMultiset neighborColorMultiset at *
  calc
    (G.neighborFinset u).val.map (fun v => s(colorG u, colorG v)) =
        ((G.neighborFinset u).val.map colorG).map
          (fun c => s(colorG u, c)) := by
      simp [Multiset.map_map]
    _ = ((H.neighborFinset x).val.map colorH).map
          (fun c => s(colorG u, c)) := by rw [hprofile]
    _ = ((H.neighborFinset x).val.map colorH).map
          (fun c => s(colorH x, c)) := by rw [hcolor]
    _ = (H.neighborFinset x).val.map
          (fun y => s(colorH x, colorH y)) := by
      simp [Multiset.map_map]

/-- Darts are equivalently a root vertex together with one of its neighbors. -/
def sigmaNeighborEquivDart
    (G : SimpleGraph X) : (Sigma fun u => G.neighborSet u) ≃ G.Dart where
  toFun p := ⟨(p.1, p.2.1), p.2.2⟩
  invFun d := ⟨d.fst, ⟨d.snd, d.adj⟩⟩
  left_inv p := by
    rcases p with ⟨u, v, huv⟩
    rfl
  right_inv d := by
    apply SimpleGraph.Dart.ext
    rfl

/-- The global dart endpoint-color histogram is the sum of the incident
endpoint-color multisets over all root vertices. -/
theorem dartColorHistogram_eq_sum_incident
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) :
    colorHistogram (dartEndpointColor (G := G) color) =
      ∑ u : X, incidentEndpointColorMultiset G color u := by
  classical
  unfold colorHistogram incidentEndpointColorMultiset dartEndpointColor
  rw [← Finset.map_univ_equiv (sigmaNeighborEquivDart G)]
  simp only [Finset.map_val, Multiset.map_map, Function.comp_apply]
  change
    (Finset.univ : Finset (Sigma fun u => G.neighborSet u)).val.map
        (fun p => s(color p.1, color p.2.1)) = _
  apply Multiset.ext.mpr
  intro q
  rw [show (∑ u : X,
      (G.neighborFinset u).val.map fun v => s(color u, color v)) =
      ∑ u ∈ (Finset.univ : Finset X),
        (G.neighborFinset u).val.map fun v => s(color u, color v) by rfl]
  rw [Multiset.count_sum']
  simp only [Multiset.count_map]
  change
    ((Finset.univ : Finset (Sigma fun u => G.neighborSet u)).filter
      (fun p => q = s(color p.1, color p.2.1))).card =
      ∑ u : X, ((G.neighborSet u).toFinset.filter
        (fun v => q = s(color u, color v))).card
  rw [← Finset.univ_sigma_univ, Finset.filter_sigma]
  simp only [Finset.card_sigma]
  apply Finset.sum_congr rfl
  intro u hu
  apply Finset.card_bij (fun x hx => x.1)
  · intro x hx
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx
    simp only [Finset.mem_filter, Set.mem_toFinset]
    exact ⟨x.2, hx⟩
  · intro x hx y hy hxy
    exact Subtype.ext hxy
  · intro v hv
    simp only [Finset.mem_filter, Set.mem_toFinset] at hv
    refine ⟨⟨v, hv.1⟩, ?_, rfl⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact hv.2

/-- Reversing a dart does not change its unordered endpoint color. -/
@[simp]
theorem dartEndpointColor_symm {G : SimpleGraph X}
    (color : X -> C) (dart : G.Dart) :
    dartEndpointColor color dart.symm = dartEndpointColor color dart := by
  simp [dartEndpointColor]

/-- A dart and its underlying edge carry the same endpoint color. -/
@[simp]
theorem dartEndpointColor_eq_edgeEndpointColor
    {G : SimpleGraph X} (color : X -> C) (dart : G.Dart) :
    dartEndpointColor color dart =
      edgeEndpointColor color ⟨dart.edge, dart.edge_mem⟩ := by
  rfl

/-- Matched equitable root profiles give equal global endpoint-colored dart
histograms. -/
theorem dartColorHistograms_eq_of_matchedRootProfiles
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (colorG : X -> C) (colorH : Y -> C)
    (hhist : SameColorHistogram colorG colorH)
    (hprofiles : forall u x, colorG u = colorH x ->
      neighborColorMultiset G colorG u =
        neighborColorMultiset H colorH x) :
    SameColorHistogram (dartEndpointColor (G := G) colorG)
      (dartEndpointColor (G := H) colorH) := by
  unfold SameColorHistogram
  rw [dartColorHistogram_eq_sum_incident,
    dartColorHistogram_eq_sum_incident]
  have hincident : SameColorHistogram
      (incidentEndpointColorMultiset G colorG)
      (incidentEndpointColorMultiset H colorH) := by
    apply sameColorHistogram_of_matchedByCells_on_support
      colorG colorH hhist
    intro u x hcolor
    exact incidentEndpointColorMultiset_eq_of_profiles G H
      colorG colorH hcolor (hprofiles u x hcolor)
  have hsum := congrArg Multiset.sum hincident
  simpa [colorHistogram] using hsum

/-- Counting endpoint-colored edge subtypes is the same as filtering the raw
finite root-edge set. -/
theorem edgeEndpointColorMultiplicity_eq_raw
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (q : Sym2 C) :
    colorMultiplicity (edgeEndpointColor (G := G) color) q =
      (G.edgeFinset.filter fun e => Sym2.map color e = q).card := by
  unfold colorMultiplicity
  apply Finset.card_bij (fun edge hedge => edge.1)
  · intro edge hedge
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hedge
    simp only [Finset.mem_filter, SimpleGraph.mem_edgeFinset]
    exact ⟨edge.2, hedge⟩
  · intro edge hedge other hother heq
    exact Subtype.ext heq
  · intro e he
    simp only [Finset.mem_filter, SimpleGraph.mem_edgeFinset] at he
    refine ⟨⟨e, he.1⟩, ?_, rfl⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact he.2

/-- Every endpoint-colored undirected edge contributes its two orientations
to the dart histogram. -/
theorem dartEndpointColorMultiplicity_eq_two_mul_edge
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (q : Sym2 C) :
    colorMultiplicity (dartEndpointColor (G := G) color) q =
      2 * colorMultiplicity (edgeEndpointColor (G := G) color) q := by
  classical
  let darts : Finset G.Dart :=
    Finset.univ.filter fun d => dartEndpointColor color d = q
  let edges : Finset (Sym2 X) :=
    G.edgeFinset.filter fun e => Sym2.map color e = q
  have hmaps : (darts : Set G.Dart).MapsTo SimpleGraph.Dart.edge edges := by
    intro d hd
    have hd' : d ∈ darts := hd
    have hedge : d.edge ∈ edges := by
      apply Finset.mem_filter.mpr
      refine ⟨SimpleGraph.mem_edgeFinset.mpr d.edge_mem, ?_⟩
      have hcolor : dartEndpointColor color d = q := by
        simpa only [darts, Finset.mem_filter, Finset.mem_univ, true_and]
          using hd'
      simpa [dartEndpointColor, SimpleGraph.Dart.edge, Sym2.map_mk]
        using hcolor
    exact hedge
  have hfiber (e : Sym2 X) (he : e ∈ edges) :
      ({d ∈ darts | d.edge = e} : Finset G.Dart) =
        ({d : G.Dart | d.edge = e} : Finset G.Dart) := by
    ext d
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · exact fun h => h.2
    · intro hedge
      refine ⟨?_, hedge⟩
      simp only [darts, Finset.mem_filter, Finset.mem_univ, true_and]
      simp only [edges, Finset.mem_filter, SimpleGraph.mem_edgeFinset] at he
      rw [dartEndpointColor_eq_edgeEndpointColor]
      change Sym2.map color d.edge = q
      rw [hedge]
      exact he.2
  have hdarts : darts.card = 2 * edges.card := by
    calc
      darts.card = ∑ e ∈ edges, ({d ∈ darts | d.edge = e} :
          Finset G.Dart).card :=
        Finset.card_eq_sum_card_fiberwise hmaps
      _ = ∑ e ∈ edges, 2 := by
        apply Finset.sum_congr rfl
        intro e he
        rw [hfiber e he]
        exact G.dart_edge_fiber_card e
          (SimpleGraph.mem_edgeFinset.mp
            ((Finset.mem_filter.mp he).1))
      _ = 2 * edges.card := by simp [mul_comm]
  change darts.card = 2 *
    colorMultiplicity (edgeEndpointColor (G := G) color) q
  rw [hdarts, edgeEndpointColorMultiplicity_eq_raw]

/-- Equality of endpoint-colored dart histograms implies equality of the
underlying endpoint-colored edge histograms. -/
theorem edgeColorHistograms_eq_of_dartColorHistograms
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (colorG : X -> C) (colorH : Y -> C)
    (hdarts : SameColorHistogram (dartEndpointColor (G := G) colorG)
      (dartEndpointColor (G := H) colorH)) :
    SameColorHistogram (edgeEndpointColor (G := G) colorG)
      (edgeEndpointColor (G := H) colorH) := by
  apply (sameColorHistogram_iff_multiplicity_eq _ _).mpr
  intro q
  have hcount := (sameColorHistogram_iff_multiplicity_eq _ _).mp hdarts q
  rw [dartEndpointColorMultiplicity_eq_two_mul_edge,
    dartEndpointColorMultiplicity_eq_two_mul_edge] at hcount
  omega

/-- Matched equitable root profiles therefore give equal endpoint-color-pair
histograms on the two root edge sets. -/
theorem edgeColorHistograms_eq_of_matchedRootProfiles
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (colorG : X -> C) (colorH : Y -> C)
    (hhist : SameColorHistogram colorG colorH)
    (hprofiles : forall u x, colorG u = colorH x ->
      neighborColorMultiset G colorG u =
        neighborColorMultiset H colorH x) :
    SameColorHistogram (edgeEndpointColor (G := G) colorG)
      (edgeEndpointColor (G := H) colorH) :=
  edgeColorHistograms_eq_of_dartColorHistograms G H colorG colorH
    (dartColorHistograms_eq_of_matchedRootProfiles G H
      colorG colorH hhist hprofiles)

/-! ## Local line-neighbor profiles -/

/-- Adjacency of raw root edges before packaging membership proofs. -/
def rawLineAdjacent (e f : Sym2 X) : Prop :=
  e ≠ f ∧ exists x, x ∈ e ∧ x ∈ f

/-- Raw root edges adjacent to `e` in the line graph. -/
noncomputable def rawLineNeighborFinset
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : Sym2 X) :
    Finset (Sym2 X) := by
  classical
  exact G.edgeFinset.filter (rawLineAdjacent e)

/-- Root edges at `u`, excluding the distinguished edge `e`. -/
def endpointWingFinset
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : Sym2 X) (u : X) :
    Finset (Sym2 X) :=
  (G.incidenceFinset u).erase e

/-- Forget the proof that a line-graph vertex is an actual root edge. -/
def edgeValueEmbedding (G : SimpleGraph X) : G.edgeSet ↪ Sym2 X :=
  ⟨Subtype.val, Subtype.val_injective⟩

/-- The actual and raw presentations of a line neighborhood agree. -/
theorem lineNeighborFinset_map_value
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    [DecidableRel G.lineGraph.Adj] (e : G.edgeSet) :
    (G.lineGraph.neighborFinset e).map (edgeValueEmbedding G) =
      rawLineNeighborFinset G e.1 := by
  classical
  ext f
  rw [Finset.mem_map, rawLineNeighborFinset, Finset.mem_filter,
    SimpleGraph.mem_edgeFinset]
  constructor
  · rintro ⟨a, ha, rfl⟩
    have hadj := (SimpleGraph.mem_neighborFinset G.lineGraph e a).mp ha
    exact ⟨a.2, by
      rw [SimpleGraph.lineGraph_adj_iff_exists] at hadj
      exact ⟨fun hval => hadj.1 (Subtype.ext hval), hadj.2⟩⟩
  · rintro ⟨hf, hraw⟩
    let a : G.edgeSet := ⟨f, hf⟩
    refine ⟨a, ?_, rfl⟩
    apply (SimpleGraph.mem_neighborFinset G.lineGraph e a).mpr
    rw [SimpleGraph.lineGraph_adj_iff_exists]
    exact ⟨fun hea => hraw.1 (congrArg Subtype.val hea), hraw.2⟩

/-- The raw line neighborhood of `uv` is the union of the two endpoint
wings. -/
theorem rawLineNeighborFinset_mk_eq_wing_union
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    rawLineNeighborFinset G s(u, v) =
      endpointWingFinset G s(u, v) u ∪
        endpointWingFinset G s(u, v) v := by
  classical
  have huvne : u ≠ v := huv.ne
  ext f
  induction f using Sym2.inductionOn with
  | _ a b =>
      simp [rawLineNeighborFinset, rawLineAdjacent, endpointWingFinset,
        SimpleGraph.mem_incidenceFinset, SimpleGraph.incidenceSet,
        Sym2.mem_iff]
      aesop

/-- The two endpoint wings of a root edge are disjoint. -/
theorem endpointWingFinset_mk_disjoint
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    Disjoint (endpointWingFinset G s(u, v) u)
      (endpointWingFinset G s(u, v) v) := by
  classical
  rw [Finset.disjoint_left]
  intro f hfu hfv
  rw [endpointWingFinset, Finset.mem_erase,
    SimpleGraph.mem_incidenceFinset] at hfu hfv
  have hboth : f ∈ G.incidenceSet u ∩ G.incidenceSet v :=
    ⟨hfu.2, hfv.2⟩
  rw [G.incidenceSet_inter_incidenceSet_of_adj huv] at hboth
  exact hfu.1 (Set.mem_singleton_iff.mp hboth)

/-- Endpoint colors of all raw line neighbors. -/
noncomputable def rawLineNeighborEndpointColorMultiset
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (e : Sym2 X) : Multiset (Sym2 C) :=
  (rawLineNeighborFinset G e).val.map (Sym2.map color)

/-- Endpoint colors contributed by one wing. -/
def endpointWingColorMultiset
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (e : Sym2 X) (u : X) : Multiset (Sym2 C) :=
  (endpointWingFinset G e u).val.map (Sym2.map color)

/-- Raw line-neighbor endpoint colors split over the two disjoint endpoint
wings. -/
theorem rawLineNeighborEndpointColorMultiset_mk_eq_add
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) {u v : X} (huv : G.Adj u v) :
    rawLineNeighborEndpointColorMultiset G color s(u, v) =
      endpointWingColorMultiset G color s(u, v) u +
        endpointWingColorMultiset G color s(u, v) v := by
  classical
  have hdisjoint := endpointWingFinset_mk_disjoint G huv
  have hvalDisjoint : Disjoint
      (endpointWingFinset G s(u, v) u).val
      (endpointWingFinset G s(u, v) v).val := by
    rw [Multiset.disjoint_left]
    intro f hfu hfv
    exact (Finset.disjoint_left.mp hdisjoint) hfu hfv
  have hadd := Multiset.add_eq_union_iff_disjoint.mpr hvalDisjoint
  unfold rawLineNeighborEndpointColorMultiset endpointWingColorMultiset
  rw [rawLineNeighborFinset_mk_eq_wing_union G huv, Finset.union_val,
    ← hadd, Multiset.map_add]

/-- Neighbor vertices embed as the incident raw edges through a fixed root
vertex. -/
def incidentEdgeEmbedding (u : X) : X ↪ Sym2 X :=
  ⟨fun v => s(u, v), fun _ _ h => Sym2.congr_right.mp h⟩

/-- Mapping the root neighborhood through `v ↦ uv` gives exactly the
incidence finset at `u`. -/
theorem neighborFinset_map_incidentEdgeEmbedding
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (u : X) :
    (G.neighborFinset u).map (incidentEdgeEmbedding u) =
      G.incidenceFinset u := by
  classical
  have hsymmetric : forall {a b : X}, G.Adj a b -> G.Adj b a :=
    fun {_ _} h => h.symm
  ext e
  induction e using Sym2.inductionOn with
  | _ a b =>
      simp [incidentEdgeEmbedding, SimpleGraph.mem_incidenceFinset,
        SimpleGraph.incidenceSet, Sym2.mem_iff]
      aesop

/-- Mapping endpoint colors over the incidence finset is the incident
endpoint-color multiset defined from root neighbors. -/
theorem incidenceEndpointColorMultiset_eq_incident
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (u : X) :
    (G.incidenceFinset u).val.map (Sym2.map color) =
      incidentEndpointColorMultiset G color u := by
  rw [← neighborFinset_map_incidentEdgeEmbedding G u,
    Finset.map_val, Multiset.map_map]
  unfold incidentEndpointColorMultiset
  apply Multiset.map_congr
  · rfl
  · intro v hv
    rfl

/-- Removing the distinguished edge from one incidence wing removes one copy
of its endpoint-color pair. -/
theorem endpointWingColorMultiset_mk_eq_erase
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) {u v : X} (huv : G.Adj u v) :
    endpointWingColorMultiset G color s(u, v) u =
      (incidentEndpointColorMultiset G color u).erase
        s(color u, color v) := by
  have hedge : s(u, v) ∈ G.incidenceFinset u := by
    simp [SimpleGraph.mem_incidenceFinset, SimpleGraph.incidenceSet, huv]
  unfold endpointWingColorMultiset endpointWingFinset
  rw [Finset.erase_val,
    Multiset.map_erase_of_mem (Sym2.map color) _ hedge,
    incidenceEndpointColorMultiset_eq_incident, Sym2.map_mk]

/-- Exact formula for the endpoint-color cells neighboring a line vertex. -/
theorem lineNeighborEndpointColorMultiset_mk_eq_erase_add
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    [DecidableRel G.lineGraph.Adj]
    (color : X -> C) {u v : X} (huv : G.Adj u v) :
    neighborColorMultiset G.lineGraph
        (edgeEndpointColor (G := G) color) ⟨s(u, v), huv⟩ =
      (incidentEndpointColorMultiset G color u).erase
          s(color u, color v) +
        (incidentEndpointColorMultiset G color v).erase
          s(color u, color v) := by
  let edge : G.edgeSet := ⟨s(u, v), huv⟩
  calc
    neighborColorMultiset G.lineGraph
        (edgeEndpointColor (G := G) color) edge =
        rawLineNeighborEndpointColorMultiset G color s(u, v) := by
      unfold neighborColorMultiset rawLineNeighborEndpointColorMultiset
      rw [← lineNeighborFinset_map_value G edge,
        Finset.map_val, Multiset.map_map]
      apply Multiset.map_congr
      · rfl
      · intro other hother
        rfl
    _ = endpointWingColorMultiset G color s(u, v) u +
        endpointWingColorMultiset G color s(u, v) v :=
      rawLineNeighborEndpointColorMultiset_mk_eq_add G color huv
    _ = _ := by
      have hvwing :
          endpointWingColorMultiset G color s(u, v) v =
            (incidentEndpointColorMultiset G color v).erase
              s(color u, color v) := by
        calc
          endpointWingColorMultiset G color s(u, v) v =
              endpointWingColorMultiset G color s(v, u) v := by
            rw [Sym2.eq_swap]
          _ = (incidentEndpointColorMultiset G color v).erase
              s(color v, color u) :=
            endpointWingColorMultiset_mk_eq_erase G color huv.symm
          _ = (incidentEndpointColorMultiset G color v).erase
              s(color u, color v) := by
            rw [Sym2.eq_swap]
      rw [endpointWingColorMultiset_mk_eq_erase G color huv, hvwing]

/-- Matching root neighbor-color profiles transport the complete
endpoint-color multiset around matching line-graph vertices. -/
theorem lineNeighborEndpointColorMultiset_eq_of_matchedRootProfiles
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    [DecidableRel G.lineGraph.Adj] [DecidableRel H.lineGraph.Adj]
    (colorG : X -> C) (colorH : Y -> C)
    (hprofiles : forall u x, colorG u = colorH x ->
      neighborColorMultiset G colorG u =
        neighborColorMultiset H colorH x)
    {edgeG : G.edgeSet} {edgeH : H.edgeSet}
    (hcolor : edgeEndpointColor colorG edgeG =
      edgeEndpointColor colorH edgeH) :
    neighborColorMultiset G.lineGraph (edgeEndpointColor colorG) edgeG =
      neighborColorMultiset H.lineGraph (edgeEndpointColor colorH) edgeH := by
  rcases edgeG with ⟨edgeG, hedgeG⟩
  induction edgeG using Sym2.inductionOn with
  | _ u v =>
      rcases edgeH with ⟨edgeH, hedgeH⟩
      induction edgeH using Sym2.inductionOn with
      | _ x y =>
          change G.Adj u v at hedgeG
          change H.Adj x y at hedgeH
          change s(colorG u, colorG v) = s(colorH x, colorH y) at hcolor
          rcases Sym2.eq_iff.mp hcolor with haligned | hswapped
          · have hu := incidentEndpointColorMultiset_eq_of_profiles G H
                colorG colorH haligned.1 (hprofiles u x haligned.1)
            have hv := incidentEndpointColorMultiset_eq_of_profiles G H
                colorG colorH haligned.2 (hprofiles v y haligned.2)
            rw [lineNeighborEndpointColorMultiset_mk_eq_erase_add
                  G colorG hedgeG,
                lineNeighborEndpointColorMultiset_mk_eq_erase_add
                  H colorH hedgeH,
                hu, hv, haligned.1, haligned.2]
          · have hu := incidentEndpointColorMultiset_eq_of_profiles G H
                colorG colorH hswapped.1 (hprofiles u y hswapped.1)
            have hv := incidentEndpointColorMultiset_eq_of_profiles G H
                colorG colorH hswapped.2 (hprofiles v x hswapped.2)
            rw [lineNeighborEndpointColorMultiset_mk_eq_erase_add
                  G colorG hedgeG,
                lineNeighborEndpointColorMultiset_mk_eq_erase_add
                  H colorH hedgeH,
                hu, hv, hswapped.1, hswapped.2]
            simp only [Sym2.eq_swap, Multiset.add_comm]

/-- Equal root-cell histograms and matching equitable root profiles induce
ordinary exact `1`-WL equivalence of the two line graphs. -/
theorem lineGraphs_oneWLEquivalent_of_matchedRootProfiles
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    [DecidableRel G.lineGraph.Adj] [DecidableRel H.lineGraph.Adj]
    (colorG : X -> C) (colorH : Y -> C)
    (hhist : SameColorHistogram colorG colorH)
    (hprofiles : forall u x, colorG u = colorH x ->
      neighborColorMultiset G colorG u =
        neighborColorMultiset H colorH x) :
    GraphOneWLEquivalent G.lineGraph H.lineGraph := by
  apply oneWLEquivalent_of_matched_equitable_cells_on_support
    G.lineGraph H.lineGraph
    (edgeEndpointColor colorG) (edgeEndpointColor colorH)
  · exact edgeColorHistograms_eq_of_matchedRootProfiles G H
      colorG colorH hhist hprofiles
  · intro edgeG edgeH hedge
    exact lineNeighborEndpointColorMultiset_eq_of_matchedRootProfiles
      G H colorG colorH hprofiles hedge
  · intro edgeG edgeH hedge
    rfl

end ILGProof.VertexRefinement
