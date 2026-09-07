import ILGTower.Algebra.PhysicalBinaryCarrierProduct
import ILGTower.Graph.GeodesicHistoryCoverage
import ILGTower.Graph.ShortestPathCover
import ILGTower.Graph.ShortestPathInterval

/-!
# A physical endpoint-pair cover for one typed relation

Let `R` be an oriented root relation concentrated at one graph distance.
The positive ancestry selector at that distance chooses literal vertices of
one actual iterated line graph.  Every chosen history contains an `R`-pair,
and shortest-path rigidity makes that pair unique up to reversal.  If `R`
runs between two disjoint typed domains, reversal is impossible.  The
selected physical carrier therefore has a well-defined ordered `R`-pair
class map.

Conversely, connectedness supplies a shortest path for every `R`-pair and
the checked geodesic-history construction realizes that path on the genuine
depth carrier.  Hence the ordered class map is surjective.  This is the
per-relation physical cover needed before common-level padding and colour
fusion in the binary tuple compiler; no coherent provenance or common-anchor
claim is made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PhysicalTypedEndpointCover

open scoped Sym2

open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.Algebra.PhysicalBinaryCarrierProduct
open ILGTower.GeodesicHistoryCoverage
open ILGTower.LineHistorySupport
open ILGTower.ShortestPathCover
open ILGTower.ShortestPathInterval

universe u

local instance physicalTypedCoverVertexDecidableEq
    (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _

local instance physicalTypedCoverAdjDecidable
    (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

/-- Ordered pairs belonging to one oriented relation. -/
def RelationPair (G : FiniteSimpleGraph.{u})
    (R : G.Vertex → G.Vertex → Prop) :=
  {xy : G.Vertex × G.Vertex // R xy.1 xy.2}

/-- The literal depth-`r` histories selected by the ancestry score of `R`. -/
def typedRelationSelected (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : (G.iteratedLineGraph r).Vertex) : Prop :=
  ShortestPathCover.Selected G r R h

/-- The selected carrier is a subtype of the genuine vertex carrier of
`L^r(G)`. -/
abbrev TypedRelationCarrier (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop) :=
  PhysicalCarrier G r (typedRelationSelected G r R)

/-- A selected history supports an ordered pair belonging to `R`. -/
def IsSupportedRelationPair (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : (G.iteratedLineGraph r).Vertex) (xy : RelationPair G R) : Prop :=
  xy.1.1 ∈ rootSupport G r h ∧ xy.1.2 ∈ rootSupport G r h

theorem exists_supportedRelationPair
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : TypedRelationCarrier G r R) :
    ∃ xy : RelationPair G R,
      IsSupportedRelationPair G r R h.1 xy := by
  obtain ⟨x, hx, y, hy, hR⟩ :=
    (selected_iff_exists_support_pair G r R h.1).1 h.2
  exact ⟨⟨(x, y), hR⟩, hx, hy⟩

/-- The ordered relation pair represented by a selected physical history.
Its independence of the choice is proved below under the typed-distance
hypotheses used by the compiler. -/
noncomputable def representedRelationPair
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop) :
    TypedRelationCarrier G r R → RelationPair G R :=
  fun h ↦ Classical.choose (exists_supportedRelationPair G r R h)

theorem representedRelationPair_supported
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : TypedRelationCarrier G r R) :
    IsSupportedRelationPair G r R h.1
      (representedRelationPair G r R h) :=
  Classical.choose_spec (exists_supportedRelationPair G r R h)

/-! ## Parity-independent endpoint uniqueness -/

/-- Every interval of a shortest walk is geodesic.  This local form keeps
the physical cover independent of either parity-specific endpoint module. -/
private theorem dist_getVert_getVert_of_shortest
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

/-- In a depth-`r` history, any two root-support pairs attaining distance
`r` are the same unordered pair.  This is the parity-independent geometric
core of the endpoint cover. -/
theorem unorderedEndpointPair_unique_of_mem_rootSupport
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : (G.iteratedLineGraph r).Vertex)
    {x y x' y' : G.Vertex}
    (hx : x ∈ rootSupport G r h)
    (hy : y ∈ rootSupport G r h)
    (hDist : G.graph.dist x y = r)
    (hx' : x' ∈ rootSupport G r h)
    (hy' : y' ∈ rootSupport G r h)
    (hDist' : G.graph.dist x' y' = r) :
    s(x, y) = s(x', y') := by
  obtain ⟨p, _hpPath, hpLength, hpSupport⟩ :=
    exists_shortestPath_support_eq_rootSupport
      G r h hx hy hDist
  have hpShortest : p.length = G.graph.dist x y :=
    hpLength.trans hDist.symm
  have hx'List : x' ∈ p.support := by
    rw [← List.mem_toFinset, hpSupport]
    exact hx'
  have hy'List : y' ∈ p.support := by
    rw [← List.mem_toFinset, hpSupport]
    exact hy'
  let i : Nat := p.support.idxOf x'
  let j : Nat := p.support.idxOf y'
  have hiLt : i < p.support.length :=
    List.idxOf_lt_length_of_mem hx'List
  have hjLt : j < p.support.length :=
    List.idxOf_lt_length_of_mem hy'List
  have hi : i ≤ p.length := by
    rw [SimpleGraph.Walk.length_support] at hiLt
    omega
  have hj : j ≤ p.length := by
    rw [SimpleGraph.Walk.length_support] at hjLt
    omega
  have hiDepth : i ≤ r := by omega
  have hjDepth : j ≤ r := by omega
  have hgetI : p.getVert i = x' :=
    p.getVert_support_idxOf hx'List
  have hgetJ : p.getVert j = y' :=
    p.getVert_support_idxOf hy'List
  by_cases hij : i ≤ j
  · have hSub := dist_getVert_getVert_of_shortest
      p hpShortest hij hj
    rw [hgetI, hgetJ, hDist'] at hSub
    have hiZero : i = 0 := by omega
    have hjEnd : j = r := by omega
    have hx'Eq : x' = x := by
      calc
        x' = p.getVert i := hgetI.symm
        _ = p.getVert 0 := by rw [hiZero]
        _ = x := p.getVert_zero
    have hy'Eq : y' = y := by
      calc
        y' = p.getVert j := hgetJ.symm
        _ = p.getVert r := by rw [hjEnd]
        _ = p.getVert p.length := by rw [hpLength]
        _ = y := p.getVert_length
    rw [hx'Eq, hy'Eq]
  · have hji : j ≤ i := Nat.le_of_not_ge hij
    have hSub := dist_getVert_getVert_of_shortest
      p hpShortest hji hi
    have hDistRev : G.graph.dist y' x' = r := by
      rw [G.graph.dist_comm]
      exact hDist'
    rw [hgetJ, hgetI, hDistRev] at hSub
    have hjZero : j = 0 := by omega
    have hiEnd : i = r := by omega
    have hx'Eq : x' = y := by
      calc
        x' = p.getVert i := hgetI.symm
        _ = p.getVert r := by rw [hiEnd]
        _ = p.getVert p.length := by rw [hpLength]
        _ = y := p.getVert_length
    have hy'Eq : y' = x := by
      calc
        y' = p.getVert j := hgetJ.symm
        _ = p.getVert 0 := by rw [hjZero]
        _ = x := p.getVert_zero
    rw [hx'Eq, hy'Eq]
    exact Sym2.eq_swap

/-- Typed disjointness removes the reversal ambiguity from the unordered
endpoint theorem, so a selected history supports at most one ordered
`R`-pair. -/
theorem supportedRelationPair_unique
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (A B : G.Vertex → Prop)
    (hDistance : AtDistance G r R)
    (hTyped : ∀ {x y}, R x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (h : (G.iteratedLineGraph r).Vertex)
    (xy uv : RelationPair G R)
    (hxy : IsSupportedRelationPair G r R h xy)
    (huv : IsSupportedRelationPair G r R h uv) :
    xy = uv := by
  rcases xy with ⟨⟨x, y⟩, hRxy⟩
  rcases uv with ⟨⟨u, v⟩, hRuv⟩
  have hPair : s(x, y) = s(u, v) :=
    unorderedEndpointPair_unique_of_mem_rootSupport
      G r h hxy.1 hxy.2 (hDistance hRxy)
        huv.1 huv.2 (hDistance hRuv)
  rw [Sym2.eq_iff] at hPair
  rcases hPair with hStraight | hReverse
  · apply Subtype.ext
    exact Prod.ext hStraight.1 hStraight.2
  · have hTypedXY := hTyped hRxy
    have hTypedUV := hTyped hRuv
    have hBx : B x := by
      simpa only [hReverse.1] using hTypedUV.2
    exact False.elim (hDisjoint x ⟨hTypedXY.1, hBx⟩)

/-! ## Surjective physical cover -/

/-- Every ordered pair of a connected typed relation concentrated at depth
`r` is represented by a selected literal depth-`r` line history. -/
theorem representedRelationPair_surjective
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (A B : G.Vertex → Prop)
    (hConnected : G.graph.Connected)
    (hDistance : AtDistance G r R)
    (hTyped : ∀ {x y}, R x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x)) :
    Function.Surjective (representedRelationPair G r R) := by
  rintro ⟨⟨x, y⟩, hRxy⟩
  obtain ⟨p, hpLength⟩ :=
    (hConnected x y).exists_walk_length_eq_dist
  have hpPath : p.IsPath := p.isPath_of_length_eq_dist hpLength
  have hpDepth : p.length = r :=
    hpLength.trans (hDistance hRxy)
  obtain ⟨h, hSupport⟩ :=
    exists_levelHistory_rootSupport_eq_walkSupport
      G r p hpPath hpDepth
  have hx : x ∈ rootSupport G r h := by
    rw [hSupport, List.mem_toFinset]
    exact p.start_mem_support
  have hy : y ∈ rootSupport G r h := by
    rw [hSupport, List.mem_toFinset]
    exact p.end_mem_support
  have hSelected : ShortestPathCover.Selected G r R h :=
    (selected_iff_exists_support_pair G r R h).2
      ⟨x, hx, y, hy, hRxy⟩
  let carrier : TypedRelationCarrier G r R := ⟨h, hSelected⟩
  refine ⟨carrier, ?_⟩
  exact supportedRelationPair_unique G r R A B hDistance hTyped hDisjoint
    h (representedRelationPair G r R carrier) ⟨(x, y), hRxy⟩
    (representedRelationPair_supported G r R carrier) ⟨hx, hy⟩

/-- Existential interface matching the physical binary-product kernel: for
one typed fixed-distance relation, the selected subtype and its surjective
ordered endpoint-pair map are constructed rather than assumed. -/
theorem exists_surjective_physical_typedRelationPairClass
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (A B : G.Vertex → Prop)
    (hConnected : G.graph.Connected)
    (hDistance : AtDistance G r R)
    (hTyped : ∀ {x y}, R x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x)) :
    ∃ (Selected : (G.iteratedLineGraph r).Vertex → Prop)
      (fineClass : PhysicalCarrier G r Selected → RelationPair G R),
      Function.Surjective fineClass := by
  exact ⟨typedRelationSelected G r R, representedRelationPair G r R,
    representedRelationPair_surjective
      G r R A B hConnected hDistance hTyped hDisjoint⟩

end ILGTower.Algebra.PhysicalTypedEndpointCover
