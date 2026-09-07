import ILGProof.PairRefinement.ComponentwiseCongruence
import ILGProof.PairRefinement.InitialProfileCertificate
import ILGProof.PairRefinement.IsoInvariance
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Connected
import Mathlib.Combinatorics.SimpleGraph.Sum

/-!
# Finite component reassembly

This file isolates the purely finite reassembly step needed after matching
connected components.  It is deliberately independent of the construction of
the binary direct-sum bridge in `ComponentwiseCongruence`.

The key intermediate representation is a right-associated disjoint sum of a
family indexed by `Fin n`.  A pointwise family of pair-refinement
equivalences reassembles by induction from the binary sum congruence.  The
second half identifies the corresponding sigma graph of the connected
components with the original graph.
-/

set_option autoImplicit false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGProof.PairRefinement
namespace ComponentwiseReassembly

universe u v w

/-! ## Heterogeneous finite disjoint sums -/

/-- Vertex type of a right-associated disjoint sum of a `Fin n`-indexed
heterogeneous family. -/
def FinFamilyVertex : (n : Nat) -> (Fin n -> Type u) -> Type u
  | 0, _ => ULift.{u} (Fin 0)
  | n + 1, V => V 0 ⊕ FinFamilyVertex n (fun i => V i.succ)

/-- The nested carrier is finite when each member of the family is finite. -/
@[reducible] noncomputable def finFamilyVertexFintype :
    (n : Nat) -> (V : Fin n -> Type u) ->
      [forall i, Fintype (V i)] ->
        Fintype (FinFamilyVertex n V)
  | 0, _, _ => @ULift.fintype (Fin 0) _
  | n + 1, V, inst =>
      @instFintypeSum (V 0) (FinFamilyVertex n (fun i => V i.succ))
        (inst 0) (@finFamilyVertexFintype n (fun i => V i.succ)
          (fun i => inst i.succ))

attribute [local instance] finFamilyVertexFintype

/-- Right-associated disjoint sum of a finite heterogeneous graph family. -/
def finFamilyGraph :
    {n : Nat} -> {V : Fin n -> Type u} ->
      ((i : Fin n) -> SimpleGraph (V i)) ->
      SimpleGraph (FinFamilyVertex n V)
  | 0, _, _ => (⊥ : SimpleGraph (ULift.{u} (Fin 0)))
  | _n + 1, _, G => G 0 ⊕g finFamilyGraph (fun i => G i.succ)

/-! ## Canonical sigma decomposition into connected components -/

/-- Disjoint union of an arbitrary heterogeneous graph family, on its sigma
carrier.  Vertices in different fibers are nonadjacent. -/
def sigmaGraph {I : Type u} {V : I -> Type v}
    (G : (i : I) -> SimpleGraph (V i)) : SimpleGraph (Sigma V) where
  Adj p q := exists h : p.1 = q.1,
    (G p.1).Adj p.2 (h ▸ q.2)
  symm := ⟨by
    rintro ⟨i, x⟩ ⟨j, y⟩ ⟨h, hxy⟩
    cases h
    exact ⟨rfl, (G i).adj_symm hxy⟩⟩
  loopless := ⟨by
    rintro ⟨i, x⟩ ⟨_h, hxx⟩
    exact (G i).loopless.irrefl x hxx⟩

@[simp]
theorem sigmaGraph_adj_mk_same {I : Type u} {V : I -> Type v}
    (G : (i : I) -> SimpleGraph (V i)) (i : I) (x y : V i) :
    (sigmaGraph G).Adj ⟨i, x⟩ ⟨i, y⟩ ↔ (G i).Adj x y := by
  constructor
  · rintro ⟨h, hxy⟩
    cases h
    exact hxy
  · intro hxy
    exact ⟨rfl, hxy⟩

/-- The graph induced on one connected-component fiber. -/
def connectedComponentFiberGraph {X : Type u} (G : SimpleGraph X)
    (c : G.ConnectedComponent) :
    SimpleGraph c :=
  c.toSimpleGraph

noncomputable instance connectedComponentFintype
    {X : Type u} [Fintype X] (G : SimpleGraph X) :
    Fintype G.ConnectedComponent :=
  Fintype.ofFinite _

noncomputable instance connectedComponentVertexFintype
    {X : Type u} [Fintype X] (G : SimpleGraph X)
    (c : G.ConnectedComponent) : Fintype c :=
  Fintype.ofFinite _

/-- A finite or infinite graph is canonically isomorphic to the sigma
disjoint union of its connected-component fibers. -/
def connectedComponentSigmaIso {X : Type u} (G : SimpleGraph X) :
    sigmaGraph (connectedComponentFiberGraph G) ≃g G where
  toEquiv := Equiv.sigmaFiberEquiv G.connectedComponentMk
  map_rel_iff' := by
    rintro ⟨c, x, hx⟩ ⟨d, y, hy⟩
    simp only [sigmaGraph, connectedComponentFiberGraph]
    constructor
    · intro hxy
      have hcd : c = d := by
        rw [← hx, ← hy]
        exact
          SimpleGraph.ConnectedComponent.connectedComponentMk_eq_of_adj hxy
      cases hcd
      exact ⟨rfl, hxy⟩
    · rintro ⟨h, hxy⟩
      cases h
      exact hxy

/-- The explicit fiber cast used when a sigma family is reindexed. -/
def reindexFiberEquiv {I : Type u} {J : Type v} (e : I ≃ J)
    (V : I -> Type w) (i : I) : V i ≃ V (e.symm (e i)) :=
  Equiv.cast (congrArg V (e.symm_apply_apply i).symm)

theorem cast_family_adj_iff {I : Type u} {V : I -> Type w}
    (G : (i : I) -> SimpleGraph (V i)) {i j : I}
    (h : j = i) (x y : V i) :
    (G j).Adj (Equiv.cast (congrArg V h.symm) x)
        (Equiv.cast (congrArg V h.symm) y) ↔
      (G i).Adj x y := by
  cases h
  rfl

theorem reindexFiberEquiv_adj_iff {I : Type u} {J : Type v} (e : I ≃ J)
    {V : I -> Type w} (G : (i : I) -> SimpleGraph (V i))
    (i : I) (x y : V i) :
    (G (e.symm (e i))).Adj (reindexFiberEquiv e V i x)
        (reindexFiberEquiv e V i y) ↔
      (G i).Adj x y := by
  exact cast_family_adj_iff G (e.symm_apply_apply i) x y

/-- Reindexing the fibers of a sigma type along an equivalence. -/
def sigmaReindexEquiv {I : Type u} {J : Type v} (e : I ≃ J)
    (V : I -> Type w) :
    Sigma V ≃ Sigma (fun j => V (e.symm j)) :=
  Equiv.sigmaCongr e (reindexFiberEquiv e V)

/-- Reindexing a graph family does not change its sigma disjoint union. -/
def sigmaGraphReindexIso {I : Type u} {J : Type v} (e : I ≃ J)
    {V : I -> Type w} (G : (i : I) -> SimpleGraph (V i)) :
    sigmaGraph G ≃g sigmaGraph (fun j => G (e.symm j)) where
  toEquiv := sigmaReindexEquiv e V
  map_rel_iff' := by
    rintro ⟨i, x⟩ ⟨k, y⟩
    constructor
    · rintro ⟨h, hxy⟩
      have hik : i = k := e.injective h
      subst k
      have hxy' :
          (G (e.symm (e i))).Adj (reindexFiberEquiv e V i x)
            (reindexFiberEquiv e V i y) := by
        simpa [sigmaReindexEquiv, Equiv.sigmaCongr,
          Equiv.sigmaCongrRight, Equiv.sigmaCongrLeft] using hxy
      exact ⟨rfl, (reindexFiberEquiv_adj_iff e G i x y).mp hxy'⟩
    · rintro ⟨h, hxy⟩
      cases h
      have hxy' :
          (G (e.symm (e i))).Adj (reindexFiberEquiv e V i x)
            (reindexFiberEquiv e V i y) :=
        (reindexFiberEquiv_adj_iff e G i x y).mpr hxy
      exact ⟨rfl, by
        simpa [sigmaReindexEquiv, Equiv.sigmaCongr,
          Equiv.sigmaCongrRight, Equiv.sigmaCongrLeft] using hxy'⟩

/-! ## The nested carrier and the sigma carrier -/

/-- Forget the recursive binary-sum bracketing of a finite family. -/
def finFamilyToSigma :
    (n : Nat) -> (V : Fin n -> Type u) ->
      FinFamilyVertex n V -> Sigma V
  | 0, _, x => Fin.elim0 x.down
  | _n + 1, _V, .inl x => ⟨0, x⟩
  | n + 1, V, .inr xs =>
      let p := finFamilyToSigma n (fun i => V i.succ) xs
      ⟨p.1.succ, p.2⟩

theorem finFamilyToSigma_surjective :
    forall (n : Nat) (V : Fin n -> Type u),
      Function.Surjective (finFamilyToSigma n V) := by
  intro n
  induction n with
  | zero =>
      intro _V p
      exact Fin.elim0 p.1
  | succ n ih =>
      intro V p
      rcases p with ⟨i, x⟩
      refine Fin.cases (motive := fun i => forall x : V i,
        exists y, finFamilyToSigma (n + 1) V y = ⟨i, x⟩) ?_ ?_ i x
      · intro x
        exact ⟨.inl x, rfl⟩
      · intro j x
        obtain ⟨xs, hxs⟩ := ih (fun k => V k.succ) ⟨j, x⟩
        refine ⟨.inr xs, ?_⟩
        simp only [finFamilyToSigma]
        rw [hxs]

theorem finFamilyToSigma_injective :
    forall (n : Nat) (V : Fin n -> Type u),
      Function.Injective (finFamilyToSigma n V) := by
  intro n
  induction n with
  | zero =>
      intro V x
      exact Fin.elim0 x.down
  | succ n ih =>
      intro V x y hxy
      rcases x with x | xs <;> rcases y with y | ys
      · apply congrArg Sum.inl
        simpa only [finFamilyToSigma, Sigma.mk.inj_iff,
          true_and, heq_eq_eq] using hxy
      · have hindex := congrArg Sigma.fst hxy
        let p := finFamilyToSigma n (fun i => V i.succ) ys
        change (0 : Fin (n + 1)) = p.1.succ at hindex
        exact False.elim ((Fin.succ_ne_zero p.1) hindex.symm)
      · have hindex := congrArg Sigma.fst hxy
        let p := finFamilyToSigma n (fun i => V i.succ) xs
        change p.1.succ = (0 : Fin (n + 1)) at hindex
        exact False.elim ((Fin.succ_ne_zero p.1) hindex)
      · apply congrArg Sum.inr
        apply ih (fun i => V i.succ)
        let px := finFamilyToSigma n (fun i => V i.succ) xs
        let py := finFamilyToSigma n (fun i => V i.succ) ys
        have hlift :
            (Sigma.mk px.1.succ px.2 : Sigma V) =
              Sigma.mk py.1.succ py.2 := by
          simpa only [finFamilyToSigma] using hxy
        apply Sigma.ext
        · exact Fin.succ_injective n (Sigma.ext_iff.mp hlift).1
        · exact (Sigma.ext_iff.mp hlift).2

/-- The nested binary-sum carrier is equivalent to the sigma carrier. -/
def finFamilyVertexEquivSigma (n : Nat) (V : Fin n -> Type u) :
    FinFamilyVertex n V ≃ Sigma V :=
  Equiv.ofBijective (finFamilyToSigma n V)
    ⟨finFamilyToSigma_injective n V, finFamilyToSigma_surjective n V⟩

@[simp]
theorem finFamilyVertexEquivSigma_apply
    (n : Nat) (V : Fin n -> Type u) (x : FinFamilyVertex n V) :
    finFamilyVertexEquivSigma n V x = finFamilyToSigma n V x := rfl

theorem sigmaGraph_adj_succ_iff
    (n : Nat) (V : Fin (n + 1) -> Type u)
    (G : (i : Fin (n + 1)) -> SimpleGraph (V i))
    (p q : Sigma fun i : Fin n => V i.succ) :
    (sigmaGraph G).Adj ⟨p.1.succ, p.2⟩ ⟨q.1.succ, q.2⟩ ↔
      (sigmaGraph (I := Fin n) (V := fun i : Fin n => V i.succ)
        (fun i => G i.succ)).Adj p q := by
  rcases p with ⟨i, x⟩
  rcases q with ⟨j, y⟩
  constructor
  · rintro ⟨h, hxy⟩
    have hij : i = j := Fin.succ_injective n h
    subst j
    exact ⟨rfl, by simpa using hxy⟩
  · rintro ⟨h, hxy⟩
    cases h
    exact ⟨rfl, by simpa using hxy⟩

/-- Adjacency is preserved by forgetting the recursive binary-sum
bracketing. -/
theorem finFamilyToSigma_map_rel_iff :
    forall (n : Nat) (V : Fin n -> Type u)
      (G : (i : Fin n) -> SimpleGraph (V i))
      (x y : FinFamilyVertex n V),
      (sigmaGraph G).Adj (finFamilyToSigma n V x)
          (finFamilyToSigma n V y) ↔
        (finFamilyGraph G).Adj x y := by
  intro n
  induction n with
  | zero =>
      intro V G x
      exact Fin.elim0 x.down
  | succ n ih =>
      intro V G x y
      rcases x with x | xs <;> rcases y with y | ys
      · simp only [finFamilyToSigma, sigmaGraph_adj_mk_same,
          finFamilyGraph, SimpleGraph.sum_adj_inl]
      · simp only [finFamilyToSigma, finFamilyGraph]
        constructor
        · rintro ⟨h, _⟩
          exact False.elim
            ((Fin.succ_ne_zero
              (finFamilyToSigma n (fun i => V i.succ) ys).1) h.symm)
        · simp
      · simp only [finFamilyToSigma, finFamilyGraph]
        constructor
        · rintro ⟨h, _⟩
          exact False.elim
            ((Fin.succ_ne_zero
              (finFamilyToSigma n (fun i => V i.succ) xs).1) h)
        · simp
      · simp only [finFamilyToSigma, finFamilyGraph,
          SimpleGraph.sum_adj_inr]
        rw [sigmaGraph_adj_succ_iff]
        exact ih (fun i => V i.succ) (fun i => G i.succ) xs ys

/-- The recursively bracketed finite sum is isomorphic to the same graph on
its sigma carrier. -/
def finFamilyGraphIsoSigma
    (n : Nat) (V : Fin n -> Type u)
    (G : (i : Fin n) -> SimpleGraph (V i)) :
    finFamilyGraph G ≃g sigmaGraph G where
  toEquiv := finFamilyVertexEquivSigma n V
  map_rel_iff' := by
    intro x y
    simpa only [finFamilyVertexEquivSigma_apply] using
      finFamilyToSigma_map_rel_iff n V G x y

/-! ## Congruence of a finite family -/

/-- The arbitrary finite-family congruence reduces only to congruence of a
binary disjoint sum.  Keeping the binary theorem as an explicit parameter
makes the dependency of the reassembly step transparent. -/
theorem exactGraphPairRefinementEquivalent_finFamily_of_sum
    (sumCongruence :
      forall {A B : Type u} {A' B' : Type v}
        [Fintype A] [Fintype B] [Fintype A'] [Fintype B']
        (GA : SimpleGraph A) (GA' : SimpleGraph A')
        (GB : SimpleGraph B) (GB' : SimpleGraph B'),
        ExactGraphPairRefinementEquivalent GA GA' ->
        ExactGraphPairRefinementEquivalent GB GB' ->
        ExactGraphPairRefinementEquivalent
          (GA ⊕g GB) (GA' ⊕g GB')) :
    forall (n : Nat)
      (V : Fin n -> Type u) (W : Fin n -> Type v)
      [forall i, Fintype (V i)] [forall i, Fintype (W i)]
      (G : (i : Fin n) -> SimpleGraph (V i))
      (H : (i : Fin n) -> SimpleGraph (W i)),
      (forall i, ExactGraphPairRefinementEquivalent (G i) (H i)) ->
      ExactGraphPairRefinementEquivalent
        (finFamilyGraph G) (finFamilyGraph H) := by
  intro n
  induction n with
  | zero =>
      intro V W _ _ G H h
      let emptyEquiv : FinFamilyVertex 0 V ≃ FinFamilyVertex 0 W :=
        { toFun := fun x => Fin.elim0 x.down
          invFun := fun y => Fin.elim0 y.down
          left_inv := fun x => Fin.elim0 x.down
          right_inv := fun y => Fin.elim0 y.down }
      let emptyIso : finFamilyGraph G ≃g finFamilyGraph H :=
        { toEquiv := emptyEquiv
          map_rel_iff' := by
            intro x
            exact Fin.elim0 x.down }
      exact exactGraphPairRefinementEquivalent_of_iso emptyIso
  | succ n ih =>
      intro V W instV instW G H h
      letI : Fintype (V 0) := instV 0
      letI : Fintype (W 0) := instW 0
      letI : forall i : Fin n, Fintype (V i.succ) := fun i => instV i.succ
      letI : forall i : Fin n, Fintype (W i.succ) := fun i => instW i.succ
      apply sumCongruence (G 0) (H 0)
        (finFamilyGraph (fun i => G i.succ))
        (finFamilyGraph (fun i => H i.succ))
      · exact h 0
      · exact ih (fun i => V i.succ) (fun i => W i.succ)
          (fun i => G i.succ) (fun i => H i.succ) (fun i => h i.succ)

/-- Pointwise equivalence of two finite, equally indexed graph families
reassembles to equivalence of their sigma disjoint unions. -/
theorem exactGraphPairRefinementEquivalent_sigmaFin_of_sum
    (sumCongruence :
      forall {A B : Type u} {A' B' : Type v}
        [Fintype A] [Fintype B] [Fintype A'] [Fintype B']
        (GA : SimpleGraph A) (GA' : SimpleGraph A')
        (GB : SimpleGraph B) (GB' : SimpleGraph B'),
        ExactGraphPairRefinementEquivalent GA GA' ->
        ExactGraphPairRefinementEquivalent GB GB' ->
        ExactGraphPairRefinementEquivalent
          (GA ⊕g GB) (GA' ⊕g GB'))
    (n : Nat)
    (V : Fin n -> Type u) (W : Fin n -> Type v)
    [forall i, Fintype (V i)] [forall i, Fintype (W i)]
    (G : (i : Fin n) -> SimpleGraph (V i))
    (H : (i : Fin n) -> SimpleGraph (W i))
    (h : forall i,
      ExactGraphPairRefinementEquivalent (G i) (H i)) :
    ExactGraphPairRefinementEquivalent (sigmaGraph G) (sigmaGraph H) := by
  have hleft : ExactGraphPairRefinementEquivalent
      (sigmaGraph G) (finFamilyGraph G) :=
    exactGraphPairRefinementEquivalent_of_iso
      (finFamilyGraphIsoSigma n V G).symm
  have hmiddle : ExactGraphPairRefinementEquivalent
      (finFamilyGraph G) (finFamilyGraph H) :=
    exactGraphPairRefinementEquivalent_finFamily_of_sum
      sumCongruence n V W G H h
  have hright : ExactGraphPairRefinementEquivalent
      (finFamilyGraph H) (sigmaGraph H) :=
    exactGraphPairRefinementEquivalent_of_iso
      (finFamilyGraphIsoSigma n W H)
  exact hleft.trans (hmiddle.trans hright)

/-- Finite-index version, with no chosen enumeration in the statement. -/
theorem exactGraphPairRefinementEquivalent_sigma_of_sum
    (sumCongruence :
      forall {A B : Type u} {A' B' : Type v}
        [Fintype A] [Fintype B] [Fintype A'] [Fintype B']
        (GA : SimpleGraph A) (GA' : SimpleGraph A')
        (GB : SimpleGraph B) (GB' : SimpleGraph B'),
        ExactGraphPairRefinementEquivalent GA GA' ->
        ExactGraphPairRefinementEquivalent GB GB' ->
        ExactGraphPairRefinementEquivalent
          (GA ⊕g GB) (GA' ⊕g GB'))
    {I : Type w} [Fintype I]
    (V : I -> Type u) (W : I -> Type v)
    [forall i, Fintype (V i)] [forall i, Fintype (W i)]
    (G : (i : I) -> SimpleGraph (V i))
    (H : (i : I) -> SimpleGraph (W i))
    (h : forall i,
      ExactGraphPairRefinementEquivalent (G i) (H i)) :
    ExactGraphPairRefinementEquivalent (sigmaGraph G) (sigmaGraph H) := by
  let e : I ≃ Fin (Fintype.card I) := Fintype.equivFin I
  let V' : Fin (Fintype.card I) -> Type u := fun i => V (e.symm i)
  let W' : Fin (Fintype.card I) -> Type v := fun i => W (e.symm i)
  let G' : (i : Fin (Fintype.card I)) -> SimpleGraph (V' i) :=
    fun i => G (e.symm i)
  let H' : (i : Fin (Fintype.card I)) -> SimpleGraph (W' i) :=
    fun i => H (e.symm i)
  letI : forall i, Fintype (V' i) := fun i => inferInstance
  letI : forall i, Fintype (W' i) := fun i => inferInstance
  have hleft : ExactGraphPairRefinementEquivalent
      (sigmaGraph G) (sigmaGraph G') :=
    exactGraphPairRefinementEquivalent_of_iso (sigmaGraphReindexIso e G)
  have hmiddle : ExactGraphPairRefinementEquivalent
      (sigmaGraph G') (sigmaGraph H') :=
    exactGraphPairRefinementEquivalent_sigmaFin_of_sum sumCongruence
      (Fintype.card I) V' W' G' H' (fun i => h (e.symm i))
  have hright : ExactGraphPairRefinementEquivalent
      (sigmaGraph H') (sigmaGraph H) :=
    exactGraphPairRefinementEquivalent_of_iso (sigmaGraphReindexIso e H).symm
  exact hleft.trans (hmiddle.trans hright)

/-- A bijection of connected components, together with pair-refinement
equivalence of every matched induced component, reassembles to equivalence of
the original finite graphs.  The only external input is binary disjoint-sum
congruence. -/
theorem exactGraphPairRefinementEquivalent_of_components_of_sum
    (sumCongruence :
      forall {A B : Type u} {A' B' : Type v}
        [Fintype A] [Fintype B] [Fintype A'] [Fintype B']
        (GA : SimpleGraph A) (GA' : SimpleGraph A')
        (GB : SimpleGraph B) (GB' : SimpleGraph B'),
        ExactGraphPairRefinementEquivalent GA GA' ->
        ExactGraphPairRefinementEquivalent GB GB' ->
        ExactGraphPairRefinementEquivalent
          (GA ⊕g GB) (GA' ⊕g GB'))
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (componentEquiv : G.ConnectedComponent ≃ H.ConnectedComponent)
    (hcomponent : forall c : G.ConnectedComponent,
      ExactGraphPairRefinementEquivalent
        (connectedComponentFiberGraph G c)
        (connectedComponentFiberGraph H (componentEquiv c))) :
    ExactGraphPairRefinementEquivalent G H := by
  classical
  letI : Fintype G.ConnectedComponent := Fintype.ofFinite _
  letI : Fintype H.ConnectedComponent := Fintype.ofFinite _
  let V : G.ConnectedComponent -> Type u := fun c => c
  let W : G.ConnectedComponent -> Type v := fun c => componentEquiv c
  let GG : (c : G.ConnectedComponent) -> SimpleGraph (V c) :=
    fun c => connectedComponentFiberGraph G c
  let HH : (c : G.ConnectedComponent) -> SimpleGraph (W c) :=
    fun c => connectedComponentFiberGraph H (componentEquiv c)
  have hleft : ExactGraphPairRefinementEquivalent G (sigmaGraph GG) :=
    exactGraphPairRefinementEquivalent_of_iso
      (connectedComponentSigmaIso G).symm
  have hmiddle : ExactGraphPairRefinementEquivalent
      (sigmaGraph GG) (sigmaGraph HH) :=
    exactGraphPairRefinementEquivalent_sigma_of_sum sumCongruence
      V W GG HH (fun c => by
        simpa only [V, W, GG, HH] using hcomponent c)
  let HFamily : H.ConnectedComponent -> Type v := fun d => d
  let HGraphs : (d : H.ConnectedComponent) -> SimpleGraph (HFamily d) :=
    fun d => connectedComponentFiberGraph H d
  let reindexIso : sigmaGraph HGraphs ≃g sigmaGraph HH := by
    simpa [HGraphs, HFamily, HH, W] using
      (sigmaGraphReindexIso componentEquiv.symm HGraphs)
  have hright : ExactGraphPairRefinementEquivalent (sigmaGraph HH) H :=
    exactGraphPairRefinementEquivalent_of_iso
      (reindexIso.symm.trans (connectedComponentSigmaIso H))
  exact hleft.trans (hmiddle.trans hright)

/-- Kernel-checked finite component reassembly using the binary direct-sum
congruence theorem. -/
theorem exactGraphPairRefinementEquivalent_of_components
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (componentEquiv : G.ConnectedComponent ≃ H.ConnectedComponent)
    (hcomponent : forall c : G.ConnectedComponent,
      ExactGraphPairRefinementEquivalent
        (connectedComponentFiberGraph G c)
        (connectedComponentFiberGraph H (componentEquiv c))) :
    ExactGraphPairRefinementEquivalent G H := by
  exact exactGraphPairRefinementEquivalent_of_components_of_sum
    (sumCongruence := fun GA GA' GB GB' hGA hGB =>
      ComponentwiseCongruence.exactGraphPairRefinementEquivalent_sum
        GA GA' GB GB' hGA hGB)
    G H componentEquiv hcomponent

/-- The same reassembly theorem in Mathlib's standard
`ConnectedComponent.toSimpleGraph` presentation. -/
theorem exactGraphPairRefinementEquivalent_of_component_toSimpleGraphs
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (componentEquiv : G.ConnectedComponent ≃ H.ConnectedComponent)
    (hcomponent : forall c : G.ConnectedComponent,
      ExactGraphPairRefinementEquivalent c.toSimpleGraph
        (componentEquiv c).toSimpleGraph) :
    ExactGraphPairRefinementEquivalent G H := by
  apply exactGraphPairRefinementEquivalent_of_components G H
    componentEquiv
  intro c
  simpa [connectedComponentFiberGraph,
    SimpleGraph.ConnectedComponent.toSimpleGraph] using hcomponent c

end ComponentwiseReassembly
end ILGProof.PairRefinement
