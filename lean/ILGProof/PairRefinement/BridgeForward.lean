import ILGProof.PairRefinement.Bridge
import ILGProof.PairRefinement.Exact
import ILGProof.PairRefinement.GraphInitial

/-!
# Exact-refinement forward direction of the pair-coherent bridge

This module starts from literal, collision-free exact-refinement histograms.
It constructs the canonical bijection of realized colors at a common stable
round and derives the numerical and initial-class data consumed by
`Bridge.lean`.  Thus the forward implication does not assume intersection
numbers or an algebra map under the name "refinement equivalence".
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v w

variable {X : Type u} {Y : Type v} {K : Type w}
variable [Fintype X] [Fintype Y] [DecidableEq K]

/-- Multiplicity of a literal pair color in a finite ordered-pair coloring. -/
def pairColorMultiplicity {Z L : Type*} [Fintype Z] [DecidableEq L]
    (color : Z -> Z -> L) (gamma : L) : Nat :=
  ((Finset.univ : Finset (Z × Z)).filter fun xy =>
    color xy.1 xy.2 = gamma).card

/-- Multiplicity of an exact signature at a specified refinement round. -/
def roundColorMultiplicity {Z L : Type*} [Fintype Z] [DecidableEq L]
    (initial : Z -> Z -> L) (s : Nat)
    (gamma : IteratedExactColor L s) : Nat :=
  pairColorMultiplicity (iteratedExactRefinement initial s) gamma

/-- Genuine pair-FWL equivalence: every literal exact signature has the same
multiplicity in the two graphs at every finite refinement round. -/
def PairFWLEquivalent
    (initialX : X -> X -> K) (initialY : Y -> Y -> K) : Prop :=
  forall (s : Nat) (gamma : IteratedExactColor K s),
    roundColorMultiplicity initialX s gamma =
      roundColorMultiplicity initialY s gamma

/-- The specialization to the paper's common graph initial colors. -/
abbrev ExactGraphPairRefinementEquivalent
    (G : SimpleGraph X) (H : SimpleGraph Y) : Prop :=
  PairFWLEquivalent (graphInitialColor G) (graphInitialColor H)

/-- A color is realized exactly when its multiplicity is positive. -/
theorem pairColorMultiplicity_pos_iff {Z L : Type*}
    [Fintype Z] [DecidableEq L]
    (color : Z -> Z -> L) (gamma : L) :
    0 < pairColorMultiplicity color gamma ↔
      exists x y : Z, color x y = gamma := by
  rw [pairColorMultiplicity, Finset.card_pos]
  constructor
  · rintro ⟨⟨x, y⟩, hxy⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hxy
    exact ⟨x, y, hxy⟩
  · rintro ⟨x, y, hxy⟩
    exact ⟨(x, y), by simp [hxy]⟩

/-- Equal color multiplicities give equal sets of realized literal colors. -/
theorem range_eq_of_pairColorMultiplicity_eq
    {colorX : X -> X -> K} {colorY : Y -> Y -> K}
    (h : forall gamma : K,
      pairColorMultiplicity colorX gamma =
        pairColorMultiplicity colorY gamma) :
    Set.range (fun p : X × X => colorX p.1 p.2) =
      Set.range (fun p : Y × Y => colorY p.1 p.2) := by
  ext gamma
  simp only [Set.mem_range]
  constructor
  · rintro ⟨⟨x, y⟩, hxy⟩
    have hposX : 0 < pairColorMultiplicity colorX gamma :=
      (pairColorMultiplicity_pos_iff colorX gamma).2 ⟨x, y, hxy⟩
    have hposY : 0 < pairColorMultiplicity colorY gamma := by
      simpa [h gamma] using hposX
    obtain ⟨u, v, huv⟩ :=
      (pairColorMultiplicity_pos_iff colorY gamma).1 hposY
    exact ⟨(u, v), huv⟩
  · rintro ⟨⟨u, v⟩, huv⟩
    have hposY : 0 < pairColorMultiplicity colorY gamma :=
      (pairColorMultiplicity_pos_iff colorY gamma).2 ⟨u, v, huv⟩
    have hposX : 0 < pairColorMultiplicity colorX gamma := by
      simpa [h gamma] using hposY
    obtain ⟨x, y, hxy⟩ :=
      (pairColorMultiplicity_pos_iff colorX gamma).1 hposX
    exact ⟨(x, y), hxy⟩

/-- The canonical bijection between realized colors: corresponding colors
have literally the same exact signature. -/
noncomputable def realizedColorEquiv
    {colorX : X -> X -> K} {colorY : Y -> Y -> K}
    (h : forall gamma : K,
      pairColorMultiplicity colorX gamma =
        pairColorMultiplicity colorY gamma) :
    RealizedPairColor colorX ≃ RealizedPairColor colorY :=
  Equiv.setCongr (range_eq_of_pairColorMultiplicity_eq h)

@[simp]
theorem realizedColorEquiv_val
    {colorX : X -> X -> K} {colorY : Y -> Y -> K}
    (h : forall gamma : K,
      pairColorMultiplicity colorX gamma =
        pairColorMultiplicity colorY gamma)
    (rho : RealizedPairColor colorX) :
    (realizedColorEquiv h rho : K) = (rho : K) := rfl

/-- A chosen round at which both exact refinements have stable partitions. -/
noncomputable def commonStabilizationRound
    (initialX : X -> X -> K) (initialY : Y -> Y -> K) : Nat :=
  Classical.choose
    (exists_common_exactRefinementStabilizesAt initialX initialY)

theorem commonStabilizationRound_left
    (initialX : X -> X -> K) (initialY : Y -> Y -> K) :
    ExactRefinementStabilizesAt initialX
      (commonStabilizationRound initialX initialY) :=
  (Classical.choose_spec
    (exists_common_exactRefinementStabilizesAt initialX initialY)).1

theorem commonStabilizationRound_right
    (initialX : X -> X -> K) (initialY : Y -> Y -> K) :
    ExactRefinementStabilizesAt initialY
      (commonStabilizationRound initialX initialY) :=
  (Classical.choose_spec
    (exists_common_exactRefinementStabilizesAt initialX initialY)).2

/-- The left stable partition at the shared chosen round. -/
noncomputable def commonStablePartitionLeft
    (initialX : X -> X -> K) (initialY : Y -> Y -> K) :=
  realizedStablePairPartitionOfStabilizedRound initialX
    (commonStabilizationRound initialX initialY)
    (commonStabilizationRound_left initialX initialY)

/-- The right stable partition at the shared chosen round. -/
noncomputable def commonStablePartitionRight
    (initialX : X -> X -> K) (initialY : Y -> Y -> K) :=
  realizedStablePairPartitionOfStabilizedRound initialY
    (commonStabilizationRound initialX initialY)
    (commonStabilizationRound_right initialX initialY)

/-- Pair-FWL equivalence supplies the canonical realized-color bijection at
the common stable round. -/
noncomputable def commonStableColorEquiv
    {initialX : X -> X -> K} {initialY : Y -> Y -> K}
    (hWL : PairFWLEquivalent initialX initialY) :
    RealizedPairColor
        (iteratedExactRefinement initialX
          (commonStabilizationRound initialX initialY)) ≃
      RealizedPairColor
        (iteratedExactRefinement initialY
          (commonStabilizationRound initialX initialY)) :=
  realizedColorEquiv (hWL (commonStabilizationRound initialX initialY))

@[simp]
theorem commonStableColorEquiv_val
    {initialX : X -> X -> K} {initialY : Y -> Y -> K}
    (hWL : PairFWLEquivalent initialX initialY)
    (rho : RealizedPairColor
      (iteratedExactRefinement initialX
        (commonStabilizationRound initialX initialY))) :
    (commonStableColorEquiv hWL rho :
      IteratedExactColor K (commonStabilizationRound initialX initialY)) =
        (rho : IteratedExactColor K
          (commonStabilizationRound initialX initialY)) := rfl

/-- In a realized stable partition, a stable relation size is exactly the
multiplicity of its underlying literal exact color. -/
theorem relationSize_commonStablePartitionLeft
    (initialX : X -> X -> K) (initialY : Y -> Y -> K)
    (rho : RealizedPairColor
      (iteratedExactRefinement initialX
        (commonStabilizationRound initialX initialY))) :
    (commonStablePartitionLeft initialX initialY).relationSize rho =
      roundColorMultiplicity initialX
        (commonStabilizationRound initialX initialY) rho.1 := by
  unfold StablePairPartition.relationSize roundColorMultiplicity
    pairColorMultiplicity
  apply congrArg Finset.card
  ext xy
  simp only [Finset.mem_filter, Finset.mem_univ, true_and,
    commonStablePartitionLeft,
    realizedStablePairPartitionOfStabilizedRound,
    realizedStablePairPartitionOfExactFixedPoint,
    realizedPairColoring]
  exact Subtype.ext_iff

theorem relationSize_commonStablePartitionRight
    (initialX : X -> X -> K) (initialY : Y -> Y -> K)
    (rho : RealizedPairColor
      (iteratedExactRefinement initialY
        (commonStabilizationRound initialX initialY))) :
    (commonStablePartitionRight initialX initialY).relationSize rho =
      roundColorMultiplicity initialY
        (commonStabilizationRound initialX initialY) rho.1 := by
  unfold StablePairPartition.relationSize roundColorMultiplicity
    pairColorMultiplicity
  apply congrArg Finset.card
  ext xy
  simp only [Finset.mem_filter, Finset.mem_univ, true_and,
    commonStablePartitionRight,
    realizedStablePairPartitionOfStabilizedRound,
    realizedStablePairPartitionOfExactFixedPoint,
    realizedPairColoring]
  exact Subtype.ext_iff

/-- At the common fixed round, corresponding realized colors also have the
same literal successor signature.  The proof uses the round-`t+1` histogram:
the left successor signature occurs on the right, and right-hand stability
makes it the unique successor over the same old color. -/
theorem commonStable_successorColor_eq
    {initialX : X -> X -> K} {initialY : Y -> Y -> K}
    (hWL : PairFWLEquivalent initialX initialY)
    (tau : RealizedPairColor
      (iteratedExactRefinement initialX
        (commonStabilizationRound initialX initialY))) :
    iteratedExactRefinement initialX
        (commonStabilizationRound initialX initialY + 1)
        ((commonStablePartitionLeft initialX initialY).representative tau).1
        ((commonStablePartitionLeft initialX initialY).representative tau).2 =
      iteratedExactRefinement initialY
        (commonStabilizationRound initialX initialY + 1)
        ((commonStablePartitionRight initialX initialY).representative
          (commonStableColorEquiv hWL tau)).1
        ((commonStablePartitionRight initialX initialY).representative
          (commonStableColorEquiv hWL tau)).2 := by
  let t := commonStabilizationRound initialX initialY
  let P := commonStablePartitionLeft initialX initialY
  let Q := commonStablePartitionRight initialX initialY
  let e := commonStableColorEquiv hWL
  let x := (P.representative tau).1
  let y := (P.representative tau).2
  let u := (Q.representative (e tau)).1
  let v := (Q.representative (e tau)).2
  let successorX := iteratedExactRefinement initialX (t + 1) x y
  have hposX : 0 < roundColorMultiplicity initialX (t + 1) successorX :=
    (pairColorMultiplicity_pos_iff
      (iteratedExactRefinement initialX (t + 1)) successorX).2
      ⟨x, y, rfl⟩
  have hposY : 0 < roundColorMultiplicity initialY (t + 1) successorX := by
    rw [← hWL (t + 1) successorX]
    exact hposX
  obtain ⟨a, b, hab⟩ :=
    (pairColorMultiplicity_pos_iff
      (iteratedExactRefinement initialY (t + 1)) successorX).1 hposY
  have holdAB : iteratedExactRefinement initialY t a b = tau.1 := by
    have := congrArg Prod.fst hab
    have holdXY : iteratedExactRefinement initialX t x y = tau.1 :=
      congrArg Subtype.val (P.color_representative tau)
    have hold : iteratedExactRefinement initialY t a b =
        iteratedExactRefinement initialX t x y := by
      simpa [successorX, iteratedExactRefinement] using this
    exact hold.trans holdXY
  have holdUV : iteratedExactRefinement initialY t u v = tau.1 := by
    have hrep := Q.color_representative (e tau)
    exact congrArg Subtype.val hrep
  have hsucc :
      iteratedExactRefinement initialY (t + 1) u v =
        iteratedExactRefinement initialY (t + 1) a b :=
    ((show iteratedExactRefinement initialY t u v =
          iteratedExactRefinement initialY t a b ↔
        iteratedExactRefinement initialY (t + 1) u v =
          iteratedExactRefinement initialY (t + 1) a b from
      commonStabilizationRound_right initialX initialY).mp
        (holdUV.trans holdAB.symm))
  have hfinal : successorX = iteratedExactRefinement initialY (t + 1) u v :=
    hab.symm.trans hsucc.symm
  simpa [successorX, t, P, Q, e, x, y, u, v] using hfinal

/-- Literal equality of stable and successor exact signatures transports all
intersection numbers, producing the algebraic-color datum required by the
matrix bridge. -/
noncomputable def commonStableAlgebraicColorEquiv
    {initialX : X -> X -> K} {initialY : Y -> Y -> K}
    (hWL : PairFWLEquivalent initialX initialY) :
    StablePairPartition.AlgebraicColorEquiv
      (commonStablePartitionLeft initialX initialY)
      (commonStablePartitionRight initialX initialY) where
  colorEquiv := commonStableColorEquiv hWL
  intersectionNumber_eq := by
    intro rho sigma tau
    let t := commonStabilizationRound initialX initialY
    let colorX := iteratedExactRefinement initialX t
    let colorY := iteratedExactRefinement initialY t
    let P := commonStablePartitionLeft initialX initialY
    let Q := commonStablePartitionRight initialX initialY
    let e := commonStableColorEquiv hWL
    let x := (P.representative tau).1
    let y := (P.representative tau).2
    let u := (Q.representative (e tau)).1
    let v := (Q.representative (e tau)).2
    have hsuccessor := commonStable_successorColor_eq hWL tau
    have htokens : replacementTokenMultiset colorX x y =
        replacementTokenMultiset colorY u v := by
      simpa [t, colorX, colorY, P, Q, e, x, y, u, v,
        iteratedExactRefinement, exactJointRefinement] using
        congrArg Prod.snd hsuccessor
    calc
      Q.intersectionNumber (e rho) (e sigma) (e tau) =
          intersectionCount Q.color (e rho) (e sigma) u v :=
        Q.intersectionNumber_eq_count (e rho) (e sigma) (e tau)
          (Q.color_representative (e tau))
      _ = tokenMultiplicity Q.color (e sigma) (e rho) u v :=
        intersectionCount_eq_tokenMultiplicity Q.color
          (e rho) (e sigma) u v
      _ = tokenMultiplicity colorY (e sigma).1 (e rho).1 u v := by
        simpa [Q, colorY, commonStablePartitionRight,
          realizedStablePairPartitionOfStabilizedRound,
          realizedStablePairPartitionOfExactFixedPoint] using
          tokenMultiplicity_realizedPairColoring colorY
            (e sigma) (e rho) u v
      _ = tokenMultiplicity colorX sigma.1 rho.1 x y := by
        rw [← replacementTokenMultiset_count,
          ← replacementTokenMultiset_count]
        rw [← htokens]
        simp [e]
      _ = tokenMultiplicity P.color sigma rho x y := by
        symm
        simpa [P, colorX, commonStablePartitionLeft,
          realizedStablePairPartitionOfStabilizedRound,
          realizedStablePairPartitionOfExactFixedPoint] using
          tokenMultiplicity_realizedPairColoring colorX sigma rho x y
      _ = intersectionCount P.color rho sigma x y :=
        (intersectionCount_eq_tokenMultiplicity P.color rho sigma x y).symm
      _ = P.intersectionNumber rho sigma tau :=
        (P.intersectionNumber_eq_count rho sigma tau
          (P.color_representative tau)).symm

/-- Histogram equality at the common round transports every stable relation
size. -/
theorem commonStable_relationSizeTransport
    {initialX : X -> X -> K} {initialY : Y -> Y -> K}
    (hWL : PairFWLEquivalent initialX initialY) :
    StablePairPartition.RelationSizeTransport
      (commonStableAlgebraicColorEquiv hWL) := by
  intro rho
  rw [relationSize_commonStablePartitionRight,
    relationSize_commonStablePartitionLeft]
  change roundColorMultiplicity initialY
      (commonStabilizationRound initialX initialY) rho.1 =
    roundColorMultiplicity initialX
      (commonStabilizationRound initialX initialY) rho.1
  exact (hWL (commonStabilizationRound initialX initialY) rho.1).symm

/-- Corresponding representatives at the common stable round have literally
the same exact color. -/
theorem commonStable_representativeColor_eq
    {initialX : X -> X -> K} {initialY : Y -> Y -> K}
    (hWL : PairFWLEquivalent initialX initialY)
    (rho : RealizedPairColor
      (iteratedExactRefinement initialX
        (commonStabilizationRound initialX initialY))) :
    iteratedExactRefinement initialX
        (commonStabilizationRound initialX initialY)
        ((commonStablePartitionLeft initialX initialY).representative rho).1
        ((commonStablePartitionLeft initialX initialY).representative rho).2 =
      iteratedExactRefinement initialY
        (commonStabilizationRound initialX initialY)
        ((commonStablePartitionRight initialX initialY).representative
          (commonStableColorEquiv hWL rho)).1
        ((commonStablePartitionRight initialX initialY).representative
          (commonStableColorEquiv hWL rho)).2 := by
  let P := commonStablePartitionLeft initialX initialY
  let Q := commonStablePartitionRight initialX initialY
  let e := commonStableColorEquiv hWL
  calc
    iteratedExactRefinement initialX
        (commonStabilizationRound initialX initialY)
        (P.representative rho).1 (P.representative rho).2 = rho.1 :=
      congrArg Subtype.val (P.color_representative rho)
    _ = (e rho).1 := by simp [e]
    _ = iteratedExactRefinement initialY
        (commonStabilizationRound initialX initialY)
        (Q.representative (e rho)).1
        (Q.representative (e rho)).2 :=
      (congrArg Subtype.val (Q.color_representative (e rho))).symm

/-- Project an iterated exact signature back to its retained initial color. -/
def initialComponent (s : Nat) : IteratedExactColor K s -> K :=
  match s with
  | 0 => id
  | s + 1 => fun color => initialComponent s color.1

@[simp]
theorem initialComponent_iteratedExactRefinement
    (initial : X -> X -> K) (s : Nat) (x y : X) :
    initialComponent s (iteratedExactRefinement initial s x y) =
      initial x y := by
  induction s with
  | zero => rfl
  | succ s ih => exact ih

section GraphForward

variable (G : SimpleGraph X) (H : SimpleGraph Y)

/-- Equality is constant on every common-round stable color class on `G`. -/
theorem commonGraphStableLeft_equalityCompatible :
    StablePairPartition.EqualityCompatible
      (commonStablePartitionLeft (graphInitialColor G)
        (graphInitialColor H)) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply equality_iff_of_iteratedGraphColor_eq G
    (commonStabilizationRound (graphInitialColor G) (graphInitialColor H))
  exact congrArg Subtype.val hcolor

/-- Equality is constant on every common-round stable color class on `H`. -/
theorem commonGraphStableRight_equalityCompatible :
    StablePairPartition.EqualityCompatible
      (commonStablePartitionRight (graphInitialColor G)
        (graphInitialColor H)) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply equality_iff_of_iteratedGraphColor_eq H
    (commonStabilizationRound (graphInitialColor G) (graphInitialColor H))
  exact congrArg Subtype.val hcolor

/-- Adjacency is constant on every common-round stable color class on `G`. -/
theorem commonGraphStableLeft_adjacencyCompatible :
    StablePairPartition.AdjacencyCompatible
      (commonStablePartitionLeft (graphInitialColor G)
        (graphInitialColor H)) G.Adj := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply adjacency_iff_of_iteratedGraphColor_eq G
    (commonStabilizationRound (graphInitialColor G) (graphInitialColor H))
  exact congrArg Subtype.val hcolor

/-- Adjacency is constant on every common-round stable color class on `H`. -/
theorem commonGraphStableRight_adjacencyCompatible :
    StablePairPartition.AdjacencyCompatible
      (commonStablePartitionRight (graphInitialColor G)
        (graphInitialColor H)) H.Adj := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply adjacency_iff_of_iteratedGraphColor_eq H
    (commonStabilizationRound (graphInitialColor G) (graphInitialColor H))
  exact congrArg Subtype.val hcolor

/-- Coordinate reversal is constant on common-round stable colors of `G`. -/
theorem commonGraphStableLeft_swapCompatible :
    StablePairPartition.SwapCompatible
      (commonStablePartitionLeft (graphInitialColor G)
        (graphInitialColor H)) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply Subtype.ext
  change iteratedExactRefinement (graphInitialColor G)
      (commonStabilizationRound (graphInitialColor G) (graphInitialColor H))
      y x =
    iteratedExactRefinement (graphInitialColor G)
      (commonStabilizationRound (graphInitialColor G) (graphInitialColor H))
      y' x'
  let t := commonStabilizationRound (graphInitialColor G)
    (graphInitialColor H)
  have hbase : iteratedExactRefinement (graphInitialColor G) t x y =
      iteratedExactRefinement (graphInitialColor G) t x' y' :=
    congrArg Subtype.val hcolor
  calc
    iteratedExactRefinement (graphInitialColor G) t y x =
        iteratedExactColorTranspose id t
          (iteratedExactRefinement (graphInitialColor G) t x y) :=
      iteratedGraphColor_swap G t x y
    _ = iteratedExactColorTranspose id t
          (iteratedExactRefinement (graphInitialColor G) t x' y') :=
      congrArg (iteratedExactColorTranspose id t) hbase
    _ = iteratedExactRefinement (graphInitialColor G) t y' x' :=
      (iteratedGraphColor_swap G t x' y').symm

/-- Coordinate reversal is constant on common-round stable colors of `H`. -/
theorem commonGraphStableRight_swapCompatible :
    StablePairPartition.SwapCompatible
      (commonStablePartitionRight (graphInitialColor G)
        (graphInitialColor H)) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply Subtype.ext
  change iteratedExactRefinement (graphInitialColor H)
      (commonStabilizationRound (graphInitialColor G) (graphInitialColor H))
      y x =
    iteratedExactRefinement (graphInitialColor H)
      (commonStabilizationRound (graphInitialColor G) (graphInitialColor H))
      y' x'
  let t := commonStabilizationRound (graphInitialColor G)
    (graphInitialColor H)
  have hbase : iteratedExactRefinement (graphInitialColor H) t x y =
      iteratedExactRefinement (graphInitialColor H) t x' y' :=
    congrArg Subtype.val hcolor
  calc
    iteratedExactRefinement (graphInitialColor H) t y x =
        iteratedExactColorTranspose id t
          (iteratedExactRefinement (graphInitialColor H) t x y) :=
      iteratedGraphColor_swap H t x y
    _ = iteratedExactColorTranspose id t
          (iteratedExactRefinement (graphInitialColor H) t x' y') :=
      congrArg (iteratedExactColorTranspose id t) hbase
    _ = iteratedExactRefinement (graphInitialColor H) t y' x' :=
      (iteratedGraphColor_swap H t x' y').symm

/-- The canonical color bijection transports diagonal stable classes. -/
theorem commonGraphEqualityTransport
    (hWL : ExactGraphPairRefinementEquivalent G H) :
    StablePairPartition.EqualityTransport
      (commonStableAlgebraicColorEquiv hWL) where
  left_compatible := commonGraphStableLeft_equalityCompatible G H
  right_compatible := commonGraphStableRight_equalityCompatible G H
  representative_iff := by
    intro rho
    let t := commonStabilizationRound
      (graphInitialColor G) (graphInitialColor H)
    let P := commonStablePartitionLeft
      (graphInitialColor G) (graphInitialColor H)
    let Q := commonStablePartitionRight
      (graphInitialColor G) (graphInitialColor H)
    let e := commonStableColorEquiv hWL
    have hround := commonStable_representativeColor_eq hWL rho
    have hinitial := congrArg (initialComponent t) hround
    have hcolor : graphInitialColor G
        (P.representative rho).1 (P.representative rho).2 =
      graphInitialColor H
        (Q.representative (e rho)).1 (Q.representative (e rho)).2 := by
      simpa [t, P, Q, e] using hinitial
    calc
      (P.representative rho).1 = (P.representative rho).2 ↔
          graphInitialColor G (P.representative rho).1
            (P.representative rho).2 = .diagonal :=
        (graphInitialColor_eq_diagonal_iff G _ _).symm
      _ ↔ graphInitialColor H (Q.representative (e rho)).1
            (Q.representative (e rho)).2 = .diagonal := by rw [hcolor]
      _ ↔ (Q.representative (e rho)).1 =
            (Q.representative (e rho)).2 :=
        graphInitialColor_eq_diagonal_iff H _ _

/-- The canonical color bijection transports adjacent stable classes. -/
theorem commonGraphAdjacencyTransport
    (hWL : ExactGraphPairRefinementEquivalent G H) :
    StablePairPartition.AdjacencyTransport
      (commonStableAlgebraicColorEquiv hWL) G.Adj H.Adj where
  left_compatible := commonGraphStableLeft_adjacencyCompatible G H
  right_compatible := commonGraphStableRight_adjacencyCompatible G H
  representative_iff := by
    intro rho
    let t := commonStabilizationRound
      (graphInitialColor G) (graphInitialColor H)
    let P := commonStablePartitionLeft
      (graphInitialColor G) (graphInitialColor H)
    let Q := commonStablePartitionRight
      (graphInitialColor G) (graphInitialColor H)
    let e := commonStableColorEquiv hWL
    have hround := commonStable_representativeColor_eq hWL rho
    have hinitial := congrArg (initialComponent t) hround
    have hcolor : graphInitialColor G
        (P.representative rho).1 (P.representative rho).2 =
      graphInitialColor H
        (Q.representative (e rho)).1 (Q.representative (e rho)).2 := by
      simpa [t, P, Q, e] using hinitial
    calc
      G.Adj (P.representative rho).1 (P.representative rho).2 ↔
          graphInitialColor G (P.representative rho).1
            (P.representative rho).2 = .adjacent :=
        (graphInitialColor_eq_adjacent_iff G _ _).symm
      _ ↔ graphInitialColor H (Q.representative (e rho)).1
            (Q.representative (e rho)).2 = .adjacent := by rw [hcolor]
      _ ↔ H.Adj (Q.representative (e rho)).1
            (Q.representative (e rho)).2 :=
        graphInitialColor_eq_adjacent_iff H _ _

/-- The canonical color bijection commutes with coordinate reversal. -/
theorem commonGraphSwapTransport
    (hWL : ExactGraphPairRefinementEquivalent G H) :
    StablePairPartition.SwapTransport
      (commonStableAlgebraicColorEquiv hWL) where
  left_compatible := commonGraphStableLeft_swapCompatible G H
  right_compatible := commonGraphStableRight_swapCompatible G H
  swappedColor_eq := by
    intro rho
    let t := commonStabilizationRound
      (graphInitialColor G) (graphInitialColor H)
    let P := commonStablePartitionLeft
      (graphInitialColor G) (graphInitialColor H)
    let Q := commonStablePartitionRight
      (graphInitialColor G) (graphInitialColor H)
    let e := commonStableColorEquiv hWL
    apply Subtype.ext
    change iteratedExactRefinement (graphInitialColor G) t
        (P.representative rho).2 (P.representative rho).1 =
      iteratedExactRefinement (graphInitialColor H) t
        (Q.representative (e rho)).2 (Q.representative (e rho)).1
    calc
      iteratedExactRefinement (graphInitialColor G) t
          (P.representative rho).2 (P.representative rho).1 =
        iteratedExactColorTranspose id t
          (iteratedExactRefinement (graphInitialColor G) t
            (P.representative rho).1 (P.representative rho).2) :=
        iteratedGraphColor_swap G t
          (P.representative rho).1 (P.representative rho).2
      _ = iteratedExactColorTranspose id t
          (iteratedExactRefinement (graphInitialColor H) t
            (Q.representative (e rho)).1
            (Q.representative (e rho)).2) :=
        congrArg (iteratedExactColorTranspose id t)
          (commonStable_representativeColor_eq hWL rho)
      _ = iteratedExactRefinement (graphInitialColor H) t
          (Q.representative (e rho)).2
          (Q.representative (e rho)).1 :=
        (iteratedGraphColor_swap H t
          (Q.representative (e rho)).1
          (Q.representative (e rho)).2).symm

/-- All forward data needed by the pair-coherent bridge, packaged without
replacing exact-refinement equivalence by an algebraic assumption. -/
structure FullGraphStableTransport
    (G : SimpleGraph X) (H : SimpleGraph Y) where
  algebraic : StablePairPartition.AlgebraicColorEquiv
    (commonStablePartitionLeft (graphInitialColor G) (graphInitialColor H))
    (commonStablePartitionRight (graphInitialColor G) (graphInitialColor H))
  equality : StablePairPartition.EqualityTransport algebraic
  adjacency : StablePairPartition.AdjacencyTransport algebraic G.Adj H.Adj
  swap : StablePairPartition.SwapTransport algebraic
  relationSizes : StablePairPartition.RelationSizeTransport algebraic

/-- Exact shared histograms canonically produce the complete forward
transport package. -/
noncomputable def fullGraphStableTransport
    (hWL : ExactGraphPairRefinementEquivalent G H) :
    FullGraphStableTransport G H where
  algebraic := commonStableAlgebraicColorEquiv hWL
  equality := commonGraphEqualityTransport G H hWL
  adjacency := commonGraphAdjacencyTransport G H hWL
  swap := commonGraphSwapTransport G H hWL
  relationSizes := commonStable_relationSizeTransport hWL

end GraphForward

end ILGProof.PairRefinement
