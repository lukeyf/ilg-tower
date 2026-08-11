import ILGProof.PairRefinement.BridgeOperations

/-!
# Fibers of a stable pair partition

This file makes explicit a fact used throughout Appendix A.2: every stable
relation is contained in one block of the diagonal fibers.  Its source and
target diagonal colors are therefore well defined.  The proof uses only
stability of the joint-replacement counts and compatibility with equality.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement
namespace StablePairPartition

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [DecidableEq C] [DecidableEq D]

/-- The diagonal color of the first coordinate of a represented relation. -/
noncomputable def sourceColor (P : StablePairPartition X C) (rho : C) : C :=
  P.color (P.representative rho).1 (P.representative rho).1

/-- The diagonal color of the second coordinate of a represented relation. -/
noncomputable def targetColor (P : StablePairPartition X C) (rho : C) : C :=
  P.color (P.representative rho).2 (P.representative rho).2

/-- The diagonal stable color of a vertex. -/
def vertexColor (P : StablePairPartition X C) (x : X) : C := P.color x x

/-- The vertices in one diagonal stable fiber. -/
def vertexFiber (P : StablePairPartition X C) (alpha : C) : Set X :=
  {x | P.vertexColor x = alpha}

/-- A stable color is diagonal when (equivalently, every) pair carrying it
has equal coordinates. -/
def IsDiagonalColor (P : StablePairPartition X C) (alpha : C) : Prop :=
  (P.representative alpha).1 = (P.representative alpha).2

/-- A diagonal color is exactly a color attained by a diagonal pair. -/
theorem isDiagonalColor_iff_exists_vertexColor
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (alpha : C) :
    P.IsDiagonalColor alpha ↔ ∃ x : X, P.vertexColor x = alpha := by
  constructor
  · intro hdiag
    refine ⟨(P.representative alpha).1, ?_⟩
    change P.color (P.representative alpha).1
        (P.representative alpha).1 = alpha
    calc
      P.color (P.representative alpha).1 (P.representative alpha).1 =
          P.color (P.representative alpha).1
            (P.representative alpha).2 :=
        congrArg (P.color (P.representative alpha).1) hdiag
      _ = alpha := P.color_representative alpha
  · rintro ⟨x, hx⟩
    have hcolor :
        P.color (P.representative alpha).1 (P.representative alpha).2 =
          P.color x x := by
      exact (P.color_representative alpha).trans hx.symm
    exact (hEq.iff_of_color_eq hcolor).mpr rfl

/-- With equality visible to the coloring, the only intermediate point in
`R_{color(x,x)} R_{color(x,y)}` at `(x,y)` is `x` itself. -/
theorem intersectionCount_source_diagonal
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (x y : X) :
    intersectionCount P.color (P.color x x) (P.color x y) x y = 1 := by
  classical
  rw [intersectionCount]
  have hfilter :
      (Finset.univ.filter fun z =>
        P.color x z = P.color x x ∧ P.color z y = P.color x y) = {x} := by
    ext z
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hxz, _⟩
      exact ((hEq.iff_of_color_eq hxz).mpr rfl).symm
    · rintro rfl
      exact ⟨rfl, rfl⟩
  rw [hfilter]
  simp

/-- The target-coordinate analogue of `intersectionCount_source_diagonal`. -/
theorem intersectionCount_target_diagonal
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (x y : X) :
    intersectionCount P.color (P.color x y) (P.color y y) x y = 1 := by
  classical
  rw [intersectionCount]
  have hfilter :
      (Finset.univ.filter fun z =>
        P.color x z = P.color x y ∧ P.color z y = P.color y y) = {y} := by
    ext z
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_singleton]
    constructor
    · rintro ⟨_, hzy⟩
      exact (hEq.iff_of_color_eq hzy).mpr rfl
    · rintro rfl
      exact ⟨rfl, rfl⟩
  rw [hfilter]
  simp

/-- A stable relation fixes the diagonal fiber of its first coordinate. -/
theorem sourceColor_color
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (x y : X) :
    P.sourceColor (P.color x y) = P.color x x := by
  classical
  let a := (P.representative (P.color x y)).1
  let b := (P.representative (P.color x y)).2
  have hab : P.color a b = P.color x y :=
    P.color_representative (P.color x y)
  have hcount :
      intersectionCount P.color (P.color a a) (P.color x y) x y = 1 := by
    calc
      intersectionCount P.color (P.color a a) (P.color x y) x y =
          intersectionCount P.color (P.color a a) (P.color a b) a b := by
        simpa only [hab] using (P.intersectionCount_eq_of_color_eq hab
          (P.color a a) (P.color x y)).symm
      _ = 1 := P.intersectionCount_source_diagonal hEq a b
  have hnonempty :
      (Finset.univ.filter fun z =>
        P.color x z = P.color a a ∧ P.color z y = P.color x y).Nonempty := by
    rw [← Finset.card_pos]
    simpa [intersectionCount] using congrArg (fun n => 0 < n) hcount
  let z := hnonempty.choose
  have hzprops :
      P.color x z = P.color a a ∧ P.color z y = P.color x y :=
    (Finset.mem_filter.mp hnonempty.choose_spec).2
  have hxz : P.color x z = P.color a a := hzprops.1
  have hzx : x = z := (hEq.iff_of_color_eq hxz).mpr rfl
  change P.color a a = P.color x x
  calc
    P.color a a = P.color x z := hxz.symm
    _ = P.color x x := by rw [← hzx]

/-- A stable relation fixes the diagonal fiber of its second coordinate. -/
theorem targetColor_color
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (x y : X) :
    P.targetColor (P.color x y) = P.color y y := by
  classical
  let a := (P.representative (P.color x y)).1
  let b := (P.representative (P.color x y)).2
  have hab : P.color a b = P.color x y :=
    P.color_representative (P.color x y)
  have hcount :
      intersectionCount P.color (P.color x y) (P.color b b) x y = 1 := by
    calc
      intersectionCount P.color (P.color x y) (P.color b b) x y =
          intersectionCount P.color (P.color a b) (P.color b b) a b := by
        simpa only [hab] using (P.intersectionCount_eq_of_color_eq hab
          (P.color x y) (P.color b b)).symm
      _ = 1 := P.intersectionCount_target_diagonal hEq a b
  have hnonempty :
      (Finset.univ.filter fun z =>
        P.color x z = P.color x y ∧ P.color z y = P.color b b).Nonempty := by
    rw [← Finset.card_pos]
    simpa [intersectionCount] using congrArg (fun n => 0 < n) hcount
  let z := hnonempty.choose
  have hzprops :
      P.color x z = P.color x y ∧ P.color z y = P.color b b :=
    (Finset.mem_filter.mp hnonempty.choose_spec).2
  have hzy : P.color z y = P.color b b := hzprops.2
  have hzy' : z = y := (hEq.iff_of_color_eq hzy).mpr rfl
  change P.color b b = P.color y y
  calc
    P.color b b = P.color z y := hzy.symm
    _ = P.color y y := by rw [hzy']

theorem sourceColor_isDiagonal
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (rho : C) : P.IsDiagonalColor (P.sourceColor rho) := by
  apply (P.isDiagonalColor_iff_exists_vertexColor hEq _).mpr
  exact ⟨(P.representative rho).1, rfl⟩

theorem targetColor_isDiagonal
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (rho : C) : P.IsDiagonalColor (P.targetColor rho) := by
  apply (P.isDiagonalColor_iff_exists_vertexColor hEq _).mpr
  exact ⟨(P.representative rho).2, rfl⟩

/-- A diagonal stable color, packaged as the index type of the diagonal
fibers of `P`. -/
abbrev FiberColor (P : StablePairPartition X C) :=
  {alpha : C // P.IsDiagonalColor alpha}

/-- Diagonal fiber colors form a finite type whenever the ambient stable
color type is finite.  The predicate is noncomputable only because stable
color representatives are chosen noncomputably. -/
noncomputable instance fiberColorFintype
    [Fintype C] (P : StablePairPartition X C) : Fintype (FiberColor P) :=
  Fintype.ofFinite _

/-- The diagonal-fiber label containing `x`. -/
noncomputable def diagonalFiberColor
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (x : X) :
    FiberColor P :=
  ⟨P.vertexColor x,
    (P.isDiagonalColor_iff_exists_vertexColor hEq _).2 ⟨x, rfl⟩⟩

/-- The source-fiber label of a stable relation. -/
noncomputable def sourceFiberColor
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (rho : C) :
    FiberColor P :=
  ⟨P.sourceColor rho, P.sourceColor_isDiagonal hEq rho⟩

/-- The target-fiber label of a stable relation. -/
noncomputable def targetFiberColor
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (rho : C) :
    FiberColor P :=
  ⟨P.targetColor rho, P.targetColor_isDiagonal hEq rho⟩

@[simp]
theorem diagonalFiberColor_val
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (x : X) :
    (P.diagonalFiberColor hEq x).1 = P.vertexColor x := rfl

@[simp]
theorem sourceFiberColor_val
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (rho : C) :
    (P.sourceFiberColor hEq rho).1 = P.sourceColor rho := rfl

@[simp]
theorem targetFiberColor_val
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (rho : C) :
    (P.targetFiberColor hEq rho).1 = P.targetColor rho := rfl

/-- The source-fiber label of the relation containing `(x,y)` is the
diagonal-fiber label of `x`. -/
theorem sourceFiberColor_color
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (x y : X) :
    P.sourceFiberColor hEq (P.color x y) = P.diagonalFiberColor hEq x := by
  apply Subtype.ext
  exact P.sourceColor_color hEq x y

/-- The target-fiber label of the relation containing `(x,y)` is the
diagonal-fiber label of `y`. -/
theorem targetFiberColor_color
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (x y : X) :
    P.targetFiberColor hEq (P.color x y) = P.diagonalFiberColor hEq y := by
  apply Subtype.ext
  exact P.targetColor_color hEq x y

/-- A diagonal color with a positive left intersection into `rho` must be
the source fiber of `rho`. -/
theorem eq_sourceColor_of_diagonal_of_intersectionNumber_pos
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    {alpha rho : C} (hdiag : P.IsDiagonalColor alpha)
    (hpos : 0 < P.intersectionNumber alpha rho rho) :
    alpha = P.sourceColor rho := by
  classical
  let x := (P.representative rho).1
  let y := (P.representative rho).2
  have hcount : 0 < intersectionCount P.color alpha rho x y := by
    rw [← P.intersectionNumber_eq_count alpha rho rho
      (P.color_representative rho)]
    exact hpos
  have hnonempty :
      (Finset.univ.filter fun z =>
        P.color x z = alpha ∧ P.color z y = rho).Nonempty := by
    rw [← Finset.card_pos]
    simpa [intersectionCount] using hcount
  let z := hnonempty.choose
  have hzprops : P.color x z = alpha ∧ P.color z y = rho :=
    (Finset.mem_filter.mp hnonempty.choose_spec).2
  have hdiagAtRepresentative :
      (P.representative alpha).1 = (P.representative alpha).2 := hdiag
  have hxz : x = z := by
    apply (hEq.iff_of_color_eq ?_).mpr hdiagAtRepresentative
    exact hzprops.1.trans (P.color_representative alpha).symm
  calc
    alpha = P.color x z := hzprops.1.symm
    _ = P.color x x := by rw [← hxz]
    _ = P.sourceColor rho := rfl

/-- A diagonal color with a positive right intersection into `rho` must be
the target fiber of `rho`. -/
theorem eq_targetColor_of_diagonal_of_intersectionNumber_pos
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    {alpha rho : C} (hdiag : P.IsDiagonalColor alpha)
    (hpos : 0 < P.intersectionNumber rho alpha rho) :
    alpha = P.targetColor rho := by
  classical
  let x := (P.representative rho).1
  let y := (P.representative rho).2
  have hcount : 0 < intersectionCount P.color rho alpha x y := by
    rw [← P.intersectionNumber_eq_count rho alpha rho
      (P.color_representative rho)]
    exact hpos
  have hnonempty :
      (Finset.univ.filter fun z =>
        P.color x z = rho ∧ P.color z y = alpha).Nonempty := by
    rw [← Finset.card_pos]
    simpa [intersectionCount] using hcount
  let z := hnonempty.choose
  have hzprops : P.color x z = rho ∧ P.color z y = alpha :=
    (Finset.mem_filter.mp hnonempty.choose_spec).2
  have hdiagAtRepresentative :
      (P.representative alpha).1 = (P.representative alpha).2 := hdiag
  have hzy : z = y := by
    apply (hEq.iff_of_color_eq ?_).mpr hdiagAtRepresentative
    exact hzprops.2.trans (P.color_representative alpha).symm
  calc
    alpha = P.color z y := hzprops.2.symm
    _ = P.color y y := by rw [hzy]
    _ = P.targetColor rho := rfl

/-- Relation membership implies membership in the corresponding source and
target diagonal fibers. -/
theorem mem_sourceFiber_and_targetFiber
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    {rho : C} {x y : X} (hxy : P.color x y = rho) :
    x ∈ P.vertexFiber (P.sourceColor rho) ∧
      y ∈ P.vertexFiber (P.targetColor rho) := by
  subst rho
  exact ⟨(P.sourceColor_color hEq x y).symm,
    (P.targetColor_color hEq x y).symm⟩

/-- Every stable relation is supported in its unique source-target fiber
block. -/
theorem relationMatrixReal_eq_fiber_block
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (rho : C) :
    P.relationMatrixReal rho = Matrix.of (fun x y =>
      @ite Real
        (x ∈ P.vertexFiber (P.sourceColor rho) ∧
          y ∈ P.vertexFiber (P.targetColor rho))
        (Classical.propDecidable _) (P.relationMatrixReal rho x y) 0) := by
  classical
  ext x y
  by_cases hxy : P.color x y = rho
  · have hfib := P.mem_sourceFiber_and_targetFiber hEq hxy
    simp [relationMatrixReal, hxy, hfib]
  · simp [relationMatrixReal, hxy]

/-- The common row valency of a stable relation.  Algebraically this is the
intersection number obtained by following the relation and then its
transpose back to the source diagonal fiber. -/
noncomputable def outValency
    (P : StablePairPartition X C) (rho : C) : Nat :=
  P.intersectionNumber rho (P.swappedColor rho) (P.sourceColor rho)

/-- The algebraic out-valency is the number of `rho`-successors of every
vertex in the source fiber. -/
theorem outValency_eq_card
    (P : StablePairPartition X C)
    (hSwap : SwapCompatible P)
    (rho : C) (x : X) (hx : P.color x x = P.sourceColor rho) :
    P.outValency rho =
      (Finset.univ.filter fun y => P.color x y = rho).card := by
  classical
  rw [outValency, P.intersectionNumber_eq_count _ _ _ hx]
  rw [intersectionCount]
  congr 1
  ext y
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · exact fun h => h.1
  · intro hxy
    refine ⟨hxy, ?_⟩
    calc
      P.color y x = P.swappedColor (P.color x y) :=
        (P.swappedColor_color hSwap x y).symm
      _ = P.swappedColor rho := congrArg P.swappedColor hxy

/-- Every realized stable relation has strictly positive out-valency on its
source fiber. -/
theorem outValency_pos
    (P : StablePairPartition X C)
    (hSwap : SwapCompatible P)
    (rho : C) : 0 < P.outValency rho := by
  classical
  let x := (P.representative rho).1
  let y := (P.representative rho).2
  have hx : P.color x x = P.sourceColor rho := rfl
  rw [P.outValency_eq_card hSwap rho x hx, Finset.card_pos]
  refine ⟨y, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
  exact P.color_representative rho

variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {adjX : X → X → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}
variable [Fintype C] [Fintype D]

/-- The basis-algebra bridge transports source diagonal fibers. -/
theorem BasisAlgebraBridge.map_sourceColor
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    e (P.sourceColor rho) = Q.sourceColor (e rho) := by
  have hdiagP := P.sourceColor_isDiagonal B.equalityCompatibleP rho
  have hdiagQ : Q.IsDiagonalColor (e (P.sourceColor rho)) := by
    unfold IsDiagonalColor at hdiagP ⊢
    exact (B.equalityRepresentative_iff (P.sourceColor rho)).mp hdiagP
  apply Q.eq_sourceColor_of_diagonal_of_intersectionNumber_pos
    B.equalityCompatibleQ hdiagQ
  have hp : 0 < P.intersectionNumber (P.sourceColor rho) rho rho := by
    rw [P.intersectionNumber_eq_count _ _ _
      (P.color_representative rho)]
    have hc := P.intersectionCount_source_diagonal B.equalityCompatibleP
      (P.representative rho).1 (P.representative rho).2
    simpa [sourceColor, P.color_representative] using
      congrArg (fun n : Nat => 0 < n) hc
  simpa only [B.intersectionNumber_eq] using hp

/-- The basis-algebra bridge transports target diagonal fibers. -/
theorem BasisAlgebraBridge.map_targetColor
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    e (P.targetColor rho) = Q.targetColor (e rho) := by
  have hdiagP := P.targetColor_isDiagonal B.equalityCompatibleP rho
  have hdiagQ : Q.IsDiagonalColor (e (P.targetColor rho)) := by
    unfold IsDiagonalColor at hdiagP ⊢
    exact (B.equalityRepresentative_iff (P.targetColor rho)).mp hdiagP
  apply Q.eq_targetColor_of_diagonal_of_intersectionNumber_pos
    B.equalityCompatibleQ hdiagQ
  have hp : 0 < P.intersectionNumber rho (P.targetColor rho) rho := by
    rw [P.intersectionNumber_eq_count _ _ _
      (P.color_representative rho)]
    have hc := P.intersectionCount_target_diagonal B.equalityCompatibleP
      (P.representative rho).1 (P.representative rho).2
    simpa [targetColor, P.color_representative] using
      congrArg (fun n : Nat => 0 < n) hc
  simpa only [B.intersectionNumber_eq] using hp

/-- The basis-algebra bridge transports relation out-valencies. -/
theorem BasisAlgebraBridge.map_outValency
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    Q.outValency (e rho) = P.outValency rho := by
  unfold outValency
  rw [← B.swappedColor_eq rho, ← B.map_sourceColor rho]
  exact B.intersectionNumber_eq rho (P.swappedColor rho)
    (P.sourceColor rho)

end StablePairPartition
end ILGProof.PairRefinement
