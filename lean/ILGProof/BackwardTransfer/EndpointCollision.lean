import ILGProof.BackwardTransfer.EndpointConfigurations
import ILGProof.BackwardTransfer.FiberNeighborValency
import ILGProof.BackwardTransfer.ProfileAutomorphism
import ILGProof.BackwardTransfer.ResidualContext
import ILGProof.BackwardTransfer.GraphTwins

/-!
# Elimination of the exceptional endpoint-signature collision

Equation (A.3) has one numerical collision: a pendant `(1,3)` edge and a
triangular `(2,2)` edge have the same line-local signature.  Stable
fiber equitability propagates the two equal-colored triangle legs to the
pendant side.  The resulting root is either `K₃` or a paw, both excluded in
the residual branch.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v uC vC

variable {X : Type u} {Y : Type v} {C : Type uC} {D : Type vC}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable [Fintype C] [Fintype D] [DecidableEq C] [DecidableEq D]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable (P : StablePairPartition G.edgeSet C)
variable (Q : StablePairPartition H.edgeSet D)

/-- The two other edges of a degree-two triangle have one diagonal color in
the left canonical line partition. -/
theorem linePartitionG_triangle_other_edges_same_vertexColor
    (K : SimpleGraph Y) [DecidableRel K.Adj]
    (E : ExceptionalTriangleEdge G) :
    (LinePartitionG G K).vertexColor E.leftThirdEdge =
      (LinePartitionG G K).vertexColor E.rightThirdEdge := by
  let swap := twinSwapIso G E.trueTwins
  have hmap : swap.mapEdgeSet E.leftThirdEdge = E.rightThirdEdge := by
    apply Subtype.ext
    rw [SimpleGraph.Iso.mapEdgeSet_apply, SimpleGraph.Hom.mapEdgeSet_coe]
    change Sym2.map swap s(E.left, E.third) = s(E.right, E.third)
    rw [Sym2.map_mk, twinSwapIso_apply_left,
      twinSwapIso_apply_of_ne G E.trueTwins
        E.leftThird.ne.symm E.rightThird.ne.symm]
  have hinvariant :=
    linePartitionG_vertexColor_automorphism G K swap E.leftThirdEdge
  rw [hmap] at hinvariant
  exact hinvariant.symm

/-- Right canonical-partition counterpart. -/
theorem linePartitionH_triangle_other_edges_same_vertexColor
    (K : SimpleGraph X) [DecidableRel K.Adj]
    (E : ExceptionalTriangleEdge H) :
    (LinePartitionH K H).vertexColor E.leftThirdEdge =
      (LinePartitionH K H).vertexColor E.rightThirdEdge := by
  let swap := twinSwapIso H E.trueTwins
  have hmap : swap.mapEdgeSet E.leftThirdEdge = E.rightThirdEdge := by
    apply Subtype.ext
    rw [SimpleGraph.Iso.mapEdgeSet_apply, SimpleGraph.Hom.mapEdgeSet_coe]
    change Sym2.map swap s(E.left, E.third) = s(E.right, E.third)
    rw [Sym2.map_mk, twinSwapIso_apply_left,
      twinSwapIso_apply_of_ne H E.trueTwins
        E.leftThird.ne.symm E.rightThird.ne.symm]
  have hinvariant :=
    linePartitionH_vertexColor_automorphism K H swap E.leftThirdEdge
  rw [hmap] at hinvariant
  exact hinvariant.symm

/-- Abstract structural core of the collision propagation.  It is stated
for an arbitrary equivalence of diagonal fiber colors so it can be used in
both directions of the canonical line bridge. -/
private theorem no_pendant_triangle_collision
    (hEqP : EqualityCompatible P)
    (hAdjP : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwapP : SwapCompatible P)
    (hEqQ : EqualityCompatible Q)
    (hAdjQ : AdjacencyCompatible Q H.lineGraph.Adj)
    (hSwapQ : SwapCompatible Q)
    (F : FiberColor P ≃ FiberColor Q)
    (hvalency : ∀ alpha beta,
      fiberAdjacentValency H Q hEqQ (F alpha) (F beta) =
        fiberAdjacentValency G P hEqP alpha beta)
    (hcollision : ∀ {c a : X} {u w : Y},
      (hca : G.Adj c a) → (huw : H.Adj u w) →
      Q.diagonalFiberColor hEqQ (⟨s(u, w), huw⟩ : H.edgeSet) =
          F (P.diagonalFiberColor hEqP
            (⟨s(c, a), hca⟩ : G.edgeSet)) →
      rootEdgeLocalParameters G c a = rootEdgeLocalParameters H u w ∨
        (rootEdgeLocalParameters G c a = (0, 2, 0) ∧
          rootEdgeLocalParameters H u w = (1, 1, 1)) ∨
        (rootEdgeLocalParameters G c a = (1, 1, 1) ∧
          rootEdgeLocalParameters H u w = (0, 2, 0)))
    (hconnectedG : G.Connected) (hconnectedH : H.Connected)
    (hnotPawG : ¬Nonempty (G ≃g pawGraph))
    (hnotK3H : ¬Nonempty (H ≃g k3Graph))
    (EP : ExceptionalPendantEdge G) (ET : ExceptionalTriangleEdge H)
    (hsource : Q.diagonalFiberColor hEqQ ET.edge =
      F (P.diagonalFiberColor hEqP EP.edge))
    (hbeta : Q.diagonalFiberColor hEqQ ET.leftThirdEdge =
      Q.diagonalFiberColor hEqQ ET.rightThirdEdge) : False := by
  obtain ⟨a, b, hab, hap, hbp, hca, hcb, hcenter⟩ :=
    EP.exists_otherCenters
  let alpha := P.diagonalFiberColor hEqP EP.edge
  let betaQ := Q.diagonalFiberColor hEqQ ET.leftThirdEdge
  let beta := F.symm betaQ
  have hsource' : Q.diagonalFiberColor hEqQ ET.edge = F alpha := hsource
  have hbetaMap : F beta = betaQ := F.apply_symm_apply betaQ
  have htriangleCount :
      ((H.lineGraph.neighborFinset ET.edge).filter fun edge =>
        Q.diagonalFiberColor hEqQ edge = betaQ).card = 2 := by
    rw [ET.lineNeighborFinset_edge_eq]
    rw [Finset.filter_eq_self.mpr]
    · simp [ET.leftThirdEdge_ne_rightThirdEdge]
    · intro edge hedge
      simp only [Finset.mem_insert, Finset.mem_singleton] at hedge
      rcases hedge with rfl | rfl
      · rfl
      · exact hbeta.symm
  have htriangleValency :
      fiberAdjacentValency H Q hEqQ (F alpha) betaQ = 2 := by
    rw [← lineNeighborFiber_card_eq_fiberAdjacentValency
      H Q hEqQ hAdjQ hSwapQ ET.edge (F alpha) betaQ hsource']
    exact htriangleCount
  have hpendantValency :
      fiberAdjacentValency G P hEqP alpha beta = 2 := by
    calc
      fiberAdjacentValency G P hEqP alpha beta =
          fiberAdjacentValency H Q hEqQ (F alpha) (F beta) :=
        (hvalency alpha beta).symm
      _ = fiberAdjacentValency H Q hEqQ (F alpha) betaQ := by
        rw [hbetaMap]
      _ = 2 := htriangleValency
  have hpendantCount :
      ((G.lineGraph.neighborFinset EP.edge).filter fun edge =>
        P.diagonalFiberColor hEqP edge = beta).card = 2 := by
    rw [lineNeighborFiber_card_eq_fiberAdjacentValency
      G P hEqP hAdjP hSwapP EP.edge alpha beta rfl]
    exact hpendantValency
  have hpendantNeighborCard :
      (G.lineGraph.neighborFinset EP.edge).card = 2 := by
    change
      (G.lineGraph.neighborFinset
        (⟨s(EP.pendant, EP.center), EP.adjacent⟩ : G.edgeSet)).card = 2
    rw [lineGraph_neighborFinset_card_mk_eq_excess_add G EP.adjacent]
    simp [endpointExcess, EP.pendantDegree, EP.centerDegree]
  have hallPendantNeighbors :
      (G.lineGraph.neighborFinset EP.edge).filter (fun edge =>
        P.diagonalFiberColor hEqP edge = beta) =
        G.lineGraph.neighborFinset EP.edge := by
    apply Finset.eq_of_subset_of_card_le (Finset.filter_subset _ _)
    rw [hpendantCount, hpendantNeighborCard]
  let edgeA := ExceptionalPendantEdge.centerEdge G EP a hca
  let edgeB := ExceptionalPendantEdge.centerEdge G EP b hcb
  have hedgeAMem : edgeA ∈ G.lineGraph.neighborFinset EP.edge := by
    rw [ExceptionalPendantEdge.lineNeighborFinset_edge_eq
      G EP hab hap hbp hca hcb]
    simp [edgeA]
  have hedgeBMem : edgeB ∈ G.lineGraph.neighborFinset EP.edge := by
    rw [ExceptionalPendantEdge.lineNeighborFinset_edge_eq
      G EP hab hap hbp hca hcb]
    simp [edgeB]
  have hedgeAColor : P.diagonalFiberColor hEqP edgeA = beta := by
    have hmem : edgeA ∈
        (G.lineGraph.neighborFinset EP.edge).filter (fun edge =>
          P.diagonalFiberColor hEqP edge = beta) := by
      rw [hallPendantNeighbors]
      exact hedgeAMem
    exact (Finset.mem_filter.mp hmem).2
  have hedgeBColor : P.diagonalFiberColor hEqP edgeB = beta := by
    have hmem : edgeB ∈
        (G.lineGraph.neighborFinset EP.edge).filter (fun edge =>
          P.diagonalFiberColor hEqP edge = beta) := by
      rw [hallPendantNeighbors]
      exact hedgeBMem
    exact (Finset.mem_filter.mp hmem).2
  by_cases hthirdDegree : H.degree ET.third = 2
  · exact hnotK3H
      (ExceptionalTriangleEdge.iso_k3_of_thirdDegree_two
        H ET hconnectedH hthirdDegree)
  have hthirdGreater : 2 < H.degree ET.third := by
    have := ET.two_le_thirdDegree
    omega
  have hmatchA :
      Q.diagonalFiberColor hEqQ ET.leftThirdEdge =
        F (P.diagonalFiberColor hEqP edgeA) := by
    rw [hedgeAColor, hbetaMap]
  have hcaseA := hcollision hca ET.leftThird hmatchA
  have hparametersA : rootEdgeLocalParameters G EP.center a =
      rootEdgeLocalParameters H ET.left ET.third := by
    rcases hcaseA with h | h | h
    · exact h
    · exact ((ExceptionalTriangleEdge.leftThird_parameters_ne_exceptional
        H ET hthirdGreater).2 h.2).elim
    · exact ((ExceptionalTriangleEdge.leftThird_parameters_ne_exceptional
        H ET hthirdGreater).1 h.2).elim
  obtain ⟨haDegree, hwDegree, hcommonA⟩ :=
    matchedTriangleExtension_degrees G H hca EP.centerDegree ET
      hthirdGreater hparametersA
  have hmatchB :
      Q.diagonalFiberColor hEqQ ET.rightThirdEdge =
        F (P.diagonalFiberColor hEqP edgeB) := by
    rw [← hbeta, hedgeBColor, hbetaMap]
  have hcaseB := hcollision hcb ET.rightThird hmatchB
  have hparametersB : rootEdgeLocalParameters G EP.center b =
      rootEdgeLocalParameters H ET.right ET.third := by
    rcases hcaseB with h | h | h
    · exact h
    · exact ((ExceptionalTriangleEdge.rightThird_parameters_ne_exceptional
        H ET hthirdGreater).2 h.2).elim
    · exact ((ExceptionalTriangleEdge.rightThird_parameters_ne_exceptional
        H ET hthirdGreater).1 h.2).elim
  obtain ⟨hbDegree, _, _⟩ :=
    matchedTriangleExtension_degrees_right G H hcb EP.centerDegree ET
      hthirdGreater hparametersB
  have hcommonNonempty :
      (G.neighborFinset EP.center ∩ G.neighborFinset a).Nonempty := by
    rw [← Finset.card_pos]
    simpa [rootCommonNeighborCount] using congrArg (fun n => 0 < n) hcommonA
  obtain ⟨z, hz⟩ := hcommonNonempty
  rw [Finset.mem_inter] at hz
  have hzCenter := hz.1
  rw [hcenter] at hzCenter
  simp only [Finset.mem_insert, Finset.mem_singleton] at hzCenter
  have habAdjacent : G.Adj a b := by
    rcases hzCenter with hzP | hzA | hzB
    · subst z
      have hpaAdj := (SimpleGraph.mem_neighborFinset G a EP.pendant).1 hz.2
      have hpMem := (SimpleGraph.mem_neighborFinset G EP.pendant a).2
        hpaAdj.symm
      rw [EP.neighborFinset_pendant] at hpMem
      simp only [Finset.mem_singleton] at hpMem
      exact (hca.ne hpMem.symm).elim
    · subst z
      exact (G.loopless.irrefl a
        ((SimpleGraph.mem_neighborFinset G a a).1 hz.2)).elim
    · subst z
      exact (SimpleGraph.mem_neighborFinset G a b).1 hz.2
  exact hnotPawG
    (ExceptionalPendantEdge.iso_paw_of_otherCenters G EP hconnectedG
      hab hap hbp hca hcb hcenter haDegree hbDegree habAdjacent)

section Canonical

variable (Ctxt : ResidualContext G H)

private theorem no_pendantG_triangleH
    (EP : ExceptionalPendantEdge G) (ET : ExceptionalTriangleEdge H)
    (hsource :
      (LinePartitionH G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ ET.edge =
        (lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
          ((LinePartitionG G H).diagonalFiberColor
            (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
              EP.edge)) : False := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  apply no_pendant_triangle_collision G H (LinePartitionG G H)
    (LinePartitionH G H)
    B.equalityCompatibleP B.adjacencyCompatibleP B.swapCompatibleP
    B.equalityCompatibleQ B.adjacencyCompatibleQ B.swapCompatibleQ
    B.fiberColorEquiv (EP := EP) (ET := ET)
  · intro alpha beta
    exact fiberAdjacentValency_transport G (LinePartitionG G H)
      H (LinePartitionH G H) B alpha beta
  · intro c a u w hca huw hmatch
    apply rootEdgeLocalParameters_collision_transport G H Ctxt.lineEquivalent
      hca huw
    have hvalue := congrArg Subtype.val hmatch
    simpa only [diagonalFiberColor_val, B.fiberColorEquiv_val] using
      hvalue.symm
  · exact Ctxt.connectedG
  · exact Ctxt.connectedH
  · intro hpaw
    exact Ctxt.notDirectG (Or.inr (Or.inr (Or.inl hpaw)))
  · exact Ctxt.whitneyH.2.1
  · exact hsource
  · apply Subtype.ext
    exact linePartitionH_triangle_other_edges_same_vertexColor H G ET

private theorem no_pendantH_triangleG
    (EP : ExceptionalPendantEdge H) (ET : ExceptionalTriangleEdge G)
    (hsource :
      (LinePartitionG G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP ET.edge =
        (lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv.symm
          ((LinePartitionH G H).diagonalFiberColor
            (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
              EP.edge)) : False := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  apply no_pendant_triangle_collision H G (LinePartitionH G H)
    (LinePartitionG G H)
    B.equalityCompatibleQ B.adjacencyCompatibleQ B.swapCompatibleQ
    B.equalityCompatibleP B.adjacencyCompatibleP B.swapCompatibleP
    B.fiberColorEquiv.symm (EP := EP) (ET := ET)
  · intro alpha beta
    have h := fiberAdjacentValency_transport G (LinePartitionG G H)
      H (LinePartitionH G H) B
        (B.fiberColorEquiv.symm alpha)
        (B.fiberColorEquiv.symm beta)
    simpa using h.symm
  · intro c a u w hca huw hmatch
    have hmatchForward :
        B.fiberColorEquiv
            ((LinePartitionG G H).diagonalFiberColor
              B.equalityCompatibleP (⟨s(u, w), huw⟩ : G.edgeSet)) =
          (LinePartitionH G H).diagonalFiberColor
            B.equalityCompatibleQ (⟨s(c, a), hca⟩ : H.edgeSet) := by
      calc
        B.fiberColorEquiv
            ((LinePartitionG G H).diagonalFiberColor
              B.equalityCompatibleP (⟨s(u, w), huw⟩ : G.edgeSet)) =
            B.fiberColorEquiv
              (B.fiberColorEquiv.symm
                ((LinePartitionH G H).diagonalFiberColor
                  B.equalityCompatibleQ
                    (⟨s(c, a), hca⟩ : H.edgeSet))) :=
          congrArg B.fiberColorEquiv hmatch
        _ = (LinePartitionH G H).diagonalFiberColor
              B.equalityCompatibleQ (⟨s(c, a), hca⟩ : H.edgeSet) :=
          B.fiberColorEquiv.apply_symm_apply _
    have hcases := rootEdgeLocalParameters_collision_transport
      G H Ctxt.lineEquivalent huw hca (by
        have hvalue := congrArg Subtype.val hmatchForward
        simpa only [diagonalFiberColor_val, B.fiberColorEquiv_val] using hvalue)
    rcases hcases with h | h | h
    · exact Or.inl h.symm
    · exact Or.inr (Or.inr ⟨h.2, h.1⟩)
    · exact Or.inr (Or.inl ⟨h.2, h.1⟩)
  · exact Ctxt.connectedH
  · exact Ctxt.connectedG
  · intro hpaw
    exact Ctxt.notDirectH (Or.inr (Or.inr (Or.inl hpaw)))
  · exact Ctxt.whitneyG.2.1
  · exact hsource
  · apply Subtype.ext
    exact linePartitionG_triangle_other_edges_same_vertexColor G H ET

/-- **Exact endpoint-parameter transport.**  In the residual branch the
exceptional A.3 alternative cannot occur, so corresponding line fibers have
identical sorted endpoint excess degrees and identical common-neighbor
counts. -/
theorem ResidualContext.rootEdgeLocalParameters_transport
    {u v : X} {x y : Y} (huv : G.Adj u v) (hxy : H.Adj x y)
    (hfiber : lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor
          (⟨s(u, v), huv⟩ : G.edgeSet)) =
      (LinePartitionH G H).vertexColor
        (⟨s(x, y), hxy⟩ : H.edgeSet)) :
    rootEdgeLocalParameters G u v = rootEdgeLocalParameters H x y := by
  have hcases := rootEdgeLocalParameters_collision_transport
    G H Ctxt.lineEquivalent huv hxy hfiber
  rcases hcases with h | h | h
  · exact h
  · obtain ⟨EP, hEPvalue⟩ :=
      exists_exceptionalPendantEdge_of_parameters G huv h.1
    obtain ⟨ET, hETleft, hETright⟩ :=
      exists_exceptionalTriangleEdge_of_parameters H hxy h.2
    have hEPedge : EP.edge = (⟨s(u, v), huv⟩ : G.edgeSet) := by
      apply Subtype.ext
      exact hEPvalue
    have hETedge : ET.edge = (⟨s(x, y), hxy⟩ : H.edgeSet) := by
      apply Subtype.ext
      change s(ET.left, ET.right) = s(x, y)
      rw [hETleft, hETright]
    exfalso
    apply no_pendantG_triangleH G H Ctxt EP ET
    let B := lineBasisBridge G H Ctxt.lineEquivalent
    apply Subtype.ext
    simp only [diagonalFiberColor_val, B.fiberColorEquiv_val]
    rw [hEPedge, hETedge]
    exact hfiber.symm
  · obtain ⟨ET, hETleft, hETright⟩ :=
      exists_exceptionalTriangleEdge_of_parameters G huv h.1
    obtain ⟨EP, hEPvalue⟩ :=
      exists_exceptionalPendantEdge_of_parameters H hxy h.2
    have hETedge : ET.edge = (⟨s(u, v), huv⟩ : G.edgeSet) := by
      apply Subtype.ext
      change s(ET.left, ET.right) = s(u, v)
      rw [hETleft, hETright]
    have hEPedge : EP.edge = (⟨s(x, y), hxy⟩ : H.edgeSet) := by
      apply Subtype.ext
      exact hEPvalue
    exfalso
    apply no_pendantH_triangleG G H Ctxt EP ET
    let B := lineBasisBridge G H Ctxt.lineEquivalent
    apply B.fiberColorEquiv.injective
    rw [B.fiberColorEquiv.apply_symm_apply]
    apply Subtype.ext
    simp only [diagonalFiberColor_val, B.fiberColorEquiv_val]
    rw [hETedge, hEPedge]
    exact hfiber

/-- Every left diagonal line fiber has a representative in its transported
right fiber. -/
theorem ResidualContext.exists_right_edge_in_transported_fiber
    (edge : G.edgeSet) :
    ∃ x y : Y, ∃ hxy : H.Adj x y,
      lineColorEquiv G H Ctxt.lineEquivalent
          ((LinePartitionG G H).vertexColor edge) =
        (LinePartitionH G H).vertexColor
          (⟨s(x, y), hxy⟩ : H.edgeSet) := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let alphaG : FiberColor PG :=
    PG.diagonalFiberColor B.equalityCompatibleP edge
  let alphaH : FiberColor QH := B.fiberColorEquiv alphaG
  let other : H.edgeSet := (QH.representative alphaH.1).1
  have hotherColor : QH.vertexColor other = alphaH.1 := by
    change QH.color (QH.representative alphaH.1).1
      (QH.representative alphaH.1).1 = alphaH.1
    calc
      QH.color (QH.representative alphaH.1).1
          (QH.representative alphaH.1).1 =
          QH.color (QH.representative alphaH.1).1
            (QH.representative alphaH.1).2 :=
        congrArg (QH.color (QH.representative alphaH.1).1) alphaH.2
      _ = alphaH.1 := QH.color_representative alphaH.1
  have htransport : lineColorEquiv G H Ctxt.lineEquivalent
      (PG.vertexColor edge) = QH.vertexColor other := by
    calc
      lineColorEquiv G H Ctxt.lineEquivalent (PG.vertexColor edge) =
          alphaH.1 := rfl
      _ = QH.vertexColor other := hotherColor.symm
  obtain ⟨x, y, hvalue⟩ : ∃ x y : Y, other.1 = s(x, y) := by
    rw [← Sym2.exists]
    exact ⟨other.1, rfl⟩
  have hxy : H.Adj x y := by
    rw [← H.mem_edgeSet, ← hvalue]
    exact other.2
  have hedge : other = (⟨s(x, y), hxy⟩ : H.edgeSet) := by
    apply Subtype.ext
    exact hvalue
  exact ⟨x, y, hxy, by simpa only [hedge] using htransport⟩

/-- Every right diagonal line fiber has a representative in its transported
left preimage fiber. -/
theorem ResidualContext.exists_left_edge_in_preimage_fiber
    (other : H.edgeSet) :
    ∃ u v : X, ∃ huv : G.Adj u v,
      lineColorEquiv G H Ctxt.lineEquivalent
          ((LinePartitionG G H).vertexColor
            (⟨s(u, v), huv⟩ : G.edgeSet)) =
        (LinePartitionH G H).vertexColor other := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let alphaH : FiberColor QH :=
    QH.diagonalFiberColor B.equalityCompatibleQ other
  let alphaG : FiberColor PG := B.fiberColorEquiv.symm alphaH
  let edge : G.edgeSet := (PG.representative alphaG.1).1
  have hedgeColor : PG.vertexColor edge = alphaG.1 := by
    change PG.color (PG.representative alphaG.1).1
      (PG.representative alphaG.1).1 = alphaG.1
    calc
      PG.color (PG.representative alphaG.1).1
          (PG.representative alphaG.1).1 =
          PG.color (PG.representative alphaG.1).1
            (PG.representative alphaG.1).2 :=
        congrArg (PG.color (PG.representative alphaG.1).1) alphaG.2
      _ = alphaG.1 := PG.color_representative alphaG.1
  have htransport : lineColorEquiv G H Ctxt.lineEquivalent
      (PG.vertexColor edge) = QH.vertexColor other := by
    have hmap : B.fiberColorEquiv alphaG = alphaH :=
      B.fiberColorEquiv.apply_symm_apply alphaH
    have hmapValue := congrArg Subtype.val hmap
    change lineColorEquiv G H Ctxt.lineEquivalent alphaG.1 =
      alphaH.1 at hmapValue
    calc
      lineColorEquiv G H Ctxt.lineEquivalent (PG.vertexColor edge) =
          lineColorEquiv G H Ctxt.lineEquivalent alphaG.1 :=
        congrArg (lineColorEquiv G H Ctxt.lineEquivalent) hedgeColor
      _ = alphaH.1 := hmapValue
      _ = QH.vertexColor other := rfl
  obtain ⟨u, v, hvalue⟩ : ∃ u v : X, edge.1 = s(u, v) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  have huv : G.Adj u v := by
    rw [← G.mem_edgeSet, ← hvalue]
    exact edge.2
  have hedge : edge = (⟨s(u, v), huv⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact hvalue
  exact ⟨u, v, huv, by simpa only [hedge] using htransport⟩

/-- Exact endpoint parameters are constant within a left diagonal fiber. -/
theorem ResidualContext.rootEdgeLocalParameters_eq_of_same_fiber_G
    (Ctxt : ResidualContext G H)
    {u v a b : X} (huv : G.Adj u v) (hab : G.Adj a b)
    (hcolor : (LinePartitionG G H).vertexColor
        (⟨s(u, v), huv⟩ : G.edgeSet) =
      (LinePartitionG G H).vertexColor
        (⟨s(a, b), hab⟩ : G.edgeSet)) :
    rootEdgeLocalParameters G u v = rootEdgeLocalParameters G a b := by
  obtain ⟨x, y, hxy, hfiberUV⟩ :=
    ResidualContext.exists_right_edge_in_transported_fiber G H Ctxt
      (⟨s(u, v), huv⟩ : G.edgeSet)
  have hfiberAB : lineColorEquiv G H Ctxt.lineEquivalent
      ((LinePartitionG G H).vertexColor
        (⟨s(a, b), hab⟩ : G.edgeSet)) =
    (LinePartitionH G H).vertexColor
      (⟨s(x, y), hxy⟩ : H.edgeSet) := by
    rw [← hcolor]
    exact hfiberUV
  exact (ResidualContext.rootEdgeLocalParameters_transport G H Ctxt
    huv hxy hfiberUV).trans
    (ResidualContext.rootEdgeLocalParameters_transport G H Ctxt
      hab hxy hfiberAB).symm

/-- Exact endpoint parameters are constant within a right diagonal fiber. -/
theorem ResidualContext.rootEdgeLocalParameters_eq_of_same_fiber_H
    (Ctxt : ResidualContext G H)
    {x y a b : Y} (hxy : H.Adj x y) (hab : H.Adj a b)
    (hcolor : (LinePartitionH G H).vertexColor
        (⟨s(x, y), hxy⟩ : H.edgeSet) =
      (LinePartitionH G H).vertexColor
        (⟨s(a, b), hab⟩ : H.edgeSet)) :
    rootEdgeLocalParameters H x y = rootEdgeLocalParameters H a b := by
  obtain ⟨u, v, huv, hfiberXY⟩ :=
    ResidualContext.exists_left_edge_in_preimage_fiber G H Ctxt
      (⟨s(x, y), hxy⟩ : H.edgeSet)
  have hfiberAB : lineColorEquiv G H Ctxt.lineEquivalent
      ((LinePartitionG G H).vertexColor
        (⟨s(u, v), huv⟩ : G.edgeSet)) =
    (LinePartitionH G H).vertexColor
      (⟨s(a, b), hab⟩ : H.edgeSet) := by
    rw [← hcolor]
    exact hfiberXY
  exact (ResidualContext.rootEdgeLocalParameters_transport G H Ctxt
    huv hxy hfiberXY).symm.trans
    (ResidualContext.rootEdgeLocalParameters_transport G H Ctxt
      huv hab hfiberAB)

end Canonical

end ILGProof.BackwardTransfer
