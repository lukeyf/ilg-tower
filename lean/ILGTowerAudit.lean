import ILGTower

/-!
# Trust audit for iterated line refinement

The guards check the expected foundational footprint of the reused one-step
proof, local constructions, unconditional endpoint criterion, and the complete
high-degree identification theorem. The final all-graph theorem retains only
the cited eventual-growth and connected Whitney hypotheses. Axioms and theorem
arguments are distinct: these guards do not claim the latter are formalized.
-/

/-! ## Reused checked theorem -/

/-- info: 'ILGProof.BackwardTransfer.backwardTransfer_stableSeparateCoordinateThreeWL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.BackwardTransfer.backwardTransfer_stableSeparateCoordinateThreeWL

/-! ## Tower infrastructure -/

/-- info: 'ILGTower.FiniteSimpleGraph.iteratedLineGraph_add' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.FiniteSimpleGraph.iteratedLineGraph_add

/-- info: 'ILGTower.FiniteSimpleGraph.Isomorphic.iteratedLineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.FiniteSimpleGraph.Isomorphic.iteratedLineGraph

/-! ## Elementary line geometry -/

/-- info: 'ILGTower.LineGeometry.lineGraph_degree_mk' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineGeometry.lineGraph_degree_mk

/-- info: 'ILGTower.LineGeometry.two_mul_minDegree_sub_two_le_lineGraph_minDegree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineGeometry.two_mul_minDegree_sub_two_le_lineGraph_minDegree

/-- info: 'ILGTower.LineGeometry.lineGraph_connected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineGeometry.lineGraph_connected

/-- info: 'ILGTower.LineGeometry.k3_lineGraph_isomorphic_claw_lineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineGeometry.k3_lineGraph_isomorphic_claw_lineGraph

/-- info: 'ILGTower.LineGeometry.k3_lineGraph_isomorphic_k3' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineGeometry.k3_lineGraph_isomorphic_k3

/-- info: 'ILGTower.LineGeometry.claw_lineGraph_isomorphic_k3' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineGeometry.claw_lineGraph_isomorphic_k3

/-- info: 'ILGTower.allDepthThreeWLEquivalent_iff_all_cumulative' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.allDepthThreeWLEquivalent_iff_all_cumulative

/-- info: 'ILGTower.threeWLEquivalent_of_lineGraph_of_whitneyGeneral' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.threeWLEquivalent_of_lineGraph_of_whitneyGeneral

/-- info: 'ILGTower.threeWLEquivalent_of_level_of_all_whitneyGeneral' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.threeWLEquivalent_of_level_of_all_whitneyGeneral

/-! ## Finite disconnected synchronization -/

/-- info: 'ILGTower.NestedMatching.exists_perfectMatching_all_levels' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.NestedMatching.exists_perfectMatching_all_levels

/-! ## Full-width tuple completeness -/

/-- info: 'ILGTower.WL.nonempty_graphIso_of_fullWidth_roundZero_signature_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.WL.nonempty_graphIso_of_fullWidth_roundZero_signature_eq

/-- info: 'ILGTower.WL.nonempty_graphIso_of_fullWidth_signature_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.WL.nonempty_graphIso_of_fullWidth_signature_eq

/-- info: 'ILGTower.WL.nonempty_graphIso_of_order_exact_equivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.WL.nonempty_graphIso_of_order_exact_equivalent

/-! ## Kneser-pair geometry -/

/-- info: 'ILGTower.KneserPairs.connected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.KneserPairs.connected

/-- info: 'ILGTower.KneserPairs.edist_le_two' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.KneserPairs.edist_le_two

/-! ## Endpoint-stencil recurrence -/

/-- info: 'ILGTower.EndpointStencil.coeff_alternatingStencil' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EndpointStencil.coeff_alternatingStencil

/-- info: 'ILGTower.EndpointStencil.state_closed_form' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EndpointStencil.state_closed_form

/-- info: 'ILGTower.EndpointStencil.odd_endpoint_closed_form' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EndpointStencil.odd_endpoint_closed_form

/-! ## Path-stencil graph semantics -/

/-- info: 'ILGTower.PathStencilEvaluator.real_windowRow_endpointStep_oneTwoOne' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.PathStencilEvaluator.real_windowRow_endpointStep_oneTwoOne

/-- info: 'ILGTower.PathStencilEvaluator.real_windowRow_alternatingStep' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.PathStencilEvaluator.real_windowRow_alternatingStep

/-- info: 'ILGTower.PathStencilEvaluator.real_windowRow_alternatingStencil_reverse_even_full' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.PathStencilEvaluator.real_windowRow_alternatingStencil_reverse_even_full

/-! ## Block quotient normalization -/

/-- info: 'ILGTower.Algebra.BlockQuotient.inflate_mul_normalized' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.BlockQuotient.inflate_mul_normalized

/-- info: 'ILGTower.Algebra.BlockQuotient.inflate_injective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.BlockQuotient.inflate_injective

/-! ## Concrete second-line centre-block inflation -/

/-- info: 'ILGTower.Algebra.CenterBlockInflation.centerFiberSize_eq_choose' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.CenterBlockInflation.centerFiberSize_eq_choose

/-- info: 'ILGTower.Algebra.CenterBlockInflation.centerBlockSpreadSupportMatrix_eq_centerInflate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.CenterBlockInflation.centerBlockSpreadSupportMatrix_eq_centerInflate

/-- info: 'ILGTower.Algebra.CenterBlockInflation.centerInflate_mul_normalized' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.CenterBlockInflation.centerInflate_mul_normalized

/-- info: 'ILGTower.Algebra.CenterBlockInflation.centerInflate_injective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.CenterBlockInflation.centerInflate_injective

/-! ## Nested even-level centre blocks -/

/-- info: 'ILGTower.NestedCenterBlocks.evenLevel_eq_iteratedLineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.NestedCenterBlocks.evenLevel_eq_iteratedLineGraph

/-- info: 'ILGTower.NestedCenterBlocks.rootCenter_surjective_of_minDegree_two' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.NestedCenterBlocks.rootCenter_surjective_of_minDegree_two

/-- info: 'ILGTower.NestedCenterBlocks.sameRootParabolic_eq_rootInflate_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.NestedCenterBlocks.sameRootParabolic_eq_rootInflate_one

/-- info: 'ILGTower.NestedCenterBlocks.rootInflate_mul_normalized' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.NestedCenterBlocks.rootInflate_mul_normalized

/-- info: 'ILGTower.NestedCenterBlocks.rootInflate_injective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.NestedCenterBlocks.rootInflate_injective

/-! ## Forward incidence and endpoint-path counts -/

/-- info: 'ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_apply_eq_endpointPairSum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_apply_eq_endpointPairSum

/-- info: 'ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_predicateMatrix_eq_four_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_predicateMatrix_eq_four_iff

/-- info: 'ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_mul_forwardIncidenceLift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_mul_forwardIncidenceLift

/-- info: 'ILGTower.Algebra.ForwardIncidence.IncidenceRelabeling.forwardIncidenceLift_reindexRootMatrix_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.ForwardIncidence.IncidenceRelabeling.forwardIncidenceLift_reindexRootMatrix_apply

/-- info: 'ILGTower.Algebra.ForwardIncidence.BasisAlgebraBridge.map_forwardIncidenceLift_of_relabeling' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.ForwardIncidence.BasisAlgebraBridge.map_forwardIncidenceLift_of_relabeling

/-! ## Iterated ancestry and forward incidence -/

/-- info: 'ILGTower.Algebra.IteratedForwardIncidence.sum_ancestryMatrix_column' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.IteratedForwardIncidence.sum_ancestryMatrix_column

/-- info: 'ILGTower.Algebra.IteratedForwardIncidence.ancestryMatrix_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.IteratedForwardIncidence.ancestryMatrix_nonneg

/-- info: 'ILGTower.Algebra.IteratedForwardIncidence.iteratedForwardLift_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.IteratedForwardIncidence.iteratedForwardLift_apply

/-- info: 'ILGTower.Algebra.IteratedForwardIncidence.iteratedForwardLift_succ' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.IteratedForwardIncidence.iteratedForwardLift_succ

/-! ## Coherent realization and recovered forward incidence -/

open ILGTower.Algebra.CoherentTermRealization

/-- info: 'ILGTower.Algebra.CoherentTermRealization.exists_matrixEval_eq_of_mem_graphStableCoherentAlgebra' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CoherentTermRealization.exists_matrixEval_eq_of_mem_graphStableCoherentAlgebra

/-- info: 'ILGTower.Algebra.CoherentTermRealization.exists_matrixEval_eq_of_mem_realizedGraphStableRoundCoherentAlgebra' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  exists_matrixEval_eq_of_mem_realizedGraphStableRoundCoherentAlgebra

/-- info: 'ILGTower.Algebra.RecoveredCoherentTermElement.exists_recoveredCoherentTermElement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredCoherentTermElement.exists_recoveredCoherentTermElement

/-- info: 'ILGTower.Algebra.RecoveredForwardIncidenceTerm.exists_recoveredCompressionTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredForwardIncidenceTerm.exists_recoveredCompressionTerm

/-- info: 'ILGTower.Algebra.RecoveredForwardIncidenceTerm.exists_recoveredForwardIncidenceTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredForwardIncidenceTerm.exists_recoveredForwardIncidenceTerm

/-- info: 'ILGTower.Algebra.RecoveredExactDistanceTerm.exists_exactDistanceForwardIncidenceTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredExactDistanceTerm.exists_exactDistanceForwardIncidenceTerm

/-- info: 'ILGTower.Algebra.RecoveredExactDistanceTerm.rootDistanceMatrix_eq_predicateMatrix_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredExactDistanceTerm.rootDistanceMatrix_eq_predicateMatrix_exact

/-- info: 'ILGTower.Algebra.RecoveredExactDistanceTerm.exists_oddExactDistanceForwardIncidenceTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredExactDistanceTerm.exists_oddExactDistanceForwardIncidenceTerm

/-! ## Odd-depth ancestry factorization -/

/-- info: 'ILGTower.Algebra.OddForwardAncestry.oddAncestryMatrix_eq_firstIncidence_mul_evenAncestry' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.OddForwardAncestry.oddAncestryMatrix_eq_firstIncidence_mul_evenAncestry

/-- info: 'ILGTower.Algebra.OddForwardAncestry.oddIteratedForwardLift_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.OddForwardAncestry.oddIteratedForwardLift_apply

/-- info: 'ILGTower.Algebra.OddForwardAncestry.evenAncestryLiftTerm_realizes_oddIteratedForwardLift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.OddForwardAncestry.evenAncestryLiftTerm_realizes_oddIteratedForwardLift

/-! ## Supplied-term odd saturation selector -/

/-- info: 'ILGTower.OddShortestPathSelector.hasOddGeodesicDiameterPair_iff_isOddSaturated' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddShortestPathSelector.hasOddGeodesicDiameterPair_iff_isOddSaturated

/-- info: 'ILGTower.OddShortestPathSelector.oddSaturationScoreTerm_diag_pos_iff_isOddSaturated' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddShortestPathSelector.oddSaturationScoreTerm_diag_pos_iff_isOddSaturated

/-- info: 'ILGTower.OddShortestPathSelector.oddSaturationSelectorTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddShortestPathSelector.oddSaturationSelectorTerm_matrix

/-- info: 'ILGTower.OddShortestPathSelector.oddSaturationSelectorTerm_zero_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddShortestPathSelector.oddSaturationSelectorTerm_zero_matrix

/-! ## Odd parent-window alignment and stencil cancellation -/

/-- info: 'ILGTower.OddPathStencil.real_windowRow_oddPathStencil_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.OddPathStencil.real_windowRow_oddPathStencil_apply

/-- info: 'ILGTower.OddPathStencil.real_windowRow_oddPathStencil' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.OddPathStencil.real_windowRow_oddPathStencil

/-- info: 'ILGTower.OddHistoryWindows.oddRootSupport_eq_parentSupport_union' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddHistoryWindows.oddRootSupport_eq_parentSupport_union

/-- info: 'ILGTower.OddHistoryWindows.exists_shortestPath_parent_window_alignment_of_isOddSaturated' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddHistoryWindows.exists_shortestPath_parent_window_alignment_of_isOddSaturated

/-- info: 'ILGTower.OddHistoryWindows.exists_shortestPath_parent_window_alignment_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddHistoryWindows.exists_shortestPath_parent_window_alignment_zero

/-! ## Odd endpoint Gram, completion, and recovered sharing -/

open ILGTower.Algebra.RecoveredOddEndpointGramTerm

/-- info: 'ILGTower.Algebra.OddCurrentLineTransport.oddLevel_eq_evenLevel_lineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.OddCurrentLineTransport.oddLevel_eq_evenLevel_lineGraph

/-- info: 'ILGTower.Algebra.OddCurrentLineTransport.currentOddRow_gram' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.OddCurrentLineTransport.currentOddRow_gram

/-- info: 'ILGTower.Algebra.OddCurrentLineTransport.exists_recoveredCurrentOddTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.OddCurrentLineTransport.exists_recoveredCurrentOddTerm

/-- info: 'ILGTower.OddEndpointGram.oddEndpointRowMatrix_apply_of_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.OddEndpointGram.oddEndpointRowMatrix_apply_of_geodesic

/-- info: 'ILGTower.OddEndpointGram.oddEndpointGramMatrix_eq_two_iff_unordered_endpoints' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointGram.oddEndpointGramMatrix_eq_two_iff_unordered_endpoints

/-- info: 'ILGTower.OddEndpointParabolic.oddEndpointParabolicTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointParabolic.oddEndpointParabolicTerm_matrix

/-- info: 'ILGTower.OddEndpointParabolic.completedOddSameEndpoints_equivalence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointParabolic.completedOddSameEndpoints_equivalence

/-- info: 'ILGTower.OddEndpointIncidence.oddEndpointIncidenceMatrix_row_const' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointIncidence.oddEndpointIncidenceMatrix_row_const

/-- info: 'ILGTower.OddEndpointQuotient.inflate_oddEndpointRootIncidence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointQuotient.inflate_oddEndpointRootIncidence

/-- info: 'ILGTower.OddEndpointQuotient.oddEndpointRootIncidence_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointQuotient.oddEndpointRootIncidence_unique

/-- info: 'ILGTower.OddEndpointQuotient.oddEndpointRootIncidence_apply_of_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointQuotient.oddEndpointRootIncidence_apply_of_geodesic

/-- info: 'ILGTower.OddEndpointQuotient.sum_oddEndpointRootIncidence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointQuotient.sum_oddEndpointRootIncidence

/-- info: 'ILGTower.OddEndpointQuotient.oddEndpointParabolicTerm_matrix_eq_classParabolic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointQuotient.oddEndpointParabolicTerm_matrix_eq_classParabolic

/-- info: 'ILGTower.Algebra.RecoveredOddEndpointGramTerm.oddParentIncidenceMatrix_eq_currentParentIncidenceMatrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms oddParentIncidenceMatrix_eq_currentParentIncidenceMatrix

/-- info: 'ILGTower.Algebra.RecoveredOddEndpointGramTerm.exists_recoveredOddEndpointGramTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredOddEndpointGramTerm.exists_recoveredOddEndpointGramTerm

/-- info: 'ILGTower.Algebra.RecoveredOddEndpointParabolicTerm.exists_recoveredOddEndpointParabolicTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredOddEndpointParabolicTerm.exists_recoveredOddEndpointParabolicTerm

/-- info: 'ILGTower.Algebra.RecoveredOddEndpointCompiler.exists_recoveredAlternatingGramElement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredOddEndpointCompiler.exists_recoveredAlternatingGramElement

/-- info: 'ILGTower.Algebra.RecoveredOddEndpointCompiler.exists_recoveredOddEndpointParabolicTerm_of_prefixes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RecoveredOddEndpointCompiler.exists_recoveredOddEndpointParabolicTerm_of_prefixes

/-! ## Current-even residual-context discharge -/

open ILGTower.Algebra.CurrentResidualContextFromPrefix
open ILGTower.Algebra.RecoveredOddEndpointCompilerFromThreeWL

/-- info: 'ILGTower.EvenLevelResidualConditions.whitneyGeneral_of_connected_minDegree_four' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenLevelResidualConditions.whitneyGeneral_of_connected_minDegree_four

/-- info: 'ILGTower.EvenLevelResidualConditions.not_isDirectlyResolvedRoot_of_minDegree_four' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenLevelResidualConditions.not_isDirectlyResolvedRoot_of_minDegree_four

/-- info: 'ILGTower.EvenLevelResidualConditions.evenGraph_propagation_of_linePrefix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenLevelResidualConditions.evenGraph_propagation_of_linePrefix

/-- info: 'ILGTower.EvenLevelResidualConditions.evenGraph_residualConditions_of_rootContext_linePrefixes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenLevelResidualConditions.evenGraph_residualConditions_of_rootContext_linePrefixes

/-- info: 'ILGTower.Algebra.CurrentResidualContext.currentLinePairEquivalent_of_levelThreeWL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CurrentResidualContext.currentLinePairEquivalent_of_levelThreeWL

/-- info: 'ILGTower.Algebra.CurrentResidualContext.residualContext_evenGraph_of_levelThreeWL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CurrentResidualContext.residualContext_evenGraph_of_levelThreeWL

/-- info: 'ILGTower.Algebra.CurrentResidualContext.residualContext_evenGraph_of_allDepth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CurrentResidualContext.residualContext_evenGraph_of_allDepth

/-- info: 'ILGTower.Algebra.CurrentResidualContextFromPrefix.residualContext_evenGraph_of_rootContext_linePrefixes_of_levelThreeWL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms residualContext_evenGraph_of_rootContext_linePrefixes_of_levelThreeWL

/-- info: 'ILGTower.Algebra.CurrentResidualContextFromPrefix.residualContext_evenGraph_of_rootContext_linePrefixes_of_allDepth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms residualContext_evenGraph_of_rootContext_linePrefixes_of_allDepth

/-- info: 'ILGTower.Algebra.RecoveredOddEndpointCompilerFromThreeWL.exists_recoveredOddEndpointParabolicTerm_of_levelThreeWL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_recoveredOddEndpointParabolicTerm_of_levelThreeWL

/-- info: 'ILGTower.Algebra.RecoveredOddEndpointCompilerFromThreeWL.exists_recoveredOddEndpointParabolicTerm_of_allDepth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_recoveredOddEndpointParabolicTerm_of_allDepth

/-! ## Square exact-distance and even-ancestry compilers -/

/-- info: 'ILGTower.Algebra.DistanceTerm.exactTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.DistanceTerm.exactTerm_matrix

/-- info: 'ILGTower.Algebra.DistanceTerm.BasisAlgebraBridge.map_exactTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.DistanceTerm.BasisAlgebraBridge.map_exactTerm

/-- info: 'ILGTower.Algebra.EvenForwardAncestryTerm.twoStepAncestryLiftMatrix_eq_sandwich' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.EvenForwardAncestryTerm.twoStepAncestryLiftMatrix_eq_sandwich

/-- info: 'ILGTower.Algebra.EvenForwardAncestryTerm.evenAncestryLiftTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.EvenForwardAncestryTerm.evenAncestryLiftTerm_matrix

/-- info: 'ILGTower.Algebra.EvenForwardAncestryTerm.BasisAlgebraBridge.map_evenAncestryLiftTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.EvenForwardAncestryTerm.BasisAlgebraBridge.map_evenAncestryLiftTerm

/-! ## Compact line histories and shortest-path saturation -/

/-- info: 'ILGTower.LineHistorySupport.card_rootSupport_le_succ' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineHistorySupport.card_rootSupport_le_succ

/-- info: 'ILGTower.LineHistorySupport.rootSupport_induce_connected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineHistorySupport.rootSupport_induce_connected

/-- info: 'ILGTower.LineHistorySupport.exists_shortestPath_support_eq_rootSupport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.LineHistorySupport.exists_shortestPath_support_eq_rootSupport

/-- info: 'ILGTower.LineHistorySupport.exists_support_pair_dist_eq_depth_iff_exists_shortestPath' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.LineHistorySupport.exists_support_pair_dist_eq_depth_iff_exists_shortestPath

/-! ## Path-to-history coverage -/

/-- info: 'ILGTower.GeodesicHistoryCoverage.exists_levelHistory_rootSupport_eq_walkSupport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.GeodesicHistoryCoverage.exists_levelHistory_rootSupport_eq_walkSupport

/-- info: 'ILGTower.GeodesicHistoryCoverage.exists_evenHistory_evenRootSupport_eq_walkSupport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.GeodesicHistoryCoverage.exists_evenHistory_evenRootSupport_eq_walkSupport

/-! ## Ancestry-sandwich shortest-path cover -/

/-- info: 'ILGTower.ShortestPathCover.relationScore_pos_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.ShortestPathCover.relationScore_pos_iff

/-- info: 'ILGTower.ShortestPathCover.selected_iff_exists_shortestPath' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.ShortestPathCover.selected_iff_exists_shortestPath

/-- info: 'ILGTower.ShortestPathCover.selectorMatrix_apply_eq_one_iff_shortestPath' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.ShortestPathCover.selectorMatrix_apply_eq_one_iff_shortestPath

/-! ## Even-carrier history windows -/

/-- info: 'ILGTower.EvenHistoryWindows.exists_shortestPath_support_eq_evenRootSupport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenHistoryWindows.exists_shortestPath_support_eq_evenRootSupport

/-- info: 'ILGTower.EvenHistoryWindows.rootSupport_levelWindow' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenHistoryWindows.rootSupport_levelWindow

/-- info: 'ILGTower.EvenHistoryWindows.evenRootSupport_succ_window' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenHistoryWindows.evenRootSupport_succ_window

/-! ## Saturated consecutive-window alignment -/

/-- info: 'ILGTower.ShortestPathInterval.image_dist_pathWindow_eq_Icc' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.ShortestPathInterval.image_dist_pathWindow_eq_Icc

/-- info: 'ILGTower.ShortestPathInterval.pathWindow_start_injective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.ShortestPathInterval.pathWindow_start_injective

/-- info: 'ILGTower.SaturatedWindowAlignment.three_support_card_rigidity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.SaturatedWindowAlignment.three_support_card_rigidity

/-- info: 'ILGTower.SaturatedWindowAlignment.exists_shortestPath_window_alignment' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.SaturatedWindowAlignment.exists_shortestPath_window_alignment

/-! ## Coherent functional calculus and syntax transport -/

/-- info: 'ILGTower.Algebra.CoherentFunctionalCalculus.basisLinearEquiv_entrywiseMap' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.CoherentFunctionalCalculus.basisLinearEquiv_entrywiseMap

/-- info: 'ILGTower.Algebra.CoherentTerm.eval_coe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.CoherentTerm.eval_coe

/-- info: 'ILGTower.Algebra.CoherentTerm.BasisAlgebraBridge.map_eval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.CoherentTerm.BasisAlgebraBridge.map_eval

/-! ## Coherent centre compiler and endpoint recurrence -/

/-- info: 'ILGTower.Algebra.CenterTermInflation.centerInflateTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CenterTermInflation.centerInflateTerm_matrix

/-- info: 'ILGTower.Algebra.CenterTermInflation.BasisAlgebraBridge.map_centerInflateTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CenterTermInflation.BasisAlgebraBridge.map_centerInflateTerm

/-- info: 'ILGTower.Algebra.CenterArmTransfer.centerArmTransferMatrix_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CenterArmTransfer.centerArmTransferMatrix_apply

/-- info: 'ILGTower.Algebra.CenterArmTransfer.centerArmTransferTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CenterArmTransfer.centerArmTransferTerm_matrix

/-- info: 'ILGTower.EvenEndpointTerms.armTransferTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenEndpointTerms.armTransferTerm_matrix

/-- info: 'ILGTower.EvenEndpointTerms.BasisAlgebraBridge.map_evenEndpointTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointTerms.BasisAlgebraBridge.map_evenEndpointTerm

/-- info: 'ILGTower.EvenEndpointTerms.BasisAlgebraBridge.map_evenAlternatingTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointTerms.BasisAlgebraBridge.map_evenAlternatingTerm

/-- info: 'ILGTower.EvenEndpointRowRecurrence.endpointMatrix_succ_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointRowRecurrence.endpointMatrix_succ_apply

/-- info: 'ILGTower.EvenEndpointRowRecurrence.alternatingMatrix_succ_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointRowRecurrence.alternatingMatrix_succ_apply

/-- info: 'ILGTower.EvenEndpointSupport.endpoint_alternatingMatrix_ne_zero_imp_mem_evenRootSupport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointSupport.endpoint_alternatingMatrix_ne_zero_imp_mem_evenRootSupport

/-- info: 'ILGTower.EvenEndpointGeodesicSemantics.endpoint_alternatingMatrix_apply_of_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointGeodesicSemantics.endpoint_alternatingMatrix_apply_of_geodesic

/-- info: 'ILGTower.EvenEndpointGeodesicSemantics.endpointMatrix_apply_of_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointGeodesicSemantics.endpointMatrix_apply_of_geodesic

/-- info: 'ILGTower.EvenEndpointGeodesicSemantics.alternatingGeodesicValue_swap' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointGeodesicSemantics.alternatingGeodesicValue_swap

/-! ## Normalized endpoint Gram -/

/-- info: 'ILGTower.EvenEndpointGram.endpointGramTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenEndpointGram.endpointGramTerm_matrix

/-- info: 'ILGTower.EvenEndpointGram.endpointGramMatrix_apply_of_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointGram.endpointGramMatrix_apply_of_geodesic

/-- info: 'ILGTower.EvenEndpointGram.endpointGramMatrix_eq_two_iff_unordered_endpoints' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointGram.endpointGramMatrix_eq_two_iff_unordered_endpoints

/-- info: 'ILGTower.EvenEndpointGram.endpointGramMatrix_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenEndpointGram.endpointGramMatrix_zero

/-! ## Global even saturation and endpoint parabolic -/

/-- info: 'ILGTower.EvenShortestPathSelector.evenSaturationSelectorTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenShortestPathSelector.evenSaturationSelectorTerm_matrix

/-- info: 'ILGTower.EvenShortestPathSelector.BasisAlgebraBridge.map_evenSaturationSelectorTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenShortestPathSelector.BasisAlgebraBridge.map_evenSaturationSelectorTerm

/-- info: 'ILGTower.EvenEndpointParabolic.endpointParabolicTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenEndpointParabolic.endpointParabolicTerm_matrix

/-- info: 'ILGTower.EvenEndpointParabolic.completedSameEndpoints_equivalence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointParabolic.completedSameEndpoints_equivalence

/-- info: 'ILGTower.EvenEndpointParabolic.BasisAlgebraBridge.map_endpointParabolicTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointParabolic.BasisAlgebraBridge.map_endpointParabolicTerm

/-! ## Saturated endpoint incidence -/

/-- info: 'ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_apply_of_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_apply_of_geodesic

/-- info: 'ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_zero

/-- info: 'ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_row_const' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_row_const

/-- info: 'ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_column_const' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_column_const

/-- info: 'ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_normalized_rowSum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_normalized_rowSum

/-- info: 'ILGTower.EvenEndpointIncidence.BasisAlgebraBridge.map_endpointIncidenceTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointIncidence.BasisAlgebraBridge.map_endpointIncidenceTerm

/-! ## Actual endpoint/root quotient incidence -/

/-- info: 'ILGTower.Algebra.BiBlockQuotient.existsUnique_quotient_of_constant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.BiBlockQuotient.existsUnique_quotient_of_constant

/-- info: 'ILGTower.EvenEndpointQuotient.inflate_endpointRootIncidence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointQuotient.inflate_endpointRootIncidence

/-- info: 'ILGTower.EvenEndpointQuotient.endpointRootIncidence_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointQuotient.endpointRootIncidence_unique

/-- info: 'ILGTower.EvenEndpointQuotient.endpointRootIncidence_apply_of_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointQuotient.endpointRootIncidence_apply_of_geodesic

/-- info: 'ILGTower.EvenEndpointQuotient.sum_endpointRootIncidence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.EvenEndpointQuotient.sum_endpointRootIncidence

/-- info: 'ILGTower.EvenEndpointQuotient.endpointParabolicTerm_matrix_eq_classParabolic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointQuotient.endpointParabolicTerm_matrix_eq_classParabolic

/-! ## Nested coherent root inflation -/

/-- info: 'ILGTower.Algebra.RootTermInflation.rootInflateTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RootTermInflation.rootInflateTerm_matrix

/-- info: 'ILGTower.Algebra.RootTermInflation.rootNormalizerTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RootTermInflation.rootNormalizerTerm_matrix

/-- info: 'ILGTower.Algebra.RootTermInflation.BasisAlgebraBridge.map_rootNormalizerTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.RootTermInflation.BasisAlgebraBridge.map_rootNormalizerTerm

/-! ## Second-line centre geometry -/

/-- info: 'ILGTower.LineTwoCenter.centerFiberEquivIncidentEdgeTwoSubset' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.LineTwoCenter.centerFiberEquivIncidentEdgeTwoSubset

/-- info: 'ILGTower.KneserCenterRelation.fourCommonNeighbor_iff_disjoint_and_same_center' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.KneserCenterRelation.fourCommonNeighbor_iff_disjoint_and_same_center

/-- info: 'ILGTower.KneserCenterRelation.reflexiveSquare_iff_same_center' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.KneserCenterRelation.reflexiveSquare_iff_same_center

/-- info: 'ILGTower.CenterQuotientMediator.centerFiberAdjacency_iff_root_adj_of_degree_five' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.CenterQuotientMediator.centerFiberAdjacency_iff_root_adj_of_degree_five

/-- info: 'ILGTower.CenterQuotientMediator.centerBlockSpreadSupport_iff_root_adj' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.CenterQuotientMediator.centerBlockSpreadSupport_iff_root_adj

/-- info: 'ILGTower.CenterArmGeometry.centerArmReach_iff_center_or_outer_of_degree_five' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.CenterArmGeometry.centerArmReach_iff_center_or_outer_of_degree_five

/-- info: 'ILGTower.CenterArmGeometry.centerArmMaskedMatrix_pos_iff_outer_of_degree_five' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.CenterArmGeometry.centerArmMaskedMatrix_pos_iff_outer_of_degree_five

/-! ## Coherent high-degree centre recovery -/

/-- info: 'ILGTower.HighDegreeCenter.fourCommonNeighborElement_coe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.HighDegreeCenter.fourCommonNeighborElement_coe

/-- info: 'ILGTower.HighDegreeCenter.centerParabolicElement_coe_sameCenter' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.HighDegreeCenter.centerParabolicElement_coe_sameCenter

/-- info: 'ILGTower.HighDegreeCenter.BasisAlgebraBridge.map_centerParabolicTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.HighDegreeCenter.BasisAlgebraBridge.map_centerParabolicTerm

/-- info: 'ILGTower.HighDegreeCenterQuotient.centerAdjacencyMediatorElement_coe_rootAdjacencyLift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.HighDegreeCenterQuotient.centerAdjacencyMediatorElement_coe_rootAdjacencyLift

/-- info: 'ILGTower.HighDegreeCenterQuotient.BasisAlgebraBridge.map_centerAdjacencyMediatorTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.HighDegreeCenterQuotient.BasisAlgebraBridge.map_centerAdjacencyMediatorTerm

/-- info: 'ILGTower.CenterArmRelation.centerArmElement_coe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.CenterArmRelation.centerArmElement_coe

/-- info: 'ILGTower.CenterArmRelation.BasisAlgebraBridge.map_centerArmTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.CenterArmRelation.BasisAlgebraBridge.map_centerArmTerm

/-! ## Exact minimum-degree growth -/

/-- info: 'ILGTower.DegreeGrowth.pow_mul_minDegree_sub_two_add_two_le_iteratedLineGraph_minDegree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.DegreeGrowth.pow_mul_minDegree_sub_two_add_two_le_iteratedLineGraph_minDegree

/-- info: 'ILGTower.DegreeGrowth.five_le_iteratedLineGraph_minDegree_of_two_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.DegreeGrowth.five_le_iteratedLineGraph_minDegree_of_two_le

/-- info: 'ILGTower.DegreeGrowth.iteratedLineGraph_connected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.DegreeGrowth.iteratedLineGraph_connected

/-! ## Conditional tower reductions -/

/-- info: 'ILGTower.AllDepthThreeWLEquivalent.shift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.AllDepthThreeWLEquivalent.shift

/-- info: 'ILGTower.cumulativeThreeWLEquivalent_succ_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.cumulativeThreeWLEquivalent_succ_iff

/-- info: 'ILGTower.isomorphic_of_tail_of_levelwise_descent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.isomorphic_of_tail_of_levelwise_descent

/-- info: 'ILGTower.isomorphic_of_allDepth_of_tail_completeness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.isomorphic_of_allDepth_of_tail_completeness

/-- info: 'ILGTower.isomorphic_of_eventually_connected_highDegree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.isomorphic_of_eventually_connected_highDegree

/-! ## Normalized rectangular and tuple quotients -/

/-- info: 'ILGTower.Algebra.BiBlockNormalizedProduct.inflate_mul_normalizer_mul_inflate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.BiBlockNormalizedProduct.inflate_mul_normalizer_mul_inflate

/-- info: 'ILGTower.Algebra.TupleBlockInflation.coordinateCylinder_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.TupleBlockInflation.coordinateCylinder_apply

/-- info: 'ILGTower.Algebra.TupleBlockInflation.constantTupleSelector_eq_inflate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.TupleBlockInflation.constantTupleSelector_eq_inflate

/-- info: 'ILGTower.Algebra.TupleBlockInflation.inflate_tuple_mul_normalized' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.TupleBlockInflation.inflate_tuple_mul_normalized

/-! ## Typed endpoint carrier selectors -/

/-- info: 'ILGTower.EvenEndpointOrientation.endpointOrientationScoreTerm_matrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointOrientation.endpointOrientationScoreTerm_matrix

/-- info: 'ILGTower.EvenEndpointOrientation.endpointOrientationSelectorTerm_apply_of_typed_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.EvenEndpointOrientation.endpointOrientationSelectorTerm_apply_of_typed_geodesic

/-- info: 'ILGTower.OddEndpointOrientation.oddEndpointOrientationClassSelector_apply_of_typed_geodesic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.OddEndpointOrientation.oddEndpointOrientationClassSelector_apply_of_typed_geodesic

/-! ## Predicate and finite-top extraction -/

/-- info: 'ILGTower.Algebra.CoherentPredicateTransport.predicateTransport_of_coherentLinearEquiv_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.CoherentPredicateTransport.predicateTransport_of_coherentLinearEquiv_map

/-- info: 'ILGTower.card_eq_of_threeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.card_eq_of_threeWLEquivalent

/-- info: 'ILGTower.FullWidthCylinderExtraction.isomorphic_of_cylinderTransport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.FullWidthCylinderExtraction.isomorphic_of_cylinderTransport

/-- info: 'ILGTower.FullWidthCylinderExtraction.isomorphic_of_coherentCylinderTransport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.FullWidthCylinderExtraction.isomorphic_of_coherentCylinderTransport

/-! ## Conditional global reduction bookkeeping -/

/-- info: 'ILGTower.LineComponentCorrespondence.lineComponentEquivEdgefulRootComponent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.LineComponentCorrespondence.lineComponentEquivEdgefulRootComponent

/-- info: 'ILGTower.IsolatedVertexInvariant.vertexDegreeMultiset_eq_of_threeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.IsolatedVertexInvariant.vertexDegreeMultiset_eq_of_threeWLEquivalent

/-- info: 'ILGTower.IsolatedVertexInvariant.card_isolatedConnectedComponent_eq_of_allDepthThreeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.IsolatedVertexInvariant.card_isolatedConnectedComponent_eq_of_allDepthThreeWLEquivalent

/-- info: 'ILGTower.HighDegreeTail.exists_common_connected_minDegree_five_tail_family' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.HighDegreeTail.exists_common_connected_minDegree_five_tail_family

/-- info: 'ILGTower.ProlificGrowthReduction.eventuallyConnectedMinDegreeThree_iff_exists_nonempty' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.ProlificGrowthReduction.eventuallyConnectedMinDegreeThree_iff_exists_nonempty

namespace ILGTower.ProlificGrowthReduction
/-- info: 'ILGTower.ProlificGrowthReduction.minimumDegreeTendsToInfinity_of_eventuallyConnectedMinDegreeThree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  minimumDegreeTendsToInfinity_of_eventuallyConnectedMinDegreeThree

/-- info: 'ILGTower.ProlificGrowthReduction.minimumDegreeTendsToInfinity_iff_eventuallyConnectedMinDegreeThree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  minimumDegreeTendsToInfinity_iff_eventuallyConnectedMinDegreeThree
end ILGTower.ProlificGrowthReduction

/-- info: 'ILGTower.ProlificGrowthReduction.prolificGrowth_of_minimumDegreeDivergence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.ProlificGrowthReduction.prolificGrowth_of_minimumDegreeDivergence

namespace ILGTower.DepthHierarchyBookkeeping
/-- info: 'ILGTower.DepthHierarchyBookkeeping.plateau' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms plateau

/-- info: 'ILGTower.DepthHierarchyBookkeeping.levelThreeWLEquivalent_pullbackSequence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms levelThreeWLEquivalent_pullbackSequence

/-- info: 'ILGTower.DepthHierarchyBookkeeping.cumulativeThreeWLEquivalent_strict_on_lineClosed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms cumulativeThreeWLEquivalent_strict_on_lineClosed
end ILGTower.DepthHierarchyBookkeeping

namespace ILGTower.RegularDepthHierarchy
/-- info: 'ILGTower.RegularDepthHierarchy.lineGraph_closed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms lineGraph_closed

/-- info: 'ILGTower.RegularDepthHierarchy.levelThreeWLEquivalent_of_succ' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms levelThreeWLEquivalent_of_succ

/-- info: 'ILGTower.RegularDepthHierarchy.cumulativeThreeWLEquivalent_strict' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms cumulativeThreeWLEquivalent_strict
end ILGTower.RegularDepthHierarchy

/-- info: 'ILGTower.WhitneyDescent.isomorphic_of_highDegree_tail_of_whitney_dichotomy' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.WhitneyDescent.isomorphic_of_highDegree_tail_of_whitney_dichotomy

/-- info: 'ILGTower.ComponentTailMatching.exists_root_isomorphic_matching_of_common_shift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.ComponentTailMatching.exists_root_isomorphic_matching_of_common_shift

/-! ## Final component, tag, and assembly interfaces -/

/-- info: 'ILGTower.ThreeWLEquivalent.of_iso' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.ThreeWLEquivalent.of_iso

/-- info: 'ILGTower.NonprolificClassification.certifiedNonprolific_of_canonical' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.NonprolificClassification.certifiedNonprolific_of_canonical

/-- info: 'ILGTower.ComponentParabolicMatching.hasPerfectMatching_components_of_threeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.ComponentParabolicMatching.hasPerfectMatching_components_of_threeWLEquivalent

/-- info: 'ILGTower.FixedComponentTowerMatching.hasPerfectMatching_finalAssemblyRelation_of_all_eventual' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.FixedComponentTowerMatching.hasPerfectMatching_finalAssemblyRelation_of_all_eventual

/-- info: 'ILGTower.SurvivingComponentTrace.survivingComponentIso' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.SurvivingComponentTrace.survivingComponentIso

/-- info: 'ILGTower.MixedComponentTowerMatching.prolificPersistentComponentMatching_of_growth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.MixedComponentTowerMatching.prolificPersistentComponentMatching_of_growth

/-- info: 'ILGTower.HighDegreeLineRoot.FiniteSimpleGraph.isomorphic_of_iteratedLineGraph_isomorphic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.HighDegreeLineRoot.FiniteSimpleGraph.isomorphic_of_iteratedLineGraph_isomorphic

/-- info: 'ILGTower.Algebra.FourLineTagFusion.tagGram_diag_ne_two' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Algebra.FourLineTagFusion.tagGram_diag_ne_two

/-- info: 'ILGTower.Algebra.FourLineTagBlocks.taggedParabolicMatrix_restrict_eq_inflate_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  ILGTower.Algebra.FourLineTagBlocks.taggedParabolicMatrix_restrict_eq_inflate_one

namespace ILGTower.Algebra.TwoRoundTagWords
/-- info: 'ILGTower.Algebra.TwoRoundTagWords.twoRoundTagClass_surjective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms twoRoundTagClass_surjective

/-- info: 'ILGTower.Algebra.TwoRoundTagWords.twoRoundTagLift_forget_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms twoRoundTagLift_forget_apply

/-- info: 'ILGTower.Algebra.TwoRoundTagWords.twoRoundTaggedParabolic_restrict_eq_inflate_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms twoRoundTaggedParabolic_restrict_eq_inflate_one
end ILGTower.Algebra.TwoRoundTagWords

namespace ILGTower.Algebra.RecoveredFourStepTagTransport
/-- info: 'ILGTower.Algebra.RecoveredFourStepTagTransport.exists_finite_jointlyAlignedTagPackage_of_connected_minDegree_five_allDepth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  exists_finite_jointlyAlignedTagPackage_of_connected_minDegree_five_allDepth
end ILGTower.Algebra.RecoveredFourStepTagTransport

namespace ILGTower.Algebra.PhysicalBinaryCarrierProduct
/-- info: 'ILGTower.Algebra.PhysicalBinaryCarrierProduct.fusedProductParabolic_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms fusedProductParabolic_eq

/-- info: 'ILGTower.Algebra.PhysicalBinaryCarrierProduct.productParabolic_mul_fineNormalizer_mul_productParabolic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  productParabolic_mul_fineNormalizer_mul_productParabolic

/-- info: 'ILGTower.Algebra.PhysicalBinaryCarrierProduct.repeatedProductClass_nonempty' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms repeatedProductClass_nonempty
end ILGTower.Algebra.PhysicalBinaryCarrierProduct

namespace ILGTower.Algebra.PhysicalTypedEndpointCover
/-- info: 'ILGTower.Algebra.PhysicalTypedEndpointCover.unorderedEndpointPair_unique_of_mem_rootSupport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms unorderedEndpointPair_unique_of_mem_rootSupport

/-- info: 'ILGTower.Algebra.PhysicalTypedEndpointCover.representedRelationPair_surjective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms representedRelationPair_surjective

/-- info: 'ILGTower.Algebra.PhysicalTypedEndpointCover.exists_surjective_physical_typedRelationPairClass' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_surjective_physical_typedRelationPairClass
end ILGTower.Algebra.PhysicalTypedEndpointCover

namespace ILGTower.Algebra.PhysicalEvenPadding
/-- info: 'ILGTower.Algebra.PhysicalEvenPadding.evenPaddingVertex_injective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms evenPaddingVertex_injective

/-- info: 'ILGTower.Algebra.PhysicalEvenPadding.evenPaddingCarrierEquiv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms evenPaddingCarrierEquiv

/-- info: 'ILGTower.Algebra.PhysicalEvenPadding.evenPaddedClass_surjective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms evenPaddedClass_surjective

/-- info: 'ILGTower.Algebra.PhysicalEvenPadding.exists_surjective_evenPaddedPhysicalClass' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_surjective_evenPaddedPhysicalClass
end ILGTower.Algebra.PhysicalEvenPadding

namespace ILGTower.Algebra.PhysicalThreeLinePadding
/-- info: 'ILGTower.Algebra.PhysicalThreeLinePadding.threeLinePaddedRoot_surjective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms threeLinePaddedRoot_surjective

/-- info: 'ILGTower.Algebra.PhysicalThreeLinePadding.threeLinePaddedSelected_iff_paddedGram_diag_eq_four' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms threeLinePaddedSelected_iff_paddedGram_diag_eq_four

/-- info: 'ILGTower.Algebra.PhysicalThreeLinePadding.threeLinePaddingCarrierEquiv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms threeLinePaddingCarrierEquiv

/-- info: 'ILGTower.Algebra.PhysicalThreeLinePadding.threeLinePaddedClass_surjective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms threeLinePaddedClass_surjective

/-- info: 'ILGTower.Algebra.PhysicalThreeLinePadding.exists_surjective_threeLinePaddedPhysicalClass' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_surjective_threeLinePaddedPhysicalClass
end ILGTower.Algebra.PhysicalThreeLinePadding

namespace ILGTower.ExceptionalComponentMultiplicity
/-- info: 'ILGTower.ExceptionalComponentMultiplicity.clawComponentMultiplicity_eq_of_threeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms clawComponentMultiplicity_eq_of_threeWLEquivalent

/-- info: 'ILGTower.ExceptionalComponentMultiplicity.triangleComponentMultiplicity_eq_of_threeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms triangleComponentMultiplicity_eq_of_threeWLEquivalent

/-- info: 'ILGTower.ExceptionalComponentMultiplicity.isolated_and_clawMultiplicity_eq_of_threeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isolated_and_clawMultiplicity_eq_of_threeWLEquivalent

/-- info: 'ILGTower.ExceptionalComponentMultiplicity.isolated_and_triangleMultiplicity_eq_of_threeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isolated_and_triangleMultiplicity_eq_of_threeWLEquivalent
end ILGTower.ExceptionalComponentMultiplicity

namespace ILGTower.PathComponentMultiplicity
/-- info: 'ILGTower.PathComponentMultiplicity.pathComponentMultiplicity_eq_of_threeWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms pathComponentMultiplicity_eq_of_threeWLEquivalent
end ILGTower.PathComponentMultiplicity

namespace ILGTower.EndpointSignatureReduction
/-- info: 'ILGTower.EndpointSignatureReduction.all_le_iff_anchor_and_top' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms all_le_iff_anchor_and_top

/-- info: 'ILGTower.EndpointSignatureReduction.cumulativeThreeWLEquivalent_iff_root_and_top' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms cumulativeThreeWLEquivalent_iff_root_and_top

/-- info: 'ILGTower.EndpointSignatureReduction.positivePrefix_iff_first_and_top' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms positivePrefix_iff_first_and_top

/-- info: 'ILGTower.EndpointSignatureReduction.rootLossLedger_of_levelZero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms rootLossLedger_of_levelZero

/-- info: 'ILGTower.EndpointSignatureReduction.cumulativeThreeWLEquivalent_iff_top_and_rootLossLedger' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms cumulativeThreeWLEquivalent_iff_top_and_rootLossLedger
end ILGTower.EndpointSignatureReduction

namespace ILGTower.ComponentwiseCongruence
/-- info: 'ILGTower.ComponentwiseCongruence.stableSumPartition' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms stableSumPartition

/-- info: 'ILGTower.ComponentwiseCongruence.stableSumPartition_equalityCompatible' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms stableSumPartition_equalityCompatible

/-- info: 'ILGTower.ComponentwiseCongruence.stableSumPartition_adjacencyCompatible' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms stableSumPartition_adjacencyCompatible

/-- info: 'ILGTower.ComponentwiseCongruence.stableSumPartition_refinesGraphExactRounds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms stableSumPartition_refinesGraphExactRounds
end ILGTower.ComponentwiseCongruence

namespace ILGTower.Algebra.PhysicalTwoRoundFineCover
/-- info: 'ILGTower.Algebra.PhysicalTwoRoundFineCover.twoRoundFineClass_surjective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms twoRoundFineClass_surjective

/-- info: 'ILGTower.Algebra.PhysicalTwoRoundFineCover.twoRoundProductParabolic_mul_fineNormalizer' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms twoRoundProductParabolic_mul_fineNormalizer
end ILGTower.Algebra.PhysicalTwoRoundFineCover

namespace ILGTower.FinalTowerAssembly
/-- info: 'ILGTower.FinalTowerAssembly.lineWLTowerStatement_of_componentMatching_classification_compiler_whitney' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms
  lineWLTowerStatement_of_componentMatching_classification_compiler_whitney

/-- info: 'ILGTower.FinalTowerAssembly.lineWLTowerStatement_of_classification_compiler_whitney' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms lineWLTowerStatement_of_classification_compiler_whitney
end ILGTower.FinalTowerAssembly

/-! ## Exact target proposition, separate from conditional final theorems -/

#check ILGTower.LineWLTowerStatement

/-! ## Direct partial-coordinate proof and unconditional endpoints (2026-09-05) -/

namespace ILGTower.AllGraphBackwardTransfer
/-- info: 'ILGTower.AllGraphBackwardTransfer.threeWLEquivalent_iff_loss_counts_of_line' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms threeWLEquivalent_iff_loss_counts_of_line
end ILGTower.AllGraphBackwardTransfer

namespace ILGTower.EndpointSignatureCriterion
/-- info: 'ILGTower.EndpointSignatureCriterion.lossResolvedTowerDescent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms lossResolvedTowerDescent
end ILGTower.EndpointSignatureCriterion

namespace ILGTower.EndpointSignatureCriterion
/-- info: 'ILGTower.EndpointSignatureCriterion.cumulativeThreeWLEquivalent_iff_top_and_rootLossLedger' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms cumulativeThreeWLEquivalent_iff_top_and_rootLossLedger
end ILGTower.EndpointSignatureCriterion

namespace ILGTower.EndpointSignatureCriterion
/-- info: 'ILGTower.EndpointSignatureCriterion.cumulativeThreeWLEquivalent_iff_root_and_top' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms cumulativeThreeWLEquivalent_iff_root_and_top
end ILGTower.EndpointSignatureCriterion

namespace ILGTower.PhysicalFullWidthExtraction
/-- info: 'ILGTower.PhysicalFullWidthExtraction.isomorphic_of_selectedPhysicalCylinderTerms' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic_of_selectedPhysicalCylinderTerms
end ILGTower.PhysicalFullWidthExtraction

namespace ILGTower.Algebra.PhysicalPartialTupleCover
/-- info: 'ILGTower.Algebra.PhysicalPartialTupleCover.anchoredEndpointGram_eq_two_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms anchoredEndpointGram_eq_two_iff
end ILGTower.Algebra.PhysicalPartialTupleCover

namespace ILGTower.Algebra.CoherentEvenPartialCover
/-- info: 'ILGTower.Algebra.CoherentEvenPartialCover.selectorTerm_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms selectorTerm_apply
end ILGTower.Algebra.CoherentEvenPartialCover

namespace ILGTower.Algebra.CommonRootCoordinateSuccessor
/-- info: 'ILGTower.Algebra.CommonRootCoordinateSuccessor.successorCoordinateCylinder_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms successorCoordinateCylinder_apply
end ILGTower.Algebra.CommonRootCoordinateSuccessor


namespace ILGTower.Algebra.PartialBlockNormalizedProduct
/-- info: 'ILGTower.Algebra.PartialBlockNormalizedProduct.partialNormalizer_eq_intrinsic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms partialNormalizer_eq_intrinsic

/-- info: 'ILGTower.Algebra.PartialBlockNormalizedProduct.rowLift_mul_normalizer_mul_targetLift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms rowLift_mul_normalizer_mul_targetLift

end ILGTower.Algebra.PartialBlockNormalizedProduct

namespace ILGTower.Algebra.CoherentPartialProduct
/-- info: 'ILGTower.Algebra.CoherentPartialProduct.partialProduct_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms partialProduct_apply

/-- info: 'ILGTower.Algebra.CoherentPartialProduct.anchoredLeftIncidence_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms anchoredLeftIncidence_apply

/-- info: 'ILGTower.Algebra.CoherentPartialProduct.anchoredRightIncidence_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms anchoredRightIncidence_apply

end ILGTower.Algebra.CoherentPartialProduct

namespace ILGTower.Algebra.CommonRootBinaryCopy
/-- info: 'ILGTower.Algebra.CommonRootBinaryCopy.exists_finite_commonRootBinaryCopyTerms_with_domains' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_finite_commonRootBinaryCopyTerms_with_domains

end ILGTower.Algebra.CommonRootBinaryCopy

namespace ILGTower.Algebra.TypedDistanceRelation
/-- info: 'ILGTower.Algebra.TypedDistanceRelation.chosen_source_pair' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms chosen_source_pair

end ILGTower.Algebra.TypedDistanceRelation

namespace ILGTower.Algebra.CoherentOddPartialCover
/-- info: 'ILGTower.Algebra.CoherentOddPartialCover.selectorTerm_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms selectorTerm_apply

/-- info: 'ILGTower.Algebra.CoherentOddPartialCover.exists_selected_history' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_selected_history

end ILGTower.Algebra.CoherentOddPartialCover

namespace ILGTower.Algebra.RestrictedOddAnchorIncidence
/-- info: 'ILGTower.Algebra.RestrictedOddAnchorIncidence.exists_restrictedEdgeToPaddedRootIncidenceTerm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_restrictedEdgeToPaddedRootIncidenceTerm

end ILGTower.Algebra.RestrictedOddAnchorIncidence

namespace ILGTower.PartialFrameExtraction
/-- info: 'ILGTower.PartialFrameExtraction.isomorphic_of_sharedFrames' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic_of_sharedFrames

end ILGTower.PartialFrameExtraction

namespace ILGTower.Algebra.IntrinsicNormalizerTerm
/-- info: 'ILGTower.Algebra.IntrinsicNormalizerTerm.normalizerTerm_fullMatrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms normalizerTerm_fullMatrix

/-- info: 'ILGTower.Algebra.IntrinsicNormalizerTerm.normalizerTerm_partialMatrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms normalizerTerm_partialMatrix

end ILGTower.Algebra.IntrinsicNormalizerTerm

namespace ILGTower.Algebra.SelectedParentNormalization
/-- info: 'ILGTower.Algebra.SelectedParentNormalization.selectedParentIncidence_mul_normalizer_mul' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms selectedParentIncidence_mul_normalizer_mul

end ILGTower.Algebra.SelectedParentNormalization

/-! ## Complete partial-coordinate construction (2026-09-07) -/

namespace ILGTower.Algebra.HighDegreePhysicalEndpointFrame
/-- info: 'ILGTower.Algebra.HighDegreePhysicalEndpointFrame.exists_jointFrames' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_jointFrames

end ILGTower.Algebra.HighDegreePhysicalEndpointFrame

namespace ILGTower.Algebra.PartialCoordinateExtension
/-- info: 'ILGTower.Algebra.PartialCoordinateExtension.exists_jointPreFrames' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_jointPreFrames

end ILGTower.Algebra.PartialCoordinateExtension

namespace ILGTower.HighDegreePartialIdentification
/-- info: 'ILGTower.HighDegreePartialIdentification.exists_initialState' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_initialState

/-- info: 'ILGTower.HighDegreePartialIdentification.exists_extendedState' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_extendedState

/-- info: 'ILGTower.HighDegreePartialIdentification.exists_prescribedTuple_state' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_prescribedTuple_state

/-- info: 'ILGTower.HighDegreePartialIdentification.JointState.isomorphic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms JointState.isomorphic

/-- info: 'ILGTower.HighDegreePartialIdentification.isomorphic_of_connected_minDegree_five_allDepth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic_of_connected_minDegree_five_allDepth

/-- info: 'ILGTower.HighDegreePartialIdentification.exists_separating_depth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_separating_depth

end ILGTower.HighDegreePartialIdentification

namespace ILGTower.PartialFrameFinalAssembly
/-- info: 'ILGTower.PartialFrameFinalAssembly.lineWLTowerStatement_of_growth_whitney' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms lineWLTowerStatement_of_growth_whitney

/-- info: 'ILGTower.PartialFrameFinalAssembly.exists_separating_depth_of_growth_whitney' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_separating_depth_of_growth_whitney

end ILGTower.PartialFrameFinalAssembly
