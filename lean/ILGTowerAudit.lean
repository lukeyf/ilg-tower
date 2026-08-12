import ILGTower

/-!
# Trust audit for the tower-specific Lean layer

The first guard confirms that the reused one-step theorem has the expected
foundational footprint.  The remaining guards cover every public module in
the tower aggregate: graph iteration and elementary line geometry,
full-width tuple completeness, Kneser-pair geometry, block normalization,
backward iteration, finite nested matching, and explicitly conditional
reduction lemmas.  `LineWLTowerStatement` is checked as a definition of a
proposition; no theorem asserting it exists yet.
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
#print axioms ILGTower.HighDegreeCenterQuotient.centerAdjacencyMediatorElement_coe_rootAdjacencyLift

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
#print axioms ILGTower.DegreeGrowth.pow_mul_minDegree_sub_two_add_two_le_iteratedLineGraph_minDegree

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

/-! ## Unproved target is a definition, not an axiom -/

#check ILGTower.LineWLTowerStatement
