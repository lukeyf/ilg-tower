import ILGProof

/-!
# Trust audit for the public ILG--WL results

This file is a separate build target so changes to the axiom footprint are
visible during local and release-verification builds.  The sections follow
the order of the named results in the paper.  Supporting declarations from
the complete Appendix A proof are collected after the headline results.
-/

/-! ## ILG-1-GNN is an MPNN on the line graph -/

/-- info: 'ILGProof.Framework.rootEdgeILGRun_eq_lineMPNNRun' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.rootEdgeILGRun_eq_lineMPNNRun

/-- info: 'ILGProof.Framework.rootEdgeILG_readout_eq_lineMPNN' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.rootEdgeILG_readout_eq_lineMPNN

/-! ## ILG-k-WL equals k-WL on the line graph -/

/-- info: 'ILGProof.Framework.directILGOneColor_eq_lineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.directILGOneColor_eq_lineGraph

/-- info: 'ILGProof.Framework.directILGOneEquivalent_iff_lineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.directILGOneEquivalent_iff_lineGraph

/-- info: 'ILGProof.Framework.directILGAtomicColor_eq_lineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.directILGAtomicColor_eq_lineGraph

/-- info: 'ILGProof.Framework.directILGColor_eq_lineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.directILGColor_eq_lineGraph

/-- info: 'ILGProof.Framework.directILGEquivalent_iff_lineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.directILGEquivalent_iff_lineGraph

/-! ## Global-edge ILG-k-WL and folklore refinement on the line graph -/

/-- info: 'ILGProof.Framework.globalEdgeILGColor_eq_lineGraphFolklore' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.globalEdgeILGColor_eq_lineGraphFolklore

/-- info: 'ILGProof.Framework.globalEdgeILGEquivalent_iff_lineGraphFolklore' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.globalEdgeILGEquivalent_iff_lineGraphFolklore

/-- info: 'ILGProof.Framework.globalEdgeILGThreeEquivalent_iff_lineGraphPairRefinement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.globalEdgeILGThreeEquivalent_iff_lineGraphPairRefinement

namespace ILGProof.PairRefinement

/-- info: 'ILGProof.PairRefinement.exactGraphPairRefinementEquivalent_iff_exactGraphTwoFolkloreEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exactGraphPairRefinementEquivalent_iff_exactGraphTwoFolkloreEquivalent

end ILGProof.PairRefinement

/-- info: 'ILGProof.PairRefinement.globalEdgeILGThreeEquivalent_iff_genericTwoFolklore' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.globalEdgeILGThreeEquivalent_iff_genericTwoFolklore

/-! ## First-order forward transfer and strict backward failure -/

/-- info: 'ILGProof.VertexRefinement.graphOneWLEquivalent_lineGraph_of_graphOneWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.VertexRefinement.graphOneWLEquivalent_lineGraph_of_graphOneWLEquivalent

/-- info: 'ILGProof.Framework.directILGOneEquivalent_of_graphOneWLEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.directILGOneEquivalent_of_graphOneWLEquivalent

/-- info: 'ILGProof.VertexRefinement.equalOrder_first_order_backward_failure' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.VertexRefinement.equalOrder_first_order_backward_failure

/-- info: 'ILGProof.Framework.equalOrder_directILGOne_strict_witness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.equalOrder_directILGOne_strict_witness

/-- info: 'ILGProof.VertexRefinement.equalOrderLineG_cell_sizes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.VertexRefinement.equalOrderLineG_cell_sizes

/-- info: 'ILGProof.VertexRefinement.equalOrderLineH_cell_sizes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.VertexRefinement.equalOrderLineH_cell_sizes

/-- info: 'ILGProof.VertexRefinement.equalOrderLineG_literal_quotient' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.VertexRefinement.equalOrderLineG_literal_quotient

/-- info: 'ILGProof.VertexRefinement.equalOrderLineH_literal_quotient' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.VertexRefinement.equalOrderLineH_literal_quotient

/-! ## The Shrikhande/rook line-graph gain at k = 3 -/

/-- info: 'ILGProof.Examples.shrikhande_rook_root_pair_equivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Examples.shrikhande_rook_root_pair_equivalent

/-- info: 'ILGProof.Examples.shrikhande_rook_line_pair_not_equivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Examples.shrikhande_rook_line_pair_not_equivalent

/-- info: 'ILGProof.Examples.shrikhande_rook_pair_refinement_strict_gain' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Examples.shrikhande_rook_pair_refinement_strict_gain

/-- info: 'ILGProof.Examples.shrikhande_rook_separateCoordinateThreeWL_strict_gain' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Examples.shrikhande_rook_separateCoordinateThreeWL_strict_gain

/-- info: 'ILGProof.Examples.shrikhande_rook_directILGThree_strict_gain' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Examples.shrikhande_rook_directILGThree_strict_gain

/-- info: 'ILGProof.Examples.shrikhande_rook_globalEdgeILGThree_strict_gain' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Examples.shrikhande_rook_globalEdgeILGThree_strict_gain

/-! ## Backward transfer at 3-WL -/

/-- info: 'ILGProof.Framework.stableGraphTupleRefinementEquivalent_iff_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.stableGraphTupleRefinementEquivalent_iff_exact

/-- info: 'ILGProof.PairRefinement.exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent

/-- info: 'ILGProof.BackwardTransfer.backwardTransfer_pairRefinement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.BackwardTransfer.backwardTransfer_pairRefinement

/-- info: 'ILGProof.BackwardTransfer.backwardTransfer_separateCoordinateThreeWL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.BackwardTransfer.backwardTransfer_separateCoordinateThreeWL

/-- info: 'ILGProof.BackwardTransfer.backwardTransfer_stableSeparateCoordinateThreeWL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.BackwardTransfer.backwardTransfer_stableSeparateCoordinateThreeWL

/-- info: 'ILGProof.BackwardTransfer.backwardTransfer_directILGThree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.BackwardTransfer.backwardTransfer_directILGThree

/-! ## Expressivity of the global-edge ILG-k-GNN -/

/-- info: 'ILGProof.Framework.decodedRealizedOneHotGlobalReplacementLayer_at_round' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.decodedRealizedOneHotGlobalReplacementLayer_at_round

/-- info: 'ILGProof.Framework.exists_finiteDepthFamilyExactFeatureRelationLayer' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.exists_finiteDepthFamilyExactFeatureRelationLayer

/-- info: 'ILGProof.Framework.finiteFamily_fixedDepth_semanticNeuralSimulation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.finiteFamily_fixedDepth_semanticNeuralSimulation

/-- info: 'ILGProof.Framework.finiteFamily_fixedDepth_featureRelation_semanticNeuralSimulation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.finiteFamily_fixedDepth_featureRelation_semanticNeuralSimulation

/-- info: 'ILGProof.Framework.jointAbstractGlobalStateRun_factorsThrough_iteratedRefinement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.jointAbstractGlobalStateRun_factorsThrough_iteratedRefinement

/-- info: 'ILGProof.Framework.jointFeatureRelationGlobalStateRun_factorsThrough' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.jointFeatureRelationGlobalStateRun_factorsThrough

/-- info: 'ILGProof.Framework.globalEdgeILGEquivalent_implies_sharedRunReadout_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.globalEdgeILGEquivalent_implies_sharedRunReadout_eq

/-- info: 'ILGProof.Framework.globalEdgeILGEquivalent_iff_finiteHistogramVectors_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.globalEdgeILGEquivalent_iff_finiteHistogramVectors_eq

/-- info: 'ILGProof.Framework.featuredGlobalEdge_augmentedUpdate_eq_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.featuredGlobalEdge_augmentedUpdate_eq_iff

/-- info: 'ILGProof.Framework.featuredGlobalEdge_realizedOneHot_eq_iff_augmentedUpdate_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.featuredGlobalEdge_realizedOneHot_eq_iff_augmentedUpdate_eq

/-- info: 'ILGProof.Framework.featuredGlobalEdgeEquivalent_implies_readout_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.featuredGlobalEdgeEquivalent_implies_readout_eq

/-- info: 'ILGProof.Framework.featuredGlobalEdgeEquivalent_implies_combinedReadout_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.featuredGlobalEdgeEquivalent_implies_combinedReadout_eq

/-! ### Pair-state compatibility endpoints used by the k = 3 architecture -/

/-- info: 'ILGProof.Framework.globalEdgePair_relationAugmentedUpdate_eq_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.globalEdgePair_relationAugmentedUpdate_eq_iff

/-- info: 'ILGProof.Framework.featuredGlobalEdgePair_augmentedUpdate_eq_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.featuredGlobalEdgePair_augmentedUpdate_eq_iff

/-- info: 'ILGProof.Framework.featuredGlobalEdgePair_realizedOneHot_eq_iff_augmentedUpdate_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.featuredGlobalEdgePair_realizedOneHot_eq_iff_augmentedUpdate_eq

/-- info: 'ILGProof.Framework.featuredGlobalEdgePairEquivalent_implies_readout_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.featuredGlobalEdgePairEquivalent_implies_readout_eq

/-- info: 'ILGProof.Framework.featuredGlobalEdgePairEquivalent_implies_combinedReadout_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.Framework.featuredGlobalEdgePairEquivalent_implies_combinedReadout_eq

/-! ## Appendix A: exact pair refinement and coherent-algebra transport -/

/-- info: 'ILGProof.PairRefinement.intersectionCount_eq_tokenMultiplicity' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.intersectionCount_eq_tokenMultiplicity

/-- info: 'ILGProof.PairRefinement.StablePairPartition.intersectionNumber_eq_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.StablePairPartition.intersectionNumber_eq_count

/-- info: 'ILGProof.PairRefinement.StablePairPartition.relationMatrixNat_mul_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.StablePairPartition.relationMatrixNat_mul_apply

/-- info: 'ILGProof.PairRefinement.StablePairPartition.relationMatrixNat_mul' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.StablePairPartition.relationMatrixNat_mul

/-- info: 'ILGProof.PairRefinement.StablePairPartition.relationMatrixReal_mul' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.StablePairPartition.relationMatrixReal_mul

/-- info: 'ILGProof.PairRefinement.exists_common_exactRefinementStabilizesAt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.exists_common_exactRefinementStabilizesAt

/-- info: 'ILGProof.PairRefinement.graphStablePairPartition_coherentAlgebra_isLeast' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.graphStablePairPartition_coherentAlgebra_isLeast

/-- info: 'ILGProof.PairRefinement.StablePairPartition.basisLinearEquiv_jointLevelRelationSum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.StablePairPartition.basisLinearEquiv_jointLevelRelationSum

/-- info: 'ILGProof.PairRefinement.fullGraphStableTransport' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.fullGraphStableTransport

namespace ILGProof.PairRefinement.StablePairPartition.AlgebraicColorEquiv

/-- info: 'ILGProof.PairRefinement.StablePairPartition.AlgebraicColorEquiv.exactGraphPairRefinementEquivalent_of_refines' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exactGraphPairRefinementEquivalent_of_refines

end ILGProof.PairRefinement.StablePairPartition.AlgebraicColorEquiv

/-- info: 'ILGProof.PairRefinement.StablePairPartition.BasisAlgebraBridge.relationSize_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.StablePairPartition.BasisAlgebraBridge.relationSize_eq

/-- info: 'ILGProof.PairRefinement.exactGraphPairRefinementEquivalent_iff_basisAlgebraBridge' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.exactGraphPairRefinementEquivalent_iff_basisAlgebraBridge

/-! ### Kernel-checked exceptional roots -/

/-- info: 'ILGProof.PairRefinement.diamond_profile_iff_compact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.diamond_profile_iff_compact

/-- info: 'ILGProof.PairRefinement.paw_code_classification' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.paw_code_classification

/-- info: 'ILGProof.PairRefinement.no_compact_diamond_fin_six_000' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.no_compact_diamond_fin_six_000

/-- info: 'ILGProof.PairRefinement.diamond_fin_classification' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.diamond_fin_classification

/-- info: 'ILGProof.PairRefinement.directlyResolvedRoots' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGProof.PairRefinement.directlyResolvedRoots
