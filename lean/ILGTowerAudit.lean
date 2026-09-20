import ILGTower

/-!
# Axiom checks for the paper theorems

These checks constrain proof dependencies, not source contents. Explicit
hypotheses (including Whitney, growth, interpretation and root CFI hardness) remain visible
in theorem signatures and are not discharged by checking axioms.
-/

namespace ILGProof.BackwardTransfer
/-- info: 'ILGProof.BackwardTransfer.backwardTransfer_stableSeparateCoordinateThreeWL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms backwardTransfer_stableSeparateCoordinateThreeWL
end ILGProof.BackwardTransfer

namespace ILGTower.FiniteSimpleGraph
/-- info: 'ILGTower.FiniteSimpleGraph.iteratedLineGraph_add' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms iteratedLineGraph_add
end ILGTower.FiniteSimpleGraph

namespace ILGTower.FiniteSimpleGraph.Isomorphic
/-- info: 'ILGTower.FiniteSimpleGraph.Isomorphic.iteratedLineGraph' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms iteratedLineGraph
end ILGTower.FiniteSimpleGraph.Isomorphic

namespace ILGTower.LineGeometry
/-- info: 'ILGTower.LineGeometry.lineGraph_degree_mk' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms lineGraph_degree_mk
end ILGTower.LineGeometry

namespace ILGTower
/-- info: 'ILGTower.threeWLEquivalent_of_level_of_all_whitneyGeneral' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms threeWLEquivalent_of_level_of_all_whitneyGeneral
end ILGTower

namespace ILGTower.HighDegreeLineRoot.FiniteSimpleGraph
/-- info: 'ILGTower.HighDegreeLineRoot.FiniteSimpleGraph.isomorphic_of_lineGraph_isomorphic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic_of_lineGraph_isomorphic
end ILGTower.HighDegreeLineRoot.FiniteSimpleGraph

namespace ILGTower.ProlificGrowthReduction
/-- info: 'ILGTower.ProlificGrowthReduction.minimumDegreeTendsToInfinity_iff_eventuallyConnectedMinDegreeThree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms minimumDegreeTendsToInfinity_iff_eventuallyConnectedMinDegreeThree
end ILGTower.ProlificGrowthReduction

namespace ILGTower.AllGraphBackwardTransfer
/-- info: 'ILGTower.AllGraphBackwardTransfer.threeWLEquivalent_iff_loss_counts_of_line' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms threeWLEquivalent_iff_loss_counts_of_line
end ILGTower.AllGraphBackwardTransfer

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
/-- info: 'ILGTower.HighDegreePartialIdentification.exists_prescribedTuple_state' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_prescribedTuple_state
end ILGTower.HighDegreePartialIdentification

namespace ILGTower.HighDegreePartialIdentification.JointState
/-- info: 'ILGTower.HighDegreePartialIdentification.JointState.isomorphic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic
end ILGTower.HighDegreePartialIdentification.JointState

namespace ILGTower.HighDegreePartialIdentification
/-- info: 'ILGTower.HighDegreePartialIdentification.isomorphic_of_connected_minDegree_five_allDepth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic_of_connected_minDegree_five_allDepth
end ILGTower.HighDegreePartialIdentification

namespace ILGTower.HighDegreePartialIdentification
/-- info: 'ILGTower.HighDegreePartialIdentification.exists_separating_depth' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_separating_depth
end ILGTower.HighDegreePartialIdentification

namespace ILGTower.PartialFrameFinalAssembly
/-- info: 'ILGTower.PartialFrameFinalAssembly.lineWLTowerStatement_of_growth_whitney' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms lineWLTowerStatement_of_growth_whitney
end ILGTower.PartialFrameFinalAssembly

namespace ILGTower.PartialFrameFinalAssembly
/-- info: 'ILGTower.PartialFrameFinalAssembly.exists_separating_depth_of_growth_whitney' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_separating_depth_of_growth_whitney
end ILGTower.PartialFrameFinalAssembly

namespace ILGTower.RegularDepthHierarchy
/-- info: 'ILGTower.RegularDepthHierarchy.lineGraph_closed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms lineGraph_closed
end ILGTower.RegularDepthHierarchy

namespace ILGTower.RegularIdentification
/-- info: 'ILGTower.RegularIdentification.isomorphic_of_allDepth_of_whitney' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic_of_allDepth_of_whitney
end ILGTower.RegularIdentification

namespace ILGTower.RegularIdentification
/-- info: 'ILGTower.RegularIdentification.strictHierarchy_of_whitney_survivors' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms strictHierarchy_of_whitney_survivors
end ILGTower.RegularIdentification

namespace ILGTower.Neural.GraphAdapter
/-- info: 'ILGTower.Neural.GraphAdapter.rootTop_iff_cumulative' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms rootTop_iff_cumulative
end ILGTower.Neural.GraphAdapter

namespace ILGTower.Neural.GraphAdapter
/-- info: 'ILGTower.Neural.GraphAdapter.exists_separating_encoder_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exists_separating_encoder_iff
end ILGTower.Neural.GraphAdapter

namespace ILGTower.Neural.FiniteQuotient
/-- info: 'ILGTower.Neural.FiniteQuotient.sum_eq_weighted_fibers' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms sum_eq_weighted_fibers
end ILGTower.Neural.FiniteQuotient

namespace ILGTower.Neural.FiniteQuotient
/-- info: 'ILGTower.Neural.FiniteQuotient.denseStep_eq_quotientStep' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms denseStep_eq_quotientStep
end ILGTower.Neural.FiniteQuotient

namespace ILGTower.Neural.FiniteQuotient
/-- info: 'ILGTower.Neural.FiniteQuotient.pairReadout_eq_weightedReadout' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms pairReadout_eq_weightedReadout
end ILGTower.Neural.FiniteQuotient

namespace ILGTower.Neural.LayerNormalization
/-- info: 'ILGTower.Neural.LayerNormalization.decode_zero_anchor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms decode_zero_anchor
end ILGTower.Neural.LayerNormalization

namespace ILGTower.Neural.LayerNormalization
/-- info: 'ILGTower.Neural.LayerNormalization.decode_zero_one_anchors' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms decode_zero_one_anchors
end ILGTower.Neural.LayerNormalization

namespace ILGTower.Neural.LayerNormalization
/-- info: 'ILGTower.Neural.LayerNormalization.decode_finite_code' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms decode_finite_code
end ILGTower.Neural.LayerNormalization

namespace ILGTower.Neural.UniversalAdapter
/-- info: 'ILGTower.Neural.UniversalAdapter.rootTop_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms rootTop_iff
end ILGTower.Neural.UniversalAdapter

namespace ILGTower.Neural.UniversalAdapter
/-- info: 'ILGTower.Neural.UniversalAdapter.connectedOrder_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms connectedOrder_iff
end ILGTower.Neural.UniversalAdapter

namespace ILGTower.Neural.UniversalAdapter
/-- info: 'ILGTower.Neural.UniversalAdapter.orderTop_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms orderTop_iff
end ILGTower.Neural.UniversalAdapter

namespace ILGTower.Neural.UniversalAdapter
/-- info: 'ILGTower.Neural.UniversalAdapter.topOnly_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms topOnly_iff
end ILGTower.Neural.UniversalAdapter

namespace ILGTower.ConnectedOrderCriterion
/-- info: 'ILGTower.ConnectedOrderCriterion.isomorphic_path_of_empty_iterate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic_path_of_empty_iterate
end ILGTower.ConnectedOrderCriterion

namespace ILGTower.ConnectedOrderCriterion
/-- info: 'ILGTower.ConnectedOrderCriterion.cumulativeThreeWLEquivalent_iff_order_and_top' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms cumulativeThreeWLEquivalent_iff_order_and_top
end ILGTower.ConnectedOrderCriterion

namespace ILGTower.Neural.GraphAdapter
/-- info: 'ILGTower.Neural.GraphAdapter.orderTop_iff_cumulative' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms orderTop_iff_cumulative
end ILGTower.Neural.GraphAdapter

/-! History interpretation, hard prefixes, adapter consequences and complexity. -/

/-- info: 'ILGTower.Counting.LineInterpretation.realizes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Counting.LineInterpretation.realizes

/-- info: 'ILGTower.Counting.equivalent_tagged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Counting.equivalent_tagged

/-- info: 'ILGTower.Counting.OttoInterpretationTransfer.all' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Counting.OttoInterpretationTransfer.all

/-- info: 'ILGTower.Counting.graphEquivalent_complement_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Counting.graphEquivalent_complement_iff

/-- info: 'ILGTower.HardPrefixes.counting_pullback' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.HardPrefixes.counting_pullback

/-- info: 'ILGTower.HardPrefixes.cumulative_equivalent_of_counting' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.HardPrefixes.cumulative_equivalent_of_counting

/-- info: 'ILGTower.HardPrefixes.exists_cubic_hard_prefix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.HardPrefixes.exists_cubic_hard_prefix

/-- info: 'ILGTower.HardPrefixes.strict_hierarchy' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.HardPrefixes.strict_hierarchy

/-- info: 'ILGTower.ConnectedDepthHierarchy.level_equivalent_of_succ' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.ConnectedDepthHierarchy.level_equivalent_of_succ

/-- info: 'ILGTower.ConnectedDepthHierarchy.strict_hierarchy' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.ConnectedDepthHierarchy.strict_hierarchy

/-- info: 'ILGTower.Neural.GraphAdapter.universal_identification' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.GraphAdapter.universal_identification

/-- info: 'ILGTower.Neural.GraphAdapter.strict_depth_improvement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.GraphAdapter.strict_depth_improvement

/-- info: 'ILGTower.Neural.GraphAdapter.connected_universal_identification' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.GraphAdapter.connected_universal_identification

/-- info: 'ILGTower.Neural.GraphAdapter.connected_strict_depth_improvement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.GraphAdapter.connected_strict_depth_improvement

/-- info: 'ILGTower.Complexity.regular_order_product' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.regular_order_product

/-- info: 'ILGTower.Complexity.bounded_order_product' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.bounded_order_product

/-- info: 'ILGTower.Complexity.regular_cumulative_cubic_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.regular_cumulative_cubic_bound

/-- info: 'ILGTower.Complexity.lineOrder_two_mean_variance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.lineOrder_two_mean_variance

/-- info: 'ILGTower.Complexity.lineOrder_three_of_same_degreeProfile' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.lineOrder_three_of_same_degreeProfile

/-- info: 'ILGTower.Complexity.fwlReads_eq_card' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.fwlReads_eq_card

/-- info: 'ILGTower.Complexity.fengReads_eq_card' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.fengReads_eq_card

/-- info: 'ILGTower.Complexity.feng_full_arity_binary_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.feng_full_arity_binary_bound

/-- info: 'ILGTower.Complexity.exists_unbounded_first_separation_cost' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Complexity.exists_unbounded_first_separation_cost

/-- info: 'ILGTower.Counting.threeWL_complement_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Counting.threeWL_complement_iff
