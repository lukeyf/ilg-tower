# Paper-to-Lean theorem map

Declaration names below are relative to `ILGTower`, unless explicitly
prefixed by `ILGProof`. Import `ILGTower`; inspect statements with `#check`
and proof dependencies with `#print axioms`.

## Main claims

| Paper claim | Declaration | Formal scope |
| --- | --- | --- |
| Universal graph identification | `PartialFrameFinalAssembly.lineWLTowerStatement_of_growth_whitney` | Conditional on Hartke–Higgins eventual growth and connected Whitney reconstruction; the high-degree construction and component assembly are proved internally. |
| Finite separating depth | `PartialFrameFinalAssembly.exists_separating_depth_of_growth_whitney` | Same two external inputs; the depth may depend on the pair. |
| High-degree identification | `HighDegreePartialIdentification.isomorphic_of_connected_minDegree_five_allDepth` | Unconditional for connected finite graphs of minimum degree at least five. |
| Endpoint sufficiency | `EndpointSignatureCriterion.cumulativeThreeWLEquivalent_iff_root_and_top` | Unconditional, including disconnected graphs and disappearing paths. |
| Connected order/top criterion | `ConnectedOrderCriterion.cumulativeThreeWLEquivalent_iff_order_and_top` | Unconditional for connected graphs, including paths, triangles, and claws. |
| Top signature plus path/claw counts | `EndpointSignatureCriterion.cumulativeThreeWLEquivalent_iff_top_and_rootLossLedger` | Unconditional. |
| Strict depth hierarchy | `RegularIdentification.strictHierarchy_of_whitney_survivors` | Conditional on Whitney reconstruction and nonisomorphic regular witnesses surviving each finite depth. No external growth premise. |
| Arbitrarily long hard prefixes | No complete declaration | Counting-logic interpretation and CFI witnesses remain outside Lean. |
| Root/top line graph adapter | `Neural.GraphAdapter.rootTop_iff_cumulative` | Proved from family-level 3-WL equivalence; the graph endpoint theorem is supplied internally. |
| Existence of separating parameters | `Neural.GraphAdapter.exists_separating_encoder_iff` | Proved; existential, not a guarantee for every network in the family. |
| Connected order/top adapter | `Neural.GraphAdapter.orderTop_iff_cumulative` | Proved from family-level 3-WL equivalence and a nonempty parameter family; the connected graph criterion is supplied internally. |
| Weighted compressed execution | `Neural.FiniteQuotient.denseStep_eq_quotientStep`, `pairReadout_eq_weightedReadout` | Exact finite regrouping; not floating-point or implementation verification. |
| Layer normalization | `Neural.LayerNormalization.decode_zero_anchor`, `decode_zero_one_anchors`, `decode_finite_code` | Algebraic decoder identities only; not the full finite-network interpolation theorem. |

## Main proof components

| Component | Declaration |
| --- | --- |
| Separate-coordinate 3-WL backward transfer | `ILGProof.BackwardTransfer.backwardTransfer_stableSeparateCoordinateThreeWL` |
| Empty iterates of connected graphs | `ConnectedOrderCriterion.isomorphic_path_of_empty_iterate` |
| Exact all-graph one-step criterion | `AllGraphBackwardTransfer.threeWLEquivalent_iff_loss_counts_of_line` |
| Shared even/odd endpoint frames | `Algebra.HighDegreePhysicalEndpointFrame.exists_jointFrames` |
| Partial-coordinate extension | `Algebra.PartialCoordinateExtension.exists_jointPreFrames` |
| Finite prescribed-tuple construction | `HighDegreePartialIdentification.exists_prescribedTuple_state` |
| Isomorphism extraction | `HighDegreePartialIdentification.JointState.isomorphic` |
| Growth from a nonempty degree-three iterate | `ProlificGrowthReduction.minimumDegreeTendsToInfinity_iff_eventuallyConnectedMinDegreeThree` |
| Inverse-line reconstruction at minimum degree five | `HighDegreeLineRoot.FiniteSimpleGraph.isomorphic_of_lineGraph_isomorphic` |
| Regular-domain identification | `RegularIdentification.isomorphic_of_allDepth_of_whitney` |
| Line closure of the regular domain | `RegularDepthHierarchy.lineGraph_closed` |
| Finite weighted sums | `Neural.FiniteQuotient.sum_eq_weighted_fibers` |

`LineWLTowerStatement` defines the unrestricted target proposition; it is
not an unconditional theorem. Its conditional inhabitant is the first
entry above. The two external classical statements are ordinary theorem
arguments, never custom axioms.

The pinned mathlib supplies line graphs and transport of an existing graph
isomorphism to line graphs. It does not supply Whitney's inverse theorem,
Hartke–Higgins growth, or the CFI construction. The vendored backward-transfer
result concludes WL equivalence, not root isomorphism, and cannot substitute
for Whitney reconstruction.

Coherent-term realization is noncomputable. The formalization gives no
term-generation algorithm or term-size bound. The comparisons with higher
WL dimensions and `(2,t)`-FWL, structural cost identities, and complementation
results are paper proofs and computational evidence outside Lean.
