# Line-WL Tower theorem: Lean declaration index

This file separates what the Lean kernel currently checks from the final
unrestricted target.  Fully qualified declaration names can be passed to
`#check`, `#print`, or `#print axioms`.

## Checked tower infrastructure

| Mathematical role | Declaration | Source | Status |
| --- | --- | --- | --- |
| Packaged finite simple graph | `ILGTower.FiniteSimpleGraph` | `ILGTower/Graph/IteratedLineGraph.lean` | Definition |
| One line step | `ILGTower.FiniteSimpleGraph.lineGraph` | same | Definition using mathlib's `SimpleGraph.lineGraph` |
| Depth-`r` line graph | `ILGTower.FiniteSimpleGraph.iteratedLineGraph` | same | Definition |
| Additive iteration law | `ILGTower.FiniteSimpleGraph.iteratedLineGraph_add` | same | Proved |
| Isomorphism survives every depth | `ILGTower.FiniteSimpleGraph.Isomorphic.iteratedLineGraph` | same | Proved |
| Exact line-degree formula and connectivity transfer | `ILGTower.LineGeometry.lineGraph_degree_mk`, `ILGTower.LineGeometry.lineGraph_connected` | `ILGTower/Graph/LineGeometry.lean` | Proved |
| Explicit iterated minimum-degree lower bound | `ILGTower.DegreeGrowth.pow_mul_minDegree_sub_two_add_two_le_iteratedLineGraph_minDegree` | `ILGTower/Graph/DegreeGrowth.lean` | Proved, with nonempty-edge hypotheses at every used level |
| Stable paper-3-WL equivalence | `ILGTower.ThreeWLEquivalent` | `ILGTower/Theorem/Statement.lean` | Definition backed by the vendored exact stable-signature model |
| Exact-depth predicate | `ILGTower.LevelThreeWLEquivalent` | same | Definition |
| Cumulative predicate | `ILGTower.CumulativeThreeWLEquivalent` | same | Definition |
| Every-depth predicate | `ILGTower.AllDepthThreeWLEquivalent` | same | Definition |
| All-depth/cumulative equivalence | `ILGTower.allDepthThreeWLEquivalent_iff_all_cumulative` | same | Proved |
| One-step backward transfer for Whitney-general roots | `ILGTower.threeWLEquivalent_of_lineGraph_of_whitneyGeneral` | same | Proved by the vendored zero-placeholder Theorem 1 |
| Backward transfer at arbitrary line depth | `ILGTower.levelThreeWLEquivalent_of_succ_of_whitneyGeneral` | same | Proved |
| Finite repeated backward transfer under Whitney-generality at every earlier level | `ILGTower.threeWLEquivalent_of_level_of_all_whitneyGeneral` | same | Proved; conclusion is root paper-3-WL equivalence, not isomorphism |
| Full-width tuple completeness | `ILGTower.WL.nonempty_graphIso_of_fullWidth_roundZero_signature_eq` | `ILGTower/WL/TupleCompleteness.lean` | Proved; at arity equal to graph order, round zero already reconstructs an isomorphism |
| Finite descending perfect-match compactness | `ILGTower.NestedMatching.exists_perfectMatching_all_levels` | `ILGTower/Combinatorics/NestedMatching.lean` | Proved |
| Normalized multiplication through a finite block quotient | `ILGTower.Algebra.BlockQuotient.inflate_mul_normalized` | `ILGTower/Algebra/BlockQuotient.lean` | Proved for nonuniform finite fibres |
| Exact centre-fibre size | `ILGTower.Algebra.CenterBlockInflation.centerFiberSize_eq_choose` | `ILGTower/Algebra/CenterBlockInflation.lean` | Proved: the fibre over `u` has size `choose(degree(u), 2)` |
| Concrete centre-block normalized multiplication | `ILGTower.Algebra.CenterBlockInflation.centerInflate_mul_normalized` | same | Proved under minimum degree two, with reciprocal nonuniform fibre sizes |
| Root adjacency as an inflated root matrix | `ILGTower.Algebra.CenterBlockInflation.centerBlockSpreadSupportMatrix_eq_centerInflate` | same | Proved under minimum degree two |
| Recursive even-level root projection | `ILGTower.NestedCenterBlocks.rootCenter` | `ILGTower/Graph/NestedCenterBlocks.lean` | Defined on the dependent carriers `L^(2m)(G)` |
| Nested same-root parabolic | `ILGTower.NestedCenterBlocks.sameRootParabolic_eq_rootInflate_one` | same | Proved as direct root-block inflation |
| All-even-depth normalized block algebra | `ILGTower.NestedCenterBlocks.rootInflate_mul_normalized`, `ILGTower.NestedCenterBlocks.rootInflate_injective` | same | Proved under explicit per-level minimum-degree-two hypotheses |
| Exact one-line forward incidence | `ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_apply_eq_endpointPairSum` | `ILGTower/Algebra/ForwardIncidence.lean` | Proved: `Bᵀ M B` is the four-endpoint-pair sum |
| Predicate endpoint-path count and value-four selector | `ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_predicateMatrix_apply`, `ILGTower.Algebra.ForwardIncidence.forwardIncidenceLift_predicateMatrix_eq_four_iff` | same | Proved exactly |
| Honest forward-incidence naturality boundary | `ILGTower.Algebra.ForwardIncidence.IncidenceRelabeling.forwardIncidenceLift_reindexRootMatrix_apply`, `ILGTower.Algebra.ForwardIncidence.BasisAlgebraBridge.map_forwardIncidenceLift_of_relabeling` | same | Proved only with an explicit incidence relabeling, color compatibility, and source coherent membership; no bare provenance claim |
| Dependent ancestry product on `L^r(G)` | `ILGTower.Algebra.IteratedForwardIncidence.ancestryMatrix`, `ILGTower.Algebra.IteratedForwardIncidence.sum_ancestryMatrix_column` | `ILGTower/Algebra/IteratedForwardIncidence.lean` | Defined on actual line carriers; nonnegative column mass is exactly `2^r` |
| Exact iterated forward-lift recurrence | `ILGTower.Algebra.IteratedForwardIncidence.iteratedForwardLift_succ` | same | Proved as `C_(r+1)^T M C_(r+1) = B_r^T(C_r^T M C_r)B_r` |
| Existential coherent-term realization | `ILGTower.Algebra.CoherentTermRealization.exists_matrixEval_eq_of_mem_graphStableCoherentAlgebra`, `ILGTower.Algebra.CoherentTermRealization.exists_matrixEval_eq_of_mem_realizedGraphStableRoundCoherentAlgebra` | `ILGTower/Algebra/CoherentTermRealization.lean` | Proved for graph-generated stable coherent algebras, including any supplied stabilization proof; existential and noncomputable, with no synthesis or size bound |
| Recovered coherent-term root element | `ILGTower.Algebra.RecoveredCoherentTermElement.exists_recoveredCoherentTermElement` | `ILGTower/Algebra/RecoveredCoherentTermElement.lean` | Proved in every residual context: any fixed coherent syntax term is bundled into the recovered left root algebra and its `Omega` image is the same term evaluated on the right; arbitrary entrywise nodes are handled by the checked stable relation-basis bridge |
| Recovered shared forward-incidence term | `ILGTower.Algebra.RecoveredForwardIncidenceTerm.exists_recoveredCompressionTerm`, `ILGTower.Algebra.RecoveredForwardIncidenceTerm.exists_recoveredForwardIncidenceTerm` | `ILGTower/Algebra/RecoveredForwardIncidenceTerm.lean` | Proved inside the full residual context: one square term realizes synchronized recovered compressions, and at `none/none` the two evaluations are `B_G^T Z B_G` and `B_H^T Omega(Z) B_H`; this is not arbitrary forward-incidence naturality under a bare bridge |
| Shared exact-distance first-forward-lift term | `ILGTower.Algebra.RecoveredExactDistanceTerm.exists_exactDistanceForwardIncidenceTerm`, `ILGTower.Algebra.RecoveredExactDistanceTerm.exists_oddExactDistanceForwardIncidenceTerm` | `ILGTower/Algebra/RecoveredExactDistanceTerm.lean` | Proved at every distance in a residual context by transported root-profile cells; connectedness converts the two natural-distance matrices to reachable `Exact`, yielding exactly the same supplied-term equations used by the odd selector on G and H |
| Coherent exact-distance layers | `ILGTower.Algebra.DistanceTerm.exactTerm_matrix`, `ILGTower.Algebra.DistanceTerm.exactTerm_matrix_eq_rootDistanceMatrix` | `ILGTower/Algebra/DistanceTerm.lean` | Proved by finite square syntax; disconnected pairs are handled through actual walk reachability rather than the natural-distance zero convention |
| Square even-depth ancestry compiler | `ILGTower.Algebra.EvenForwardAncestryTerm.evenAncestryLiftTerm_matrix`, `ILGTower.Algebra.EvenForwardAncestryTerm.BasisAlgebraBridge.map_evenAncestryLiftTerm` | `ILGTower/Algebra/EvenForwardAncestryTerm.lean` | Proved under the strict degree-five prefix: the square term is exactly `C_(2m)^T M C_(2m)` on the dependent carrier and transports without rectangular provenance data |
| Raw odd-depth ancestry factorization | `ILGTower.Algebra.OddForwardAncestry.oddHistoryEquiv`, `ILGTower.Algebra.OddForwardAncestry.oddAncestryMatrix_eq_firstIncidence_mul_evenAncestry`, `ILGTower.Algebra.OddForwardAncestry.evenAncestryLiftTerm_realizes_oddIteratedForwardLift` | `ILGTower/Algebra/OddForwardAncestry.lean` | Proved on an explicit carrier `L^(2m+1)(G)`: `C_(2m+1)^G = B_G C_(2m)^(L(G))`, and a supplied square term for `B_G^T M B_G` feeds the line-rooted even compiler under its strict degree-five prefix; existence/sharing of that supplied term is a separate recovered-context theorem |
| Supplied-term odd shortest-path selector | `ILGTower.OddShortestPathSelector.oddSaturationScoreTerm_diag_pos_iff_isOddSaturated`, `ILGTower.OddShortestPathSelector.oddSaturationSelectorTerm_matrix`, `ILGTower.OddShortestPathSelector.oddSaturationSelectorTerm_zero_matrix` | `ILGTower/WL/OddShortestPathSelector.lean` | Proved under the supplied reachable-`Exact` first-lift equation and `Prefix G.lineGraph m 5`: the masked nonzero selector is exactly odd shortest-path saturation; at `m=0` it is identity although the raw ordered-pair score is two; no q-existence or bridge claim occurs in this module |
| Saturated odd-parent windows | `ILGTower.OddHistoryWindows.oddRootSupport_eq_parentSupport_union`, `ILGTower.OddHistoryWindows.exists_shortestPath_parent_window_alignment_of_isOddSaturated` | `ILGTower/Graph/OddHistoryWindows.lean` | Proved at every `m` without degree or global connectedness: the two literal depth-`2m` parents cover the odd support and, under saturation, are exactly the two consecutive shortest-path windows up to swapping the chosen `Sym2.out` order |
| Odd two-window stencil cancellation | `ILGTower.OddPathStencil.windowRow_oddPathStencil`, `ILGTower.OddPathStencil.real_windowRow_oddPathStencil_apply` | `ILGTower/Combinatorics/OddPathStencil.lean` | Proved over arbitrary walks with no shortestness or bound assumptions: the two shifted width-`2m` alternating rows cancel internally and leave the two outer indicators, including `m=0` and repeated-vertex multiplicities |
| Current-even/odd-line carrier transport | `ILGTower.Algebra.OddCurrentLineTransport.oddLevel_eq_evenLevel_lineGraph`, `ILGTower.Algebra.OddCurrentLineTransport.currentOddRow_gram`, `ILGTower.Algebra.OddCurrentLineTransport.exists_recoveredCurrentOddTerm` | `ILGTower/Algebra/OddCurrentLineTransport.lean` | Proved through an explicit packaged-graph cast: `Bᵀ A` sandwiches on the recursive odd carrier are pulled back square forward lifts, and a current-level residual context recovers the square lift without transporting a rectangular incidence matrix |
| Normalized odd endpoint Gram | `ILGTower.OddEndpointGram.oddEndpointRowMatrix_apply_of_geodesic`, `ILGTower.OddEndpointGram.oddEndpointGramMatrix_eq_two_iff_unordered_endpoints` | `ILGTower/WL/OddEndpointGram.lean` | Proved under `Prefix G m 5`: the two aligned even alternating parent rows cancel to the outer root endpoints, `Bᵀ(V D Vᵀ)B` counts their overlap, and value two is equality of unordered endpoint pairs uniformly including `m=0` |
| Supplied-term completed odd endpoint parabolic | `ILGTower.OddEndpointParabolic.oddEndpointParabolicTerm_matrix`, `ILGTower.OddEndpointParabolic.completedOddSameEndpoints_equivalence` | `ILGTower/WL/OddEndpointParabolic.lean` | Proved under separate line-rooted and even-rooted prefixes plus exact supplied distance/Gram equations: `valueSelector 2 (S qGram S) + (I-S)` represents a global equivalence; no zero-depth branch, term existence, or provenance claim occurs in this module |
| Recovered odd endpoint Gram and parabolic terms | `ILGTower.Algebra.RecoveredOddEndpointGramTerm.exists_recoveredOddEndpointGramTerm`, `ILGTower.Algebra.RecoveredOddEndpointCompiler.exists_recoveredAlternatingGramElement`, `ILGTower.Algebra.RecoveredOddEndpointCompiler.exists_recoveredOddEndpointParabolicTerm_of_prefixes` | `ILGTower/Algebra/RecoveredOddEndpointGramTerm.lean`, `ILGTower/Algebra/RecoveredOddEndpointCompiler.lean` | Proved from explicit root and current-even residual contexts plus the four finite prefixes: generic recovered coherent-term packaging constructs the alternating-Gram element and discharges the earlier `Z`/`Omega(Z)` inputs, yielding one coherent syntax term for the completed odd endpoint relation on both odd carriers; construction of the residual contexts themselves is not asserted |
| Compact root support of a line history | `ILGTower.LineHistorySupport.card_rootSupport_le_succ`, `ILGTower.LineHistorySupport.rootSupport_induce_connected` | `ILGTower/Graph/LineHistorySupport.lean`, `ILGTower/Graph/LineHistoryConnected.lean` | Proved: depth-`r` support is connected and has at most `r+1` vertices |
| Shortest-path saturation | `ILGTower.LineHistorySupport.exists_shortestPath_support_eq_rootSupport`, `ILGTower.LineHistorySupport.exists_support_pair_dist_eq_depth_iff_exists_shortestPath` | `ILGTower/Graph/ShortestPathHistory.lean` | Proved: a distance-`r` endpoint pair forces the whole footprint to be exactly a shortest path |
| Simple-path-to-history coverage | `ILGTower.GeodesicHistoryCoverage.exists_levelHistory_rootSupport_eq_walkSupport`, `ILGTower.GeodesicHistoryCoverage.exists_evenHistory_evenRootSupport_eq_walkSupport` | `ILGTower/Graph/GeodesicHistoryCoverage.lean` | Proved by an explicit recursive construction on the genuine dependent carriers: every simple length-`r` root walk is the exact support of a depth-`r` history; no shortestness or degree hypothesis is needed |
| Ancestry-sandwich shortest-path selector | `ILGTower.ShortestPathCover.relationScore_pos_iff`, `ILGTower.ShortestPathCover.selectorMatrix_apply_eq_one_iff_shortestPath` | `ILGTower/Graph/ShortestPathCover.lean` | Exact semantic selector for a directed root relation concentrated at distance `r`; coherent membership and bridge transport of the rectangular ancestry sandwich are deliberately not asserted |
| Recursive-even/literal-history adapter | `ILGTower.EvenHistoryWindows.evenHistoryEquiv`, `ILGTower.EvenHistoryWindows.exists_shortestPath_support_eq_evenRootSupport` | `ILGTower/Graph/EvenHistoryWindows.lean` | Proved: even carriers are identified with literal depth-`2m` histories and inherit compact shortest-path saturation |
| Exact two-step support window | `ILGTower.EvenHistoryWindows.rootSupport_levelWindow`, `ILGTower.EvenHistoryWindows.evenRootSupport_succ_window` | same | Proved: successor support is exactly source union centre union target; this union statement deliberately forgets order and multiplicity |
| Shortest-path distance-coordinate windows | `ILGTower.ShortestPathInterval.image_dist_pathWindow_eq_Icc`, `ILGTower.ShortestPathInterval.pathWindow_start_injective` | `ILGTower/Graph/ShortestPathInterval.lean` | Proved: path windows transport exactly to integer intervals, preserving the set-difference counts needed for rigidity |
| Saturated consecutive-window alignment | `ILGTower.SaturatedWindowAlignment.exists_shortestPath_window_alignment` | `ILGTower/Graph/SaturatedWindowAlignment.lean` | Proved at every depth: centre is the middle window and outer histories are the side windows up to swap; depth zero uses actual centre/outer adjacency rather than the false abstract singleton claim |
| Coherent entrywise functional calculus | `ILGTower.Algebra.CoherentFunctionalCalculus.basisLinearEquiv_entrywiseMap` | `ILGTower/Algebra/CoherentFunctionalCalculus.lean` | Proved; noncomputable semantic calculus |
| Transport of finite-depth coherent expressions | `ILGTower.Algebra.CoherentTerm.BasisAlgebraBridge.map_eval` | `ILGTower/Algebra/CoherentTerm.lean` | Proved; arbitrary entrywise functions are oracle payloads, not an effective syntax claim |
| Canonical root-centre fibres in `L²(G)` | `ILGTower.LineTwoCenter.centerFiberEquivIncidentEdgeTwoSubset` | `ILGTower/Graph/LineTwoCenter.lean` | Proved |
| Exact four-common-neighbour/Kneser characterization | `ILGTower.KneserCenterRelation.fourCommonNeighbor_iff_disjoint_and_same_center` | `ILGTower/Graph/KneserCenterRelation.lean` | Proved |
| Degree-five centre-fibre closure | `ILGTower.KneserCenterRelation.reflexiveSquare_iff_same_center` | same | Proved |
| All-distance endpoint-stencil recurrence | `ILGTower.EndpointStencil.state_closed_form`, `ILGTower.EndpointStencil.odd_endpoint_closed_form` | `ILGTower/Combinatorics/EndpointStencil.lean` | Proved algebraically; does not assert that the graph carriers exist |
| Exact path-stencil evaluator | `ILGTower.PathStencilEvaluator.real_windowRow_endpointStep_oneTwoOne`, `ILGTower.PathStencilEvaluator.real_windowRow_alternatingStep` | `ILGTower/Combinatorics/PathStencilEvaluator.lean` | Proved on arbitrary-base shortest-path windows, with width-zero endpoint multiplicity and even reversal invariance |
| Root adjacency as the `E A E` centre quotient | `ILGTower.CenterQuotientMediator.centerBlockSpreadSupport_iff_root_adj` | `ILGTower/Graph/CenterQuotientMediator.lean` | Proved under minimum degree at least two |
| Coherent degree-five centre parabolic | `ILGTower.HighDegreeCenter.centerParabolicElement_coe_sameCenter` | `ILGTower/WL/HighDegreeCenter.lean` | Proved and transported by the stable basis bridge |
| Coherent root-adjacency quotient mediator | `ILGTower.HighDegreeCenterQuotient.centerAdjacencyMediatorElement_coe_rootAdjacencyLift` | `ILGTower/WL/HighDegreeCenterQuotient.lean` | Proved under minimum degree five and transported by the stable basis bridge |
| Exact second-line arm geometry | `ILGTower.CenterArmGeometry.centerArmMaskedMatrix_pos_iff_outer_of_degree_five` | `ILGTower/Graph/CenterArmGeometry.lean` | Proved; the masked `A E` support is exactly the two outer-endpoint centre fibres |
| Coherent two-arm relation | `ILGTower.CenterArmRelation.centerArmElement_coe` | `ILGTower/WL/CenterArmRelation.lean` | Proved under minimum degree five and transported by the stable basis bridge |
| Structural coherent centre compiler | `ILGTower.Algebra.CenterTermInflation.centerInflateTerm_matrix`, `ILGTower.Algebra.CenterTermInflation.BasisAlgebraBridge.map_centerInflateTerm` | `ILGTower/Algebra/CenterTermInflation.lean` | Exact centre-block matrix semantics under minimum degree five, with a reciprocal nonuniform normalizer inserted at every ordinary product; syntactic bridge transport is unconditional |
| Exact irregular arm transfer | `ILGTower.Algebra.CenterArmTransfer.centerArmTransferMatrix_apply`, `ILGTower.Algebra.CenterArmTransfer.centerArmTransferTerm_matrix` | `ILGTower/Algebra/CenterArmTransfer.lean` | Proved for high-degree irregular roots: `(2I+PD)ι(M)` gives outer-centre-outer row weights `1,2,1`, with fibrewise normalization |
| Fixed-depth endpoint term recurrence | `ILGTower.EvenEndpointTerms.endpoint_succ`, `ILGTower.EvenEndpointTerms.BasisAlgebraBridge.map_evenEndpointTerm` | `ILGTower/WL/EvenEndpointTerms.lean` | Proved as finite coherent syntax and transported at every fixed even depth; its graph interpretation is supplied by the separately checked history-window and geodesic-semantics modules |
| Actual-carrier endpoint row recurrence | `ILGTower.EvenEndpointRowRecurrence.endpointMatrix_succ_apply`, `ILGTower.EvenEndpointRowRecurrence.alternatingMatrix_succ_apply` | `ILGTower/WL/EvenEndpointRowRecurrence.lean` | Proved pointwise on the literal dependent carriers `L^(2m)(G)` under the local degree-five hypothesis; the recurrence module itself is algebraic, and the separate geodesic-semantics theorem identifies its saturated rows |
| Endpoint and alternating geodesic semantics | `ILGTower.EvenEndpointGeodesicSemantics.endpoint_alternatingMatrix_apply_of_geodesic`, `ILGTower.EvenEndpointGeodesicSemantics.endpointMatrix_apply_of_geodesic` | `ILGTower/WL/EvenEndpointGeodesicSemantics.lean` | Proved simultaneously under the strict high-degree prefix: endpoint rows are exactly the two root endpoint indicators and alternating rows are the signed saturated-path rows |
| Arbitrary-history endpoint support containment | `ILGTower.EvenEndpointSupport.endpoint_alternatingMatrix_ne_zero_imp_mem_evenRootSupport` | `ILGTower/WL/EvenEndpointSupport.lean` | Proved without saturation: every nonzero endpoint/alternating coefficient projects into the row history's actual root support; no converse or nonsaturated coefficient formula is claimed |
| Normalized endpoint-row Gram | `ILGTower.EvenEndpointGram.endpointGramTerm_matrix`, `ILGTower.EvenEndpointGram.endpointGramMatrix_eq_two_iff_unordered_endpoints`, `ILGTower.EvenEndpointGram.endpointGramMatrix_zero` | `ILGTower/WL/EvenEndpointGram.lean` | Coherent term and exact matrix semantics proved; value two means equal unordered endpoints only for two explicitly saturated positive-depth rows, while depth zero is `4I`; the later saturation/completion module supplies the global parabolic |
| Global even shortest-path selector | `ILGTower.EvenShortestPathSelector.evenSaturationSelectorTerm_matrix`, `ILGTower.EvenShortestPathSelector.BasisAlgebraBridge.map_evenSaturationSelectorTerm` | `ILGTower/WL/EvenShortestPathSelector.lean` | Proved under the strict degree-five prefix by the square exact-distance ancestry score; the diagonal selector is exact at every depth, including identity at depth zero |
| Completed unordered-endpoint parabolic | `ILGTower.EvenEndpointParabolic.endpointParabolicTerm_matrix`, `ILGTower.EvenEndpointParabolic.completedSameEndpoints_equivalence`, `ILGTower.EvenEndpointParabolic.BasisAlgebraBridge.map_endpointParabolicTerm` | `ILGTower/WL/EvenEndpointParabolic.lean` | Proved globally on the even carrier: saturated histories share a class exactly by unordered geodesic endpoints, nonsaturated histories are singleton classes, and depth zero is equality |
| Saturated endpoint/root-centre incidence | `ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_apply_of_geodesic`, `ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_zero`, `ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_row_const`, `ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_column_const`, `ILGTower.EvenEndpointIncidence.endpointIncidenceMatrix_normalized_rowSum` | `ILGTower/WL/EvenEndpointIncidence.lean` | Proved under the strict degree-five prefix: saturated rows are the two endpoint indicators, depth zero is `2I`, and the square masked term is constant on completed-endpoint row classes and same-root column classes; its normalized same-root-class incidence mass is two or zero, but it constructs no quotient type, orientation, or block identification |
| Nested coherent root-block compiler | `ILGTower.Algebra.RootTermInflation.rootInflateTerm_matrix`, `ILGTower.Algebra.RootTermInflation.rootNormalizerTerm_matrix` | `ILGTower/Algebra/RootTermInflation.lean` | Proved at every even depth under the strict degree-five prefix, including the reciprocal normalizer of nonuniform composite fibres and syntactic bridge transport |

The reused proof is
`ILGProof.BackwardTransfer.backwardTransfer_stableSeparateCoordinateThreeWL`.
It proves the one-step implication for finite connected roots excluding the
triangle/claw Whitney ambiguity.  Its complete proof source, 3-WL/2-FWL
arity bridge, and trust audit are vendored under `ILGProof/`.

## Formal target

`ILGTower.LineWLTowerStatement` has type `Prop` and expands to:

> For every pair of finite simple graphs, paper-3-WL equivalence at every
> finite iterated-line-graph depth implies that the root graphs are
> isomorphic.

This is currently a **definition of the theorem statement only**.  There is
no theorem of this type, no `sorry`, and no custom axiom standing in for one.

## Remaining proof boundary

A complete formal proof must still turn the checked even endpoint parabolic
and unoriented incidence into the deeper tuple-frame compiler, then add the
global graph reduction.  Simple-path-to-history coverage, raw odd ancestry,
the residual shared exact-distance base term, and supplied-term odd saturation
are now checked.  The remaining major stages are:

1. combine the checked shared odd base equations with the two line-rooted
   prefix hypotheses, build odd endpoint semantics, orient both parity
   incidences, align common anchors and padding/tag carriers, and construct
   the tuple-frame quotient without assuming a quotient-block bijection from
   row/column constancy alone;
2. a checked finite-top implication from paper-3-WL on a sufficiently deep
   line graph to full-width tuple equivalence of a high-degree connected root;
3. eventual high-degree reduction and inverse line-graph descent; and
4. stable pair-refinement transport of connected-component multiplicities,
   isolated vertices, triangle/claw ambiguity, and component matching.

The existing one-step backward theorem is a substantial reusable component,
but it cannot by itself prove the target: repeated backward transfer yields
root 3-WL equivalence, while the target conclusion is root **isomorphism**.

## Trust and build audit

`ILGTowerAudit.lean` checks the expected axiom footprints of the checked
tower lemmas.  `ILGProofAudit.lean` performs the corresponding audit for the
vendored foundation.  The only allowed nonconstructive foundations appearing
in headline proofs are Lean's standard `propext`, `Classical.choice`, and
`Quot.sound`.
