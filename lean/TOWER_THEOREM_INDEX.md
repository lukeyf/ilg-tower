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
| Strict depth hierarchy | `ConnectedDepthHierarchy.strict_hierarchy`, `HardPrefixes.strict_hierarchy` | Strict exact-depth and cumulative hierarchies; conditional on Whitney, the published interpretation theorem, 3-WL/counting correspondence, and root CFI hardness. Line-depth witnesses are proved internally; no external growth premise. |
| Arbitrarily long hard prefixes | `HardPrefixes.exists_cubic_hard_prefix` | Derived from published root CFI hardness and general logic inputs; no line-depth survival hypothesis. |
| Connected positive-depth preservation | `ConnectedDepthHierarchy.level_equivalent_of_succ` | Unconditional on connected nonpath roots; `root_equivalent_of_line_of_not_claw` covers the root step. |
| Counting-variable upper bound | `HardPrefixes.counting_pullback`, `cumulative_equivalent_of_counting` | All finite graphs, including empty iterates; pullback for `q≥2`, using the published general interpretation theorem. |
| Root/top line graph adapter | `Neural.GraphAdapter.rootTop_iff_cumulative` | Proved from family-level 3-WL equivalence; the graph endpoint theorem is supplied internally. |
| Existence of separating parameters | `Neural.GraphAdapter.exists_separating_encoder_iff` | Proved; existential, not a guarantee for every network in the family. |
| Connected order/top adapter | `Neural.GraphAdapter.orderTop_iff_cumulative` | Proved from family-level 3-WL equivalence and a nonempty parameter family; the connected graph criterion is supplied internally. |
| Universal and strict adapter families | `Neural.GraphAdapter.universal_identification`, `strict_depth_improvement`, `connected_universal_identification`, `connected_strict_depth_improvement` | Deductions from the graph theorems and backbone-family equivalence, with the same published inputs. |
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

## Complexity and logic

| Claim | Declaration |
| --- | --- |
| Concrete history quotient is the actual iterated line graph | `Counting.LineInterpretation.realizes` |
| History support has at most `r+1` vertices | `OrientedLineHistory.card_support_leafTree_le` |
| Finite tags preserve the variable budget | `Counting.equivalent_tagged` |
| Empty interpreted domains are covered | `Counting.OttoInterpretationTransfer.all` |
| Exact regular degree and order growth | `Complexity.regular_order_recurrence`, `regular_order_product` |
| Bounded-degree order bound | `Complexity.bounded_order_product` |
| Second- and third-depth degree formulas | `Complexity.lineOrder_two`, `lineOrder_three`, `lineOrder_three_degree_moments` |
| Mean and variance of root degrees | `Complexity.lineOrder_two_mean_variance`, `lineOrder_two_variance_difference` |
| Fixed degree profile and edge degree products | `Complexity.lineOrder_three_of_same_degreeProfile` |
| Direct tuple and replacement counts | `Complexity.fwlStates_eq_card`, `fwlReads_eq_card`, `fengReads_eq_card` |
| Regular line/Feng count ratios | `Complexity.regular_one_step_states`, `regular_one_step_reads` |
| Total cubic work on regular prefixes | `Complexity.regular_cumulative_cubic_bound` |
| Full-arity direct enumeration bound | `Complexity.full_arity_binary_bound`, `feng_full_arity_binary_bound` |
| Complement preservation and edge counts | `Counting.threeWL_complement_iff`, `Complexity.order_lineGraph_add_complement` |
| Literal size at first separation | `Complexity.exists_unbounded_first_separation_cost` |

The last theorem produces unbounded cubic pairs with actual first separating
depth `t`, `n≤3Ct`, and at least `2^(n²/(72C²))` vertices in each final line
graph. It is a bound for literal representations, not compressed executors.
The direct counts concern one refinement round and exclude sorting and the
number of stabilization rounds.

## Published inputs and limits

`Counting.OttoInterpretationTransfer` states the general finite-variable
interpretation result (Otto, 1997, Lemma 1.50). The concrete interpretation,
its quotient decoder, finite-copy translation, and empty-domain handling are
proved. `Counting.ThreeWLCharacterization` is the standard counting-logic/WL
correspondence. `Counting.LinearCubicCFILowerBound` concerns only uncolored
root graphs, using CFI (1992) and Chen–Flum–Liu (2025). Their deduction of
arbitrarily long line prefixes is checked. These propositions are theorem
arguments, not custom axioms. Axiom checks do not discharge theorem arguments.

Coherent-term realization is noncomputable. The formalization gives no
term-generation algorithm or term-size bound. Finite computational witnesses
for the `(2,2)`-FWL comparison, measured runtimes, full neural interpolation,
Fourier execution, and Python/CUDA behavior are outside the checked scope.
