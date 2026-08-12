import ILGTower.Algebra.BlockQuotient
import ILGTower.Algebra.CenterBlockInflation
import ILGTower.Algebra.CenterArmTransfer
import ILGTower.Algebra.CenterTermInflation
import ILGTower.Algebra.CoherentFunctionalCalculus
import ILGTower.Algebra.CoherentTerm
import ILGTower.Algebra.CoherentTermRealization
import ILGTower.Algebra.CurrentResidualContext
import ILGTower.Algebra.CurrentResidualContextFromPrefix
import ILGTower.Algebra.DistanceTerm
import ILGTower.Algebra.EvenForwardAncestryTerm
import ILGTower.Algebra.ForwardIncidence
import ILGTower.Algebra.IteratedForwardIncidence
import ILGTower.Algebra.OddCurrentLineTransport
import ILGTower.Algebra.OddForwardAncestry
import ILGTower.Algebra.RecoveredCoherentTermElement
import ILGTower.Algebra.RecoveredExactDistanceTerm
import ILGTower.Algebra.RecoveredForwardIncidenceTerm
import ILGTower.Algebra.RecoveredOddEndpointCompiler
import ILGTower.Algebra.RecoveredOddEndpointCompilerFromThreeWL
import ILGTower.Algebra.RecoveredOddEndpointGramTerm
import ILGTower.Algebra.RecoveredOddEndpointParabolicTerm
import ILGTower.Algebra.RootTermInflation
import ILGTower.Combinatorics.EndpointStencil
import ILGTower.Combinatorics.KneserPairs
import ILGTower.Combinatorics.OddPathStencil
import ILGTower.Combinatorics.PathStencilEvaluator
import ILGTower.Graph.LineGeometry
import ILGTower.Graph.GeodesicHistoryCoverage
import ILGTower.Graph.LineHistoryConnected
import ILGTower.Graph.LineHistorySupport
import ILGTower.Graph.LineTwoCenter
import ILGTower.Graph.SaturatedWindowAlignment
import ILGTower.Graph.ShortestPathInterval
import ILGTower.Graph.ShortestPathCover
import ILGTower.Graph.ShortestPathHistory
import ILGTower.Graph.KneserCenterRelation
import ILGTower.Graph.CenterQuotientMediator
import ILGTower.Graph.CenterArmGeometry
import ILGTower.Graph.DegreeGrowth
import ILGTower.Graph.EvenHistoryWindows
import ILGTower.Graph.EvenLevelResidualConditions
import ILGTower.Graph.NestedCenterBlocks
import ILGTower.Graph.OddHistoryWindows
import ILGTower.Theorem.ConditionalReduction
import ILGTower.WL.HighDegreeCenter
import ILGTower.WL.HighDegreeCenterQuotient
import ILGTower.WL.CenterArmRelation
import ILGTower.WL.EvenEndpointTerms
import ILGTower.WL.EvenEndpointRowRecurrence
import ILGTower.WL.EvenEndpointSupport
import ILGTower.WL.EvenEndpointGeodesicSemantics
import ILGTower.WL.EvenEndpointGram
import ILGTower.WL.EvenShortestPathSelector
import ILGTower.WL.EvenEndpointParabolic
import ILGTower.WL.EvenEndpointIncidence
import ILGTower.WL.OddEndpointGram
import ILGTower.WL.OddEndpointParabolic
import ILGTower.WL.OddShortestPathSelector
import ILGTower.WL.TupleCompleteness

/-!
# Lean verification for the Line-WL Tower project

This is the public import for the tower-specific formalization.  It imports
every checked module in the tower layer: the finite dependent line-graph
tower and elementary line geometry, exact minimum-degree growth, the
second-line root-centre fibres and their Kneser closure, the exact paper-3-WL
predicate and full-width tuple completeness, normalized block quotients and
coherent term transport, recursively nested even-level centre blocks, the
exact forward-incidence endpoint-path calculus, square even-depth ancestry
and exact-distance compilers, existential coherent-term realization,
recovered square forward-incidence transport and the explicit odd ancestry
factorization, the supplied-term odd saturation selector and recovered shared
exact-distance base terms, packaged current-line transport, the normalized odd
endpoint Gram and completed supplied-term odd parabolic, recovered conditional
sharing of that parabolic on two odd carriers with the alternating-Gram
element constructed from coherent syntax, construction of the current-even
residual context from the root residual context, odd-level degree prefixes,
and odd-depth paper-3-WL equivalence, the global even
saturated-history selector and completed unordered-endpoint parabolic,
simple-path-to-history coverage and the checked degree-five-prefix unoriented
endpoint/root-centre incidence semantics, saturated odd-parent window
alignment and the exact two-window alternating cancellation, the statement of
the unrestricted tower result, the
checked adapter to the vendored one-step backward-transfer theorem, and the
unconditional finite nested-matching plus explicitly conditional tower
reductions.

The proposition `ILGTower.LineWLTowerStatement` is currently a definition of
the target statement, not a theorem claiming that the target has been proved.
The headline declarations proved in this layer are sampled in
`ILGTowerAudit.lean`; the newly added residual-context API is guarded in full.
-/
