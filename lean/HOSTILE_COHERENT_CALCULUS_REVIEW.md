# Hostile review: coherent functional calculus and term transport

Status date: 2026-08-10.

Verdict: **accepted, with an effectiveness qualification.**

Reviewed mathematical sources:

- `ILGTower/Algebra/CoherentFunctionalCalculus.lean`, SHA-256
  `88fec378acad375a9aa4f8a9454eea4cd53a699197d31c55478f0f46b6fa51db`;
- `ILGTower/Algebra/CoherentTerm.lean`, reviewed SHA-256
  `5f9f2f1d639d0f29eabbc393133602356bea913f938bf56d0160ac423c086c4e`.

The current `CoherentTerm.lean` differs from the reviewed snapshot only by
documentation that makes the qualification below explicit.  Its post-review
SHA-256 is `6d10f594c174c8b56c83e0f145349298925b335c12a02d75c28004e5afe04569`.

## Accepted claims

The arbitrary entrywise map is mathematically legitimate.  A coherent matrix
is constant on every stable relation, the canonical basis equivalence maps
each relation matrix exactly to its reindexed relation, and the previously
proved representative-value theorem preserves the coefficient attached to
that relation.  Therefore relation-basis transport commutes with every scalar
function `ℝ → ℝ`.  No multiplicative law is being assumed in this step.

The structural theorem `BasisAlgebraBridge.map_eval` uses an explicit
operation-preserving bridge.  Its multiplication, Hadamard, transpose,
identity, all-ones, adjacency, equality, and swap hypotheses are fields of the
bridge or of the evaluation context; none is hidden.  The nonzero selector and
the reciprocal-with-zero operation have the advertised exact semantics.

Standalone builds succeeded with warnings treated as errors.  The headline
declarations use only Lean's standard `propext`, `Classical.choice`, and
`Quot.sound`; neither source contains `sorry`, `admit`, or a custom axiom.

## Required qualification

`CoherentTerm` has finite constructor depth, but it is not an effective syntax
in full generality.  An `entrywise` node contains an arbitrary semantic
function `ℝ → ℝ`, and real constants are semantic values as well.  Such data
need not be computable or finitely encoded.  Accordingly, the theorem proves
transport for an oracle-enriched, noncomputable expression language.  It must
not be cited as a compiler or finite-specification theorem without separately
restricting the allowed scalar functions and constants.

The Tower modules currently use explicit equality, support, and reciprocal
functions, so this qualification does not invalidate those concrete terms.
