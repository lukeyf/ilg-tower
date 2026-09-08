import ILGTower.Neural.FiniteQuotient
import ILGTower.Neural.UniversalAdapter

/-! Audits for finite regrouping and architecture-family lifting.
The graph-theoretic endpoint facts are explicit hypotheses in the lifting
module. These declarations do not formalize learned parameter selection or
floating-point execution. -/

/-- info: 'ILGTower.Neural.FiniteQuotient.sum_eq_weighted_fibers' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.FiniteQuotient.sum_eq_weighted_fibers
/-- info: 'ILGTower.Neural.FiniteQuotient.denseStep_eq_quotientStep' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.FiniteQuotient.denseStep_eq_quotientStep
/-- info: 'ILGTower.Neural.FiniteQuotient.pairReadout_eq_weightedReadout' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.FiniteQuotient.pairReadout_eq_weightedReadout
/-- info: 'ILGTower.Neural.UniversalAdapter.rootTop_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.UniversalAdapter.rootTop_iff
/-- info: 'ILGTower.Neural.UniversalAdapter.connectedOrder_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.UniversalAdapter.connectedOrder_iff
/-- info: 'ILGTower.Neural.UniversalAdapter.orderTop_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.UniversalAdapter.orderTop_iff
/-- info: 'ILGTower.Neural.UniversalAdapter.topOnly_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ILGTower.Neural.UniversalAdapter.topOnly_iff
