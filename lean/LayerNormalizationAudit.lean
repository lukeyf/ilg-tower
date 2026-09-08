import ILGTower.Neural.LayerNormalization

/-! Algebraic decoder checks only; not an end-to-end neural expressivity audit. -/

open ILGTower.Neural.LayerNormalization

/-- info: 'ILGTower.Neural.LayerNormalization.decode_zero_anchor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms decode_zero_anchor

/-- info: 'ILGTower.Neural.LayerNormalization.decode_zero_one_anchors' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms decode_zero_one_anchors

/-- info: 'ILGTower.Neural.LayerNormalization.decode_finite_code' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms decode_finite_code
