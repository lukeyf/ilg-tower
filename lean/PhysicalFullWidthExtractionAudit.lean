import ILGTower.WL.PhysicalFullWidthExtraction

/-! Focused trust audit for direct extraction on physical tuple blocks. -/

open ILGTower.PhysicalFullWidthExtraction

/-- info: 'ILGTower.PhysicalFullWidthExtraction.atomicTypeTerm_ne_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms atomicTypeTerm_ne_zero_iff

/-- info: 'ILGTower.PhysicalFullWidthExtraction.matrixEval_eq_zero_iff_of_pairEquivalent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms matrixEval_eq_zero_iff_of_pairEquivalent

/-- info: 'ILGTower.PhysicalFullWidthExtraction.isomorphic_of_selectedPhysicalCylinderTerms' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms isomorphic_of_selectedPhysicalCylinderTerms
