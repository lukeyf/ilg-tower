Native r=0 baseline measurements on every requested pair.

Settings: width 16; 5 layers; model/state float64, loss float64; activation sine (frequency 5); layernorm; root adapter; streaming execution.

Schedule: 32 relabelings per main/reliability side; output dimension 16; at most 20 epochs; batch 32 graphs; learning rate 0.0001; weight decay 0.0001; early-stop loss 0.2. Declared seeds: 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000.

| Model | r=0 baseline /400 |
| --- | ---: |
| PPGN++ | pending: 0 passes; 0/4000 complete |
| G²N² | pending: 0 passes; 0/4000 complete |
| Joint ILG³-3-GNN | pending: 0 passes; 0/4000 complete |

Completed cohorts show mean raw passes ± sample SD across all declared seeds; a single seed has no SD. Pending passes and completion counts sum across seeds. An em dash denotes no planned cells.

Requested pairs: 400; assigned: 400; excluded: 0. The minimum-depth ledger does not exclude any requested baseline pair or supply learned outcomes.

By BREC paper section, all at r=0:

| Section | PPGN++ | G²N² | Joint ILG³-3-GNN |
| --- | ---: | ---: | ---: |
| Basic | pending: 0 passes; 0/600 complete | pending: 0 passes; 0/600 complete | pending: 0 passes; 0/600 complete |
| Regular | pending: 0 passes; 0/1400 complete | pending: 0 passes; 0/1400 complete | pending: 0 passes; 0/1400 complete |
| Extension | pending: 0 passes; 0/1000 complete | pending: 0 passes; 0/1000 complete | pending: 0 passes; 0/1000 complete |
| CFI | pending: 0 passes; 0/1000 complete | pending: 0 passes; 0/1000 complete | pending: 0 passes; 0/1000 complete |

Per-seed and finer-family observations are retained in the JSON report.
