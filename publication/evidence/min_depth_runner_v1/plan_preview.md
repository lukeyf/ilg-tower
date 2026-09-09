Minimum-depth assigned measurements (not a fixed-depth or cumulative BREC score).

Settings: width 16; 5 layers; model/state float64, loss float64; activation sine (frequency 5); layernorm; general adapter; streaming execution.

Schedule: 32 relabelings per main/reliability side; output dimension 16; at most 20 epochs; batch 32 graphs; learning rate 0.0001; weight decay 0.0001; early-stop loss 0.2. Declared seeds: 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000.

| Model | Assigned r=0 (n=270) | Assigned r=1 (n=89) | Assigned r=2 (n=1) | Assigned r=3 (n=39) | Assigned-depth total /400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPGN++ | pending: 0 passes; 0/2700 complete | pending: 0 passes; 0/890 complete | pending: 0 passes; 0/10 complete | pending: 0 passes; 0/390 complete | pending: 0 passes; 0/3990 complete |
| G²N² | pending: 0 passes; 0/2700 complete | pending: 0 passes; 0/890 complete | pending: 0 passes; 0/10 complete | pending: 0 passes; 0/390 complete | pending: 0 passes; 0/3990 complete |
| Joint ILG³-3-GNN | pending: 0 passes; 0/2700 complete | pending: 0 passes; 0/890 complete | pending: 0 passes; 0/10 complete | pending: 0 passes; 0/390 complete | pending: 0 passes; 0/3990 complete |

Completed cohorts show mean raw passes ± sample SD across all declared seeds; a single seed has no SD. Pending passes and completion counts sum across seeds. An em dash denotes no assigned cells.

Requested pairs: 400; assigned: 399; excluded: 1. Excluded pairs receive no measured credit and are not measured failures.

By BREC paper section, at each pair's assigned depth:

| Section | PPGN++ | G²N² | Joint ILG³-3-GNN |
| --- | ---: | ---: | ---: |
| Basic | pending: 0 passes; 0/600 complete | pending: 0 passes; 0/600 complete | pending: 0 passes; 0/600 complete |
| Regular | pending: 0 passes; 0/1400 complete | pending: 0 passes; 0/1400 complete | pending: 0 passes; 0/1400 complete |
| Extension | pending: 0 passes; 0/1000 complete | pending: 0 passes; 0/1000 complete | pending: 0 passes; 0/1000 complete |
| CFI | pending: 0 passes; 0/990 complete | pending: 0 passes; 0/990 complete | pending: 0 passes; 0/990 complete |

Per-seed and finer-family observations are retained in the JSON report.
