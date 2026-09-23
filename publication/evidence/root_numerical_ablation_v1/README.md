# Root numerical ablation

Trained root-graph controls supporting the numerical settings in the paper. These are separate from the main untrained experiments.

| Model | ReLU / FP32 mean (range) | sin(5x) / FP64 mean (range) |
|---|---:|---:|
| PPGN | 231.2 (229–234) | 265.7 (265–267) |
| PPGN++ | 204.1 (202–206) | 270 (270–270) |
| G²N² | 206.2 (204–209) | 270 (270–270) |

Each condition covers all 400 pairs at seeds 100, 200, …, 1000. Original PPGN reaches 270 only in the union across seeds; PPGN++ and G²N² reach 270 in every seed.

- `summary.json`: settings, per-seed/category counts and provenance.
- `cells.jsonl`: all 24,000 per-pair records, including main/control statistics.
- `factorial.json`: activation × precision study on pairs 266, 275, 282, 300, 319; seed 100; 20 epochs without early stopping. Counts are 0/5 (ReLU/FP32), 3/5 (ReLU/FP64), 3/5 (sine/FP32), 4/5 (sine/FP64).
- `source/`: portable training harnesses for reproducing these settings. Recorded metadata retains the original harness identity; the current files add configurable paths and resume validation without changing model or training equations. Upstream PPGN source is [BREC d09e8c3](https://github.com/GraphPKU/BREC/tree/d09e8c349a8bbc0882d2932f7b37b2726f576ce9), under `ProvablyPowerfulGraphNetworks_torch`.

Run the commands in the [experiment guide](../../../experiments/README.md#root-numerical-ablation). CUDA is required.

## Protocol

Each pair uses 32 main comparisons and 32 isomorphic controls. Training uses batches of 32 graphs, Adam learning rate/weight decay 1e-4, ReduceLROnPlateau, negative-pair cosine loss, and at most 20 epochs with early stopping below mean loss 0.2. PPGN has five width-32 blocks; PPGN++/G²N² have five width-16 layers, hidden LayerNorm and all-layer readout. Outputs have 16 dimensions. Dtype applies to the network, loss and statistic. Runs used PyTorch 2.5.1+cu124 on a V100 32 GB.

Every saved decision was recomputed from its statistics. All controls pass; every separation belongs to the 270 root-positive pairs in `../brec_min_depth_schedule_v1.json`. Coverage is complete, with no duplicate or nonfinite records.

## Scope

The full-dataset comparison changes activation and precision together; the five-pair study varies them separately. Precision also changes the covariance pseudoinverse tolerance. Initialization is independently seeded and does not reproduce the official DataLoader random sequence. Original PPGN retains upstream pooling whose FP64 mask can admit diagonal values into the off-diagonal maximum; corrected-pooling results were not measured. PPGN++ and G²N² use separate sum readouts. Metadata binds the local harness but not every imported source. These checks verify recorded statistics, not a replay of trained embeddings.
