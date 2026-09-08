# Exact final-layer replay and its numerical limits

This checkpoint implements one shared final-layer reduction for PPGN++, G²N²
and native joint ILG-3-GNN. It consumes complete target histograms in batches,
applies the unchanged update, normalization and readout, and immediately pools
the result. Backward replays batches and returns accumulated prefix/parameter
gradients. It retains no final pair state or per-batch forward tape.

The implementation still retains its input prefix states. It does not solve
oversized penultimate states or make arbitrary later contractions inexpensive.
The real analytic source currently supports regular roots at r=3 with two
interactions, using vectorized second-round queries. It enumerates every
ordered target pair, with an explicit total-work guard. Models with four or
five interactions are not replaced by this two-interaction configuration.

## Correctness and resources

The [validation record](validation.json) contains 615 passing CPU cases from
the combined regression, plus 24 additional four-update cases; six CUDA
checks were skipped locally. Tests cover complete encoders, all parameter
gradients, arbitrary asymmetric prefix states, three/four/five updates,
ReLU/sine5, LayerNorm, all/last readouts, unequal branch widths, frozen
parameters, repeated backward, empty carriers and pair-gradient replay.

The actual analytic-source integration is checked against an independently
constructed dense carrier. Saved-tensor tests confirm that final replay saves
only supplied prefix states and final-module parameters. Source preparation,
total target work and batch conversion limits are checked before their large
allocations. These checks do not measure GPU allocator/kernel workspace or
claim full fixed-r3 training feasibility.

## FP32 sine is a separate numerical question

The [precision script](precision_probe.py) and [receipt](precision_receipt.json)
compare every route to a common dense FP64 reference on the K4 root, whose
third line graph has 36 vertices. Models have two interactions, width four,
LayerNorm and sine5. Each model/readout combination is initialized once in
FP32; the reference uses the exact FP64 cast of those same parameter tensors.
There are 1,410 retained named-parameter gradient comparisons.

Across the six combinations, streamed FP64 agrees with the dense FP64
reference within 6.3e−12 maximum output error and 3.84e−11 relative L2 error
of the complete parameter-gradient vector. These are measured errors on this
bounded audit, not a universal numerical bound.

FP32 errors relative to the same FP64 reference are appreciable in some cases:

| Model | Readout | Dense FP32 gradient error, % | Streamed FP32 gradient error, % |
|---|---|---:|---:|
| PPGN++ | all | 5.806 | 5.770 |
| PPGN++ | last | 0.485 | 0.434 |
| G²N² | all | 0.079 | 0.018 |
| G²N² | last | 0.0045 | 0.0038 |
| Joint ILG-3-GNN | all | 0.404 | 1.077 |
| Joint ILG-3-GNN | last | 0.133 | 3.640 |

The error is the norm of the entire gradient difference divided by the norm
of the reference gradient, not the worst coordinatewise relative error.
Dense FP32 is therefore not an exact numerical oracle either. Original FP32
sine allclose failures were investigated quantitatively; their tolerances
were not widened to create passing parity claims. Passing FP32 integration
checks use ReLU, while sine equation/gradient parity uses FP64.

The forward diagnostics support sensitivity of the sine head to upstream
feature discrepancies. Reference head phases reach roughly 816–3,398 radians.
For joint/all, a 1.26e−5 relative pooled-vector error gives about 0.0397 radians
of phase error and 0.0154 maximum output error. Accumulating only pooled
summaries in FP64, or evaluating an FP64 head on the same perturbed summary,
does not remove the discrepancy. Those experiments do not isolate every
source of gradient error, establish BREC reliability, or justify silently
changing the architecture. No production precision policy was changed.

```sh
PYTHONPATH=src:. python publication/evidence/streamed_final_cpu_v1/precision_probe.py
```

The next required evidence is practical access to the preceding layers and
the complete forward/backward cost. Final-layer replay solves one live-storage
problem; it does not yet establish a feasible full BREC training run.

## Hard-BREC query and neural fragments

The [tile report](TILE_PROBE.md) and [receipt](tile_probe.json) cover both sides
of pairs 146/360/363, with 1,024 and 8,192 targets. Separate uniform and
overlapping-target stress samples avoid hiding the slower overlap fallback.
All 24 exact query cases and 12 selected width-32 FP64 sine5 neural cases
completed with reproducible hashes and unchanged parameters.

Uniform queries took 1.96–6.53 microseconds per target on the recorded CPU;
the deliberately overlapping stress took 133–138 microseconds. The largest
explicit NumPy query bound was 33.61 MB. Cumulative process RSS high-water was
354.62 MB during querying and 468.06 MB including neural fragments; these are
process-wide CPU figures, not isolated stage or GPU peaks.

The neural fragment uses the actual first-layer states and differentiates
the selected second-layer outputs with respect to those prefix states and
second-layer parameters. It does not run the first-layer parameter chain,
graph readout, loss, optimizer or later layers. The complete-model parity
tests above cover those relevant mathematical routes on small graphs. No
full-graph or GPU training ETA follows from these fragment timings.

```sh
python -m pip install -e '.[neural,experiments]'
PYTHONPATH=src:. python experiments/neural/probe_regular_second_tiles.py --neural --output results/second_tiles_cpu.json
```
