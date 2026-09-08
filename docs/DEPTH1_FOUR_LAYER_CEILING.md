The current four-layer PPGN++ and G2N2 implementations cannot realize all 359
stable depth-one BREC separations in exact arithmetic. Their separation count
is at most 355/400, regardless of training or hidden width, with the current
constant input features, pointwise normalization, and invariant readouts.
This is an upper bound; it does not establish that 355 is attainable.

The four additional obstructions are BREC indices **275, 280, 282, and 298**
(zero-based). On each pair, both the root graph and its first line graph have
identical joint 2-FWL class histograms at every round from 0 through 4. Both
carriers first distinguish at round 5. Ordered-pair 2-FWL is the refinement
corresponding to the paper's 3-WL convention; line depth and refinement rounds
are distinct quantities.

The independently recomputed, collision-free evidence is
[`brec_depth1_four_layer_obstructions_v1.json`](../publication/evidence/brec_depth1_four_layer_obstructions_v1.json).
It retains the two complete integer class histograms after every round in one
shared color namespace, per-carrier sizes and digests, root digests, pinned
BREC dataset identity, the exact-depth ledger's content hash, and source hashes.
Its refinement kernel compares full signature bytes. Dictionary hash collisions
cannot merge unequal signatures, and SHA-256 is used only to bind artifacts.
No neural output, GPU execution, or floating-point multiset encoding enters
these traces. The explicit construction is bounded to 512 carrier vertices
and 128 MB of unique signature payload per round.

The proof connecting those traces to the current models is in
[`FINITE_ROUND_NEURAL_EXECUTION.md`](FINITE_ROUND_NEURAL_EXECUTION.md).
After t layers, each pair state is a function of its round-t pair color. For
G2N2, each node state is a function of its round-t diagonal color. The functions
are common to both compared graphs because the parameters are shared.
Each matrix product contracts the previous-round joint replacement multiset;
pointwise MLPs, transposition, diagonal selection, Hadamard products, and per-state
LayerNorm preserve the corresponding color dependence. G2N2's matrix-vector
branch uses the same-round endpoint-color map and also costs at most one
refinement round. Both G2N2 memories are updated from their old values.

Equal joint histograms therefore imply equal invariant readouts at every
recorded layer, including the all-layer readout. Equal root and line-graph
outputs also imply equal outputs of the shared root-plus-top adapter. No
choice of four-layer weights can distinguish these four pairs in exact
arithmetic. Their root orders agree too, so protected root-order metadata does
not change that conclusion. Floating-point roundoff can produce apparent
differences and must not be counted as overcoming this obstruction.

The retained exact-depth ledger identifies 359 pairs distinguishable by the
stable depth-one invariant, with negatives exactly 320–359 and 380. The four
newly traced pairs belong to those 359 positives. Combining the 41 stable
negatives with these four distinct finite-round negatives gives

\[
\#\text{separations by the current four-layer family at line depth 1}
\leq 400-41-4=355.
\]

The earlier ILG-WL paper's untrained dense model used **five** replacement
layers, width 32, sine activations, CPU float64, and a four-copy cluster-margin
criterion. Its reported 359 count does not imply that the new four-layer ReLU
models with canonical BREC training and RPC will match it. Five layers remove
the specific four-round obstruction certified here, but do not guarantee
injectivity at fixed width, successful optimization, or an empirical 359 score.
A five-layer experiment must be identified separately from a previously
declared four-layer experiment.

Regenerate from the repository root with the pinned BREC binary installed:

```sh
PYTHONPATH=src python -m experiments.neural.finite_layer_obstructions
```

The new runner imports only the current `ilg-tower` refinement and graph code;
it does not depend on the historical `ilg-wl` experiment implementation. Tests
compare one exact round with a literal Python multiset implementation, check
relabeling invariance and resource refusal, and validate every retained
histogram and round-five separation. The exact-depth ledger and the finite-layer
induction remain explicit dependencies of the 355 upper bound; the eight
root/line traces alone certify the four additional obstructions.
