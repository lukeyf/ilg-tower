# Trained joint-message ILG depth model

`src/ilg_tower/neural/joint_ilg3.py` exposes `JointILG3Encoder`, a trainable
carrier encoder compatible with `UniversalLineAdapter`. The BREC name is
`jointilg3`. This is a new controlled instantiation of the ILG joint-message
architecture. It is not a reproduction of the earlier untrained sine
experiment or its reported score.

Let `J_3(H)` denote the pair-state encoder applied directly to a supplied graph
`H`. The general adapter returns

\[
  [J_3(G),\ J_3(L^r(G))].
\]

The connected adapter returns `[J_3(L^r(G)), |V(G)|]`. At `r=0`, general mode
evaluates one shared encoder and duplicates its output, as for the other
backbones. A 16-dimensional general embedding therefore uses an 8-dimensional
carrier encoder, with effective dimension at most 8 at depth zero. This is
the existing matched-adapter comparison, not a native 16-dimensional baseline.

The previous `ilg-wl` whole-graph `GlobalEdgeILG3Classifier(G)` internally
constructed the carrier `L(G)`: it corresponds to `J_3(L(G))`. The new encoder
does **not** perform that internal line transformation. Applying one inside
the encoder would accidentally turn the requested depth `r` into `r+1`.
Line preparation and root protection belong entirely to the universal adapter.

## Relation to existing code

The current `neural/model.py` contains `CumulativeILG3Model`, an exploratory
cumulative model with a learned readout at every supplied line level. Its
`FactoredJointPairLayer` in `neural/layers.py` already implements the same
unrestricted joint-message recurrence as the previous `ilg-wl` k=3 layer.
The new bridge reuses that layer's parameters and affine-routing method, and
reuses the current MLP implementation. It supplies a single-carrier interface,
safe tile checkpointing and independently learned readouts of initial and
intermediate states. It does not modify the cumulative model or either old
implementation. The older `LineGraphAdapter` appends a component-loss ledger;
the BREC bridge instead uses the existing `UniversalLineAdapter` modes above.

All graph inputs are uncolored: object features are `x_g=1`, and relation
codes `0/1/2` mean equality, adjacency and distinct nonadjacency. On a line
carrier these are the previous edge relations same/incident/disjoint. Learned
relation embeddings act only on those three atomic classes. No WL colors,
graph IDs, orbit IDs, permutation IDs or exact-ledger values enter the updates.

## Update and factorization

For target pair `(i,j)`, the message at replacement vertex `g` is

\[
 m^t_{ijg}=W^t_2\,\sigma\!\left(
 W^t_1[x_g,E^t_{\rho(g,i)},E^t_{\rho(g,j)},h^t_{gj},h^t_{ig}]
 +b^t_1\right)+b^t_2,
 \qquad
 h^{t+1}_{ij}=\operatorname{Norm}_t\!\left(
 U_t[h^t_{ij},\textstyle\sum_g m^t_{ijg}]
 \right).
\]

`U_t` is a two-affine-layer MLP. The default has no outer residual; the
constructor's explicit residual variant adds `h^t_ij` before normalization.
Initialization applies a learned MLP to `[1,1,E^0_{rho(i,j)}]`.

Partitioning the columns of `W_1` gives exact affine routes

\[
 u_g=W_xx_g+b_1,\quad
 a_{gj}=W_{\rho_2}E_{\rho(g,j)}+W_{h_1}h_{gj},\quad
 b_{ig}=W_{\rho_1}E_{\rho(g,i)}+W_{h_2}h_{ig}.
\]

The aggregate is computed as

\[
 W_2\left(\sum_g\sigma(u_g+a_{gj}+b_{ig})\right)+N b_2.
\]

The `N b_2` term is required: the second affine bias appears once per
replacement. Nonlinearity remains inside the joint replacement sum. This is
an exact real-arithmetic factorization, not a replacement by one matrix
product or a finite sum of separable messages. Floating-point accumulation
order differs from an unfactored implementation and changes with tile sizes.

For comparable state/message widths `h`, affine routing costs `O(N²h²)` and
the nonlinear replacement sum costs `O(N³h)`. The latter cubic work remains;
the encoder is not a scalable substitute for every large line carrier.

## Controlled configuration and readout

| Option | Carrier-encoder default |
|---|---|
| Hidden width / output width | 32 / 16; runner sets output width per adapter |
| Interaction layers | 4 |
| Activation / frequency | ReLU / 1 |
| Relation width / message width | 8 / hidden width |
| Outer residual | Off |
| Pair readouts | Independent MLP sum maps of initialization and every layer |
| Object readout | MLP sum map of constant object features |
| Graph readout | MLP of the concatenated pooled vectors |
| Normalization | None in constructor; runner's declared none/LayerNorm setting |
| Target pairs / replacement vertices per tile | At most 256 / 512 |
| Tile checkpoints | On whenever gradients are enabled |
| Whole-layer and readout checkpoints | Constructor off; common runner setting applies |
| Supported execution backend | Dense only |

`readout_layers='last'` is an explicit constructor alternative. A sine
activation with frequency 5 is also available through the constructor; such
experiments must record that configuration separately. The initial runner
registration fixes ReLU/frequency 1 and introduces no sine sweep flags.
Source hashes bind both `joint_ilg3.py` and the reused `layers.py`.

The historical untrained experiment used a five-layer sine configuration,
different relation widths/readout choices, value-sorted reductions and a
separate decision rule. The present four-layer trainable ReLU model shares
its update construction but not that finite numerical protocol or a claimed
359/400 result. The stable 3-WL statement concerns sufficiently expressive
families with suitable width, depth and multiset maps; no particular finite
network, initialization or training run is guaranteed to attain it.

With hidden width `h`, message width `m`, relation width `a`, `L` layers,
`S=L+1` readout scales (or `S=1` for last-only), output width `d` and
`v=1` for affine LayerNorm (`0` otherwise), the parameter count is

\[
 (3+3S)h^2+(a+8+2S)h+hd+d+3a
 +L\bigl[3h^2+(3h+2a+2)m+3h+3a+2vh\bigr].
\]

Empty carriers return an explicit zero embedding connected to every model
parameter with zero derivative. Singleton graphs execute the learned encoder
normally. This convention is part of the new finite instantiation.

## Memory and validation

The implementation tiles both target pairs and replacement vertices. Each
nonlinear tile has at most `256 × 512 × message_dim` entries by default.
Tile checkpointing discards nonlinear activations after forward and replays
one tile during backward. Reusing quadratic affine routes avoids copying
them for every checkpoint. Optional whole-layer checkpointing also replays
routes and updates; pointwise readout checkpoints replay their MLPs.

Forward tiling alone would retain cubic nonlinear activations under autograd.
Disabling tile checkpoints explicitly restores that risk, which the resource
estimate includes. Checkpointing bounds tensor activations, not the number of
small Python checkpoint records, the cubic arithmetic cost, or total process
RAM. `JointDenseBackend.memory_estimate` records tile storage, message count,
and a conservative tensor proxy. It excludes Python metadata, framework and
allocator overhead. The encoder checks this proxy before learned allocations;
the common runners additionally check simultaneous branches and preserve the
actual CUDA allocator cap. Budget refusals are resource-limited cells, not
graph distinctions. No all-BREC high-depth memory feasibility is claimed.

`prepare_joint_backend` borrows the checked dense relation matrix, graph/depth
provenance and global carrier limits. It does not duplicate the matrix or
silently accept orbital/Fourier execution. Supporting compressed joint
nonlinear messages would require a separate exact execution design.

`tests/test_joint_ilg3.py` checks ragged tiles against the literal unfactored
message MLP on asymmetric pair states, including every parameter and input
gradient for ReLU and sine. It also checks inherited state-dict compatibility,
nested checkpoint parity, the absence of saved nonlinear tiles, permutation
and gradient invariance, empty/singleton behavior, universal-adapter execution,
and resource refusal before learned allocations. A tiny CUDA parity test
skips explicitly when CUDA is unavailable. These are implementation checks,
not learned BREC measurements or a formal proof of finite-network completeness.
