# Exact execution of finite-depth pair GNNs

Mathematical formulation and implementation audit, 8 September 2026. This note
specifies a possible executor; it does not report an implemented backend, a
GPU measurement, or feasibility for all 400 BREC pairs at fixed line depth 3.
No production code was changed for this analysis.

The current PPGN++, G²N² and native joint ILG³-3-GNN can all be executed on
finite-round ordered-pair color classes with unchanged learned parameters.
The required compression is of the computation, not a replacement graph fed
new WL features. Exact integer replacement multiplicities are essential.
The guarantee is equality over the reals and equality of parameter gradients
where derivatives exist; it is not bitwise equality of floating-point programs.

There is also a more immediate route for the native **single-hidden-layer
sine message MLP**: its entire nonlinear replacement sum is exactly two
channelwise matrix products. This identity is compatible with dense, orbital,
Fourier, and finite-round transition executors. It avoids evaluating an MLP
for every replacement token. It does not remove the storage requirement of
whichever pair-state representation is selected.

## 1. Code and mathematical scope

The audited modules are:

- [`backbones.py`](../src/ilg_tower/neural/backbones.py): `PPGNPlusPlusLayer`,
  `G2N2Layer`, both encoders, and their initialization/readout definitions.
- [`layers.py`](../src/ilg_tower/neural/layers.py): `MLP`, `Sine`, and
  `FactoredJointPairLayer`.
- [`joint_ilg3.py`](../src/ilg_tower/neural/joint_ilg3.py):
  `CheckpointedJointPairLayer` and `JointILG3Encoder`.

Fix a finite uncolored simple carrier graph H with N vertices. Apply the
construction independently to the root and top carrier selected by the line
adapter. The general adapter uses the original/root carrier and L^r(G).
Here a neural interaction layer is one complete pair/node update, not one
affine map inside an MLP. The repository's ordered-pair 2-FWL convention
corresponds to the paper's 3-WL convention.

Current native joint object features are fixed scalar ones. Below we also
allow fixed nonconstant object features, provided initial colors encode them
exactly. Arbitrary vertex-ID embeddings, independent per-pair random noise,
dropout masks, or features that differ inside an initial class invalidate that
class partition. Pointwise sine, ReLU, MLPs, residual updates, and per-state
LayerNorm preserve class equality. Batch normalization across represented
entities would require multiplicity-weighted statistics; it is not used here.

## 2. Finite-round metadata and its validity

Let c_0(x,y) record equality, adjacency, and distinct nonadjacency. If fixed
object attributes are present, also encode the two endpoint attributes. Use
injective encodings of complete signatures:

\[
c_i(x,y)=\operatorname{enc}\left(c_{i-1}(x,y),
 \{\!\{(c_{i-1}(x,z),c_{i-1}(z,y)):z\in V(H)\}\!\}\right).
\]

Let C_i denote the occurring pair classes and D_i their diagonal subset.
For each round retain:

\[
\begin{aligned}
p_i(c_i(x,y))&=c_{i-1}(x,y),\\
\tau_i(c_i(x,y))&=c_i(y,x),\\
s_i(c_i(x,y))&=c_i(x,x),\\
u_i(c_i(x,y))&=c_i(y,y),\\
w_i(c)&=|\{(x,y):c_i(x,y)=c\}|,\\
M_i(c;a,b)&=|\{z:c_{i-1}(x,z)=a,\ c_{i-1}(z,y)=b\}|,
\quad c=c_i(x,y).
\end{aligned}
\]

The atomic relation projection rho_i(c) follows the predecessor chain. It
determines the diagonal flag delta_i(c). Store class IDs only as indices;
their integer magnitudes must never enter learned features.

**Lemma 1.** All these maps and counts are representative-independent.

The definition of c_i gives p_i and M_i. At round zero, transposition swaps
endpoint attributes, and the diagonal endpoint colors follow those
attributes. Inductively, transposition maps each signature token (a,b) to
(tau_{i-1}(b),tau_{i-1}(a)). For a source endpoint, the first marginal
sum_b M_i(c;a,b) counts colors c_{i-1}(x,z). The pairs
(a,tau_{i-1}(a)), with those multiplicities, reconstruct the replacement
signature of (x,x). Its old diagonal color is
s_{i-1}(p_i(c)). This determines s_i(c). The second marginal similarly
determines u_i(c). This proves the claim without stable closure.

Useful exact validation identities include

\[
\begin{gathered}
\sum_{a,b}M_i(c;a,b)=N,\qquad
\sum_c w_i(c)=N^2,\qquad \sum_{d\in D_i}w_i(d)=N,\\
\tau_i^2=\operatorname{id},\qquad
s_i\tau_i=u_i,\qquad p_i\tau_i=\tau_{i-1}p_i,\\
p_i(s_i(c))=s_{i-1}(p_i(c)),\qquad
\sum_{c:p_i(c)=a}w_i(c)=w_{i-1}(a).
\end{gathered}
\]

For every nonzero M_i(c;a,b), the endpoints must satisfy
u_{i-1}(a)=s_{i-1}(b). Transpose rows must satisfy
M_i(tau_i(c);tau_{i-1}(b),tau_{i-1}(a))=M_i(c;a,b).
These identities are necessary checks; a complete compiler certificate must
also establish that its rows are the actual replacement histograms.

**Important limitation.** A finite-round partition need not be closed under
matrix multiplication. Products of old-class tensors land on C_i, not
necessarily C_{i-1}. A smaller fixed backend with no predecessor/lifting
operation is therefore insufficient. The claim that same-round endpoint maps
exist is correct; it does not make old colors closed under another product.

## 3. A common bilinear primitive

For old pair features U_a,V_a with matching product-channel width, define

\[
\mathcal B_i(U,V)_c
 =\sum_{a,b}M_i(c;a,b)\,U_a\odot V_b.
\]

Expanding U and V to vertex pairs makes this exactly channelwise matrix
multiplication. The old-state lift is (P_i Z)_c=Z_{p_i(c)}. Pointwise maps
act once per represented class. Transposition gathers Z_{tau_{i-1}(a)}.
Diagonal/off-diagonal and node readouts use the appropriate w_i values.

### PPGN++

Let f_i,g_i,v_i be the existing diagonal/off-diagonal MLPs, and norm_i the
configured pointwise normalization. With old pair states Z_a,

\[
\begin{aligned}
U_a&=f_i([Z_a,Z_{\tau_{i-1}(a)}],\delta_{i-1}(a)),\\
V_a&=g_i(Z_a,\delta_{i-1}(a)),\\
Z'_c&=\operatorname{norm}_i\!\left(
 v_i([\mathcal B_i(U,V)_c,Z_{p_i(c)}],\delta_i(c))\right).
\end{aligned}
\]

This preserves the two separate MLP branches and permits asymmetric learned
pair states. Pool diagonal and off-diagonal states separately at each declared
readout layer, including the atomic initialization; then apply the original
graph head. Replacing a ReLU by sine changes the model setting, but does not
change the validity of this execution formula for that setting.

### G²N²

Write old node states as h_d for d in D_{i-1}. The product branch is
\(\mathcal B_i(W_{PL}Z,W_{PR}Z)\). The Hadamard branch and pair skip are computed
on old classes and lifted through p_i. The diagonal branch at a next class c is

\[
\delta_i(c) W_D h_{s_{i-1}(p_i(c))}.
\]

For a next diagonal class d, let R_i(d;a)=sum_b M_i(d;a,b). The matrix-vector
branch is

\[
V_d=\sum_a R_i(d;a)\,
 (W_{MP}Z_a)\odot(W_{MN}h_{u_{i-1}(a)}).
\]

The existing pair update consumes its lifted old pair state, product,
Hadamard, and diagonal branches. The existing node update consumes
[h_{p_i(d)},V_d]. Normalize both outputs as configured. Both updates consume
**old memories**; feeding updated nodes into the pair branch, or updated pairs
into the node branch, changes the model and may change its refinement depth.
Initialization remains C=(I,A), h=1. Node pooling uses w_i(d) because each
diagonal position represents one vertex.

## 4. General native joint messages need token contractions

Set a=c_{i-1}(x,z), b=c_{i-1}(z,y). The complete current message input is

\[
\xi_i(a,b)=\left[
 x_{u_{i-1}(a)},\ E_i(\rho_{i-1}(\tau_{i-1}(a))),\
 E_i(\rho_{i-1}(b)),\ Z_b,\ Z_a\right].
\]

Here x_d is the fixed object feature associated with old diagonal class d;
E_i is the layer's learned three-relation embedding. The feature of the
replacement object can equivalently use s_{i-1}(b). The relation order is
rel(z,x), rel(z,y), and the state order is Z(z,y), Z(x,z). Keeping these
orientations explicit prevents an accidental transpose or swapped state block.
On the current undirected carriers rho(tau(a))=rho(a), but the two learned
relation slots still have different weight blocks.

For any shared message MLP phi_i, the exact aggregate is

\[
A_c=\sum_{a,b}M_i(c;a,b)\,\phi_i(\xi_i(a,b)).
\]

Then apply the unchanged update MLP to [Z_{p_i(c)},A_c], add the old state
if residual=True, and apply the configured normalization. This proves that
**the same M_i suffices for arbitrary current joint message MLPs**, not only
bilinear messages. If a future message also consumes its target's old state,
phi must additionally receive Z_{p_i(c)}; token reuse across different target
parents then requires a richer key. That is not the current recurrence.

The distinction from bilinear contraction matters: in general
sum M phi(U_a,V_b) cannot be replaced by an MLP of a bilinear aggregate or of
separate marginal sums. Nonlinearity must remain before aggregation.

A token implementation may share phi(xi(a,b)) across all rows using the same
ordered (a,b). Let T_i be the number of distinct occurring token types and
Z_i=nnz(M_i) the number of target/token incidences. An arbitrary MLP can be
evaluated once per token, followed by a weighted sparse reduction. Stream and
recompute token chunks in backward instead of storing Z_i or T_i full hidden
vectors. This reduces storage but does not guarantee that T_i or Z_i is small.

For current native readouts, preserve

\[
q_i=\sum_{c\in C_i}w_i(c)\,\chi_i(Z_c),
\]

where chi_i is its independent nonlinear pair-readout MLP. Pooling Z first
and applying chi_i afterwards would change the model. Retain every configured
readout layer and the object branch; the current constant-object branch is
N times object_readout(1).

**Empty-carrier exception.** Current `JointILG3Encoder` returns an exact zero
output connected to every parameter with zero derivative when N=0. It does
not evaluate its biased graph head. PPGN++ and G²N² instead retain their
configured readout computation on zero sums. The executor must preserve each
encoder's own empty behavior; a common rule that always retains readout biases
would be wrong for the joint encoder.

## 5. Sine messages reduce to two matrix products

This section is a direct algebraic derivation for the audited native layer.
Its message MLP has one hidden nonlinear layer and a final affine map. Write
its first affine preactivation as

\[
u_z+L_{zy}+R_{xz},
\]

where the code's learned weight blocks give

\[
\begin{aligned}
u_z&=W_x x_z+b_1,\\
L_{zy}&=W_{r2}E_i(\rho(z,y))+W_{h1}Z(z,y),\\
R_{xz}&=W_{r1}E_i(\rho(z,x))+W_{h2}Z(x,z).
\end{aligned}
\]

All three vectors have the message hidden width m. Let T_{zy}=u_z+L_{zy}.
For every hidden channel separately, define

\[
A=\sin(\omega R),\quad B=\cos(\omega R),\quad
C=\cos(\omega T),\quad D=\sin(\omega T).
\]

**Proposition 2 (sine contraction).** The hidden aggregate satisfies

\[
S_{xy}=\sum_z\sin(\omega(R_{xz}+T_{zy}))
       =(AC+BD)_{xy}.
\]

The proof applies sin(alpha+beta)=sin(alpha)cos(beta)+cos(alpha)sin(beta)
to each replacement z and sums. This is valid for arbitrary parameters,
fixed real frequency omega (including 5), asymmetric pair states, and
nonconstant object features. It is not a low-rank approximation.

The complete original message aggregate is

\[
W_2 S_{xy}+N b_2.
\]

Keep the update MLP, residual choice, normalization, initialization, all-layer
nonlinear readouts and graph head unchanged. In particular, do not move the
update's sine outside its MLP or insert an extra normalization. The N b_2
term is required because the final message bias occurs once per replacement.

On finite-round classes, define R_a from Z_a and rho(tau(a)), and define
T_b from Z_b, rho(b), and the source-object feature x_{s_{i-1}(b)}. Then

\[
S=\mathcal B_i(\sin(\omega R),\cos(\omega T))
 +\mathcal B_i(\cos(\omega R),\sin(\omega T)).
\]

On a complete orbital algebra the same two operations are ordinary orbital
products. Its existing Fourier product can therefore be reused after forming
the pointwise sine/cosine arrays in the orbital basis. Pointwise sine is not
applied directly to Fourier coefficients: that would be a different function.
Fixed object attributes must be invariant under the action used by an orbital
backend; otherwise that backend must refine its action/partition.

Dense execution still has O(N^3 m) conventional matrix-product work and
O(N^2 m) pair/route storage. The benefit is replacing explicit nonlinear
triple tiles and their backward recomputation with optimized products.
Fourier block products can reduce arithmetic where their representation is
small enough. Neither argument removes the complete orbital-state lower
bounds documented in `R3_96GB_CAPACITY.md`.

This rank-two separation uses the single sine hidden layer and additive
routes. A second nonlinear hidden message layer generally destroys this
particular factorization. A general ReLU MLP is not covered. More generally,
an activation admitting sigma(r+t)=sum_{k=1}^K f_k(r)g_k(t) gives K products;
sine has K=2. No novelty claim is made for the elementary identity itself.

This is separation across the **two message routes**, not low matrix rank of
the pair state. For example, for N >= 1 and omega != 0, the matrix
X_{ij}=ij*pi/(omega*(N+1)), 1 <= i,j <= N, has rank one, but
sin(omega X_{ij})=sin(ij*pi/(N+1)) is the discrete sine transform matrix.
Its columns have inner products (N+1)/2 on the diagonal and zero off the
diagonal, so it has rank N. Arbitrary elementwise sine therefore does not
preserve low-rank pair-state storage. The two-product route supplies no
general low-rank escape from quadratic or orbital-state memory.

An independently retained CPU audit now compares literal full message-MLP
evaluation, the existing affine-factorized layer, and the two-product formula.
It covers 24 cases with orders 1/3/7, state widths 4/8/32, nonconstant object
features, asymmetric relation codes/states, frequencies 1/5, both residual
choices, and FP32/FP64. All declared output and input/parameter-gradient checks
passed. For the two-product form, worst absolute output/gradient errors were
5.18e-15/8.11e-13 in FP64 and 2.21e-6/3.47e-4 in FP32; maximum reported global
relative gradient errors were 2.99e-15 and 1.36e-6. These are small single-layer
CPU checks, not GPU, stacked-encoder, permutation, training or sorted-reduction
validation. See the
[audit receipt](../publication/evidence/executor_formulation_v1/sine_identity_cpu.json)
and [audit program](../publication/evidence/executor_formulation_v1/audit_sine_identity.py).

## 6. Reverse-mode differentiation

All adjoints below use ordinary Euclidean inner products on the represented
arrays. An overbar denotes the derivative of a scalar loss with respect to
that array. Graph loss, adapter concatenation, and shared root/top parameters
are unchanged.

For \(P=\mathcal B_i(U,V)\),

\[
\begin{aligned}
\overline U_a&\mathrel{+}=\sum_{c,b}
 M_i(c;a,b)\,\overline P_c\odot V_b,\\
\overline V_b&\mathrel{+}=\sum_{c,a}
 M_i(c;a,b)\,\overline P_c\odot U_a.
\end{aligned}
\]

For the predecessor lift Y_c=Z_{p_i(c)}, scatter-add
bar Z_a += sum_{c:p_i(c)=a} bar Y_c. For the G²N² matvec, with
Q_a=W_MP Z_a and K_d=W_MN h_d,

\[
\begin{aligned}
\overline Q_a&\mathrel{+}=\sum_{d\in D_i}
 R_i(d;a)\,\overline V_d\odot K_{u_{i-1}(a)},\\
\overline K_e&\mathrel{+}=\sum_{d\in D_i}\sum_{a:u_{i-1}(a)=e}
 R_i(d;a)\,\overline V_d\odot Q_a.
\end{aligned}
\]

Diagonal embeddings, transpose gathers, old-memory skips and endpoint gathers
use their corresponding scatter-add adjoints. Backpropagate these arrays
through the same pointwise maps and add contributions to shared parameters.

For the arbitrary joint token contraction, let Phi_{ab}=phi_i(xi_i(a,b)).
Then

\[
\overline\Phi_{ab}=\sum_c M_i(c;a,b)\,\overline A_c,
\qquad
\overline\theta\mathrel{+}=
 \sum_{a,b}(D_\theta\phi_i(\xi_i(a,b)))^T\overline\Phi_{ab}.
\]

Apply its input Jacobian and scatter both state slots, relation slots and
object slots to their sources. When a=b, both state-slot contributions must
be added. Multiplicities are structural constants, not learned weights.

For the dense sine identity S=AC+BD, each channel has

\[
\begin{aligned}
\overline A&=\overline S C^T,&\overline C&=A^T\overline S,\\
\overline B&=\overline S D^T,&\overline D&=B^T\overline S,\\
\overline R&=\omega(\overline A\odot B-\overline B\odot A),\\
\overline T&=\omega(-\overline C\odot D+\overline D\odot C),\\
\overline u_z&=\sum_y\overline T_{zy},&
\overline L_{zy}&=\overline T_{zy}.
\end{aligned}
\]

Then differentiate the original affine routes. These are precisely the
derivatives of the summed sine messages over the reals. On finite classes,
use the weighted bilinear adjoint above, followed by the same pointwise
derivatives and the source-diagonal gather adjoint; unweighted dense transpose
formulas cannot simply be applied to the small class arrays. A hypothetical
learned frequency also admits differentiation through the identity, but the
current frequency is a configuration constant.

### Why parameter gradients agree, and where multiplicities belong

Let E_i expand one class state to every represented pair. The forward
identities establish layerwise commutation

\[
E_i\widehat F_i(Z,\theta)=F_i(E_{i-1}Z,\theta).
\]

The weighted readout establishes equality of the scalar loss functions for
every parameter vector. Differentiating gives equality of parameter gradients
where the functions are differentiable. For ReLU kinks, a consistent derivative
convention must be used on corresponding identical preactivations; one should
not claim a unique classical derivative where none exists.

The compressed state adjoint is E_i^T times a dense adjoint: it is the **sum**
over occurrences, not a per-occurrence gradient. An intermediate dense adjoint
need not be constant on a forward color class because later refinement can
separate its occurrences. Consequently:

- initialize a linear pooled-readout adjoint with w_i(c) times its upstream
  vector; for nonlinear pooling, also apply the readout Jacobian;
- use the transition adjoints as written, without another w_i(c) factor at
  every layer;
- do not divide class adjoints by class size before updating shared weights;
- do not claim reconstruction of every independently perturbed dense input
  derivative. The guarantee concerns shared parameters and class-respecting
  inputs, not perturbations that split an initial class.

Checkpointing can recompute class/token activations during backward. Adam,
gradient accumulation and weight decay then receive the same mathematical
parameter gradients under the same schedule. Floating-point optimizer
trajectories need not coincide after changing an executor.

## 7. Memory and compiler requirements

Let q_i=|C_i|, d_i=|D_i|, Z_i=nnz(M_i), and T_i be the number of distinct
ordered old-class tokens. A straightforward representation stores
O(sum_i(q_i+Z_i)) integer metadata. With recomputation, pair-state activation
storage is governed by the retained q_i times hidden widths, plus a bounded
token or contraction workspace; G²N² additionally retains d_i node states.
Simple sparse bilinear evaluation takes O(Z_i h) contraction work. Generic
token-MLP evaluation costs O(T_i times MLP cost + Z_i h), with sharing when
useful. The current single-hidden-layer affine factorization reduces repeated
first-affine work, and sine eliminates token-MLP evaluation altogether.

Neither small q_i alone nor a coarser partition guarantees a small Z_i. Each
row has at most N occurring replacement tokens, but there may still be up to
q_i N incidences. A complete table of all class triples is unnecessary; dense
materialization would usually destroy the proposed benefit.

Exact integer metadata must be retained with checked integer widths. Casting
counts to a floating type can itself round them: binary32 represents every
integer only through 2^24, and binary64 through 2^53. Class weights can be much
larger than a single replacement count. Keep compiler validation in integer
arithmetic and report the numerical weighted-sum policy separately.

The largest unresolved problem is constructing these classes and transitions
without first storing N^2 colors or a color for every complete orbital. A
planner that stores those arrays merely moves the existing obstruction to
host memory or disk. Representative-only transition storage can avoid a full
CSR, but recovering each row still needs an exact replacement enumerator.
It does not by itself supply an implicit compiler for a huge iterated line
graph. Finite-round class and transition counts for the large depth-three
carriers remain unknown.

## 8. Real equality, floating arithmetic, and BREC

There are three separate properties:

1. Equality of real functions and their parameter gradients, proved above.
2. Agreement within a declared floating-point tolerance on measured inputs.
3. Reproduction of a particular historical executable's bits and RPC score.

The first does not imply the other two. Grouping m repeated values as m*v
changes rounding relative to repeated addition. A matrix kernel chooses a
different reduction tree from a chunked message loop. Atomic scatter-adds can
be nondeterministic. The sine identity additionally changes argument rounding:
computing sin(omega*(R+T)) differs from computing separate sine/cosine values
of omega*R and omega*T, even before summation. Large arguments and cancellation
can magnify relative discrepancies. The identity does not promise better
numerical stability.

The earlier ilg-wl paper's FP64 profile uses globally value-sorted replacement
and readout sums. Sorting class tokens and multiplying by their counts does
not reproduce that dense repeated-value reduction tree. Sorting independently
inside chunks does not reproduce a global sort. The two-product sine form
also does not reproduce the individual floating-point messages being sorted.
It therefore requires its own precision and permutation audit; it is not an
unverified shortcut to the old 359/400 reproduction.

A reproducible executor can define a canonical structural ordering of classes
and tokens, deterministic weighted reductions, and a documented precision
policy. It must avoid floating feature-based class merging. An exact
accumulator could address summation reproducibility, but cannot undo changed
rounding of preactivations or the trigonometric factorization itself. Cost and
stability of any such policy must be measured.

For BREC, structural plans may be transported through known vertex
permutations and reused across weights/models when the primitive features and
action bindings match. This is execution metadata reuse. Preserve the
declared independent samples, model forwards, gradient schedule, and
reliability evaluation; do not copy a previously computed embedding into every
sample and label that repeated inference. Fully canonical exact execution can
produce zero relabelling covariance. Preserve the existing raw RPC and
degeneracy handling, and report any auxiliary gap or regularized statistic
under a separate label rather than silently replacing the primary score.

Plan compilation can itself perform the same refinement that certifies
distinguishability. A cheap subsequent neural phase does not establish a cheap
end-to-end isomorphism algorithm or trained separation. Report compilation,
storage, cache reuse, inference, backward, and reliability evaluation together.

## 9. Prior work and defensible contribution scope

Exact WL-based compression of GNN learning is already established. Bollen,
Steegmans, Van den Bussche and Vansummeren define equivalence through equality
of loss for every member of a shared hypothesis space. Their Theorem 3.11
supports finite-depth color-refinement reductions, not only stable partitions.
This is direct prior art for the general idea that a shallower GNN can use a
coarser exact quotient. Their node-message setting does not itself provide the
ordered replacement-pair tables and backbone-specific maps derived here.
[Learning Graph Neural Networks using Exact Compression, 2023](https://arxiv.org/pdf/2304.14793).

More broadly, color refinement has been used for dimension reduction of
linear systems and linear programs. It would be inaccurate to present
symmetry-aware exact computational compression as a new general principle.
[Grohe, Kersting, Mladenov and Selman, Dimension Reduction via Colour Refinement](https://arxiv.org/abs/1307.5697).

Fan, Che and Wu study model-class-oriented graph compression for GNN
inference, including structural preservation and approximate alternatives.
Their work further limits broad novelty claims about once-per-graph reusable
compression. Its inference results do not establish correctness or feasibility
of the present pair-transition training executor.
[Inference-friendly Graph Compression for Graph Neural Networks, PVLDB 2025](https://www.vldb.org/pvldb/vol18/p3203-fan.pdf).

There is also relevant prior implementation inside this project family:
[`ilg-wl/exact_color_quotient.py`](../../ilg-wl/experiments/neural_expressivity/exact_color_quotient.py)
already compresses the old joint ILG-3 recurrence with exact token
multiplicities, includes streaming/checkpointing, and has output/parameter
gradient parity tests including sine. Its stored color matrices remain
quadratic. The present tower
[`quotient_endpoint.py`](../src/ilg_tower/neural/quotient_endpoint.py) is another
small-carrier starting point, not an implicit large-carrier compiler.

A defensible proposed contribution is the combination of an unchanged-parameter
executor for the adapter's three backbone equations, a verified sine message
contraction, and a genuinely scalable implicit line-carrier compiler **if one
can be constructed and evaluated**. The first two require a production executor
and broader numerical validation; the third is still research. The bounded literature
search here did not establish priority for the specific sine implementation,
and no absence-of-prior-art claim should be inferred from it.

## 10. Recommended proof and evaluation gates

Before GPU work, establish the following in order:

1. Independently check every compiler map and full replacement row on small
   graphs, including asymmetric class-state assignments and nonconstant fixed
   object features. Check identities at every layer, not only final outputs.
2. Compare unchanged weights and every parameter gradient for all three
   backbones, with ReLU and sine where applicable, both normalization choices,
   residual choices for joint messages, multiple layers, readout modes, and
   empty carriers. Test the sine identity separately before composing it with
   class compression or Fourier products.
3. Compare the two-product sine form against the current token recurrence
   under modest and large preactivation magnitudes, in FP64 and FP32. Audit
   fresh permutations and below-required-depth negative controls. A large
   gap on one positive does not validate the executor or its RPC behavior.
4. Census q_i, Z_i, T_i and preparation costs under host/time/storage caps.
   Early stopping at the first WL distinction is not a valid plan for later
   neural layers. Make no full-400 memory promise from a partial trace.
5. Only after these gates, measure whether the sine product route and/or
   finite-round executor improve end-to-end cost on feasible large carriers.
   Keep full-400 fixed-r=3 coverage as an explicit unresolved requirement.

The earlier finite-round map proposal is mathematically sound for its stated
PPGN++ and G²N² scope. Its extension must add the joint-token equations,
sine specialization, encoder-specific empty behavior, and the weighted-adjoint
and numerical qualifications above. None of these derivations by itself
guarantees learned separation, a favorable compression ratio, or a completed
BREC experiment.
