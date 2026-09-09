# Exact executor scheduling for the line-adapted neural models

**Historical design memo, 8 September 2026.** The subsequent [local implementation and verification](STREAMING_EXECUTOR_LOCAL_VALIDATION.md) implements the three-state replay schedule with a more conservative stripe workspace. The four-stripe figures below remain design counts, not the implemented memory proxy. No GPU fit is established by this memo.

The strongest practical opportunity is to stream a feature-channel stripe through the entire product computation and its consumers, then recompute the corresponding derivatives. The existing channel setting only tiles block GEMMs: it does not prevent full-width spatial features, transforms, products, gradients, and update inputs from coexisting. A whole-layer executor can avoid most of those copies without changing weights, width, depth, activation, normalization, loss, or readout.

The constructive schedules below establish real-arithmetic equivalence and explicit logical buffer counts. They are **not measured CUDA peaks**, do not establish bitwise equivalence, and do not prove an optimal lower bound over all possible algorithms. Preserving a chosen `sin(5x)` profile is a requirement, not a proposed approximation. The inspected PPGN++/G²N² implementation currently uses ReLU; applying sine to those models is a separate profile choice. The retained capacity measurements concern that existing ReLU/LayerNorm profile. Native joint layers already support sine.

## 1. State size, arithmetic, and the measured failure

Write $q$ for pair orbitals, $p$ for vertex orbits, $h$ for a uniform feature width, $d$ for bytes per scalar, and $L$ for neural depth. Define

\[
 S=qhd,\qquad V=phd,\qquad \sigma=qcd,
\]

where $c\le h$ is a streamed channel width. The Fourier action has order $g$, character-block sizes $b_\chi$, and

\[
 \sum_\chi b_\chi^2=q,\quad B=\max_\chi b_\chi,
 \quad F=\sum_\chi b_\chi^3.
\]

Let $W=\sum_\beta s_\beta m_\beta\log_2 m_\beta\le q\log_2g$, with $s_\beta$ quotient transforms of length $m_\beta$ in bucket $\beta$. A Fourier product has arithmetic order $h(W+F)$. Channel streaming leaves that leading product arithmetic unchanged. It can change GEMM efficiency, launch overhead, and pointwise-map recomputation substantially.

The retained p345, $r=3,h=8,L=4$, FP32 Fourier receipts give $q=150{,}770{,}480$, $p=B=4{,}180$, $F=276{,}402{,}613{,}012$, and

\[
 S=4{,}824{,}655{,}360\text{ bytes}=4.49331\text{ GiB}.
\]

The allocation failures request 8.99 and 4.49 GiB, matching $2S$ and $S$. These are **size matches, not stack-proven allocation locations**. The expandable-allocation retry reports 86.98 GiB allocated and only 134.39 MiB reserved but unused before requesting another 4.49 GiB. Fragmentation alone therefore does not explain that failure. Its allocator allowance was 96,000,000,000 bytes, or 89.41 GiB; the device reported 94.97 GiB physical capacity. Both runs already used pair replay and layer checkpointing.

Sources: [first capacity receipt](../publication/evidence/pro6000_96gb_resume_v1/p345-ppgnpp-h8-L4-capacity.json), [expandable-allocation receipt](../publication/evidence/pro6000_96gb_resume_v1/p345-ppgnpp-h8-L4-expandable.json). Each receipt includes source hashes and a configuration. Neither contains a memory-allocation stack trace.

## 2. Where the current executor materializes full arrays

The following facts follow directly from the source; their individual peak contributions have not been isolated experimentally.

| Operation | Current materialization | Exact scheduling alternative |
|---|---|---|
| PPGN++ diagonal/off-diagonal maps | Both MLPs run on all $q$ rows, followed by `where` | Evaluate the selected map on each row tile; the diagonal is structural |
| PPGN++ transpose input | Full gathered transpose and a $q\times2h$ concatenation | Gather transpose rows only for a pointwise tile; partition the first affine map |
| Fourier multiplication | Full-width transformed operands, packed output, inverse output; both packed operands saved | Run a channel stripe through transforms, product, inverse and consumer before advancing |
| Fourier backward | Both full packed derivatives allocated together | Compute one operand derivative, transform and consume it, then the other |
| G²N² pair update | Product, Hadamard and embedded-diagonal branches, then $q\times4h$ concatenation | Accumulate their first-affine contributions into one update preactivation |
| G²N² diagonal/matvec | Node gathers and messages across all pair rows | Visit only diagonal rows; tile weighted source reductions |
| Pair readout | Masked pair tensors and weighted pair tensors | Weighted row-tile reductions; regenerate their simple adjoints |

Relevant source locations: [backbones.py](../src/ilg_tower/neural/backbones.py), lines 68–93, 125–132, 194–223, 266–279 and 330–350; [matrix_backend.py](../src/ilg_tower/neural/matrix_backend.py), lines 615–663; [fourier_backend.py](../src/ilg_tower/neural/fourier_backend.py), lines 200–220 and 287–384.

Deleting dead Python locals may help a less ambitious implementation, particularly PPGN++'s spatial product operands after their transformed copies have been saved. It cannot free a tensor still held by autograd, another view, or a saved context. Such lifetime edits offer no justified fixed saving without an ownership trace. The current `memory_estimate` is explicitly a conservative proxy, including a 24-state active-layer reserve, rather than an allocation ledger.

## 3. Fourier product and its exact adjoint

Let $T$ map spatial orbital coefficients to packed Fourier coefficients. For one feature channel,

\[
 P=T^{-1}(C),\qquad C_\chi=A_\chi D_\chi B_\chi,
 \quad A=T(U),\quad B=T(V),
\]

where $D_\chi$ is diagonal with inverse point-stabilizer orders. For a spatial output adjoint $\bar P$,

\[
 G=(T^{-1})^*\bar P,\qquad
 \bar A_\chi=G_\chi B_\chi^\top D_\chi,\qquad
 \bar B_\chi=D_\chi A_\chi^\top G_\chi,
\]
\[
 \bar U=T^*\bar A,\qquad \bar V=T^*\bar B.
\]

These are the compressed-coordinate Euclidean adjoints implemented by the current backend. The Walsh transform is symmetric but the complete transform, with its bucket-dependent scaling, is **not orthonormal**. Replacing an adjoint by an inverse without retaining those scalings is incorrect.

Channel stripes are independent through $T$, block multiplication, and $T^{-1}$. Arbitrary spatial rows are not independent through those operations: a quotient transform couples its whole quotient, and a character block product couples its inner block index. The simplest exact stripe still contains all $q$ orbital entries of $c$ channels. The transform tile must hold at least one complete quotient transform. A product-channel flag alone does not change these full transformed allocations.

An intermediate, modular design could keep full $U,V,P$, stream transforms over channels, save spatial inputs, and recompute transformed operands during backward. Its backward interface already needs up to $5S$: two operands, an incoming gradient and two returned gradients, plus stripe scratch. This is easier to validate than fusion but leaves major avoidable state copies around the product.

## 4. A constructive fused PPGN++ layer schedule

Use row-vector features, with every affine weight oriented accordingly. For each structural row type $a\in\{\mathrm{diag},\mathrm{off}\}$, write

\[
 U_i=f_a([Z_i,Z_{\tau(i)}]),\quad V_i=g_a(Z_i),\quad P=U\star V,
\]
\[
 A_i=Z_iW_{Z,a}+P_iW_{P,a}+b_a,\qquad
 Z'_i=N_a\big(\rho(A_i)W_{2,a}+b_{2,a}\big).
\]

Here $\tau$ is orbital transpose, $\star$ is the exact matrix product above, $\rho$ is the fixed activation, and $N$ is the fixed identity or LayerNorm. Separating the first affine update into $W_Z,W_P$ preserves the original concatenated affine map, with its bias added once.

### Forward

1. Retain old $Z$. Allocate $A$ and fill $Z_iW_{Z,a}+b_a$ in row tiles of size $u$.
2. For each channel stripe $J$, construct only $U_J,V_J$, using row-tiled producer MLPs. Transpose access gathers only the needed rows.
3. Compute $P_J=T^{-1}(T(U_J)D T(V_J))$.
4. For each row tile, add $P_{i,J}W_{P,a}[J,:]$ into $A_i$. Release the entire stripe before advancing.
5. After all channels contribute, apply the fixed activation, second affine map and normalization row by row. Overwrite each completed row of $A$ with $Z'_i$.

For uniform input, hidden and output widths, this uses **two full feature arrays**, $Z,A$, plus stripe/tile scratch. Neither the nonlinear activation nor LayerNorm may be applied to an incomplete channel sum. In-place reuse here is a custom executor schedule, not permission to modify arbitrary tensors saved by ordinary autograd.

### Reverse

The local inputs are $Z$ and $\bar Z'$.

1. Reconstruct $A$ using the forward stripe schedule.
2. In each row tile, recompute the second affine and normalization. Accumulate their parameter gradients and form $D_i=\partial\ell/\partial A_i$. Overwrite that row of $A$ with $D_i$.
3. After all incoming rows have been consumed, recycle the storage of $\bar Z'$ as $\bar Z$. Initialize it with $D_iW_{Z,a}^{\top}$; accumulate $W_Z,b$ gradients from $Z,D$.
4. For stripe $J$, regenerate its producer values/transforms and $P_J$. Accumulate $\bar W_{P,a}[J,:]=\sum_{i\in a}P_{i,J}^{\top}D_i$. Form $\bar P_{i,J}=D_iW_{P,a}[J,:]^{\top}$.
5. Apply the product adjoint above. Consume $\bar U_J$ and $\bar V_J$ through row-tiled producer VJPs, regenerating their hidden activations. Add their parameter gradients and their contributions to $\bar Z$, including the transpose scatter. Then release the stripe.

Only $Z,D,\bar Z$ are full-width arrays. Each chain-rule contribution is included once. For a one-hidden-layer producer, reconstructing its hidden features for different output stripes repeats arithmetic but does not add extra terms to the derivative: each stripe carries only its own final-output adjoint.

LayerNorm is row-local. With pre-normalization row $y$, $\hat y=(y-\mu)/\sqrt{v+\epsilon}$, and incoming gradient $g$, its input adjoint is

\[
 \bar y=\frac{a-\operatorname{mean}(a)-\hat y\operatorname{mean}(a\hat y)}
 {\sqrt{v+\epsilon}},\qquad a=g\odot\gamma.
\]

All statistics are computed over the full row width. The affine normalization parameters also receive their usual gradients. For a sine profile, use the unchanged $\rho'(x)=5\cos(5x)$. No approximation of either operation is required.

### Stripe lifetime ledger

Let one stripe have size $\sigma=qcd$. A serial forward can construct and transform $U_J$, release its spatial copy, then construct and transform $V_J$. Its maximum is three stripe arrays, excluding transform/GEMM internal tiles. After the product, release its transformed operands before the inverse and consumer.

In reverse, keep the two transformed operands while reconstructing $P_J$. During its inverse, four stripe arrays suffice. Release $P_J$ after the $W_P$ gradient. Transform its output adjoint, compute $\bar A_J$, release the transformed right operand, inverse-transform and consume $\bar U_J$, then compute and consume $\bar V_J$. Again, **four stripe arrays suffice** if those lifetimes are implemented deliberately.

For $K$ additional resident checkpoints, a logical uniform-width budget is therefore

\[
 M_{\mathrm{fwd}}\le(K+2)S+3\sigma+W_{\mathrm{scratch}}+M_{\mathrm{fixed}},
\]
\[
 M_{\mathrm{rev}}\le(K+3)S+4\sigma+W_{\mathrm{scratch}}+M_{\mathrm{fixed}}.
\]

These bounds describe named array storage under this proposed allocator/VJP schedule. They exclude allocator fragmentation, unexamined library workspace and accidental layout copies. Those must later be bounded separately. $M_{\mathrm{fixed}}$ includes parameters, optimizer state, summaries and any resident metadata. With update hidden width $m\ne h$ and equal input/output width $h$, reserve $qd(h+\max\{m,h\})$ forward, allowing the accumulator allocation to hold the eventual output, and $qd(2h+m)$ in the local reverse. Producer hidden widths enter row-tile scratch.

For transform tile size $t$, a conservative source-derived tile allowance is

\[
 W_{\mathrm{scratch}}=
 O\!\left(\max\{t(cd+16),\, B^2cd\}+uhd+h^2d\right).
\]

The current code uses the more explicit allowances $t(5cd+16)$ and $4B^2cd$. These are proxies for a future stripe implementation too; they are not a substitute for checking actual GEMM/layout allocations.

The critical time tradeoff is channel mixing in producer MLPs. A stripe of their output still needs every hidden channel. Without storing all hidden features, the hidden computation is repeated roughly $\lceil h/c\rceil$ times. For comparable widths,

\[
 T_F(c)=\Theta\!\left(qh^2\lceil h/c\rceil+h(W+F)\right).
\]

The custom reverse has the same asymptotic order with larger constants: it reconstructs $A$, reconstructs products for weight gradients, and performs both product adjoints. Saving a preactivation can reduce this recomputation at the cost of another full state. The best $c$ is a memory/throughput choice, not automatically one channel.

## 5. G²N² and native sine joint layers

For G²N², keep old pair and node memories $Z,H$. Partition the pair-update first affine map into its old-state, product, Hadamard and diagonal components. Accumulate the product by stripes as above. Evaluate Hadamard contributions in row tiles and diagonal contributions on the $p$ diagonal rows only. Compute the node matvec from the **old** $Z,H$:

\[
 v_{s,c}=\sum_{o:\,\mathrm{src}(o)=s}
 \nu_o\,a(Z_o)_c\,b(H_{\mathrm{tgt}(o)})_c,
\]

where $\nu_o$ is the backend valency. Its reverse can regenerate each message tile and accumulate pair/node adjoints, with the same valencies. The logical bound becomes $2(S+V)$ forward and $3(S+V)$ reverse, plus product stripes, checkpoints and tiles. CUDA repeated-index accumulation can alter reproducibility; a deterministic reduction order is a separate numerical requirement.

The native joint sine recurrence has an additional exact identity. The current first message affine map is

\[
 t_{igj,c}=u_{g,c}+L_{gj,c}+R_{ig,c}.
\]

For the selected frequency $\omega=5$, put $D_{gj,c}=u_{g,c}+L_{gj,c}$. Then

\[
 \sum_g\sin(\omega t_{igj,c})=
 [\sin(\omega R_c)\cos(\omega D_c)]_{ij}
 +[\cos(\omega R_c)\sin(\omega D_c)]_{ij}.
\]

The products are ordinary matrix products; compressed execution must retain the Fourier stabilizer factors. Process the two products sequentially into the same consumer accumulator, then release their stripes. Apply the original second affine and its **$N b_2$** bias contribution, original update, residual and normalization. Because the message's second affine and update's first affine have no intervening nonlinearity, their small weight matrices can also be composed algebraically, provided reverse mode differentiates that composition and both bias paths correctly.

This removes the nonlinear three-index message tile without changing the sine. Dense leading product work remains cubic in carrier order; Fourier work remains proportional to the character-block cubic sum. It does not remove $q\times h$ state storage. Unlike PPGN++'s nonlinear producer MLP, these routes are affine before sine and a selected route-output stripe can be computed directly: repeated all-hidden-channel producer evaluation is unnecessary. The identity is specific to this single-hidden-layer additive message structure; it does not justify replacing an arbitrary nonlinear message MLP by a product.

Source: [layers.py](../src/ilg_tower/neural/layers.py), lines 89–221. The retained [24-case CPU algebra audit](../publication/evidence/executor_formulation_v1/sine_identity_cpu.json) compares the literal message, existing affine factorization and two-product identity, including all input and parameter gradients. Full-encoder, streamed-schedule and GPU validation remain pending.

For a generic orbital backend without Fourier, the same consumer/producer stripe schedule applies with product work $\Theta(qNh)$ and target/replacement tile scratch. Its product adjoint must still accumulate every replacement contribution. It lacks the Fourier arithmetic reduction.

## 6. Readouts, terminal elimination, and replay across the network

For the current PPGN++ pair readout,

\[
 s^\mathrm{diag}=\sum_{o\in\mathrm{diag}}w_o Z_o,\qquad
 s^\mathrm{off}=\sum_{o\notin\mathrm{diag}}w_o Z_o.
\]

Its reverse is just $\bar Z_o=w_o\bar s^{a(o)}$. Store only the tiny summaries and later inject this adjoint into each layer's accumulated state adjoint. Neither full masked products nor a separate readout tape are needed. If a model has a learned pointwise readout before pooling, apply and differentiate that nonlinear readout **before** reducing; pooling its inputs first would change the model.

The final layer's output rows can be pooled immediately and discarded. This eliminates a separate final state and its tape. However, under channel streaming the final update still needs the full preactivation accumulator $A$ until all product channels contribute. Terminal pooling therefore does **not** automatically subtract another $S$ from the fused $2S/3S$ bounds. Removing $A$ as well requires storing products elsewhere, accumulating out of core, or repeating global transforms/products for output row tiles. A naive last option can multiply expensive global work by the number of output row tiles. The current inverse transform has no selected-output-row API.

Whole-encoder reverse mode can first differentiate the small final head with respect to its summaries, then process layers backward. Keeping all layer-input checkpoints costs $\Theta(LS)$ even though internal layer tapes are checkpointed. At the opposite endpoint, reconstruct the required layer input from the initialization for each reverse step. This keeps only a constant number of full states, and performs

\[
 \sum_{\ell=1}^{L}(\ell-1)=L(L-1)/2
\]

additional prefix forward layers, beyond the initial forward and local reverse recomputation. An incoming state adjoint can coexist with the two arrays of a prefix forward, so the three-state active bound still covers that phase. Intermediate checkpoint schedules trade these repeated prefixes against $K$ stored states. General activation-checkpointing tradeoffs are established in [Chen et al., 2016](https://arxiv.org/abs/1604.06174); the counts here are for this proposed recurrence schedule, not performance predictions imported from that work.

Finally, for graph branches $e_b=f_\theta(G_b)$,

\[
 \nabla_\theta\ell=\sum_b J_\theta f_\theta(G_b)^\top\bar e_b.
\]

Evaluate small branch outputs first, differentiate the loss with respect to them, then recompute and reverse one branch at a time. Shared parameters receive a sum before the unchanged optimizer step. This applies to left/right graphs and to root/top adapter branches. At depth zero the general adapter duplicates one embedding, so add its two output adjoints before one encoder reverse. A protected graph-order coordinate has no trainable encoder derivative. Existing [gradient_replay.py](../src/ilg_tower/neural/gradient_replay.py), lines 11–64, implements left/right replay only; [universal_adapter.py](../src/ilg_tower/neural/universal_adapter.py), lines 166–175, still computes root and top within one call.

## 7. What these schedules would and would not fit

For p345 and $c=1$, the designed active reverse term $3S+4\sigma$ is:

| Fixed feature profile | One $S$ | $3S+4\sigma$, before all other costs |
|---|---:|---:|
| $h=8$, FP32 | 4.49 GiB | 15.73 GiB |
| $h=32$, FP32 | 17.97 GiB | 56.17 GiB |
| $h=32$, FP64 | 35.95 GiB | 112.33 GiB |

These are logical array counts for an unimplemented whole-layer VJP with no additional resident layer checkpoints. They cannot be cited as achieved peaks. They do show why full-width FP32 fusion is worth analyzing, and why this particular all-device schedule **cannot** fit the previous width-32 FP64 profile inside 96 GB on p345, even before overhead.

Exact host/off-device storage provides another point on the tradeoff curve. Retaining old $Z$ on the host while streaming producer input tiles can remove one device-resident full state; device $D,\bar Z$ remain. For p345 at width 32, FP64, $c=1$, the resulting designed active term $2S+4\sigma$ is **76.39 GiB**, before scratch, metadata and any device checkpoints. This is an explicit candidate for preserving that profile, not a measured fit. Moving update accumulators/adjoints to host as well can reduce device storage toward $O(qcd+uhd)$, at the cost of repeatedly transferring row tiles and storing $\Theta(qhd)$ or more on the host. A straightforward stripe-wise host accumulator transfers $\Theta((h/c)S)$ bytes per pass, in addition to stripe transforms and checkpoint traffic. Recomputing instead of transferring has a different, potentially much larger global-product cost. Neither option is a free memory reduction, and neither has been benchmarked here. Host graph-plan memory is already about 22.8 billion bytes for the two p345 plans.

These state counts are not universal impossibility bounds. They concern explicit orbital-feature schedules. Conversely, constant-factor savings on p345 do not establish that every BREC graph at fixed $r=3$ fits: larger $q$, metadata and arithmetic must be checked separately without substituting an easier/adaptive-depth experiment.

## 8. Why incidence factorization is not a general state compression proof

For unsigned vertex-edge incidence $B_G$ of a finite simple graph,

\[
 A_{L(G)}=B_G^\top B_G-2I.
\]

This gives an exact initial adjacency representation and useful linear matvec identities. It does not show that all learned pair states remain an incidence product or have a fixed small rank. The model repeatedly mixes channels and applies nonlinear functions entrywise.

Even a rank-one numerical matrix $X_{ij}=a_i b_j$ can become full rank after elementwise sine. In the expansion of $\sin(\epsilon a_i b_j)$, distinct odd powers yield Vandermonde factors; for generic distinct nonzero $a_i^2,b_j^2$, the leading nonzero determinant term has exponent $1+3+\cdots+(2n-1)=n^2$. Thus no universal fixed-rank closure follows from sine. This generic argument does not rule out additional structure on a particular graph family; such a representation needs its own closure and differentiation proof.

The joint sine addition identity above avoids this obstruction for one special additive three-index expression. It factors a sum of sines into two products of pair matrices; it does not force those pair matrices themselves into a small incidence factorization. The existing Fourier algebra already exploits an exact automorphism action while keeping the spatial nonlinearities explicit.

## 9. Design decision and required evidence before implementation

The proposed target is a whole-layer custom VJP with explicit buffer ownership, end-to-end product stripes, selected diagonal/off-diagonal maps, row-local normalization, weighted readout adjoints, and encoder/adapter replay. A modular striped product is a smaller intermediate step but should not be presented as achieving the fused bounds. For a fixed width-32 FP64 target, choose an explicit off-device-storage or more expensive recomputation policy before asserting a device budget.

The mathematical obligations are: preserve the transform adjoints and stabilizer factors; account for every branch/parameter contribution; keep updates based on old memories; preserve affine biases and residuals; preserve nonlinear readouts and loss scaling. The engineering obligations are: a phase-by-phase allocation/alias ledger, bounded tile/layout workspaces, checkpoint ownership, deterministic replay contexts, and separate CPU/device budget accounting.

Later validation must compare outputs and parameter/input gradients against the original recurrence on small graphs, including unequal orbit sizes, nontrivial stabilizers, diagonal branches, optional LayerNorm, and the selected sine profile. Sine makes reduction-order errors relevant to permutation stability: real-arithmetic equality does not guarantee matching finite-precision separation scores. The current pair-replay guard requires exact repeated embeddings, so a deterministic executor schedule must be used in both no-gradient and replay passes. The retained single-layer sine identity audit is relevant supporting evidence; it does not validate the proposed fused schedules or their training behavior.

### Source snapshot

Inspected Git HEAD: `c372f5f2cdb0253c07f09a08a24b5b3d89af68f6`. Unrelated dirty mathematics files were left untouched. SHA-256 values:

| Source | SHA-256 |
|---|---|
| `src/ilg_tower/neural/backbones.py` | `180cd7ea104a5b553d387e0810910666ee561ec96d1041fdda93cdb7ed3294c0` |
| `src/ilg_tower/neural/fourier_backend.py` | `2b085a755e20829b38e3edfa0665752ca8ad5d652869fae8c37ef167045036b0` |
| `src/ilg_tower/neural/matrix_backend.py` | `a1cd63546213f66ddc448d1ae795a1b578f743ee240fd3ff0fe2827d9c3e50c1` |
| `src/ilg_tower/neural/layers.py` | `c0870c2c365186a9ffab41e2e1d1e632b6b45bb0190ae235f8af8edaed23ea77` |
| `src/ilg_tower/neural/gradient_replay.py` | `09d1f0a805e5928944044c94de194483622e9024e4da753993daefbcfe4be07d` |
| `src/ilg_tower/neural/universal_adapter.py` | `cf14b33a7cafb2ef4b11499ed91169d7dd453725d0e1b78373904dda335a20c3` |
