# Research handoff: practical exact execution of GNNs on iterated line graphs

Please approach this as a mathematical algorithms problem, using your strongest reasoning. An earlier coding agent implemented and tested several correct local optimizations without first establishing a practical end-to-end algorithm. I want you to challenge the formulation and conclusions below, search for a cleaner solution, and formulate the complete algorithm before suggesting implementation.

This prompt is self-contained. Optional repository references appear at the end; do not assume you can access them. Distinguish supplied evidence, independently derived claims, conjectures, and things requiring experiments. Do not interpret a failed representation as an impossibility theorem for the problem.

## 1. Research context and actual objective

We are writing a graph-learning paper about augmenting expressive GNNs with repeated line graph transformations. For a finite simple unlabelled graph G, let L(G) be its line graph and L^r(G) its r-fold iteration.

The intended experiment measures how a line-graph adaptor improves three existing expressive architectures on BREC: PPGN++, G²N², and our joint ILG-3-GNN. The practical obstacle is executing the existing models on the transformed graphs.

Find the simplest practical **exact executor** for these models, ideally sharing the main execution primitive across them, that can train the full 400-pair BREC benchmark with every graph evaluated at **exactly r=3**.

The current target is one GPU with approximately **96 GB** memory. Fitting within 80 GB would be better, but 96 GB is the present target. Account for actual available bytes and workspace. Host/NVMe resources are finite and must be included in the cost; moving terabytes off the GPU is not automatically practical.

The main fixed workload is **width 32 and four neural interaction layers**. Earlier exploratory profiles used five layers; keep those separate. Line depth r and neural layer count ell are different parameters. Every pair at r=3 is required, including pairs already separable at smaller r.

Preserve weights, width, neural depth, activation, normalization, readout, loss, gradients and optimizer update boundaries. Do not silently replace the model with sampled replacements, sparse edge-only messages, approximate ranks, a different WL-equivalent architecture, fewer layers, a smaller width or adaptive r. Such alternatives may be discussed separately if exact execution cannot be made practical.

The models have conventional ReLU versions and selected sine variants using sin(5x). The configured practical normalization is channelwise LayerNorm. Preserve whichever profile is selected; the primary target includes sin(5x). LayerNorm is a practical profile choice, not itself a fixed-width completeness guarantee.

BREC training is per graph pair, so different pairs need not coexist on the GPU. But one side of one hard pair can already exceed memory. Relabelings, epochs and repeated forward/backward evaluations still matter. Current runner defaults include 32 relabelings, up to 20 epochs, output dimension 16 and batch_graphs=32; an executor must preserve the selected protocol rather than equating one successful forward with benchmark feasibility.

The general adaptor uses the root and top carrier; its connected-case variant uses only the top carrier under the stated injectivity conditions. Branches may be replayed sequentially with the same loss cotangents. This reduces simultaneous tapes but not the size of one hard top carrier.

**Requested outcome:** a concrete end-to-end algorithm with credible storage, arithmetic, preprocessing and backward costs on the hard instances below. If you cannot find one, give a precise, bounded negative assessment and identify the smallest additional assumption or change that would enable a viable approach. Do not disguise an open subproblem as an implementation step.

## 2. Models and operation contract

Write X=L³(G), N=|V(X)|, and Z_ij for an ordered-pair feature vector. The models use **all ordered pairs**, including nonedges, and replacements k range over all N vertices.

All products below are channelwise matrix products:

\[
 (U\star V)_{ij,c}=\sum_{k=1}^{N}U_{ik,c}V_{kj,c}.
\]

Channel mixing in surrounding affine maps is unrestricted. Readout uses unnormalized sums. Do not replace sums by means or move a nonlinear map across a sum.

### PPGN++

Initialization is the three atomic indicators: equality, adjacency, distinct nonadjacency. A layer is

\[
 U_{ij}=\phi_{\delta_{ij}}([Z_{ij},Z_{ji}]),\qquad
 V_{ij}=\psi_{\delta_{ij}}(Z_{ij}),\qquad P=U\star V,
\]
\[
 Z'_{ij}=\operatorname{Norm}\!\left(
 \eta_{\delta_{ij}}([Z_{ij},P_{ij}])\right).
\]

Here each phi, psi and eta is an independent affine–activation–affine MLP, with distinct diagonal/off-diagonal branches. Norm is the configured identity or LayerNorm. The graph head consumes concatenated diagonal/off-diagonal sum summaries from every configured layer, including initialization in the all-layer profile.

### G²N²

It retains pair states Z and node states h. Initialize Z=(I,A_X), h=1. All branch maps below are learned linear channel maps:

\[
 P=(aZ)\star(bZ),\qquad Q_{ij}=(cZ_{ij})\odot(dZ_{ij}),
\qquad D_{ij}=\mathbf1_{i=j}\,e(h_i),
\]
\[
 v_i=\sum_j f(Z_{ij})\odot g(h_j),
\]
\[
 Z'_{ij}=\operatorname{Norm}_{p}
    \left(\eta([Z_{ij},P_{ij},Q_{ij},D_{ij}])\right),
\quad
 h'_i=\operatorname{Norm}_{v}\left(\zeta([h_i,v_i])\right).
\]

Both updates use **old pair and old node memories**. Pair and node readouts retain the configured layer summaries. Branch widths may differ; use width 32 for the concrete main-workload estimates.

### Joint ILG-3-GNN

Initialization is a shared MLP of the two object features and the learned atomic-relation embedding. BREC object features are constant ones. At each layer,

\[
 m_{ij}=\sum_k \Phi\!\left(
 [x_k,E(\rho(k,i)),E(\rho(k,j)),Z_{kj},Z_{ik}]
 \right),
\]
\[
 Z'_{ij}=\operatorname{Norm}\!\left(
 \Psi([Z_{ij},m_{ij}])+\epsilon_{\rm res}Z_{ij}\right).
\]

Keep the selected residual flag. Phi has **one hidden nonlinear layer**, followed by an affine output. Each configured layer has an independent nonlinear pair-readout chi:

\[
 q_\ell=\sum_{i,j}\chi_\ell(Z^\ell_{ij}),
\]

followed by the unchanged graph head and object branch. Pooling Z before chi is incorrect.

For empty carriers, the current joint encoder returns an exact parameter-connected zero with zero derivatives; the other encoders retain their biased heads on zero summaries. This distinction matters for complete all-graph support, though not the large-case bottleneck.

## 3. What “exact” means

Separate three requirements:

1. Structural exactness: no missing pairs/replacements, exact integer multiplicities.
2. Mathematical exactness: identical real-valued function and parameter gradients, with the existing derivative convention at nonsmooth points.
3. Numerical fidelity: explicitly assessed floating-point errors under the declared precision and reduction order.

Bitwise equality is not required merely because contractions are reassociated. But a mathematically exact rewrite is not automatically reliable for BREC with oscillatory activations. Close learned features cannot simply be merged: equality of forward values at one parameter setting need not preserve derivatives.

No GPU is currently rented for this task. First solve and review the theoretical algorithm; hardware verification comes afterward.

## 4. Concrete scale

For a d0-regular root on n0 vertices, set K=L(G), with n=n0*d0/2 vertices and degree d=2*d0-2. Then

\[
 X=L^2(K),\qquad N=n\binom d2.
\]

Each X vertex is a K-wedge x=(a,{b,c}), with b,c distinct neighbors of a. Arms are unordered.

| BREC pair | Root order | Root degree | N at r=3 |
|---|---:|---:|---:|
| 146 | 35 | 18 | 176,715 |
| 360 | 63 | 30 | 1,562,085 |
| 363 | 63 | 30 | 1,562,085 |

Both sides have these orders/degrees. The full benchmark also contains irregular roots.

For N=1,562,085:

- N²=2,440,109,547,225 ordered pairs.
- One dense width-32 FP32 pair state occupies approximately **312.3 TB**, in decimal units.
- One conventional width-32 product requires approximately **2 N³*32 = 2.439×10²⁰ scalar operations**.
- Even at an illustrative sustained **1 PFLOP/s**, that one product is 67.8 hours. This is an arithmetic yardstick, not a GPU specification, measured ETA or universal complexity lower bound.

## 5. Existing exact approaches and their boundaries

### A. Automorphism/orbital and Fourier execution

The existing executor shares pair features across orbits of an admissible automorphism action. If q is the number of ordered-pair orbits, one state costs q*w*b bytes. Exact Fourier block products can reduce multiplication cost for suitable actions, but retain q scalar degrees of freedom per feature channel.

A full-400 capacity audit, using verified group/lifting evidence where available, excludes at least 55 pairs at width-32 FP32 from 96 GB for **one orbital state alone**. One side of pair 363 requires at least **1.220 TB even for a single FP32 channel**. These bounds concern complete orbital coefficient storage.

On pair 345, N=109,156 and q=150,770,480. One width-32 FP32 state costs 19.30 GB; three cost 57.90 GB before workspace and metadata. A fused schedule could plausibly improve this case. Full FP64 doubles those amounts. Earlier width-eight runs exceeded their memory allowance due to simultaneously live state-sized buffers; allocator tuning did not fix them.

A proposed whole-layer schedule partitions affine weights to avoid concatenations, streams product channels into update preactivations, and replays derivatives. Its designed local ledger is roughly two full states forward and three backward, plus channel/tile workspaces. This is not a measured GPU implementation or a solution where one full state already exceeds capacity.

### B. Finite-round pair-class execution

Let c_0(i,j) be the atomic relation, and define exact ordered joint pair refinement

\[
 c_t(i,j)=\left(c_{t-1}(i,j),
   \operatorname{multiset}_k(c_{t-1}(i,k),c_{t-1}(k,j))\right).
\]

This is often called 2-FWL and is the pair-refinement convention used here for the paper's 3-WL-equivalent models. Please keep the recurrence explicit to avoid indexing conventions.

Let C_t be the number of occurring colors and

\[
 M_t(c;a,b)=\#\{k:c_{t-1}(i,k)=a,\ c_{t-1}(k,j)=b\},
 \quad c_t(i,j)=c.
\]

One learned state per color suffices. A bilinear product becomes

\[
 P_c=\sum_{a,b}M_t(c;a,b)\,U_a\odot V_b.
\]

For joint messages, evaluate the original nonlinear message on each ordered class pair and use the same multiplicities. Predecessor, transpose, endpoint-diagonal, atomic and multiplicity maps route all remaining operations.

This gives feature storage O(w sum_t C_t), plus transition/lookup metadata, and roughly O(sum_t(C_t*w²+nnz(M_t)*w)) bilinear work. These terms must include **compilation** costs. The old literal compiler materializes N² integer colors and visits replacements; it cannot serve the hard cases.

Readout weights count represented pairs. In backward a class cotangent is the sum of the corresponding dense cotangents; do not multiply by class size again at every layer.

### C. Exact compact early structure

For regular roots, the first-round pair partition on X has at most eight colors:

- D: equality, common-neighbor count 4d-6;
- E_minus/E_plus: adjacency, common-neighbor counts 2d-4 and 2d-3;
- M_j, j=0,...,4: distinct nonadjacency, common-neighbor count j.

For K-wedges x,y, M_0 is exactly disjointness of their three-coordinate supports.

An analytic first-round compiler exists. Degree-conditioned extensions cover irregular roots. All 800 BREC graph sides have completed first-layer preparation and width-32 FP64 sine5 first-layer forward/local-gradient evaluation across the three models. **That is not complete four-layer execution or a separation result.**

For regular roots, a requested second-round histogram is computable from

\[
 n,\ d,\ A_K[S,S],\ (A_K^2)[S,S],
\]

where S contains at most six K vertices from the two target wedges. It uses at most 118 counting categories and returns an 8×8 histogram, without enumerating N replacements. There is a tested bounded batched implementation.

For disjoint targets, this simplifies to two endpoint triples

\[
 (\tau_x,U_x,V_x)=
 (A_{bc},(A^2)_{ab}+(A^2)_{ac},(A^2)_{bc}),
\]

and ten cross statistics from adjacency/common-neighbor counts. The complete histogram has at most 37 nonzero entries; the mixed non-M_0 block has at most 22. For K=L(G) with regular G, second-round diagonal colors have at most 18 possibilities by a loose bound; the hard examples have exactly 12.

Thus requested second-layer features can be produced from a small shared message bank and exact structural counts. **A cheap query is not a cheap complete product or a complete class-multiplicity census.**

There is also an exact first-color matrix-vector operator: all eight A_alpha*v can be evaluated in O(N+n²) work/storage using 34 coordinate-matching inclusion–exclusion patterns, reduced by arm symmetry to 19 marginal/gather routes. It works for arbitrary vector weights. The audited integer implementation enabled the growth certificates below. It does not directly multiply arbitrary later learned pair matrices.

### D. Exact sine addition rewrite

The joint message's first affine preactivation decomposes as

\[
 R_{ik,c}+u_{k,c}+L_{kj,c}.
\]

Put T_kj=u_k+L_kj. For each channel,

\[
 S=\sin(\omega R)\cos(\omega T)
    +\cos(\omega R)\sin(\omega T),\qquad \omega=5,
\]

where juxtaposition is matrix multiplication. The complete message aggregate is the second affine map applied to S, with **N times its output bias**.

This identity preserves the real function and gradients and removes explicit nonlinear triple-message evaluation. It applies to the current single-hidden-layer message MLP, not arbitrary deeper MLPs.

It is **not** low matrix rank. For example Z_ij=ij*pi/[omega*(N+1)] has rank one, while sin(omega Z_ij) is the full-rank discrete sine transform matrix. This rejects a universal fixed-rank preservation assumption, not every structured fast representation or the actual reachable matrices of these models.

### E. Final-layer streaming and replay

A shared final-layer reducer is implemented for all three models. It generates complete target histograms in batches, performs the entire update/normalization/readout, pools immediately, and reconstructs batches during backward.

It retains no final pair state or per-batch forward tape. It still retains its supplied prefix states and needs a way to produce final inputs. Actual analytic integration currently supports regular-root r=3 with **two** neural updates; it must not be presented as four-update support.

Bounded-memory recursive backward requires explicitly reconstructing a tile's full aggregate to obtain its update cotangent, then replaying replacement blocks and recursively propagating operand cotangents. Ordinary autograd retaining all child tapes defeats the bound.

## 6. End-to-end approaches already rejected

### Recursive tiling without useful reuse

Let B be a tile width and Q=ceil(N/B). Start from the analytic second-layer oracle and recursively generate later tiles.

An optimistic product-only recurrence is

\[
 T_3(B)=2Q\,T_2(B)+O(QB^3w),\qquad
 T_4(B)=2Q\,T_3(B)+O(QB^3w).
\]

There are Q² final tiles. This gives O(N⁴w/B) contraction work plus O(N⁴/B²) second-layer pair queries. Transpose/predecessor requests and other branches add work.

At N=1,562,085 and B=4096, the padded schedule's repeated third-layer products alone require approximately 1.873×10²³ operations: 2,168 days at the hypothetical sustained 1 PFLOP/s, forward on one graph only. Smaller B is worse. This schedule was rejected before implementation.

Tiling may bound live pair memory by O(ell*B²*w), with O(ell*N*w) node memories, but this does not rescue its runtime. The above is a cost for that schedule, not a general lower bound.

### Fixed induced-root-pattern algebra

Each X vertex consists of three selected root edges, forming a marked star/path/triangle on at most four root vertices. The marked induced root pattern tau(x,y) on at most eight vertices determines the regular-root second-round pair color. Hence Z²_ij=v[tau(i,j)] is valid.

Pointwise activations and LayerNorm preserve this grouping. A product requires

\[
 p_{st}(i,j)=\#\{k:\tau(i,k)=s,\ \tau(k,j)=t\},
\]

which counts extensions through at most twelve root vertices and need not be constant on tau(i,j).

The failure is visible in existing certificates: a single marked X vertex has at most **13** induced root types (six star, six path, one triangle), while the third-round diagonal class counts below are far larger. Thus the fixed local-type partition does not close under the next refinement/product operation.

Refining with extension counts repairs that step, but creates graph-dependent profiles; nonlinear functions of these profiles do not automatically have a bounded-degree motif-polynomial representation. The following product needs distributions of the richer profiles.

### A small complete matrix basis

Suppose a real linear matrix space V contains I,J,A_X and is closed under ordinary and Hadamard products. It contains every joint-refinement color mask:

1. Atomic masks belong to V.
2. If current masks E_a belong to V, products E_a E_b record replacement counts.
3. Finite polynomial interpolation evaluated entrywise gives indicators for each count value.
4. Hadamard-multiply those indicators and the predecessor mask to obtain the next color masks.

If refinement becomes discrete, V is the entire N×N matrix algebra.

This rejects a **small complete basis/coefficient representation closed under all operations** on the certified example below. It does not establish a storage lower bound for every execution: a full-dimensional algebra may have few generators; a particular matrix may have a short symbolic circuit, parameter-dependent factors or a more economical finite-depth representation.

## 7. Certified class growth: evidence, not neural lower bounds

A one-sided screen computes exact first-color matrix actions with deterministic modular weights of earlier diagonal labels. Inductively, each screen label is a function of the corresponding exact diagonal color. Collisions can merge classes but cannot create false splits.

A round-t ordered-pair color determines both endpoints' round-t diagonal colors. Therefore m distinct certified diagonal labels imply at least m² pair colors at that same round.

| Pair / side | Certified diagonal classes at round 3 | At round 4 | At round 5 |
|---|---:|---:|---:|
| 146 / 0 | 2,713 | 89,845 | 90,183 |
| 146 / 1 | 4,537 | 176,715 | 176,715 |
| 360 / 0 | 183 | 50,471 | 55,958 |
| 360 / 1 | 379 | 52,456 | 62,094 |
| 363 / 0 | 607 | 187,938 | 208,586 |
| 363 / 1 | 162 | 25,928 | 31,906 |

For pair 146 side 1, round 4 distinguishes all N=176,715 diagonal positions. The full pair partition is consequently **exactly discrete**, with N²=31,228,191,225 classes. One complete width-32 FP32 class state needs **3.997 TB**. Even one FP32 coefficient per complete basis dimension needs 124.91 GB.

Important qualifications:

- These bounds concern exact WL structural partitions, not distinct learned states of every width-32 network.
- A huge final partition can be streamed; for four layers, round 4 is final. The unresolved interior layer is round 3.
- For five layers, round 4 is interior.
- Small round-3 lower bounds do not establish small actual pair partitions or affordable transition metadata.
- The screen is not a cross-graph separation certificate; internal labels from different graphs are not compared.
- No general impossibility of exact, parameter-dependent or implicit execution follows.

## 8. Numerical and implementation evidence

Existing CPU validation includes 639 passing cases across the relevant suites, with six CUDA checks skipped locally. Coverage includes the three encoders, outputs and all parameter gradients, asymmetric prefix inputs, sin(5x), ReLU, normalization, readout variants and final replay. These are bounded instances, not full hard-BREC training.

In a two-layer K4-root audit (N=36, width four, LayerNorm, sine5), streamed FP64 versus dense FP64 had maximum output error below 6.3×10^-12 and complete-gradient relative L2 error below 3.84×10^-11.

FP32 versus the common FP64 reference showed gradient discrepancies of several percent in some configurations, including the original dense route. Across selected cases, dense PPGN++/all had about 5.806% gradient error; streamed joint/last about 3.640%. The graph-head sine phases reached roughly 816–3398 radians. FP64 pooling alone did not consistently solve upstream error.

Thus preserve a separate numerical analysis. Do not propose silently switching to BF16 or accepting approximate rank as “exact,” and do not claim FP32 is a reliable oracle because it is the historical implementation.

The second-round CPU query handles 1,024/8,192 targets in bounded memory. Uniform timings were about 1.96–6.53 microseconds per target; a deliberate overlap stress was about 133–138 microseconds. The largest retained explicit NumPy query bound was 33.61 MB; process-wide RSS reached about 468 MB including neural fragments. These are local CPU fragment measurements, not GPU memory or full-run ETA.

## 9. What I want you to deliver

First reassess the problem and attempts. Correct any invalid assumption, overly broad rejection, wrong recurrence or missed mathematical structure.

Then develop **one strongest complete algorithm**, if possible:

1. Define the representation precisely: what is stored per graph, layer and training step?
2. Explain exactly how it supports the required channel maps, transpose, diagonal operations, full replacement products, nonlinear updates, LayerNorm and readouts.
3. Derive forward and parameter-gradient computation. Include recomputation and metadata lifetimes.
4. Bound preprocessing, host/GPU storage, arithmetic and data movement. Substitute N=176,715 and N=1,562,085, width 32, four layers, and both FP32/FP64 where relevant. Include graph-pair/relabeling/training repetition.
5. State the precise condition under which it improves on existing approaches. If that condition is graph- or parameter-dependent, specify how to establish it without first doing the intractable computation.
6. Give a short correctness argument and the smallest decisive validation experiment.
7. End with a clear decision: plausible to implement, conditional on one explicit unresolved lemma, or no practical exact route found.

Consider parameter-dependent structure, shared expression evaluation, incidence factorization, structured matrix algorithms or other approaches if justified. Those are invitations to challenge the existing direction, not a request for a catalogue of speculative methods.

Do not stop at “use checkpointing,” “use sparse tensors,” “use FlashAttention-style tiling,” “use low rank,” or “compress by WL colors.” Explain the missing full contraction and nonlinear-layer problem. Do not spend the response redesigning the graph-learning paper or running ordinary benchmarks.

**Prefer an elegant end-to-end argument over more local kernels, diagnostics or software infrastructure. If no feasible exact route emerges, say so candidly and distinguish a practical assessment from a proved impossibility.**

## Optional supporting material

Repository: ilg-tower, research state through commit eb53b4c, 9 September 2026. If files are supplied, the most useful are:

- docs/EXECUTOR_END_TO_END_DECISION.md — current formulation and reviewed rejections.
- docs/FINITE_ROUND_EXECUTOR_FORMULATION.md — precise model/class equations and adjoints.
- docs/SECOND_ROUND_SIMPLIFICATION.md — complete compact second-round histogram formulas.
- docs/REGULAR_SECOND_ROUND_QUERY.md — general regular-root query including overlaps.
- docs/EXECUTOR_SCHEDULING_ANALYSIS.md — proposed fused orbital/Fourier forward/backward ledger.
- publication/evidence/diagonal_growth_v1/README.md — proof and retained growth certificates.
- publication/evidence/incidence_color_matvec_v1/README.md — exact fast first-color actions.
- publication/evidence/streamed_final_cpu_v1/README.md — implementation scope and precision findings.

Relevant primary literature includes [Puny et al., Equivariant Polynomials for Graph Neural Networks](https://proceedings.mlr.press/v202/puny23a.html), [Bollen et al., Learning Graph Neural Networks using Exact Compression](https://arxiv.org/abs/2304.14793), and the standard connection between joint pair refinement and coherent matrix algebras. Do not treat those references as already supplying the missing executor.
