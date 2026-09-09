# Research problem: a universal executor for GNNs on iterated line graphs

Please investigate this independently as a mathematical and systems research problem. Start from the definitions and objective below, derive your own candidate algorithms, and prefer an elegant end-to-end design. Formulate the algorithm first, review its correctness and complete resource costs, and only then recommend implementation.

I am deliberately providing the problem rather than previous proposed solutions. Do not assume that a particular representation, execution order, lower bound or optimization technique has already been selected.

## 1. What we want to achieve

We are developing a graph-learning framework that augments a GNN by applying it to repeated line graph transformations of its input. We want a **universal executor/adaptor** that takes an existing model, the original graph and a line depth, and efficiently executes the model on that transformed graph.

For a model F_theta, graph G and line depth r, the central contract is

\[
 \mathcal E(F_\theta,G,r)=F_\theta(L^r(G)),
 \qquad
 \nabla_\theta\mathcal E(F_\theta,G,r)
 =\nabla_\theta F_\theta(L^r(G)).
\]

These are equalities of real-valued functions and their parameter derivatives, with the model's chosen derivative conventions at nonsmooth points. Floating-point agreement needs separate assessment.

The executor may exploit the original graph, the structure of the transformation, the model's operations, and any valid alternative computational representation. **Explicitly constructing the transformed graph or its full pair tensors is not a requirement.** Neither is assuming that a compact representation must exist.

Some adaptor variants also combine the root embedding F_theta(G) with the top embedding F_theta(L^r(G)) through a fixed readout. The executor must support those branches while preserving their specified parameters and combination.

By universal, I mean a reusable transformation/execution framework for a clearly defined class of GNN operations, with support for the representative models below. I do not require one kernel to accelerate every conceivable neural architecture. State the exact supported model class and any necessary specializations.

Our paper concerns expressivity gains. The execution problem is to make the learning experiment practical; a graph-isomorphism certificate alone is not a substitute for training and evaluating the GNNs.

## 2. Line graph fundamentals

Let G=(V,E) be a finite simple undirected graph. Its line graph L(G) has one vertex for each edge of G. Two distinct vertices of L(G) are adjacent exactly when their corresponding edges of G share an endpoint.

Define L^0(G)=G and L^{r+1}(G)=L(L^r(G)). Useful identities include

\[
 |V(L(G))|=|E(G)|,\qquad
 |E(L(G))|=\sum_{v\in V}\binom{d_G(v)}2,
\]
\[
 d_{L(G)}(\{u,v\})=d_G(u)+d_G(v)-2.
\]

For the unsigned vertex-edge incidence matrix B_G,

\[
 A_{L(G)}=B_G^\top B_G-2I.
\]

These identities describe the input transformation; derive what they do or do not imply for learned operations.

If G is d0-regular on n0 vertices, then L(G) is (2d0-2)-regular on n0*d0/2 vertices. In particular,

\[
 |V(L^3(G))|
 =\frac{n_0d_0}{2}\binom{2d_0-2}{2}.
\]

The benchmark is unlabelled, so initialization uses constant object features and structural relations. A general framework should specify how any other input features would be lifted, but attributed-graph tasks are not the present optimization target.

Repeated transformation can produce large carriers from small roots. Isolated vertices and empty intermediate carriers need well-defined behavior.

## 3. Target models

We want to augment representative pair-based expressive GNNs: **PPGN++, G²N², and a joint ILG-3-GNN**. Their defining operations are given below so that the execution target is precise. Use them to define a common computational interface if possible, but you may find that some benefit from specialization.

Write X=L^r(G), N=|V(X)| and Z_ij for an ordered-pair feature vector. Pair products are channelwise:

\[
 (U\star V)_{ij,c}=\sum_{k=1}^{N}U_{ik,c}V_{kj,c}.
\]

The target models include all ordered pairs and all replacements k, including nonedges. This specifies the function, not its required storage layout or implementation.

**PPGN++.** Initialize pair features with equality, adjacency and distinct-nonadjacency indicators. A layer is

\[
 U_{ij}=\phi_{\delta_{ij}}([Z_{ij},Z_{ji}]),\quad
 V_{ij}=\psi_{\delta_{ij}}(Z_{ij}),\quad P=U\star V,
\]
\[
 Z'_{ij}=\operatorname{Norm}
 \bigl(\eta_{\delta_{ij}}([Z_{ij},P_{ij}])\bigr).
\]

The phi, psi and eta maps are affine–activation–affine MLPs with separate diagonal/off-diagonal branches.

**G²N².** Initialize pair memory Z=(I,A_X) and node memory h=1. With learned linear channel maps a,b,c,d,e,f,g,

\[
 P=(aZ)\star(bZ),\quad
 Q_{ij}=c(Z_{ij})\odot d(Z_{ij}),\quad
 D_{ij}=\mathbf1_{i=j}e(h_i),
\]
\[
 v_i=\sum_j f(Z_{ij})\odot g(h_j),
\]
\[
 Z'_{ij}=\operatorname{Norm}_p
       \bigl(\eta([Z_{ij},P_{ij},Q_{ij},D_{ij}])\bigr),\quad
 h'_i=\operatorname{Norm}_v\bigl(\zeta([h_i,v_i])\bigr).
\]

Both updates consume the previous pair and node memories.

**Joint ILG-3-GNN.** Initialize pairs using a shared MLP of the two object features and the atomic-relation embedding. A layer is

\[
 m_{ij}=\sum_k\Phi\bigl(
 [x_k,E(\rho(k,i)),E(\rho(k,j)),Z_{kj},Z_{ik}]
 \bigr),
\]
\[
 Z'_{ij}=\operatorname{Norm}
 \bigl(\Psi([Z_{ij},m_{ij}])+\epsilon_{\rm res}Z_{ij}\bigr).
\]

The message MLP Phi has one hidden nonlinear layer and an affine output. The selected residual flag is fixed. Object features x_k are constant ones for BREC.

The models use ReLU profiles and selected **sin(5x)** profiles. The practical configuration uses channelwise LayerNorm; the original unnormalized profiles are also well-defined alternatives. Treat each configuration explicitly.

PPGN++ and G²N² use diagonal/off-diagonal pair sums, plus node sums for G²N², feeding a graph head. The joint model uses independent nonlinear pair readouts followed by sums,

\[
 q_\ell=\sum_{i,j}\chi_\ell(Z^\ell_{ij}),
\]

plus an object readout and graph head. Preserve all configured readout layers. The baseline uses all-layer readout, including initialization. All sums are unnormalized.

## 4. Experiment and hardware target

The central experiment is the **full 400-pair BREC benchmark**, with both graphs in every pair run at **exactly r=3**. Pairs are trained/tested separately; the full dataset does not need to coexist in GPU memory.

The baseline is:

- Hidden width w=32.
- Four neural interaction layers, distinct from line depth r=3.
- Output dimension 16.
- The selected activation, LayerNorm and all-layer readout.
- A per-pair training/evaluation protocol with relabelings and repeated optimizer steps.

A current runner uses 32 relabelings, up to 20 epochs and batch_graphs=32. If the exact optimizer/evaluation schedule is necessary but unavailable, state a cost formula in terms of its actual calls and steps, and clearly label any example substitution. Do not silently treat these defaults as a complete specification of the official BREC protocol.

Representative hard carrier sizes, for **both sides** of each listed pair, are:

| Pair | Root vertices | Root degree | Vertices of L^3(G) |
|---|---:|---:|---:|
| 146 | 35 | 18 | 176,715 |
| 360 | 63 | 30 | 1,562,085 |
| 363 | 63 | 30 | 1,562,085 |

The complete benchmark also contains irregular roots. These examples are workload data, not assumptions about their symmetry or optimal representation.

The initial hardware target is **one 96 GB GPU**; an 80 GB fit would be preferable. However, I am willing to consider:

- Reasonable width reduction, especially **32 → 16 → 8**.
- Multiple GPUs, initially **2, 4 or 8 devices**.
- Device capacities such as 32, 48, 80 or 96 GB.
- A larger device count if you can demonstrate a credible, economically meaningful scaling law.

CPU RAM, local storage and interconnect capacity are not unlimited. Give explicit requirements. Do not assume that multiple devices form one pooled-memory GPU, or that ordinary data parallelism fixes a single oversized graph.

No machine is currently rented. The first deliverable is the algorithm and feasibility analysis; recommend the smallest decisive empirical probes afterward.

## 5. What may change, and what must remain explicit

First attempt the baseline w=32, four-layer, r=3 workload with mathematically exact execution.

A narrower network is an **explicitly permitted alternative configuration**, not an exact implementation of the width-32 network. For each proposed width, the executor must still compute that selected network and its gradients exactly in real arithmetic.

Distributing a selected network across GPUs should preserve its mathematical computation and optimizer boundaries. Quantify any floating-point effects of changed reduction order separately.

Keep r=3 for every pair in the primary experiment. Keep four neural layers in the primary width/hardware feasibility comparison, so that width and distribution effects are interpretable. If neither permitted adjustment suffices, additional changes may be proposed as separately labelled fallbacks, not silently used to satisfy the original target.

Keep each proposed width, activation and precision configuration fixed across all benchmark pairs. Report any adaptation by pair as a separate experiment.

Do not infer a trained separation score from family-level WL expressivity. Finite width, depth, normalization, precision and optimization may all affect the result. Explain what can be proved and what needs a controlled BREC comparison.

Structural completeness, real-arithmetic equivalence and numerical reliability are separate requirements. In particular, assess sin(5x), sum magnitudes, normalization and gradient accuracy under the proposed precision. Do not assume that promoting only the loss solves hidden-state numerical errors.

## 6. Independent algorithm discovery

Make the special structure of line graphs and their repeated construction a central source of algorithmic savings. Seek the most memory-efficient practical exact executor by exploiting these properties, and explain which properties enable each saving and how the benefit extends through the complete forward and backward computation.

Develop your own approach from the problem above. Do not restrict the search to optimizing a presumed dense implementation, and do not assume that reducing memory is useful if runtime or preprocessing becomes prohibitive.

For the strongest candidate, specify:

1. The representation and executor interface, including what depends on graph structure, model parameters and training step.
2. How it computes the complete model, including nonlinear maps, replacement aggregation, normalization, readout and backward.
3. Exactness conditions and a concise correctness argument.
4. Preparation cost, persistent storage, temporary storage, arithmetic and data movement.
5. How shared work is reused without changing the selected training/evaluation protocol.
6. Concrete estimates on the supplied hard sizes, with clearly stated hardware throughput assumptions.
7. The exact supported graph/model class and the extension required for irregular roots or another model.

A fast-operation interface is not a complete algorithm if its implementation, construction cost or reverse pass is left as an unresolved assumption.

Review existing research if useful. Prefer primary sources and distinguish a cited result from your own proposed extension. Explain why each result applies to these models. Do not use literature names as substitutes for the algorithm.

## 7. Required fallback: discover the feasible operating range

If the baseline is excluded by a **valid bound**, or if your concrete search produces no practical baseline algorithm, continue to this stage. Do not end the response with a negative conclusion.

Distinguish:
- A bound that applies to every permitted executor.
- A bound limited to a particular representation or algorithm.
- A conditional estimate.
- No practical method found after a stated, bounded search.

Do not claim to have exhausted all possible algorithms. Explain which serious alternatives were assessed and what remains unresolved.

Build a **feasibility map** over width and hardware using the strongest justified method, covering w∈{8,16,32} and device counts p∈{1,2,4,8}, with relevant per-device capacities. Report whether each conclusion is proved, estimated, conditional or unmeasured; use “unknown” where necessary.

Declare storage and compute precision, accumulation precision, and all pair, node, message and MLP hidden widths. Where these are unspecified, give symbolic costs or state an explicit configuration assumption.

For promising configurations, report:

- Peak memory **per device**, including activations, gradients, metadata, temporary buffers, parameters and optimizer state.
- CPU RAM and storage requirements.
- What is sharded, what is replicated, and what can run independently.
- Communication volume per training step, required bandwidth and sensitivity to interconnect/topology.
- Full forward/backward and preprocessing time, not only a local kernel.
- How costs accumulate over pairs, relabelings, optimizer steps and evaluation.
- Expected GPU-hours or cost as a function of rental price. If using current hardware/prices, verify them; otherwise provide transparent symbolic estimates.

In particular, answer whether adding GPUs gives useful near-linear scaling. Define the scaling quantity: aggregate memory capacity, fixed-workload speedup, or throughput across independent pairs. Analyze single-graph model/tensor/pipeline decomposition separately from assigning different pairs to different GPUs. Include unavoidable replicated memory and communication bottlenecks.

If the one-GPU baseline cannot run, do not invent a measured one-GPU speedup denominator. Use an explicit algorithmic reference or compare feasible multi-GPU configurations.

Also derive the largest transformed size, line depth, or input graph range that the proposed configuration can handle. Use the regular-root formula where appropriate, but state any additional structural parameter the bound depends on. A limit in N alone may be insufficient. Without the full dataset, provide a reproducible procedure for obtaining exact benchmark coverage rather than inventing counts.

For narrower models, recommend the smallest controlled experiment that tests whether separation performance is materially harmed: matched settings/seeds, per-category and per-pair results, reliability across relabelings, and comparison against the best feasible width-32 reference. Separate arithmetic-equivalent distribution from architectural width reduction.

## 8. Desired output

Give a decisive, concise research answer:

1. **Best independent algorithm:** equations and complete execution schedule.
2. **Correctness and feasibility review:** the real benefits, limiting costs and unresolved assumptions.
3. **Practical configuration:** one recommended width/device configuration, or a clearly stated conditional recommendation.
4. **Feasibility table:** a succinct set of useful width/hardware tradeoffs, with evidence status.
5. **Minimal verification plan:** first end-to-end numerical parity, then hardest-case memory/runtime, then a focused BREC separation comparison.
6. **Go/no-go:** what should be implemented, what should be rented, and what evidence must come first.

Prefer the cleanest solution that meets the purpose. A justified feasible range is valuable if the preferred baseline is unreachable. I want a constructive path to the experiment, with clear distinctions between mathematical guarantees, engineering estimates and empirical learning performance.
