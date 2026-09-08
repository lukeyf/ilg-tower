# Paper-defined PPGN++ and G²N² backbones

The two encoders in `src/ilg_tower/neural/backbones.py` implement published
matrix programs over the same backend interface. A dense backend evaluates
one state per ordered pair; an orbital backend evaluates one state per
automorphism orbit, with exact multiplicities in products and readouts.
Neither encoder receives orbit identifiers as learned features. The backend
changes execution, not the encoder's mathematical inputs or parameters.

The encoders operate on one supplied graph carrier. The shared line adapter
is responsible for selecting line depth and retaining the root information
required by the paper's theorem. A graph embedding alone is not an
isomorphism certificate.

## Source versions and scope

| Backbone | Published definition | Inspected official implementation |
|---|---|---|
| PPGN++ | Puny et al., ICML 2023, Equation (10), Appendix A.3 | `omri1348/Equivariant-Polynomaials`, commit `8262feb38ced2ba589d1aab338112c9d26bebbd3` |
| G²N² | Piquenot et al., ICLR 2024, Equations (3)–(4), Theorem 3.3 | `JPiquenot/Wesfeiler-and-Lehman-go-grammatical`, commit `d2a8527cbb5136cc905e71d7ede911ebcaa9fb09` |

Sources: [PPGN++ paper](https://proceedings.mlr.press/v202/puny23a/puny23a.pdf),
[PPGN++ code](https://github.com/omri1348/Equivariant-Polynomaials/blob/8262feb38ced2ba589d1aab338112c9d26bebbd3/models/ppgn.py),
[G²N² paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/8ece25974724edad00c8d0bcc8a235e8-Paper-Conference.pdf),
[G²N² layer code](https://github.com/JPiquenot/Wesfeiler-and-Lehman-go-grammatical/blob/d2a8527cbb5136cc905e71d7ede911ebcaa9fb09/libs/layer_gnn.py).

These are independent implementations of the equations, not copied official
training pipelines. In particular, we do not add the optional high-degree
polynomial inputs of the PPGN++ paper. Those inputs can exceed the 3-WL
baseline before any line transformation.

The expressivity statements concern architecture families with sufficient
width, depth and suitable parameters. They do not state that every trained
four-layer, width-32 model realizes stable 3-WL. All default reductions are
sums. The default MLPs have one hidden ReLU layer and an unrestricted final
affine map. Hidden width is configurable independently of state width.

There is also a strict finite-layer restriction: at line depth one, the current
four-layer root-plus-top models have a true-separation upper bound of
**355/400 BREC pairs**, not 359/400, for every width and parameter setting.
The [proof](DEPTH1_FOUR_LAYER_CEILING.md) identifies four pairs whose root and
line-graph histograms first differ at round five. Five interaction layers are
necessary on these pairs, but do not guarantee a distinguishing realization.
The completed five-layer controls on pairs 282 and 298 (both backbones, width
32, seed 100) still showed no robust separation; see the
[saved-weight verification report](ILG3_359_VERIFICATION_2026-09-08.md).

## Interface and configuration

```python
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.matrix_backend import build_line_backend

backend = build_line_backend(graph, depth=2, kind="dense")
encoder = PPGNPlusPlusEncoder(hidden_dim=32, output_dim=16, layers=4)
embedding = encoder(backend)  # shape [16]
```

For CUDA, move the model with `encoder.to("cuda")`; the backend's operations
use the state tensors' device. `checkpoint_layers=True` enables PyTorch's
non-reentrant layer checkpointing during gradient-enabled training. It has
no effect on the specified forward function and is not used during
evaluation. The backend can independently recompute streamed relation
indices during backward.

| Configuration | Default |
|---|---|
| `hidden_dim` | 32; 64 is the second suggested width |
| `output_dim` | 16 |
| `layers` | 4 |
| `mlp_hidden_dim` | Equal to output state width |
| PPGN++ `product_channels` | Equal to pair state width |
| G²N² branch widths | Each equal to output state width |
| `readout_layers` | `"all"`: concatenate initial and intermediate summaries |
| `normalization` | `"none"` |
| `checkpoint_layers` | `False` |

`readout_layers="last"` uses only the final summaries. The all-layer default
retains initial equality counts, and therefore can retain graph order without
a separate input. `normalization="layernorm"` applies per-state LayerNorm
after each layer update. The paper's separate normalization lemma shows how
constant-norm codes and anchor coordinates preserve the finite-family
simulation argument, allowing enough channel count and MLP capacity. This does
not assert equivalence for every fixed width, depth or trained parameter
setting. The backbone constructors retain `"none"` as the cited reference;
the training runner defaults to LayerNorm float32 for numerical stability.
Normalization is never applied across graphs by these encoders.

## PPGN++

Let `Z` have a last feature axis, with leading axes representing ordered
pairs or pair orbits. A layer computes

\[
 U=\bar m_1([Z,Z^\top]),\qquad V=\bar m_2(Z),\qquad
 Z'=\bar m_3([U\star V,Z]),
\]

where `(U star V)[i,j,c] = sum_k U[i,k,c] V[k,j,c]` and each barred map
has separate diagonal and off-diagonal MLPs. The implementation evaluates
both pointwise branches and selects with the structural diagonal mask.

Initialization consists of three atomic indicators: equality, adjacency,
and distinct non-adjacency. This redundant encoding only expresses the
initial relation types. Readout concatenates the sum of diagonal states
with the sum of off-diagonal states. The configured history summaries are
concatenated and passed through a final MLP.

The official implementation realizes diagonal/off-diagonal conditioning by
appending the identity matrix before shared MLPs, as explicitly described in
Appendix A.3. It uses a linear skip projection and mean readout. Our explicit
branches, nonlinear update MLP and sum readout follow the mathematical family
and are documented implementation choices; this is not a claim to reproduce
the published model's parameterization or reported scores exactly.

## G²N²

Let `C` denote pair states and `H` vertex states. Both next states use the
old memories:

\[
\begin{aligned}
 C' &= m_M\big[C,
 L_1(C)\star L_2(C),
 L_3(C)\odot L_4(C),
 \operatorname{Diag}(L_6(H))\big],\\
 H' &= m_V\big[H,L_5(C)\star L_7(H)\big].
\end{aligned}
\]

The second product is channel-matched matrix–vector multiplication:
`vector[i,c] = sum_j matrix[i,j,c] node[j,c]`. The seven branch maps are
bias-free linear maps on channels. Product, Hadamard, diagonal and matvec
branch widths are independently configurable through `product_channels`,
`hadamard_channels`, `diagonal_channels`, and `matvec_channels`.

Initialization is `C=(I,A)` and `H=1`. This supplies the constants used by
the paper's constructive proof and by its released preprocessing. Readout
concatenates the vertex-state sum, diagonal pair-state sum, and off-diagonal
pair-state sum. The configured history summaries feed an MLP.

The released code instead uses the **new** pair tensor for vertex aggregation,
does not concatenate the old vertex tensor into that update, and applies
LayerNorm/GELU within its MLPs. Its aggregation mixes a bank of pair channels.
Our implementation follows Equations (3)–(4), preserving their old-memory
skip connections and matching-channel matrix–vector rule. These differences
must remain explicit in experimental descriptions.

## Parameters and arithmetic costs

Define the parameter count of our biased two-affine-layer MLP as

\[
 P(a,w,b)=w(a+b+1)+b,
\]

where `a,w,b` are input, hidden and output dimensions.

A PPGN++ layer with input width `s`, output width `t`, product width `p`,
and MLP hidden width `w` has

\[
 2\{P(2s,w,p)+P(s,w,p)+P(s+p,w,t)\}
 =2w(4s+3p+t+3)+4p+2t
\]

parameters. Its dense product performs `p` channel-matched `N by N` matrix
multiplications, costing `O(p N^3)`, with `O(N^2)` pairwise MLP positions.
The orbital product cost depends on the chosen relation executor and must
be measured together with its preprocessing and streamed-index costs.

A G²N² layer with pair input/output widths `s,t`, vertex input/output
widths `f,g`, branch widths `p,q,r,u`, and MLP width `w` has

\[
 2sp+2sq+fr+su+fu
 +P(s+p+q+r,w,t)+P(f+u,w,g)
\]

parameters. Dense arithmetic uses `p` matrix products and `u` matrix–vector
products, costing `O(p N^3 + u N^2)`, plus feature maps and pointwise MLPs.
Neither implementation creates a dense `N by N by N` feature tensor.

For constant width `h`, all branch widths and MLP widths `h`, `L` layers,
output dimension `d`, all-layer readout and no normalization, total counts are

\[
\begin{aligned}
 P_{\mathrm{PPGN++}}
 &=8h^2+36h+(L-1)(16h^2+12h)+P(6+2Lh,h,d),\\
 P_{\mathrm{G^2N^2}}
 &=6h^2+19h+(L-1)(15h^2+4h)+P(5+3Lh,h,d).
\end{aligned}
\]

With `L=4,d=16`, these give 68,592/66,224 parameters at `h=32` and
268,240/261,456 at `h=64`, respectively. These counts describe the specified
untrained configurations; no experimental accuracy is implied. LayerNorm
adds two parameters per output channel per layer and memory.

## Validation

`tests/test_neural_backbones.py` checks the equations using independent
explicit-index references, including input and all parameter gradients;
permutation equivariance on asymmetric intermediate pair tensors; exact
selection of matrix multiplication, Hadamard product, diagonalization,
transpose and matrix–vector aggregation; empty/singleton inputs; and
checkpoint gradient parity.

The integration checks compare complete dense and orbital encoders and all
parameter gradients at line depths zero through three, using a graph with
multiple vertex orbits. Separate CUDA integration tests are provided and
skip when CUDA is unavailable. CPU success does not claim CUDA execution.

```sh
python -m pytest tests/test_neural_backbones.py -q
```

Batch padding and cross-graph batching belong to the backend/runner contract;
the encoder interface here accepts a single graph carrier. No padded-batch
or BREC accuracy claim follows from these unit tests.
