# A cheap, one-sided test of later class growth

This CPU diagnostic asks whether an explicit finite-round pair-class table is
already too large before attempting to compile that table. It is not a neural
executor, a complete refinement census, or a GPU capacity measurement.

Let the root be regular, let K=L(root), and let X=L²(K). Write c_t for exact
joint pair refinement on X, starting with equality/adjacency/nonadjacency at
t=0. All diagonals have the same c_1 color. The eight possible c_1 relations
have implicit matrix operators A_α; their action on a vector can be counted
from the three-coordinate wedge descriptions without an X-by-X matrix.

## Why different screen labels certify different diagonal colors

Two elementary properties of joint pair refinement are useful here.

1. Transposition acts consistently on colors at every round.
2. A pair's round-t color determines both endpoints' round-t diagonal colors.

For the second property, take the left marginal of the replacement histogram
in c_t(x,y). It gives the multiset of c_(t−1)(x,z). Using the transpose map,
this determines the diagonal replacement histogram at (x,x), whose entries
pair each color with its transpose. The predecessor diagonal color follows
inductively from the predecessor pair color. The right endpoint follows in
the same way. At t=0 both properties hold directly.

Start the screen with a constant label s_1. Suppose s_t(z) is a function of
c_t(z,z). Choose any deterministic integer weight function h on screen labels
and compute, for every first color α,

    u_α(x) = sum over z with c_1(x,z)=α of h(s_t(z)), modulo p.

The diagonal color c_(t+1)(x,x) determines the multiset of c_t(x,z). Each such
color determines its first-color predecessor and the endpoint diagonal
c_t(z,z), hence s_t(z). Therefore all u_α, together with s_t(x), are functions
of c_(t+1)(x,x). Interning these complete integer descriptor rows cannot split
a true diagonal class. Different screen labels certify different diagonal
colors; equal labels are inconclusive.

At t=1, use weight 1 and retain exact sums rather than residues. These are the
complete c_1 marginals, so this first step gives the *exact* c_2 diagonal
partition. Subsequent steps use two deterministic weight functions with
p=65,521. Random-looking weights are reproducible public diagnostic constants;
there is no probabilistic correctness assumption. A collision only weakens
the lower bound. Class labels are internal indices and never neural inputs.
Labels from separate graphs must not be compared as graph certificates.

If there are m screen labels at round t, there are at least m true diagonal
classes. Every ordered pair of occupied diagonal classes occurs, and different
endpoint-class pairs require different pair colors by property 2. Consequently

    number of round-t pair classes >= m².

An executor storing one width-w vector for every exact pair class therefore
needs at least m²*w*b bytes for just that state, where b is bytes per scalar.
This excludes gradients, other layers, metadata and temporary storage. It is
**not** a memory lower bound for every exact executor or every model parameter
setting: lazy recomputation, another representation, or actual equality of
learned features can change what must be stored. A small lower bound also
does not establish a small complete partition or prove that training fits.

## Bounded implementation and audit

The runner accepts at most two million top vertices and rounds 2–8. It uses
the independently audited first-color incidence operator with exact int64
arithmetic. Its two modular channels require 17 uint32 descriptor columns
per top vertex; descriptor sorting and the operator have additional host
workspace. Reported process RSS includes the dataset and Python runtime and
is not an isolated preparation or GPU peak. There is no top pair matrix.

The independent audit builds small literal pair partitions through round 5,
checks that every exact diagonal class has one screen label, verifies exact
agreement at round 2, and directly checks the same-round endpoint property.
It imports neither the production pair-plan compiler nor its refinement code.

```sh
PYTHONPATH=src:. python publication/evidence/diagonal_growth_v1/probe_diagonal_growth.py --audit --output publication/evidence/diagonal_growth_v1/audit_receipt.json
PYTHONPATH=src:. python publication/evidence/diagonal_growth_v1/probe_diagonal_growth.py --output publication/evidence/diagonal_growth_v1/brec_receipt.json
```

## Results: complete class storage fails on the hard cases

The [literal audit](audit_receipt.json) passed on 24 small regular hosts through
round 5. The [BREC probe](brec_receipt.json) examined six hard regular graphs,
in 61.49 seconds on the recorded local CPU runtime. Its process peak RSS was
847,118,336 bytes, including dataset/runtime and prior probe allocations.
These are CPU diagnostics, not training timings.

All six graphs have exactly 12 second-round diagonal classes. Later counts
below are certified lower bounds. GB means 10^9 bytes. Memory columns count
one width-32 FP32 state indexed by the complete exact pair partition, excluding
all other storage.

| Pair | Side | Diagonal classes at round 3, at least | At round 4, at least | At round 5, at least | Round-4 state, GB at least | Round-5 state, GB at least |
|---|---:|---:|---:|---:|---:|---:|
| 146 | 0 | 2,713 | 89,845 | 90,183 | 1,033.23 | 1,041.02 |
| 146 | 1 | 4,537 | 176,715 | 176,715 | 3,997.21 | 3,997.21 |
| 360 | 0 | 183 | 50,471 | 55,958 | 326.06 | 400.81 |
| 360 | 1 | 379 | 52,456 | 62,094 | 352.21 | 493.53 |
| 363 | 0 | 607 | 187,938 | 208,586 | 4,521.05 | 5,569.04 |
| 363 | 1 | 162 | 25,928 | 31,906 | 86.05 | 130.30 |

On pair 146 side 1, the screen distinguishes all 176,715 top vertices by
round 4. Therefore that diagonal partition is exactly discrete, and so is
the full pair partition: all 31,228,191,225 ordered pairs have different
round-4 colors. This conclusion uses a lower bound attaining the carrier
size, not a claim that modular equality is exact.

Every tested graph exceeds 96 GB for even one full round-5 class state at
width 32 in FP32. Five of six already exceed it at round 4. FP64 doubles
these bounds. Round 4 means four joint-refinement updates; the matching
encoder state must be identified by its actual update count.

This rejects a *complete retained finite-class state* as the universal later
layer representation. It leaves early-layer compression useful. The clean
remaining exact candidate is to retain compact early states and generate later
tiles on demand, with recomputation in backward. Its runtime and preprocessing
cost still need analysis. The bounds neither prove that every exact algorithm
is infeasible nor show that every fixed-width trained model has distinct
features on all these classes.
