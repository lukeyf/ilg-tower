The current complete pair-orbit representation cannot execute all 400 BREC pairs
at exactly line depth 3 within 80 GB. This conclusion already holds for a single
float32 feature channel on 26 pairs in the checked subset. It does not establish
an impossibility for arbitrary exact algorithms, coherent partitions, recomputation,
out-of-core execution, or a future compressed representation.

The retained computation covers all pairs 360–379 first, followed by every other
main BREC pair having a depth-3 carrier of at least 50,000 vertices on either
side: 59 pairs, 118 graphs. All 118 computations completed, with no timeouts.
The artifact is
[`autodl_r3_orbital_lower_bounds_v1.json`](../publication/evidence/autodl_r3_orbital_lower_bounds_v1.json).
It records the pinned BREC dataset hash, each indexed root digest, the complete
generator lists returned by nauty, exact generated-group orders, source hashes,
package versions, and integer memory lower bounds. No line graph was constructed,
and no model was trained or evaluated.

**Why the bound holds.** Let Γ = Aut(G), let X = V(L³(G)), and let N = |X|.
The lifted action of Γ partitions X × X into q ordered-pair orbits. Each orbit
has at most |Γ| elements, so

\[
N^2=\sum_{O\in (X\times X)/\Gamma}|O|\leq q|\Gamma|,
\qquad
q\geq\left\lceil\frac{N^2}{|\Gamma|}\right\rceil.
\]

Consequently, storing one float32 scalar per orbit requires at least 4q bytes.
Width h requires at least 4hq bytes for one pair activation on one graph alone.
These are storage lower bounds, not estimates of peak allocator usage. Gradients,
additional activations, relation metadata, workspaces, and optimizer state cost
more. A smaller automorphism subgroup produces at least as many pair orbits.
When the group is trivial, q=N² exactly.

Root sizes are obtained from integer degree identities. In particular,
N = Σ_{uv∈E(G)} binom(d(u)+d(v)−2, 2). Automorphism groups are obtained from
nauty's full-generator API, every generator is verified to preserve the indexed
root edges, and the group order is computed with exact SymPy Schreier–Sims.
Nauty's floating group-order field is only cross-checked; it is not used as the
divisor. Completeness of the generators relies on nauty's contract. This is an
independently checkable computational record, not a formal verification of nauty.

**Full line-graph symmetries do not remove this boundary on the checked graphs.**
For a connected graph on at least five vertices, every line-graph automorphism
is induced by a unique root automorphism. Applying that statement three times
gives Aut(L³(G)) = lifted Aut(G) whenever G is connected and G, L(G), L²(G)
each have at least five vertices. Every checked root satisfies these conditions.
See Theorem 3 and its following paragraph in
[Gijswijt and de Meijer, EJC 31(3), P3.27 (2024)](https://www.combinatorics.org/ojs/index.php/eljc/article/download/v31i3p27/pdf/).
Connectedness alone would not suffice: K4 has 24 automorphisms while L(K4)
has 48. The receipt explicitly records the stronger size conditions.

All roots in pairs 360–379 have depth-3 order 1,562,085, hence
N²=2,440,109,547,225. The following are per-graph lower bounds for one float32
channel; GB means 10⁹ bytes. Values are rounded for display; the JSON retains
exact integers.

| Pair | Left group order | Right group order | Left minimum GB | Right minimum GB |
| --- | ---: | ---: | ---: | ---: |
| 360 | 32 | 32 | 305.014 | 305.014 |
| 361 | 64 | 192 | 152.507 | 50.836 |
| 362 | 64 | 64 | 152.507 | 152.507 |
| 363 | 8 | 64 | 1,220.055 | 152.507 |
| 364 | 16 | 32 | 610.027 | 305.014 |
| 365 | 8 | 64 | 1,220.055 | 152.507 |
| 366 | 32 | 64 | 305.014 | 152.507 |
| 367 | 32 | 32 | 305.014 | 305.014 |
| 368 | 64 | 32 | 152.507 | 305.014 |
| 369 | 16 | 128 | 610.027 | 76.253 |
| 370 | 32 | 16 | 305.014 | 610.027 |
| 371 | 64 | 128 | 152.507 | 76.253 |
| 372 | 16 | 4,608 | 610.027 | 2.118 |
| 373 | 16 | 384 | 610.027 | 25.418 |
| 374 | 128 | 16 | 76.253 | 610.027 |
| 375 | 192 | 512 | 50.836 | 19.063 |
| 376 | 16 | 16 | 610.027 | 610.027 |
| 377 | 32 | 32 | 305.014 | 305.014 |
| 378 | 64 | 16 | 152.507 | 610.027 |
| 379 | 16 | 64 | 610.027 | 152.507 |

Nineteen of these twenty pairs exceed 80 GB on at least one side even at width 1.
All twenty do so at width 32. Across the 59 selected pairs, 41 individual graphs
belonging to 26 pairs exceed 80 GB at width 1; 55 pairs exceed 80 GB on at least
one side at width 32. These counts are proven failures of this representation's
storage budget, not a complete classification of feasibility for all 400 pairs.
A lower bound below the budget does not establish that a graph fits.

The additional width-1 obstructions are pairs 146, 151, 153, 154, 157, 158, and
159. Each has at least one asymmetric root. For those sides N=176,715 and the
pair-orbit count is exactly 31,228,191,225, so one float32 channel takes
124,912,764,900 bytes (124.913 GB). Symmetry compression cannot reduce those
states at any of the three line depths under the verified lifting conditions.

The proposed universal graph adapter remains mathematically valid. This result
limits the current dense/orbital/Fourier execution routes for a uniform depth-3
study: Fourier transforms preserve the number of scalar degrees of freedom in
the orbital algebra, so they accelerate products but do not eliminate this
storage lower bound. A smaller coherent partition or another exact execution
strategy must be established and measured before claiming all-400 coverage under
80 GB. Individual parameter choices may also produce equal activations on
different orbits; this census does not assess that different compression route.

Regenerate from the repository root with the pinned BREC binary installed:

```sh
PYTHONPATH=src python -m experiments.neural.orbital_lower_bound_census
```

The per-root timeout is 30 seconds. The retained computation used pynauty
2.8.8.1 and SymPy 1.14.0. Known group-order checks cover a path, a cycle, K5,
and the asymmetric Frucht graph; artifact tests verify exact ceiling arithmetic,
byte units, and the root-size conditions. The content hash of the retained
receipt is `6aa1e525807511a8b9640b71610c4a29cfbdede7df8f1bdf3fbda6d35ac01706`.
