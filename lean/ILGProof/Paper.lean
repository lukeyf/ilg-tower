import ILGProof.Paper.Correspondences
import ILGProof.Paper.FirstOrder
import ILGProof.Paper.NeuralExpressivity
import ILGProof.Paper.ThirdOrder

/-!
# Paper-facing formal result index

This declaration-free facade gathers the formal statements aligned with the
named results in the ILG--WL paper:

* `ILGProof.Paper.Correspondences` covers the ILG/line-graph WL and GNN
  correspondences;
* `ILGProof.Paper.FirstOrder` covers forward transfer, the equal-order
  backward-failure witness, and the strict first-order comparison;
* `ILGProof.Paper.ThirdOrder` covers the Shrikhande/rook strict gain,
  backward transfer, and strict containment at `3`-WL;
* `ILGProof.Paper.NeuralExpressivity` covers the constructive finite-family
  neural simulation and the feature- and relation-aware converse.

Each thematic module records the paper label, the fully qualified Lean
declarations that support it, the implementation modules, and any formal
scope boundary.  The proof declarations retain their established namespaces
so existing downstream imports do not break.
-/
