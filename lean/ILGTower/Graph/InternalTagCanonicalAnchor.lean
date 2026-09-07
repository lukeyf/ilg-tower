import ILGTower.Graph.FourStepTagGeometry
import ILGTower.Algebra.BiBlockNormalizedProduct
import ILGTower.Algebra.RootTermInflation

/-!
# Internal four-line tags land in the canonical root anchor

The internal tag over a root vertex is a genuine fourth-line history whose
two third-line parents both lie inside the same second-line centre fibre.
Its composite two-step centre is therefore exactly that root vertex.
Consequently the internal tag classes are contained, with the same labels,
in the full canonical two-successive-centre classes.

Every internal class is nonempty under minimum degree five.  Reciprocal
normalization then extends a row constant on internal root classes to the
entire canonical root anchor, without assuming uniform class sizes.  The
last theorem identifies the restriction of the existing canonical coherent
inflation with those same internal root labels.

This checks the final containment and normalization in the odd-to-even
anchor.  It does not assert coherent provenance of an arbitrary input row or
construct the preceding edge-indexed restricted-star carrier.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.InternalTagCanonicalAnchor

open ILGTower.Algebra
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.RootTermInflation
open ILGTower.FourStepTagGeometry
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks

universe u v

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance anchorLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance anchorLineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj := Classical.decRel _

local instance anchorLineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _

local instance anchorInternalCarrierDecidableEq :
    DecidableEq (InternalCarrier G) := Classical.decEq _

/-- The full two-successive-centre root map on the literal fourth line. -/
def canonicalRoot (h : LineFourVertex G) : X :=
  center G (center G.lineGraph.lineGraph h)

/-- Every internal tag lies in its canonically indexed full root block. -/
theorem canonicalRoot_eq_of_internal
    {x : X} {h : LineFourVertex G} (hInternal : IsInternalAt G x h) :
    canonicalRoot G h = x := by
  have hPadded := hInternal h.1.out.1 (Sym2.out_fst_mem h.1)
  exact hPadded (center G.lineGraph.lineGraph h)
    (center_mem_out_fst G.lineGraph.lineGraph h)

/-- Root label on the actual internal-tag subtype. -/
def internalRoot (h : InternalCarrier G) : X := h.1.1

/-- The actual fourth-line vertex represented by an internal tag. -/
def internalEmbedding : InternalCarrier G ↪ LineFourVertex G where
  toFun h := h.1.2
  inj' := by
    intro h k hEq
    have hRoots : h.1.1 = k.1.1 := by
      calc
        h.1.1 = canonicalRoot G h.1.2 :=
          (canonicalRoot_eq_of_internal G h.2).symm
        _ = canonicalRoot G k.1.2 := congrArg (canonicalRoot G) hEq
        _ = k.1.1 := canonicalRoot_eq_of_internal G k.2
    exact Subtype.ext (Prod.ext hRoots hEq)

/-- The inclusion preserves the root label exactly; no reindexing is chosen. -/
@[simp]
theorem canonicalRoot_internalEmbedding (h : InternalCarrier G) :
    canonicalRoot G (internalEmbedding G h) = internalRoot G h :=
  canonicalRoot_eq_of_internal G h.2

/-- Every root has an actual internal tag under the existing degree-five
tag geometry. -/
theorem internalRoot_surjective (hDegree : ∀ x, 5 ≤ G.degree x) :
    Function.Surjective (internalRoot G) := by
  intro x
  obtain ⟨h, hh⟩ := tagClass_surjective G hDegree (x, false)
  cases h with
  | inl h => exact ⟨h, congrArg Prod.fst hh⟩
  | inr h =>
      have hImpossible := congrArg Prod.snd hh
      simp only [tagClass] at hImpossible
      contradiction

/-- In particular, the full canonical anchor covers all roots. -/
theorem canonicalRoot_surjective (hDegree : ∀ x, 5 ≤ G.degree x) :
    Function.Surjective (canonicalRoot G) := by
  intro x
  obtain ⟨h, hh⟩ := internalRoot_surjective G hDegree x
  exact ⟨internalEmbedding G h,
    (canonicalRoot_internalEmbedding G h).trans hh⟩

/-! ## Exact extension from internal classes to full root blocks -/

/-- Incidence from an internal tag to its containing full canonical block. -/
def internalToCanonicalIncidence :
    Matrix (InternalCarrier G) (LineFourVertex G) ℝ :=
  fun h z ↦ if canonicalRoot G (internalEmbedding G h) = canonicalRoot G z
    then 1 else 0

/-- Containment makes this incidence the literal lift of root equality. -/
theorem internalToCanonicalIncidence_eq_inflate :
    internalToCanonicalIncidence G =
      BiBlockQuotient.inflate (internalRoot G) (canonicalRoot G)
        (1 : Matrix X X ℝ) := by
  ext h z
  simp [internalToCanonicalIncidence, BiBlockQuotient.inflate_apply, Matrix.one_apply]

/-- Cancel each internal-class size separately to spread any root-indexed
row over the entire corresponding canonical block.  The incidence is
constructed from the actual geometric inclusion proved above. -/
theorem normalized_internal_row_extension
    (hDegree : ∀ x, 5 ≤ G.degree x)
    {R : Type v} (M : Matrix R X ℝ) :
    BiBlockQuotient.inflate id (internalRoot G) M * normalizer (internalRoot G) *
        internalToCanonicalIncidence G =
      BiBlockQuotient.inflate id (canonicalRoot G) M := by
  rw [internalToCanonicalIncidence_eq_inflate]
  rw [BiBlockNormalizedProduct.inflate_mul_normalizer_mul_inflate
    id (internalRoot G) (internalRoot_surjective G hDegree)
      (canonicalRoot G) M 1, Matrix.mul_one]

/-! ## Alignment with the existing coherent canonical root lift -/

local instance anchorPackagedVertexDecidableEq (K : FiniteSimpleGraph.{u}) :
    DecidableEq K.Vertex := Classical.decEq _

local instance anchorPackagedAdjDecidable (K : FiniteSimpleGraph.{u}) :
    DecidableRel K.graph.Adj := Classical.decRel _

/-- The literal four-line projection is the root map used by canonical
coherent inflation, not a separately chosen root labelling. -/
theorem canonicalRoot_eq_rootCenter (K : FiniteSimpleGraph.{u})
    (h : LineFourVertex K.graph) :
    canonicalRoot K.graph h = rootCenter K 2 h := rfl

/-- Every existing canonical root-term lift has the advertised entries on
internal tags, with exactly the same root indices as the anchor extension. -/
theorem rootInflateTerm_on_internal
    (K : FiniteSimpleGraph.{u}) (P : Prefix K 2 5)
    (t : CoherentTerm) (h k : InternalCarrier K.graph) :
    CoherentTerm.matrixEval (evenGraph K 2).Adj (rootInflateTerm 2 t)
        (internalEmbedding K.graph h) (internalEmbedding K.graph k) =
      CoherentTerm.matrixEval K.graph.Adj t
        (internalRoot K.graph h) (internalRoot K.graph k) := by
  rw [rootInflateTerm_matrix K 2 P.minDegree]
  change CoherentTerm.matrixEval K.graph.Adj t
      (rootCenter K 2 (internalEmbedding K.graph h))
      (rootCenter K 2 (internalEmbedding K.graph k)) = _
  rw [← canonicalRoot_eq_rootCenter, ← canonicalRoot_eq_rootCenter,
    canonicalRoot_internalEmbedding, canonicalRoot_internalEmbedding]

end ILGTower.InternalTagCanonicalAnchor
