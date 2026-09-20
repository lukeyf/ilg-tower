import ILGTower.Logic.Counting
import Mathlib.Data.Fintype.Sum

/-! Fixed finite tagged copies of a relational structure. -/

namespace ILGTower.Counting

inductive TaggedSignature (R : Signature) (T : Type) : Signature where
  | base {n : ℕ} : R n → TaggedSignature R T n
  | tag : T → TaggedSignature R T 1
  | sameBase : TaggedSignature R T 2

instance {R : Signature} {T : Type} [Finite (Sigma R)] [Finite T] :
    Finite (Sigma (TaggedSignature R T)) := by
  letI := Fintype.ofFinite (Sigma R)
  letI := Fintype.ofFinite T
  let f : (Sigma R) ⊕ (T ⊕ Unit) → Sigma (TaggedSignature R T)
    | .inl ⟨n, r⟩ => ⟨n, .base r⟩
    | .inr (.inl t) => ⟨1, .tag t⟩
    | .inr (.inr _) => ⟨2, .sameBase⟩
  apply Finite.of_surjective f
  rintro ⟨n, r⟩
  cases r with
  | base r => exact ⟨.inl ⟨_, r⟩, rfl⟩
  | tag t => exact ⟨.inr (.inl t), rfl⟩
  | sameBase => exact ⟨.inr (.inr ()), rfl⟩

abbrev tagged {R : Signature} (A : Structure R) (T : Type) [Fintype T] :
    Structure (TaggedSignature R T) where
  Carrier := T × A.Carrier
  rel r xs := match r with
    | .base r => A.rel r (fun i => (xs i).2)
    | .tag t => (xs 0).1 = t
    | .sameBase => (xs 0).2 = (xs 1).2

end ILGTower.Counting
