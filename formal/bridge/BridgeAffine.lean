import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# The scalar-affine identity for assignments

A generator that maps the data law through `T y = c + v + λ (y - c)`, a
dilation by `λ > 0` about a centre `c` followed by a translation by `v`,
changes the cost of every assignment between two samples by one and the
same affine map: for every bijection `σ` of the indices,

    Σᵢ |xᵢ - T y_σ(i)|² = λ Σᵢ |xᵢ - y_σ(i)|² + K(x, y),

where `K` does not depend on `σ` (`cost_aff`). Hence the optimal assignments
of `(X, T Y)` and `(X, Y)` coincide (`optimal_aff_iff`), and the exact
squared plug-in distance transforms as `n D²(X, T Y) = λ n D²(X, Y) + K`
(`mincost_aff`). The translation identity is the case `λ = 1`, `c = 0`
(`cost_translate`). The expectation and variance formulas of
`certgen.moments` for affine generators start from this identity.

This is Proposition 2 of the paper for points of `ℝ^d` written as coordinate
functions `Fin d → ℝ`, with the squared Euclidean distance as the cost.
`BridgeAssignment.lean` proves the same identity in every real inner product
space, and it is that version which `BridgePaper.lean` indexes and which the
family results (Corollaries 1 and 2, Proposition 4) build on. Every theorem
of this file is pinned below by `#guard_msgs`.
-/

open Finset

namespace CertgenBridge
namespace Affine

variable {n d : ℕ}

/-- Squared Euclidean distance between two points of `ℝ^d`. -/
def sqd (u w : Fin d → ℝ) : ℝ := ∑ k, (u k - w k) ^ 2

/-- The cost of the assignment `σ` between samples `x` and `y` of `n` points. -/
def cost (x y : Fin n → Fin d → ℝ) (σ : Equiv.Perm (Fin n)) : ℝ :=
  ∑ i, sqd (x i) (y (σ i))

/-- The scalar-affine map `T y = c + v + λ (y - c)`. -/
def aff (c v : Fin d → ℝ) (l : ℝ) (y : Fin d → ℝ) : Fin d → ℝ :=
  fun k => c k + v k + l * (y k - c k)

/-- The terms of the transformed cost that involve the reference point only. -/
def bx (x : Fin n → Fin d → ℝ) (c v : Fin d → ℝ) (l : ℝ) (i : Fin n) (k : Fin d) : ℝ :=
  (1 - l) * (x i k - c k) ^ 2 + v k ^ 2 - 2 * (v k * (x i k - c k))

/-- The terms of the transformed cost that involve the generated point only. -/
def cy (y : Fin n → Fin d → ℝ) (c v : Fin d → ℝ) (l : ℝ) (j : Fin n) (k : Fin d) : ℝ :=
  l * (l - 1) * (y j k - c k) ^ 2 + 2 * l * (v k * (y j k - c k))

/-- The part of the transformed cost that does not depend on the assignment. -/
def affK (x y : Fin n → Fin d → ℝ) (c v : Fin d → ℝ) (l : ℝ) : ℝ :=
  (∑ i, ∑ k, bx x c v l i k) + ∑ j, ∑ k, cy y c v l j k

/-- The pointwise identity behind the theorem. -/
theorem sq_aff (x y : Fin n → Fin d → ℝ) (c v : Fin d → ℝ) (l : ℝ) (i j : Fin n)
    (k : Fin d) :
    (x i k - aff c v l (y j) k) ^ 2
      = l * (x i k - y j k) ^ 2 + (bx x c v l i k + cy y c v l j k) := by
  unfold aff bx cy
  ring

/-- **The scalar-affine identity.** The cost of every assignment between
`x` and the transformed sample is `λ` times its cost between `x` and `y`,
plus a term that does not depend on the assignment. -/
theorem cost_aff (x y : Fin n → Fin d → ℝ) (c v : Fin d → ℝ) (l : ℝ)
    (σ : Equiv.Perm (Fin n)) :
    cost x (fun i => aff c v l (y i)) σ = l * cost x y σ + affK x y c v l := by
  unfold cost sqd affK
  simp only [sq_aff, Finset.sum_add_distrib, ← Finset.mul_sum]
  have h : ∑ i, ∑ k, cy y c v l (σ i) k = ∑ j, ∑ k, cy y c v l j k :=
    Equiv.sum_comp σ (fun j => ∑ k, cy y c v l j k)
  rw [h]

/-- For `λ > 0` the transformation preserves the order of assignment costs. -/
theorem cost_aff_le_iff {l : ℝ} (hl : 0 < l) (x y : Fin n → Fin d → ℝ)
    (c v : Fin d → ℝ) (σ τ : Equiv.Perm (Fin n)) :
    cost x (fun i => aff c v l (y i)) σ ≤ cost x (fun i => aff c v l (y i)) τ
      ↔ cost x y σ ≤ cost x y τ := by
  rw [cost_aff, cost_aff]
  constructor
  · intro h
    exact le_of_mul_le_mul_left (le_of_add_le_add_right h) hl
  · intro h
    exact add_le_add_right (mul_le_mul_of_nonneg_left h hl.le) _

/-- **The optimal assignment is invariant** under a scalar-affine
transformation of the generated sample with `λ > 0`. -/
theorem optimal_aff_iff {l : ℝ} (hl : 0 < l) (x y : Fin n → Fin d → ℝ)
    (c v : Fin d → ℝ) (σ : Equiv.Perm (Fin n)) :
    (∀ τ, cost x (fun i => aff c v l (y i)) σ ≤ cost x (fun i => aff c v l (y i)) τ)
      ↔ (∀ τ, cost x y σ ≤ cost x y τ) :=
  ⟨fun h τ => (cost_aff_le_iff hl x y c v σ τ).mp (h τ),
   fun h τ => (cost_aff_le_iff hl x y c v σ τ).mpr (h τ)⟩

/-- The optimal assignment cost, `n` times the squared plug-in distance. -/
noncomputable def mincost (x y : Fin n → Fin d → ℝ) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (cost x y)

/-- **The squared plug-in distance transforms affinely**:
`n D²(X, T Y) = λ n D²(X, Y) + K`. -/
theorem mincost_aff {l : ℝ} (hl : 0 < l) (x y : Fin n → Fin d → ℝ) (c v : Fin d → ℝ) :
    mincost x (fun i => aff c v l (y i)) = l * mincost x y + affK x y c v l := by
  unfold mincost
  apply le_antisymm
  · obtain ⟨σ, -, hσ⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty (cost x y)
    rw [hσ, ← cost_aff]
    exact Finset.inf'_le _ (Finset.mem_univ σ)
  · apply Finset.le_inf'
    intro τ _
    rw [cost_aff]
    have h := Finset.inf'_le (cost x y) (Finset.mem_univ τ)
    have h2 := mul_le_mul_of_nonneg_left h hl.le
    linarith

/-- **The translation identity** (`λ = 1`): translating the generated sample
by `v` adds `Σᵢ (|v|² - 2 ⟨v, xᵢ - yᵢ⟩)` to the cost of every assignment,
an amount that does not depend on the assignment. -/
theorem cost_translate (x y : Fin n → Fin d → ℝ) (v : Fin d → ℝ)
    (σ : Equiv.Perm (Fin n)) :
    cost x (fun i k => y i k + v k) σ
      = cost x y σ + ∑ i, ∑ k, (v k ^ 2 - 2 * (v k * (x i k - y i k))) := by
  have h := cost_aff x y 0 v 1 σ
  have e : (fun i => aff 0 v 1 (y i)) = (fun i k => y i k + v k) := by
    funext i k
    unfold aff
    simp only [Pi.zero_apply]
    ring
  rw [e, one_mul] at h
  rw [h]
  congr 1
  unfold affK bx cy
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  simp only [Pi.zero_apply]
  ring

end Affine

/-! ## Axiom audit -/

/-- info: 'CertgenBridge.Affine.cost_aff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Affine.cost_aff

/-- info: 'CertgenBridge.Affine.optimal_aff_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Affine.optimal_aff_iff

/-- info: 'CertgenBridge.Affine.mincost_aff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Affine.mincost_aff

/-- info: 'CertgenBridge.Affine.cost_translate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Affine.cost_translate

end CertgenBridge
